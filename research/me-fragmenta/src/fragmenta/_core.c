#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

enum {
    GLOBAL_DIM = 24,
    SIDE_DIM = 12,
    N_SIDES = 4,
    FIBER_BINS = 8,
    DESCRIPTOR_DIM = GLOBAL_DIM + N_SIDES * SIDE_DIM + FIBER_BINS,
    ORIENT_BINS = 8,
    MAX_SIDE_SAMPLES = 96,
    PROFILE_LEN = 32,
    PROFILE_FLAT = N_SIDES * PROFILE_LEN,
    MAX_PROFILE_SHIFT = 8
};

typedef struct {
    Py_buffer view;
    Py_ssize_t height;
    Py_ssize_t width;
    int channels;
} ImageView;

typedef struct {
    int width, height, perimeter;
    uint8_t *data;
    float *lum;
} CompactMask;

typedef struct {
    int a;
    int b;
    double score;
} PairScoreJob;

typedef struct {
    double x, y, lum, grad_angle, grad_mag;
} EdgeSample;

static int image_open(PyObject *obj, ImageView *image) {
    if (PyObject_GetBuffer(obj, &image->view, PyBUF_STRIDES | PyBUF_FORMAT) < 0) {
        return 0;
    }
    if (image->view.ndim != 2 && image->view.ndim != 3) {
        PyErr_SetString(PyExc_ValueError, "expected a 2-D mask or HxWx4 image");
        PyBuffer_Release(&image->view);
        return 0;
    }
    if (image->view.itemsize != 1) {
        PyErr_SetString(PyExc_ValueError, "expected uint8 image data");
        PyBuffer_Release(&image->view);
        return 0;
    }
    image->height = image->view.shape[0];
    image->width = image->view.shape[1];
    image->channels = image->view.ndim == 3 ? (int)image->view.shape[2] : 1;
    if (image->channels != 1 && image->channels != 4) {
        PyErr_SetString(PyExc_ValueError, "expected one-channel mask or four-channel RGBA");
        PyBuffer_Release(&image->view);
        return 0;
    }
    return 1;
}

static inline uint8_t channel_at(const ImageView *im, Py_ssize_t y, Py_ssize_t x, int c) {
    const char *base = (const char *)im->view.buf;
    Py_ssize_t offset = y * im->view.strides[0] + x * im->view.strides[1];
    if (im->view.ndim == 3) {
        offset += c * im->view.strides[2];
    }
    return *((const uint8_t *)(base + offset));
}

static inline int opaque_at(const ImageView *im, Py_ssize_t y, Py_ssize_t x) {
    if (y < 0 || x < 0 || y >= im->height || x >= im->width) {
        return 0;
    }
    return channel_at(im, y, x, im->channels == 4 ? 3 : 0) > 0;
}

static inline double luminance_at(const ImageView *im, Py_ssize_t y, Py_ssize_t x) {
    if (im->channels != 4) {
        return (double)channel_at(im, y, x, 0);
    }
    double b = channel_at(im, y, x, 0);
    double g = channel_at(im, y, x, 1);
    double r = channel_at(im, y, x, 2);
    return 0.299 * r + 0.587 * g + 0.114 * b;
}

static void mask_free(CompactMask *mask) {
    PyMem_Free(mask->data);
    PyMem_Free(mask->lum);
    mask->data = NULL;
    mask->lum = NULL;
}

static int mask_compact(const ImageView *im, CompactMask *out, int max_dim) {
    Py_ssize_t min_x = im->width, min_y = im->height, max_x = -1, max_y = -1;
    for (Py_ssize_t y = 0; y < im->height; ++y) {
        for (Py_ssize_t x = 0; x < im->width; ++x) {
            if (!opaque_at(im, y, x)) continue;
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
        }
    }
    if (max_x < min_x || max_y < min_y) return 0;
    int source_w = (int)(max_x - min_x + 1);
    int source_h = (int)(max_y - min_y + 1);
    int step = (source_w > source_h ? source_w : source_h) / max_dim + 1;
    out->width = (source_w + step - 1) / step;
    out->height = (source_h + step - 1) / step;
    out->data = PyMem_Calloc((size_t)out->width * (size_t)out->height, 1);
    out->lum = PyMem_Calloc((size_t)out->width * (size_t)out->height, sizeof(float));
    out->perimeter = 0;
    if (out->data == NULL || out->lum == NULL) {
        mask_free(out);
        return 0;
    }
    for (int y = 0; y < out->height; ++y) {
        for (int x = 0; x < out->width; ++x) {
            Py_ssize_t sy = min_y + (Py_ssize_t)y * step;
            Py_ssize_t sx = min_x + (Py_ssize_t)x * step;
            int opaque = opaque_at(im, sy, sx);
            out->data[y * out->width + x] = (uint8_t)opaque;
            out->lum[y * out->width + x] = opaque ? (float)luminance_at(im, sy, sx) : 0.0f;
        }
    }
    for (int y = 0; y < out->height; ++y) {
        for (int x = 0; x < out->width; ++x) {
            if (!out->data[y * out->width + x]) continue;
            if (x == 0 || y == 0 || x + 1 == out->width || y + 1 == out->height ||
                !out->data[y * out->width + x - 1] ||
                !out->data[y * out->width + x + 1] ||
                !out->data[(y - 1) * out->width + x] ||
                !out->data[(y + 1) * out->width + x]) {
                ++out->perimeter;
            }
        }
    }
    return 1;
}

static inline int mask_at(const CompactMask *mask, int y, int x) {
    return x >= 0 && y >= 0 && x < mask->width && y < mask->height
        ? mask->data[y * mask->width + x] != 0 : 0;
}

static double pose_score(const CompactMask *a, const CompactMask *b, int dx, int dy) {
    int contact = 0, overlap = 0;
    for (int y = 0; y < a->height; ++y) {
        for (int x = 0; x < a->width; ++x) {
            if (!mask_at(a, y, x)) continue;
            int bx = x - dx, by = y - dy;
            if (mask_at(b, by, bx)) {
                ++overlap;
                continue;
            }
            int adjacent = 0;
            for (int oy = -1; oy <= 1 && !adjacent; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if ((ox != 0 || oy != 0) && mask_at(b, by + oy, bx + ox)) {
                        adjacent = 1;
                        break;
                    }
                }
            }
            contact += adjacent;
        }
    }
    double norm = sqrt((double)(a->perimeter + 1) * (double)(b->perimeter + 1));
    return ((double)contact - 5.0 * (double)overlap) / norm;
}

static double seam_score_masks(const CompactMask *a, const CompactMask *b) {
    double best = -1e30;
    for (int side = 0; side < 4; ++side) {
        if (side < 2) {
            int base_dx = side == 0 ? a->width : -b->width;
            for (int dx = base_dx - 5; dx <= base_dx + 5; ++dx) {
                for (int dy = -b->height + 3; dy <= a->height - 3; dy += 2) {
                    double score = pose_score(a, b, dx, dy);
                    if (score > best) best = score;
                }
            }
        } else {
            int base_dy = side == 2 ? a->height : -b->height;
            for (int dy = base_dy - 5; dy <= base_dy + 5; ++dy) {
                for (int dx = -b->width + 3; dx <= a->width - 3; dx += 2) {
                    double score = pose_score(a, b, dx, dy);
                    if (score > best) best = score;
                }
            }
        }
    }
    return best;
}

static void compute_global_embedding(const ImageView *im, double *values) {
    enum { BINS = 16 };
    memset(values, 0, sizeof(double) * GLOBAL_DIM);
    double rgb[3] = {0.0, 0.0, 0.0};
    double lum_sum = 0.0, lum_sq = 0.0;
    Py_ssize_t area = 0, perimeter = 0;
    Py_ssize_t min_x = im->width, min_y = im->height, max_x = -1, max_y = -1;

    for (Py_ssize_t y = 0; y < im->height; ++y) {
        for (Py_ssize_t x = 0; x < im->width; ++x) {
            if (!opaque_at(im, y, x)) continue;
            ++area;
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
            if (im->channels == 4) {
                double b = channel_at(im, y, x, 0);
                double g = channel_at(im, y, x, 1);
                double r = channel_at(im, y, x, 2);
                rgb[0] += r; rgb[1] += g; rgb[2] += b;
                double lum = 0.299 * r + 0.587 * g + 0.114 * b;
                lum_sum += lum;
                lum_sq += lum * lum;
            }
            int gx = opaque_at(im, y, x + 1) - opaque_at(im, y, x - 1);
            int gy = opaque_at(im, y + 1, x) - opaque_at(im, y - 1, x);
            if (gx != 0 || gy != 0) {
                double angle = atan2((double)gy, (double)gx) + M_PI;
                int bin = (int)(angle * BINS / (2.0 * M_PI)) % BINS;
                values[bin] += 1.0;
                ++perimeter;
            }
        }
    }
    if (area <= 0) return;
    double inv_perimeter = perimeter > 0 ? 1.0 / (double)perimeter : 0.0;
    for (int i = 0; i < BINS; ++i) values[i] *= inv_perimeter;
    double box_w = (double)(max_x - min_x + 1);
    double box_h = (double)(max_y - min_y + 1);
    double inv_area = 1.0 / (double)area;
    values[16] = (double)area / ((double)im->width * (double)im->height);
    values[17] = log((box_w + 1.0) / (box_h + 1.0));
    values[18] = (double)perimeter / sqrt((double)area);
    values[19] = rgb[0] * inv_area / 255.0;
    values[20] = rgb[1] * inv_area / 255.0;
    values[21] = rgb[2] * inv_area / 255.0;
    double mean_lum = lum_sum * inv_area;
    values[22] = mean_lum / 255.0;
    values[23] = sqrt(fmax(0.0, lum_sq * inv_area - mean_lum * mean_lum)) / 255.0;
}

static void local_gradient(const ImageView *im, Py_ssize_t y, Py_ssize_t x, double *angle, double *mag) {
    double gx = luminance_at(im, y, x + 1) - luminance_at(im, y, x - 1);
    double gy = luminance_at(im, y + 1, x) - luminance_at(im, y - 1, x);
    *angle = atan2(gy, gx);
    *mag = sqrt(gx * gx + gy * gy);
}

static int collect_side_samples(
    const ImageView *im,
    int side,
    EdgeSample *samples,
    int capacity
) {
    Py_ssize_t min_x = im->width, min_y = im->height, max_x = -1, max_y = -1;
    for (Py_ssize_t y = 0; y < im->height; ++y) {
        for (Py_ssize_t x = 0; x < im->width; ++x) {
            if (!opaque_at(im, y, x)) continue;
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
        }
    }
    if (max_x < min_x || max_y < min_y) return 0;

    int count = 0;
    if (side == 0 || side == 1) {
        for (Py_ssize_t y = min_y; y <= max_y && count < capacity; ++y) {
            Py_ssize_t edge_x = side == 0 ? min_x : max_x;
            for (Py_ssize_t x = min_x; x <= max_x; ++x) {
                if (!opaque_at(im, y, x)) continue;
                if (side == 0 && x < edge_x) edge_x = x;
                if (side == 1 && x > edge_x) edge_x = x;
            }
            if (!opaque_at(im, y, edge_x)) continue;
            int boundary = 0;
            if (side == 0) {
                boundary = !opaque_at(im, y, edge_x - 1);
            } else {
                boundary = !opaque_at(im, y, edge_x + 1);
            }
            if (!boundary) continue;
            double angle = 0.0, mag = 0.0;
            local_gradient(im, y, edge_x, &angle, &mag);
            samples[count].x = (double)(edge_x - min_x);
            samples[count].y = (double)(y - min_y);
            samples[count].lum = luminance_at(im, y, edge_x);
            samples[count].grad_angle = angle;
            samples[count].grad_mag = mag;
            ++count;
        }
    } else {
        for (Py_ssize_t x = min_x; x <= max_x && count < capacity; ++x) {
            Py_ssize_t edge_y = side == 2 ? min_y : max_y;
            for (Py_ssize_t y = min_y; y <= max_y; ++y) {
                if (!opaque_at(im, y, x)) continue;
                if (side == 2 && y < edge_y) edge_y = y;
                if (side == 3 && y > edge_y) edge_y = y;
            }
            if (!opaque_at(im, edge_y, x)) continue;
            int boundary = 0;
            if (side == 2) {
                boundary = !opaque_at(im, edge_y - 1, x);
            } else {
                boundary = !opaque_at(im, edge_y + 1, x);
            }
            if (!boundary) continue;
            double angle = 0.0, mag = 0.0;
            local_gradient(im, edge_y, x, &angle, &mag);
            samples[count].x = (double)(x - min_x);
            samples[count].y = (double)(edge_y - min_y);
            samples[count].lum = luminance_at(im, edge_y, x);
            samples[count].grad_angle = angle;
            samples[count].grad_mag = mag;
            ++count;
        }
    }
    return count;
}

static void compute_side_embedding_fixed(const EdgeSample *samples, int count, int side, double *out) {
    memset(out, 0, sizeof(double) * SIDE_DIM);
    if (count <= 1) return;

    double lum_sum = 0.0, lum_sq = 0.0;
    double pos_sum = 0.0, pos_sq = 0.0;
    double orient_hist[ORIENT_BINS] = {0.0};
    double orient_weight = 0.0;
    int horizontal = side == 2 || side == 3;

    for (int i = 0; i < count; ++i) {
        lum_sum += samples[i].lum;
        lum_sq += samples[i].lum * samples[i].lum;
        double pos = horizontal ? samples[i].x : samples[i].y;
        pos_sum += pos;
        pos_sq += pos * pos;
        double angle = samples[i].grad_angle + M_PI;
        int bin = (int)(angle * ORIENT_BINS / (2.0 * M_PI)) % ORIENT_BINS;
        orient_hist[bin] += samples[i].grad_mag;
        orient_weight += samples[i].grad_mag;
    }

    double inv = 1.0 / (double)count;
    double mean_lum = lum_sum * inv;
    double std_lum = sqrt(fmax(0.0, lum_sq * inv - mean_lum * mean_lum));
    double mean_pos = pos_sum * inv;
    double std_pos = sqrt(fmax(0.0, pos_sq * inv - mean_pos * mean_pos));

    out[0] = (double)count / (double)MAX_SIDE_SAMPLES;
    out[1] = mean_lum / 255.0;
    out[2] = std_lum / 255.0;
    out[3] = std_pos / fmax(1.0, mean_pos + 1.0);
    if (orient_weight > 1e-6) {
        for (int i = 0; i < ORIENT_BINS; ++i) {
            out[4 + i] = orient_hist[i] / orient_weight;
        }
    }
}

static void compute_fiber_histogram(const ImageView *im, double *hist) {
    memset(hist, 0, sizeof(double) * FIBER_BINS);
    double total = 0.0;
    for (Py_ssize_t y = 1; y < im->height - 1; ++y) {
        for (Py_ssize_t x = 1; x < im->width - 1; ++x) {
            if (!opaque_at(im, y, x)) continue;
            if (!opaque_at(im, y - 1, x) || !opaque_at(im, y + 1, x) ||
                !opaque_at(im, y, x - 1) || !opaque_at(im, y, x + 1)) {
                continue;
            }
            double angle = 0.0, mag = 0.0;
            local_gradient(im, y, x, &angle, &mag);
            if (mag < 2.0) continue;
            angle += M_PI;
            int bin = (int)(angle * FIBER_BINS / (2.0 * M_PI)) % FIBER_BINS;
            hist[bin] += mag;
            total += mag;
        }
    }
    if (total > 1e-6) {
        for (int i = 0; i < FIBER_BINS; ++i) hist[i] /= total;
    }
}

static void compute_descriptor(const ImageView *im, double *descriptor) {
    memset(descriptor, 0, sizeof(double) * DESCRIPTOR_DIM);
    compute_global_embedding(im, descriptor);
    EdgeSample samples[MAX_SIDE_SAMPLES];
    for (int side = 0; side < N_SIDES; ++side) {
        int count = collect_side_samples(im, side, samples, MAX_SIDE_SAMPLES);
        compute_side_embedding_fixed(
            samples,
            count,
            side,
            descriptor + GLOBAL_DIM + side * SIDE_DIM
        );
    }
    compute_fiber_histogram(im, descriptor + GLOBAL_DIM + N_SIDES * SIDE_DIM);
}

static void resample_side_profile(
    const ImageView *im,
    int side,
    double *profile
) {
    EdgeSample samples[MAX_SIDE_SAMPLES];
    int count = collect_side_samples(im, side, samples, MAX_SIDE_SAMPLES);
    memset(profile, 0, sizeof(double) * PROFILE_LEN);
    if (count <= 1) return;

    int horizontal = side == 2 || side == 3;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        double t = (double)i * (double)(count - 1) / (double)(PROFILE_LEN - 1);
        int idx = (int)floor(t);
        int next = idx + 1 < count ? idx + 1 : idx;
        double frac = t - (double)idx;
        double lum = samples[idx].lum * (1.0 - frac) + samples[next].lum * frac;
        profile[i] = lum / 255.0;
        (void)horizontal;
    }

    // Normalize and emphasize local variation (more robust than raw luminance).
    double mean = 0.0;
    for (int i = 0; i < PROFILE_LEN; ++i) mean += profile[i];
    mean /= (double)PROFILE_LEN;
    double var = 0.0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        double d = profile[i] - mean;
        var += d * d;
    }
    double std = sqrt(var / (double)PROFILE_LEN);
    if (std < 1e-6) std = 1.0;

    // Convert to first derivative (then z-score) to match edge texture rather than exposure.
    double prev = profile[0];
    profile[0] = 0.0;
    for (int i = 1; i < PROFILE_LEN; ++i) {
        double cur = profile[i];
        profile[i] = (cur - prev) / std;
        prev = cur;
    }
}

static void compute_border_profiles(const ImageView *im, double *profiles) {
    memset(profiles, 0, sizeof(double) * PROFILE_FLAT);
    for (int side = 0; side < N_SIDES; ++side) {
        resample_side_profile(im, side, profiles + side * PROFILE_LEN);
    }
}

static void resample_depth_profile(const ImageView *im, int side, double *profile) {
    Py_ssize_t min_x = im->width, min_y = im->height, max_x = -1, max_y = -1;
    for (Py_ssize_t y = 0; y < im->height; ++y) {
        for (Py_ssize_t x = 0; x < im->width; ++x) {
            if (!opaque_at(im, y, x)) continue;
            if (x < min_x) min_x = x;
            if (x > max_x) max_x = x;
            if (y < min_y) min_y = y;
            if (y > max_y) max_y = y;
        }
    }
    memset(profile, 0, sizeof(double) * PROFILE_LEN);
    if (max_x < min_x || max_y < min_y) return;

    double sum = 0.0;
    int filled = 0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        double depth = 0.0;
        int found = 0;
        if (side == 0 || side == 1) {
            Py_ssize_t y = min_y;
            if (PROFILE_LEN > 1) {
                y = min_y + (Py_ssize_t)llround(
                    (double)i * (double)(max_y - min_y) / (double)(PROFILE_LEN - 1)
                );
            }
            Py_ssize_t edge_x = side == 0 ? max_x + 1 : min_x - 1;
            for (Py_ssize_t x = min_x; x <= max_x; ++x) {
                if (!opaque_at(im, y, x)) continue;
                if (side == 0) {
                    if (x < edge_x) edge_x = x;
                } else if (x > edge_x) {
                    edge_x = x;
                }
                found = 1;
            }
            if (!found) {
                profile[i] = 0.0;
                continue;
            }
            depth = side == 0
                ? (double)(edge_x - min_x)
                : (double)(max_x - edge_x);
        } else {
            Py_ssize_t x = min_x;
            if (PROFILE_LEN > 1) {
                x = min_x + (Py_ssize_t)llround(
                    (double)i * (double)(max_x - min_x) / (double)(PROFILE_LEN - 1)
                );
            }
            Py_ssize_t edge_y = side == 2 ? max_y + 1 : min_y - 1;
            for (Py_ssize_t y = min_y; y <= max_y; ++y) {
                if (!opaque_at(im, y, x)) continue;
                if (side == 2) {
                    if (y < edge_y) edge_y = y;
                } else if (y > edge_y) {
                    edge_y = y;
                }
                found = 1;
            }
            if (!found) {
                profile[i] = 0.0;
                continue;
            }
            depth = side == 2
                ? (double)(edge_y - min_y)
                : (double)(max_y - edge_y);
        }
        profile[i] = depth;
        sum += depth;
        ++filled;
    }

    double mean = filled > 0 ? sum / (double)filled : 0.0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        if (profile[i] == 0.0 && filled == 0) {
            profile[i] = mean;
        }
    }
}

static void compute_depth_profiles(const ImageView *im, double *profiles) {
    memset(profiles, 0, sizeof(double) * PROFILE_FLAT);
    for (int side = 0; side < N_SIDES; ++side) {
        resample_depth_profile(im, side, profiles + side * PROFILE_LEN);
    }
}

static void compact_depth_profile(const CompactMask *mask, int side, double *profile) {
    memset(profile, 0, sizeof(double) * PROFILE_LEN);
    if (mask->width <= 0 || mask->height <= 0) return;

    double sum = 0.0;
    int filled = 0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        double depth = 0.0;
        int found = 0;
        if (side == 0 || side == 1) {
            int y = 0;
            if (PROFILE_LEN > 1) {
                y = (int)llround((double)i * (double)(mask->height - 1) / (double)(PROFILE_LEN - 1));
            }
            int edge_x = side == 0 ? mask->width : -1;
            for (int x = 0; x < mask->width; ++x) {
                if (!mask_at(mask, y, x)) continue;
                if (side == 0) {
                    if (x < edge_x) edge_x = x;
                } else if (x > edge_x) {
                    edge_x = x;
                }
                found = 1;
            }
            if (!found) continue;
            depth = side == 0
                ? (double)edge_x
                : (double)(mask->width - 1 - edge_x);
        } else {
            int x = 0;
            if (PROFILE_LEN > 1) {
                x = (int)llround((double)i * (double)(mask->width - 1) / (double)(PROFILE_LEN - 1));
            }
            int edge_y = side == 2 ? mask->height : -1;
            for (int y = 0; y < mask->height; ++y) {
                if (!mask_at(mask, y, x)) continue;
                if (side == 2) {
                    if (y < edge_y) edge_y = y;
                } else if (y > edge_y) {
                    edge_y = y;
                }
                found = 1;
            }
            if (!found) continue;
            depth = side == 2
                ? (double)edge_y
                : (double)(mask->height - 1 - edge_y);
        }
        profile[i] = depth;
        sum += depth;
        ++filled;
    }
    if (filled == 0) return;
    double mean = sum / (double)filled;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        if (profile[i] == 0.0) profile[i] = mean;
    }
}

static void compact_depth_profiles(const CompactMask *mask, double *profiles) {
    memset(profiles, 0, sizeof(double) * PROFILE_FLAT);
    for (int side = 0; side < N_SIDES; ++side) {
        compact_depth_profile(mask, side, profiles + side * PROFILE_LEN);
    }
}

static double depth_profile_stats(
    const double *a,
    const double *b,
    int shift,
    double *out_corr,
    double *out_std_a,
    double *out_std_b
) {
    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    int n = 0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        int j = i + shift;
        if (j < 0 || j >= PROFILE_LEN) continue;
        double va = a[i];
        double vb = b[j];
        sum_a += va;
        sum_b += vb;
        sum_aa += va * va;
        sum_bb += vb * vb;
        sum_ab += va * vb;
        ++n;
    }
    if (n < 6) {
        *out_corr = 0.0;
        *out_std_a = 0.0;
        *out_std_b = 0.0;
        return -1.0;
    }
    double inv = 1.0 / (double)n;
    double ma = sum_a * inv, mb = sum_b * inv;
    double var_a = fmax(0.0, sum_aa * inv - ma * ma);
    double var_b = fmax(0.0, sum_bb * inv - mb * mb);
    double std_a = sqrt(var_a);
    double std_b = sqrt(var_b);
    double denom = std_a * std_b;
    double corr = denom > 1e-9 ? (sum_ab * inv - ma * mb) / denom : 0.0;
    *out_corr = corr;
    *out_std_a = std_a;
    *out_std_b = std_b;
    return 0.0;
}

static double best_depth_anticorrelation(const double *a, const double *b) {
    double best = -1.0;
    for (int shift = -MAX_PROFILE_SHIFT; shift <= MAX_PROFILE_SHIFT; ++shift) {
        double corr = 0.0, std_a = 0.0, std_b = 0.0;
        if (depth_profile_stats(a, b, shift, &corr, &std_a, &std_b) < 0.0) {
            continue;
        }
        double amp = std_a < std_b ? std_a : std_b;
        double score = (-corr) * tanh(amp / 3.0);
        if (score > best) best = score;
    }
    return best;
}

static double geometric_complementary_flat(const double *depth_a, const double *depth_b) {
    static const int modes[4][2] = {{1, 0}, {0, 1}, {3, 2}, {2, 3}};
    double best = -1.0;
    for (int m = 0; m < 4; ++m) {
        double score = best_depth_anticorrelation(
            depth_a + modes[m][0] * PROFILE_LEN,
            depth_b + modes[m][1] * PROFILE_LEN
        );
        if (score > best) best = score;
    }
    return fmax(0.0, best);
}

static double profile_correlation_shifted(
    const double *a,
    const double *b,
    int shift,
    int *overlap_count
) {
    double sum_a = 0.0, sum_b = 0.0, sum_aa = 0.0, sum_bb = 0.0, sum_ab = 0.0;
    int n = 0;
    for (int i = 0; i < PROFILE_LEN; ++i) {
        int j = i + shift;
        if (j < 0 || j >= PROFILE_LEN) continue;
        double va = a[i];
        double vb = b[j];
        sum_a += va;
        sum_b += vb;
        sum_aa += va * va;
        sum_bb += vb * vb;
        sum_ab += va * vb;
        ++n;
    }
    if (overlap_count != NULL) *overlap_count = n;
    if (n < 6) return -1.0;
    double inv = 1.0 / (double)n;
    double ma = sum_a * inv, mb = sum_b * inv;
    double denom = sqrt(fmax(1e-9, (sum_aa * inv - ma * ma) * (sum_bb * inv - mb * mb)));
    return (sum_ab * inv - ma * mb) / denom;
}

static double best_profile_correlation(const double *a, const double *b, int *best_shift) {
    double best = -1.0;
    int shift = 0;
    for (int s = -MAX_PROFILE_SHIFT; s <= MAX_PROFILE_SHIFT; ++s) {
        double corr = profile_correlation_shifted(a, b, s, NULL);
        if (corr > best) {
            best = corr;
            shift = s;
        }
    }
    if (best_shift != NULL) *best_shift = shift;
    return best;
}

typedef struct {
    int attach_mode;
    int dx_hint;
    int dy_hint;
    double profile_score;
} PairPoseHint;

/* attach_mode: 0 right-left, 1 left-right, 2 bottom-top, 3 top-bottom */
static PairPoseHint best_pair_pose_hint(
    const double *profiles_a,
    const double *profiles_b,
    const CompactMask *mask_a,
    const CompactMask *mask_b
) {
    static const int modes[4][2] = {{1, 0}, {0, 1}, {3, 2}, {2, 3}};
    PairPoseHint best = {0, 0, 0, -1.0};

    for (int m = 0; m < 4; ++m) {
        int side_a = modes[m][0];
        int side_b = modes[m][1];
        int shift = 0;
        double corr = best_profile_correlation(
            profiles_a + side_a * PROFILE_LEN,
            profiles_b + side_b * PROFILE_LEN,
            &shift
        );
        if (corr <= best.profile_score) continue;

        PairPoseHint hint;
        hint.attach_mode = m;
        hint.profile_score = corr;
        int scale_y = mask_a->height > 1 ? mask_a->height / PROFILE_LEN : 1;
        int scale_x = mask_a->width > 1 ? mask_a->width / PROFILE_LEN : 1;
        if (m == 0) {
            hint.dx_hint = mask_a->width;
            hint.dy_hint = shift * scale_y;
        } else if (m == 1) {
            hint.dx_hint = -mask_b->width;
            hint.dy_hint = shift * scale_y;
        } else if (m == 2) {
            hint.dy_hint = mask_a->height;
            hint.dx_hint = shift * scale_x;
        } else {
            hint.dy_hint = -mask_b->height;
            hint.dx_hint = shift * scale_x;
        }
        best = hint;
    }
    return best;
}

static double seam_score_masks_guided(
    const CompactMask *a,
    const CompactMask *b,
    const PairPoseHint *hint,
    int window
) {
    if (hint == NULL || hint->profile_score < -0.5) {
        return seam_score_masks(a, b);
    }
    int base_dx = hint->dx_hint;
    int base_dy = hint->dy_hint;
    double best = -1e30;
    for (int dx = base_dx - window; dx <= base_dx + window; ++dx) {
        for (int dy = base_dy - window; dy <= base_dy + window; ++dy) {
            double score = pose_score(a, b, dx, dy);
            if (score > best) best = score;
        }
    }
    return best;
}

static double cross_seam_appearance_score(
    const CompactMask *a,
    const CompactMask *b,
    int dx,
    int dy
) {
    double lum_diff = 0.0;
    int contacts = 0;
    for (int y = 0; y < a->height; ++y) {
        for (int x = 0; x < a->width; ++x) {
            if (!mask_at(a, y, x)) continue;
            int bx = x - dx;
            int by = y - dy;
            if (mask_at(b, by, bx)) continue;
            int adjacent = 0;
            for (int oy = -1; oy <= 1 && !adjacent; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    if (mask_at(b, by + oy, bx + ox)) adjacent = 1;
                }
            }
            if (!adjacent) continue;
            float la = a->lum[y * a->width + x];
            float lb = 0.0f;
            int best_dist = 1000000;
            for (int oy = -1; oy <= 1; ++oy) {
                for (int ox = -1; ox <= 1; ++ox) {
                    if (ox == 0 && oy == 0) continue;
                    if (!mask_at(b, by + oy, bx + ox)) continue;
                    int dist = ox * ox + oy * oy;
                    if (dist < best_dist) {
                        best_dist = dist;
                        lb = b->lum[(by + oy) * b->width + (bx + ox)];
                    }
                }
            }
            lum_diff += fabs((double)la - (double)lb);
            ++contacts;
        }
    }
    if (contacts < 3) return -1.0;
    double mae = lum_diff / (double)contacts;
    return 1.0 - mae / 96.0;
}

static double fracture_pair_score(
    const CompactMask *a,
    const CompactMask *b,
    const double *profiles_a,
    const double *profiles_b,
    int window
) {
    PairPoseHint hint = best_pair_pose_hint(profiles_a, profiles_b, a, b);
    double profile = hint.profile_score;
    if (profile < -0.5) return -1.0;

    int search = window < 4 ? 4 : (window > 14 ? 14 : window);
    double best_appear = -1.0;
    for (int dx = hint.dx_hint - search; dx <= hint.dx_hint + search; ++dx) {
        for (int dy = hint.dy_hint - search; dy <= hint.dy_hint + search; ++dy) {
            double appear = cross_seam_appearance_score(a, b, dx, dy);
            if (appear > best_appear) best_appear = appear;
        }
    }

    double guided = seam_score_masks_guided(a, b, &hint, search);
    double profile_n = fmax(0.0, profile);
    double appear_n = best_appear > -0.5 ? fmax(0.0, best_appear) : 0.0;
    double guided_n = fmax(0.0, guided);
    return 0.40 * profile_n + 0.25 * appear_n + 0.35 * guided_n;
}

static double fracture_pair_score_refined(
    const CompactMask *a,
    const CompactMask *b,
    const double *profiles_a,
    const double *profiles_b,
    int window
) {
    PairPoseHint hint = best_pair_pose_hint(profiles_a, profiles_b, a, b);
    if (hint.profile_score < -0.5) return -1.0;
    int search = window < 6 ? 6 : (window > 16 ? 16 : window);
    double best_appear = -1.0;
    for (int dx = hint.dx_hint - search; dx <= hint.dx_hint + search; ++dx) {
        for (int dy = hint.dy_hint - search; dy <= hint.dy_hint + search; ++dy) {
            double appear = cross_seam_appearance_score(a, b, dx, dy);
            if (appear > best_appear) best_appear = appear;
        }
    }
    double guided = seam_score_masks_guided(a, b, &hint, search);
    double depth_a[PROFILE_FLAT], depth_b[PROFILE_FLAT];
    compact_depth_profiles(a, depth_a);
    compact_depth_profiles(b, depth_b);
    double geo_n = geometric_complementary_flat(depth_a, depth_b);
    double profile_n = fmax(0.0, hint.profile_score);
    double appear_n = best_appear > -0.5 ? fmax(0.0, best_appear) : 0.0;
    double guided_n = fmax(0.0, guided);
    return 0.25 * profile_n + 0.15 * appear_n + 0.45 * guided_n + 0.15 * geo_n;
}

static double combined_pair_score(
    const CompactMask *a,
    const CompactMask *b,
    const double *profiles_a,
    const double *profiles_b,
    int window,
    int refined
) {
    if (refined) {
        return fracture_pair_score_refined(a, b, profiles_a, profiles_b, window);
    }
    return fracture_pair_score(a, b, profiles_a, profiles_b, window);
}

static double profile_complementary_flat(const double *profiles_a, const double *profiles_b) {
    static const int modes[4][2] = {{1, 0}, {0, 1}, {3, 2}, {2, 3}};
    double best = -1.0;
    for (int m = 0; m < 4; ++m) {
        double corr = best_profile_correlation(
            profiles_a + modes[m][0] * PROFILE_LEN,
            profiles_b + modes[m][1] * PROFILE_LEN,
            NULL
        );
        if (corr > best) best = corr;
    }
    return best;
}

static PyObject *profile_complementary_score(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;
    if (!PyTuple_Check(a_obj) || !PyTuple_Check(b_obj) ||
        PyTuple_Size(a_obj) != PROFILE_FLAT || PyTuple_Size(b_obj) != PROFILE_FLAT) {
        PyErr_SetString(PyExc_ValueError, "profiles must be tuples of 128 floats");
        return NULL;
    }
    double pa[PROFILE_FLAT], pb[PROFILE_FLAT];
    for (int i = 0; i < PROFILE_FLAT; ++i) {
        pa[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(a_obj, i));
        pb[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(b_obj, i));
    }
    if (PyErr_Occurred()) return NULL;
    double score;
    Py_BEGIN_ALLOW_THREADS
    score = profile_complementary_flat(pa, pb);
    Py_END_ALLOW_THREADS
    return PyFloat_FromDouble(score);
}

static PyObject *border_profiles(PyObject *self, PyObject *obj) {
    (void)self;
    ImageView im;
    if (!image_open(obj, &im)) return NULL;
    double profiles[PROFILE_FLAT];
    Py_BEGIN_ALLOW_THREADS
    compute_border_profiles(&im, profiles);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&im.view);

    PyObject *tuple = PyTuple_New(PROFILE_FLAT);
    if (tuple == NULL) return NULL;
    for (int i = 0; i < PROFILE_FLAT; ++i) {
        PyTuple_SET_ITEM(tuple, i, PyFloat_FromDouble(profiles[i]));
    }
    return tuple;
}

static PyObject *depth_profiles(PyObject *self, PyObject *obj) {
    (void)self;
    ImageView im;
    if (!image_open(obj, &im)) return NULL;
    double profiles[PROFILE_FLAT];
    Py_BEGIN_ALLOW_THREADS
    compute_depth_profiles(&im, profiles);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&im.view);

    PyObject *tuple = PyTuple_New(PROFILE_FLAT);
    if (tuple == NULL) return NULL;
    for (int i = 0; i < PROFILE_FLAT; ++i) {
        PyTuple_SET_ITEM(tuple, i, PyFloat_FromDouble(profiles[i]));
    }
    return tuple;
}

static PyObject *geometric_complementary_score(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *a_obj, *b_obj;
    if (!PyArg_ParseTuple(args, "OO", &a_obj, &b_obj)) return NULL;
    if (!PyTuple_Check(a_obj) || !PyTuple_Check(b_obj) ||
        PyTuple_Size(a_obj) != PROFILE_FLAT || PyTuple_Size(b_obj) != PROFILE_FLAT) {
        PyErr_SetString(PyExc_ValueError, "depth profiles must be tuples of 128 floats");
        return NULL;
    }
    double pa[PROFILE_FLAT], pb[PROFILE_FLAT];
    for (int i = 0; i < PROFILE_FLAT; ++i) {
        pa[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(a_obj, i));
        pb[i] = PyFloat_AsDouble(PyTuple_GET_ITEM(b_obj, i));
    }
    if (PyErr_Occurred()) return NULL;
    double score;
    Py_BEGIN_ALLOW_THREADS
    score = geometric_complementary_flat(pa, pb);
    Py_END_ALLOW_THREADS
    return PyFloat_FromDouble(score);
}

static PyObject *pair_match_scores_batch(PyObject *self, PyObject *args, PyObject *kwargs) {
    (void)self;
    static char *kwlist[] = {"images", "profiles", "pairs", "max_dim", "window", "refined", NULL};
    PyObject *images_obj, *profiles_obj, *pairs_obj;
    int max_dim = 160;
    int window = 12;
    int refined = 0;
    if (!PyArg_ParseTupleAndKeywords(
            args, kwargs, "OOO|iip", kwlist,
            &images_obj, &profiles_obj, &pairs_obj, &max_dim, &window, &refined)) {
        return NULL;
    }
    if (!PyList_Check(images_obj) || !PyList_Check(profiles_obj)) {
        PyErr_SetString(PyExc_TypeError, "images and profiles must be lists");
        return NULL;
    }
    if (!PySequence_Check(pairs_obj)) {
        PyErr_SetString(PyExc_TypeError, "pairs must be a sequence");
        return NULL;
    }

    Py_ssize_t n_images = PyList_GET_SIZE(images_obj);
    if (PyList_GET_SIZE(profiles_obj) != n_images) {
        PyErr_SetString(PyExc_ValueError, "profiles list must match images length");
        return NULL;
    }
    Py_ssize_t n_pairs = PySequence_Size(pairs_obj);
    if (n_pairs < 0) return NULL;

    CompactMask *masks = PyMem_Calloc((size_t)n_images, sizeof(CompactMask));
    double *profiles = PyMem_Calloc((size_t)n_images * PROFILE_FLAT, sizeof(double));
    if (masks == NULL || profiles == NULL) {
        PyMem_Free(masks); PyMem_Free(profiles);
        return PyErr_NoMemory();
    }

    for (Py_ssize_t i = 0; i < n_images; ++i) {
        ImageView view;
        PyObject *image = PyList_GET_ITEM(images_obj, i);
        if (!image_open(image, &view)) {
            for (Py_ssize_t j = 0; j < i; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(profiles);
            return NULL;
        }
        if (!mask_compact(&view, &masks[i], max_dim)) {
            for (Py_ssize_t j = 0; j <= i; ++j) mask_free(&masks[j]);
            PyBuffer_Release(&view.view);
            PyMem_Free(masks); PyMem_Free(profiles);
            PyErr_SetString(PyExc_ValueError, "empty fragment mask in batch");
            return NULL;
        }
        PyBuffer_Release(&view.view);

        PyObject *prof_obj = PyList_GET_ITEM(profiles_obj, i);
        if (!PyTuple_Check(prof_obj) || PyTuple_Size(prof_obj) != PROFILE_FLAT) {
            for (Py_ssize_t j = 0; j <= i; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(profiles);
            PyErr_SetString(PyExc_ValueError, "each profile must be a tuple of 128 floats");
            return NULL;
        }
        for (int k = 0; k < PROFILE_FLAT; ++k) {
            profiles[i * PROFILE_FLAT + k] = PyFloat_AsDouble(PyTuple_GET_ITEM(prof_obj, k));
        }
    }

    PairScoreJob *jobs = PyMem_Calloc((size_t)n_pairs, sizeof(PairScoreJob));
    if (jobs == NULL) {
        for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
        PyMem_Free(masks); PyMem_Free(profiles);
        return PyErr_NoMemory();
    }

    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        PyObject *row = PySequence_GetItem(pairs_obj, i);
        if (row == NULL) goto batch_fail;
        PyObject *a_obj = PySequence_GetItem(row, 0);
        PyObject *b_obj = PySequence_GetItem(row, 1);
        Py_DECREF(row);
        if (a_obj == NULL || b_obj == NULL) {
            Py_XDECREF(a_obj); Py_XDECREF(b_obj);
            goto batch_fail;
        }
        jobs[i].a = (int)PyLong_AsLong(a_obj);
        jobs[i].b = (int)PyLong_AsLong(b_obj);
        Py_DECREF(a_obj);
        Py_DECREF(b_obj);
        if (PyErr_Occurred()) goto batch_fail;
        if (jobs[i].a < 0 || jobs[i].b < 0 ||
            jobs[i].a >= (int)n_images || jobs[i].b >= (int)n_images) {
            PyErr_SetString(PyExc_ValueError, "pair indices out of range");
            goto batch_fail;
        }
    }

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        const double *pa = profiles + jobs[i].a * PROFILE_FLAT;
        const double *pb = profiles + jobs[i].b * PROFILE_FLAT;
        jobs[i].score = combined_pair_score(
            &masks[jobs[i].a],
            &masks[jobs[i].b],
            pa,
            pb,
            window,
            refined
        );
    }
    Py_END_ALLOW_THREADS

    PyObject *scores = PyList_New(n_pairs);
    if (scores == NULL) goto batch_fail;
    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        PyList_SET_ITEM(scores, i, PyFloat_FromDouble(jobs[i].score));
    }
    PyMem_Free(jobs);
    for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
    PyMem_Free(masks);
    PyMem_Free(profiles);
    return scores;

batch_fail:
    PyMem_Free(jobs);
    for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
    PyMem_Free(masks);
    PyMem_Free(profiles);
    return NULL;
}

static PyObject *edge_embedding(PyObject *self, PyObject *obj) {
    (void)self;
    ImageView im;
    if (!image_open(obj, &im)) return NULL;
    double values[GLOBAL_DIM];
    Py_BEGIN_ALLOW_THREADS
    compute_global_embedding(&im, values);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&im.view);
    PyObject *tuple = PyTuple_New(GLOBAL_DIM);
    if (tuple == NULL) return NULL;
    for (int i = 0; i < GLOBAL_DIM; ++i) {
        PyTuple_SET_ITEM(tuple, i, PyFloat_FromDouble(values[i]));
    }
    return tuple;
}

static PyObject *fragment_descriptor(PyObject *self, PyObject *obj) {
    (void)self;
    ImageView im;
    if (!image_open(obj, &im)) return NULL;
    double descriptor[DESCRIPTOR_DIM];
    Py_BEGIN_ALLOW_THREADS
    compute_descriptor(&im, descriptor);
    Py_END_ALLOW_THREADS
    PyBuffer_Release(&im.view);

    PyObject *tuple = PyTuple_New(DESCRIPTOR_DIM);
    if (tuple == NULL) return NULL;
    for (int i = 0; i < DESCRIPTOR_DIM; ++i) {
        PyTuple_SET_ITEM(tuple, i, PyFloat_FromDouble(descriptor[i]));
    }
    return tuple;
}

static PyObject *seam_score(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *a_obj, *b_obj;
    int max_dim = 160;
    if (!PyArg_ParseTuple(args, "OO|i", &a_obj, &b_obj, &max_dim)) return NULL;
    if (max_dim < 32 || max_dim > 512) {
        PyErr_SetString(PyExc_ValueError, "max_dim must be between 32 and 512");
        return NULL;
    }
    ImageView a_view, b_view;
    if (!image_open(a_obj, &a_view)) return NULL;
    if (!image_open(b_obj, &b_view)) {
        PyBuffer_Release(&a_view.view);
        return NULL;
    }
    CompactMask a = {0}, b = {0};
    if (!mask_compact(&a_view, &a, max_dim) || !mask_compact(&b_view, &b, max_dim)) {
        mask_free(&a); mask_free(&b);
        PyBuffer_Release(&a_view.view); PyBuffer_Release(&b_view.view);
        PyErr_SetString(PyExc_ValueError, "empty fragment mask");
        return NULL;
    }
    PyBuffer_Release(&a_view.view); PyBuffer_Release(&b_view.view);
    double best;
    Py_BEGIN_ALLOW_THREADS
    best = seam_score_masks(&a, &b);
    Py_END_ALLOW_THREADS
    mask_free(&a); mask_free(&b);
    return PyFloat_FromDouble(best);
}

static PyObject *seam_scores_batch(PyObject *self, PyObject *args, PyObject *kwargs) {
    (void)self;
    static char *kwlist[] = {"images", "pairs", "max_dim", NULL};
    PyObject *images_obj, *pairs_obj;
    int max_dim = 160;
    if (!PyArg_ParseTupleAndKeywords(args, kwargs, "OO|i", kwlist, &images_obj, &pairs_obj, &max_dim)) {
        return NULL;
    }
    if (!PyList_Check(images_obj)) {
        PyErr_SetString(PyExc_TypeError, "images must be a list");
        return NULL;
    }
    if (!PySequence_Check(pairs_obj)) {
        PyErr_SetString(PyExc_TypeError, "pairs must be a sequence");
        return NULL;
    }

    Py_ssize_t n_images = PyList_GET_SIZE(images_obj);
    Py_ssize_t n_pairs = PySequence_Size(pairs_obj);
    if (n_pairs < 0) return NULL;

    CompactMask *masks = PyMem_Calloc((size_t)n_images, sizeof(CompactMask));
    ImageView *views = PyMem_Calloc((size_t)n_images, sizeof(ImageView));
    if (masks == NULL || views == NULL) {
        PyMem_Free(masks); PyMem_Free(views);
        return PyErr_NoMemory();
    }

    for (Py_ssize_t i = 0; i < n_images; ++i) {
        PyObject *item = PyList_GET_ITEM(images_obj, i);
        if (!image_open(item, &views[i])) {
            for (Py_ssize_t j = 0; j < i; ++j) {
                mask_free(&masks[j]);
                PyBuffer_Release(&views[j].view);
            }
            PyMem_Free(masks); PyMem_Free(views);
            return NULL;
        }
        if (!mask_compact(&views[i], &masks[i], max_dim)) {
            for (Py_ssize_t j = 0; j <= i; ++j) {
                mask_free(&masks[j]);
                PyBuffer_Release(&views[j].view);
            }
            PyMem_Free(masks); PyMem_Free(views);
            PyErr_SetString(PyExc_ValueError, "empty fragment mask in batch");
            return NULL;
        }
        PyBuffer_Release(&views[i].view);
    }

    PairScoreJob *jobs = PyMem_Calloc((size_t)n_pairs, sizeof(PairScoreJob));
    if (jobs == NULL) {
        for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
        PyMem_Free(masks); PyMem_Free(views);
        return PyErr_NoMemory();
    }

    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        PyObject *row = PySequence_GetItem(pairs_obj, i);
        if (row == NULL) {
            PyMem_Free(jobs);
            for (Py_ssize_t j = 0; j < n_images; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(views);
            return NULL;
        }
        PyObject *a_obj = PySequence_GetItem(row, 0);
        PyObject *b_obj = PySequence_GetItem(row, 1);
        Py_DECREF(row);
        if (a_obj == NULL || b_obj == NULL) {
            Py_XDECREF(a_obj); Py_XDECREF(b_obj);
            PyMem_Free(jobs);
            for (Py_ssize_t j = 0; j < n_images; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(views);
            return NULL;
        }
        jobs[i].a = (int)PyLong_AsLong(a_obj);
        jobs[i].b = (int)PyLong_AsLong(b_obj);
        Py_DECREF(a_obj);
        Py_DECREF(b_obj);
        if (PyErr_Occurred()) {
            PyMem_Free(jobs);
            for (Py_ssize_t j = 0; j < n_images; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(views);
            return NULL;
        }
        if (jobs[i].a < 0 || jobs[i].b < 0 || jobs[i].a >= (int)n_images || jobs[i].b >= (int)n_images) {
            PyMem_Free(jobs);
            for (Py_ssize_t j = 0; j < n_images; ++j) mask_free(&masks[j]);
            PyMem_Free(masks); PyMem_Free(views);
            PyErr_SetString(PyExc_ValueError, "pair indices out of range");
            return NULL;
        }
    }

    Py_BEGIN_ALLOW_THREADS
#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic)
#endif
    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        jobs[i].score = seam_score_masks(&masks[jobs[i].a], &masks[jobs[i].b]);
    }
    Py_END_ALLOW_THREADS

    PyObject *scores = PyList_New(n_pairs);
    if (scores == NULL) {
        PyMem_Free(jobs);
        for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
        PyMem_Free(masks); PyMem_Free(views);
        return NULL;
    }
    for (Py_ssize_t i = 0; i < n_pairs; ++i) {
        PyList_SET_ITEM(scores, i, PyFloat_FromDouble(jobs[i].score));
    }

    PyMem_Free(jobs);
    for (Py_ssize_t i = 0; i < n_images; ++i) mask_free(&masks[i]);
    PyMem_Free(masks);
    PyMem_Free(views);
    return scores;
}

static PyMethodDef methods[] = {
    {"edge_embedding", (PyCFunction)edge_embedding, METH_O,
     "Compute a compact edge/appearance embedding from a zero-copy buffer view."},
    {"fragment_descriptor", (PyCFunction)fragment_descriptor, METH_O,
     "Compute global, per-side and fiber descriptors (80 floats)."},
    {"seam_score", seam_score, METH_VARARGS,
     "Score the best non-overlapping translational seam between two fragments."},
    {"border_profiles", (PyCFunction)border_profiles, METH_O,
     "Dense 32-point luminance profiles for each border side (128 floats)."},
    {"depth_profiles", (PyCFunction)depth_profiles, METH_O,
     "Geometric fracture-depth profiles for each border side (128 floats)."},
    {"profile_complementary_score", profile_complementary_score, METH_VARARGS,
     "Best shifted correlation between complementary border profiles."},
    {"geometric_complementary_score", geometric_complementary_score, METH_VARARGS,
     "Best shifted anticorrelation between complementary fracture-depth profiles."},
    {"pair_match_scores_batch", (PyCFunction)pair_match_scores_batch, METH_VARARGS | METH_KEYWORDS,
     "Fracture-profile + cross-seam batched pair scoring (guided, no full seam scan)."},
    {"seam_scores_batch", (PyCFunction)seam_scores_batch, METH_VARARGS | METH_KEYWORDS,
     "Score many fragment pairs in parallel using cached compact masks."},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT,
    "_core",
    "Fragmenta native C11 kernels.",
    -1,
    methods
};

PyMODINIT_FUNC PyInit__core(void) {
    return PyModule_Create(&module);
}
