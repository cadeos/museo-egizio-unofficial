from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np
from shapely.geometry import Polygon

from .models import FragmentRecord, JoinRecord


MAX_FRACTURE_PLAN_PX = 1200


@dataclass(frozen=True)
class DifficultyParams:
    """Target fragment size; actual count is derived from papyrus area and canvas span."""

    target_fragment_area_px: int
    min_fragment_area_px: int
    min_fragment_extent_px: int
    min_fragment_compactness: float
    max_fragment_aspect: float
    min_fragments: int
    max_fragments: int
    gap_px: int
    edge_noise_px: float
    seed: int


@dataclass(frozen=True)
class FracturePlan:
    """Prepared canvas plus shared fracture layout (before extracting fragments)."""

    prepared_bgra: np.ndarray
    content_mask: np.ndarray
    labels: np.ndarray
    cut_polylines: list[np.ndarray]
    crop_box: tuple[int, int, int, int]
    params: DifficultyParams
    difficulty: str
    n_fragments_target: int
    plan_scale: float
    join_labels: np.ndarray
    seed: int


DIFFICULTY_PRESETS: dict[str, DifficultyParams] = {
    "L1": DifficultyParams(
        target_fragment_area_px=140_000,
        min_fragment_area_px=28_000,
        min_fragment_extent_px=55,
        min_fragment_compactness=0.20,
        max_fragment_aspect=7.0,
        min_fragments=8,
        max_fragments=50,
        gap_px=1,
        edge_noise_px=1.0,
        seed=42,
    ),
    "L2": DifficultyParams(
        target_fragment_area_px=55_000,
        min_fragment_area_px=12_000,
        min_fragment_extent_px=40,
        min_fragment_compactness=0.20,
        max_fragment_aspect=7.0,
        min_fragments=12,
        max_fragments=80,
        gap_px=2,
        edge_noise_px=1.5,
        seed=42,
    ),
    "L3": DifficultyParams(
        target_fragment_area_px=25_000,
        min_fragment_area_px=6_000,
        min_fragment_extent_px=30,
        min_fragment_compactness=0.18,
        max_fragment_aspect=8.0,
        min_fragments=18,
        max_fragments=120,
        gap_px=4,
        edge_noise_px=2.5,
        seed=42,
    ),
}


def _fracture_plan_scale(width: int, height: int) -> float:
    longest = max(width, height)
    if longest <= MAX_FRACTURE_PLAN_PX:
        return 1.0
    return MAX_FRACTURE_PLAN_PX / longest


def compute_n_fragments(
    papyrus_pixels: int,
    width: int,
    height: int,
    params: DifficultyParams,
) -> int:
    """Derive fragment count from papyrus area and shorter canvas dimension."""
    by_area = papyrus_pixels / params.target_fragment_area_px
    piece_span = max(40.0, params.target_fragment_area_px**0.5 * 0.85)
    by_span = min(width, height) / piece_span
    n = int(round(max(by_area, by_span)))
    return int(np.clip(n, params.min_fragments, params.max_fragments))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return mask
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    out = np.zeros_like(mask)
    out[labels == idx] = 255
    return out


def _contiguous_runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive [start, end] index runs where flags is True."""
    runs: list[tuple[int, int]] = []
    n = int(flags.shape[0])
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i + 1
        while j < n and flags[j]:
            j += 1
        runs.append((i, j - 1))
        i = j
    return runs


def _colour_scale_mask(bgr: np.ndarray, hsv: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """Mask colour calibration strips (horizontal checker + narrow vertical swatches)."""
    h, w = bgr.shape[:2]
    b, g, r = cv2.split(bgr)
    warm = (
        (r > g)
        & (g >= b - 5)
        & ((r.astype(int) - b) > 20)
        & (hsv[:, :, 1] > 12)
        & (hsv[:, :, 2] < 220)
    )
    ink = gray < 130
    scale_px = (hsv[:, :, 1] > 50) & ~warm & ~ink

    scale = np.zeros((h, w), dtype=bool)

    col_score = scale_px.mean(axis=0)
    for x0, x1 in _contiguous_runs(col_score > 0.45):
        if x1 - x0 + 1 <= 55:
            pad = 4
            scale[:, max(0, x0 - pad) : min(w, x1 + 1 + pad)] = True

    row_score = scale_px.mean(axis=1)
    for y0, y1 in _contiguous_runs(row_score > 0.03):
        band_h = y1 - y0 + 1
        if band_h > 280:
            continue
        band = row_score[y0 : y1 + 1]
        if band.mean() < 0.04:
            continue
        # A thin vertical swatch triggers a low row score on every row; skip that artefact.
        if band_h > h * 0.45 and float(band.max()) < 0.12:
            continue
        pad = 4
        scale[max(0, y0 - pad) : min(h, y1 + 1 + pad), :] = True

    return scale


def detect_papyrus_mask(bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Mask papyrus fibres/ink; exclude background and colour calibration strips."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(bgr)

    # Flat surround (grey/blue scan bed).
    background = (hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 170)

    # Tan/brown papyrus fibres and dark ink.
    warm = (
        (r > g)
        & (g >= b - 5)
        & ((r.astype(int) - b) > 20)
        & (hsv[:, :, 1] > 12)
        & (hsv[:, :, 2] < 220)
    )
    inkish = gray < 130

    # Local fibre texture (helps on downscaled scans).
    blur = cv2.GaussianBlur(gray, (0, 0), 2.5)
    local_var = cv2.blur((gray.astype(np.float32) - blur) ** 2, (21, 21))
    textured = local_var > 25.0

    scale_strip = _colour_scale_mask(bgr, hsv, gray)
    content = (warm | inkish | textured) & ~background & ~scale_strip
    mask = (content.astype(np.uint8)) * 255
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask = _largest_component(mask)

    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return np.ones((h, w), np.uint8) * 255, (0, 0, w, h)
    pad = 4
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return mask, (x0, y0, x1, y1)


def _natural_fracture_line(
    *,
    horizontal: bool,
    position: float,
    length: int,
    cross: int,
    rng: np.random.Generator,
    amplitude: float,
) -> np.ndarray:
    """
    Shared cut between two fragments: gentle organic tear, not a straight ruler line.
    """
    min_step = max(12, int(length * 0.028))
    max_step = max(min_step + 1, int(length * 0.11))
    knots_t: list[float] = [0.0]
    while knots_t[-1] < length - 1:
        knots_t.append(min(float(length - 1), knots_t[-1] + float(rng.integers(min_step, max_step + 1))))
    if knots_t[-1] != float(length - 1):
        knots_t.append(float(length - 1))
    knots_t_arr = np.array(knots_t, dtype=np.float64)

    n_knots = len(knots_t_arr)
    offsets = np.zeros(n_knots, dtype=np.float64)
    drift = 0.0
    for i in range(1, n_knots - 1):
        drift += rng.normal(0, amplitude * 0.38)
        if rng.random() < 0.07:
            drift += rng.uniform(-amplitude * 0.5, amplitude * 0.5)
        drift = float(np.clip(drift, -amplitude * 1.35, amplitude * 1.35))
        offsets[i] = drift

    t = np.arange(length, dtype=np.float64)
    offset = np.interp(t, knots_t_arr, offsets)

    if horizontal:
        ys = np.clip(position + offset, 0, cross - 1)
        xs = t
        return np.column_stack([xs, ys])
    xs = np.clip(position + offset, 0, cross - 1)
    ys = t
    return np.column_stack([xs, ys])


# Backwards-compatible alias used internally.
_shared_fracture_line = _natural_fracture_line


def _extreme_balance_offset(rng: np.random.Generator, extent: float) -> float:
    """Shift the cut line for very unequal piece sizes."""
    return float((rng.beta(0.28, 0.28) - 0.5) * extent)


def _wave_profile(
    along: np.ndarray,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Wavy displacement along a fracture line."""
    if along.size == 0:
        return along
    span = float(along.max() - along.min())
    n_knots = max(6, int(span / max(18.0, amplitude * 2.5)))
    knots = np.linspace(float(along.min()), float(along.max()), n_knots)
    offsets = np.zeros(n_knots, dtype=np.float64)
    drift = 0.0
    for i in range(1, n_knots - 1):
        drift += rng.normal(0, amplitude * 0.42)
        if rng.random() < 0.09:
            drift += rng.uniform(-amplitude * 0.65, amplitude * 0.65)
        drift = float(np.clip(drift, -amplitude * 1.75, amplitude * 1.75))
        offsets[i] = drift
    return np.interp(along, knots, offsets)


def _fracture_bsp_labels(
    width: int,
    height: int,
    n_fragments: int,
    rng: np.random.Generator,
    *,
    content_mask: np.ndarray | None = None,
    gap_px: int = 0,
    edge_noise_px: float = 0.0,
    min_split_pixels: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """
    Recursive splits along random angled, wavy lines — disparate organic shapes.
    """
    if content_mask is not None:
        labels = np.full((height, width), -1, dtype=np.int32)
        labels[content_mask > 0] = 0
    else:
        labels = np.zeros((height, width), dtype=np.int32)
    n_labels = 1
    papyrus_pixels = max(1, int((labels >= 0).sum()))
    min_pixels = min_split_pixels or max(200, papyrus_pixels // max(6, n_fragments * 16))
    min_span = max(16, int(min(width, height) // max(4, n_fragments * 3)))
    cut_polylines: list[np.ndarray] = []
    gap_half = gap_px / 2.0

    while n_labels < n_fragments:
        best_label = -1
        best_area = 0
        for lid in range(n_labels):
            ys, xs = np.where(labels == lid)
            if ys.size == 0:
                continue
            area = ys.size
            rw = int(xs.max() - xs.min() + 1)
            rh = int(ys.max() - ys.min() + 1)
            if area < 2 * min_pixels:
                continue
            if rw < 2 * min_span and rh < 2 * min_span:
                continue
            if area > best_area:
                best_area = area
                best_label = lid

        if best_label < 0:
            break

        ys, xs = np.where(labels == best_label)
        cx = float(xs.mean())
        cy = float(ys.mean())
        rw = float(xs.max() - xs.min() + 1)
        rh = float(ys.max() - ys.min() + 1)
        span = max(rw, rh, float(min_span) * 2.0)

        angle = float(rng.uniform(0.0, np.pi))
        nx, ny = float(np.cos(angle)), float(np.sin(angle))
        tx, ty = -ny, nx

        extent = abs(nx) * rw + abs(ny) * rh
        offset_base = _extreme_balance_offset(rng, extent)
        amp = max(12.0, span * 0.038) + edge_noise_px * 0.45

        xx_f = xs.astype(np.float64)
        yy_f = ys.astype(np.float64)
        along = (xx_f - cx) * tx + (yy_f - cy) * ty
        wave = _wave_profile(along, amp, rng)
        signed = (xx_f - cx) * nx + (yy_f - cy) * ny - offset_base + wave

        new_label = n_labels
        new_side = signed >= gap_half
        left_n = int((~new_side).sum())
        right_n = int(new_side.sum())
        if left_n < min_pixels or right_n < min_pixels:
            # Retry this split with a different angle/offset.
            for _ in range(6):
                angle = float(rng.uniform(0.0, np.pi))
                nx, ny = float(np.cos(angle)), float(np.sin(angle))
                tx, ty = -ny, nx
                offset_base = _extreme_balance_offset(rng, extent)
                along = (xx_f - cx) * tx + (yy_f - cy) * ty
                wave = _wave_profile(along, amp, rng)
                signed = (xx_f - cx) * nx + (yy_f - cy) * ny - offset_base + wave
                new_side = signed >= gap_half
                left_n = int((~new_side).sum())
                right_n = int(new_side.sum())
                if left_n >= min_pixels and right_n >= min_pixels:
                    break
            else:
                continue

        n_labels += 1

        if gap_half > 0:
            gap_m = np.abs(signed) <= gap_half
            labels[ys[gap_m], xs[gap_m]] = -1

        labels[ys[new_side], xs[new_side]] = new_label

        along_line = np.linspace(float(along.min()), float(along.max()), 220)
        wave_line = _wave_profile(along_line, amp, rng)
        dist_line = offset_base - wave_line
        poly = np.column_stack(
            [
                cx + along_line * tx + dist_line * nx,
                cy + along_line * ty + dist_line * ny,
            ]
        )
        cut_polylines.append(poly)

    if n_labels < 2:
        raise RuntimeError("BSP partition failed to produce multiple regions")

    # Drop empty labels and pack ids contiguously.
    packed = np.full_like(labels, -1)
    next_id = 0
    for lid in sorted(_label_ids(labels)):
        m = labels == lid
        if not m.any():
            continue
        packed[m] = next_id
        next_id += 1
    labels = packed

    return labels, cut_polylines


def _joins_from_labels(
    labels: np.ndarray,
    band_to_frag: dict[int, int],
    bboxes: list[tuple[int, int, int, int]],
) -> list[JoinRecord]:
    """Join records for every pair of fragments that share a label border."""
    pairs: set[tuple[int, int]] = set()

    a = labels[:, :-1].ravel()
    b = labels[:, 1:].ravel()
    m = (a >= 0) & (b >= 0) & (a != b)
    if m.any():
        aa, bb = a[m], b[m]
        stacked = np.stack([np.minimum(aa, bb), np.maximum(aa, bb)], axis=1)
        pairs.update((int(x), int(y)) for x, y in np.unique(stacked, axis=0))

    a = labels[:-1, :].ravel()
    b = labels[1:, :].ravel()
    m = (a >= 0) & (b >= 0) & (a != b)
    if m.any():
        aa, bb = a[m], b[m]
        stacked = np.stack([np.minimum(aa, bb), np.maximum(aa, bb)], axis=1)
        pairs.update((int(x), int(y)) for x, y in np.unique(stacked, axis=0))

    joins: list[JoinRecord] = []
    for a_band, b_band in sorted(pairs):
        if a_band not in band_to_frag or b_band not in band_to_frag:
            continue
        a = band_to_frag[a_band]
        b = band_to_frag[b_band]
        ax0, ay0, _, _ = bboxes[a]
        bx0, by0, _, _ = bboxes[b]
        joins.append(
            JoinRecord(
                a=a,
                b=b,
                offset_a_to_b=(float(bx0 - ax0), float(by0 - ay0)),
                angle_deg=0.0,
            )
        )
    return joins


def _joins_from_exported_fragments(
    fragments: list[np.ndarray],
    bboxes: list[tuple[int, int, int, int]],
    *,
    contact_radius_px: int,
) -> list[JoinRecord]:
    """Recover true adjacencies after gaps and independent edge roughening."""
    radius = max(1, int(contact_radius_px))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (2 * radius + 1, 2 * radius + 1),
    )
    expanded: list[tuple[np.ndarray, tuple[int, int, int, int]]] = []
    for fragment, (x0, y0, x1, y1) in zip(fragments, bboxes, strict=True):
        alpha = (fragment[:, :, 3] > 0).astype(np.uint8)
        padded = cv2.copyMakeBorder(
            alpha,
            radius,
            radius,
            radius,
            radius,
            cv2.BORDER_CONSTANT,
            value=0,
        )
        expanded.append(
            (
                cv2.dilate(padded, kernel),
                (x0 - radius, y0 - radius, x1 + radius, y1 + radius),
            )
        )

    joins: list[JoinRecord] = []
    min_contact = max(8, radius * 2)
    for a in range(len(fragments)):
        dilated_a, da = expanded[a]
        ax0, ay0, _, _ = bboxes[a]
        for b in range(a + 1, len(fragments)):
            bx0, by0, bx1, by1 = bboxes[b]
            ix0 = max(da[0], bx0)
            iy0 = max(da[1], by0)
            ix1 = min(da[2], bx1)
            iy1 = min(da[3], by1)
            if ix0 >= ix1 or iy0 >= iy1:
                continue

            a_view = dilated_a[
                iy0 - da[1] : iy1 - da[1],
                ix0 - da[0] : ix1 - da[0],
            ]
            b_alpha = fragments[b][:, :, 3] > 0
            b_view = b_alpha[
                iy0 - by0 : iy1 - by0,
                ix0 - bx0 : ix1 - bx0,
            ]
            if int(np.count_nonzero(a_view & b_view)) < min_contact:
                continue
            joins.append(
                JoinRecord(
                    a=a,
                    b=b,
                    offset_a_to_b=(float(bx0 - ax0), float(by0 - ay0)),
                    angle_deg=0.0,
                )
            )
    return joins


def _refine_labels_to_connected_fragments(
    labels: np.ndarray,
    content_mask: np.ndarray,
    *,
    min_pixels: int,
) -> tuple[np.ndarray, int]:
    """
    Split fracture labels wherever papyrus forms disjoint islands.
    Each connected component becomes its own fragment id in schema and export.
    """
    refined = np.full_like(labels, -1)
    next_id = 0
    for band_id in _label_ids(labels):
        region = ((labels == band_id) & (content_mask > 0)).astype(np.uint8)
        n_cc, cc = cv2.connectedComponents(region)
        component_areas: list[tuple[int, int]] = []
        for cc_id in range(1, n_cc):
            area = int((cc == cc_id).sum())
            if area >= min_pixels:
                component_areas.append((cc_id, area))
        if not component_areas:
            continue
        component_areas.sort(key=lambda item: item[1], reverse=True)
        largest = component_areas[0][1]
        for cc_id, area in component_areas:
            if cc_id != component_areas[0][0] and area < largest * 0.22:
                continue
            refined[cc == cc_id] = next_id
            next_id += 1

    if next_id < 2:
        raise RuntimeError("Connected-component refinement produced too few fragments")
    return refined, next_id


def _pack_label_ids(labels: np.ndarray) -> np.ndarray:
    packed = np.full_like(labels, -1)
    for i, lid in enumerate(_label_ids(labels)):
        packed[labels == lid] = i
    return packed


def _fragment_mask_metrics(mask: np.ndarray) -> tuple[int, int, float, float]:
    area = int((mask > 0).sum())
    if area == 0:
        return 0, 0, 0.0, 1.0
    ys, xs = np.where(mask > 0)
    width = int(xs.max() - xs.min() + 1)
    height = int(ys.max() - ys.min() + 1)
    compactness = area / max(1, width * height)
    aspect = max(width, height) / max(1, min(width, height))
    return area, min(width, height), compactness, aspect


def _is_valid_fragment_mask(
    mask: np.ndarray,
    params: DifficultyParams,
    *,
    scale: float = 1.0,
) -> bool:
    area, min_side, compactness, aspect = _fragment_mask_metrics(mask)
    min_area = max(80, int(params.min_fragment_area_px * scale * scale))
    min_extent = max(3, int(params.min_fragment_extent_px * scale))
    if area < min_area:
        return False
    if min_side < min_extent:
        return False
    if compactness < params.min_fragment_compactness:
        return False
    if aspect > params.max_fragment_aspect:
        return False
    return True


def _has_single_dominant_component(mask: np.ndarray, *, min_dominance: float = 0.9) -> bool:
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return False
    if n == 2:
        return True
    areas = stats[1:, cv2.CC_STAT_AREA]
    total = int(areas.sum())
    if total <= 0:
        return False
    return int(areas.max()) / total >= min_dominance


def _plan_edge_amplitude(params: DifficultyParams) -> float:
    """Fixed tear scale in planning pixels — same morphology on every scan size."""
    return max(1.8, params.edge_noise_px * 2.0)


def _export_edge_amplitude(params: DifficultyParams, plan_scale: float) -> float:
    """Equivalent full-resolution tear size after planning-space roughening."""
    return _plan_edge_amplitude(params) / max(plan_scale, 1e-6)


def _prepare_export_mask(
    ideal_mask: np.ndarray,
    *,
    plan_scale: float,
    full_bbox: tuple[int, int, int, int],
    content_mask: np.ndarray,
    rng: np.random.Generator,
    params: DifficultyParams,
) -> np.ndarray | None:
    """
    Roughen fragment edges at planning resolution, then upscale smoothly.
    Planning tear amplitude is constant across scans for consistent edge morphology.
    """
    roughen_amp = _plan_edge_amplitude(params)
    if plan_scale < 0.95:
        mask = _apply_edge_roughening(
            ideal_mask, rng, roughen_amp, params, scale=plan_scale
        )
        x0, y0, x1, y1 = full_bbox
        target_w, target_h = x1 - x0, y1 - y0
        if target_w <= 0 or target_h <= 0:
            return None
        upscaled = cv2.resize(mask, (target_w, target_h), interpolation=cv2.INTER_LINEAR)
        mask = np.where(upscaled > 127, 255, 0).astype(np.uint8)
        mask = cv2.bitwise_and(mask, content_mask[y0:y1, x0:x1])
        mask = _largest_component(mask)
    else:
        mask = _apply_edge_roughening(ideal_mask, rng, roughen_amp, params)

    if not _is_valid_fragment_mask(mask, params):
        return None
    if not _has_single_dominant_component(mask):
        return None
    return mask


def _correlated_edge_offsets(
    n: int,
    amplitude: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Low-frequency normal displacements along a closed contour."""
    if n <= 0:
        return np.zeros(0, dtype=np.float64)
    raw = rng.normal(0.0, amplitude * 0.55, size=n)
    width = max(5, int(round(amplitude * 3.5)) | 1)
    x = np.linspace(-2.0, 2.0, width)
    kernel = np.exp(-(x**2))
    kernel /= kernel.sum()
    padded = np.concatenate([raw[-width:], raw, raw[:width]])
    smoothed = np.convolve(padded, kernel, mode="same")[width : width + n]
    return np.clip(smoothed, -amplitude * 1.15, amplitude * 1.15)


def _roughen_fragment_mask(
    mask: np.ndarray,
    rng: np.random.Generator,
    amplitude_px: float,
) -> np.ndarray:
    """
    Perturb the fragment outline with a gentle organic tear.
    Each fragment is roughened independently so mates stay similar but not exact.
    """
    if amplitude_px < 0.75:
        return mask

    amp = float(amplitude_px)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return mask
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2).astype(np.float64)
    if contour.shape[0] < 8:
        return mask

    step = max(1, int(round(max(1.0, amp * 0.75))))
    pts = contour[::step]
    if pts.shape[0] < 6:
        pts = contour[:: max(1, len(contour) // 48)]

    prev = np.roll(pts, 1, axis=0)
    nxt = np.roll(pts, -1, axis=0)
    tangent = nxt - prev
    lengths = np.linalg.norm(tangent, axis=1, keepdims=True)
    lengths = np.maximum(lengths, 1e-6)
    normals = np.stack([-tangent[:, 1] / lengths[:, 0], tangent[:, 0] / lengths[:, 0]], axis=1)
    offsets = _correlated_edge_offsets(pts.shape[0], amp, rng)
    noisy = pts + normals * offsets[:, None]

    h, w = mask.shape
    roughened = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(roughened, [noisy.astype(np.int32)], 255)

    k = max(3, int(round(amp * 1.8)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    max_grow = cv2.dilate(mask, kernel, iterations=1)
    min_keep = cv2.erode(mask, kernel, iterations=1)
    roughened = cv2.bitwise_and(roughened, max_grow)
    roughened = cv2.bitwise_or(roughened, min_keep)
    roughened = _largest_component(roughened)
    return roughened


def _apply_edge_roughening(
    mask: np.ndarray,
    rng: np.random.Generator,
    amplitude_px: float,
    params: DifficultyParams,
    *,
    scale: float = 1.0,
) -> np.ndarray:
    for amp_scale in (1.0, 0.65):
        candidate = _roughen_fragment_mask(mask, rng, amplitude_px * amp_scale)
        if _is_valid_fragment_mask(candidate, params, scale=scale):
            return candidate
    return mask


def _band_mask(
    labels: np.ndarray,
    band_id: int,
    content_mask: np.ndarray,
    bbox: tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Mask for one fragment (already a single connected component)."""
    if bbox is None:
        region = (labels == band_id) & (content_mask > 0)
        if not region.any():
            return np.zeros_like(content_mask, dtype=np.uint8)
        ys, xs = np.where(region)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
    else:
        x0, y0, x1, y1 = bbox
    sub = ((labels[y0:y1, x0:x1] == band_id) & (content_mask[y0:y1, x0:x1] > 0)).astype(
        np.uint8
    ) * 255
    if bbox is None:
        return sub
    full = np.zeros_like(content_mask, dtype=np.uint8)
    full[y0:y1, x0:x1] = sub
    return full


def _band_bbox(
    labels: np.ndarray,
    band_id: int,
    content_mask: np.ndarray,
    *,
    pad: int = 2,
) -> tuple[int, int, int, int] | None:
    ys, xs = np.where((labels == band_id) & (content_mask > 0))
    if len(xs) == 0:
        return None
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(labels.shape[1], int(xs.max()) + 1 + pad)
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(labels.shape[0], int(ys.max()) + 1 + pad)
    return x0, y0, x1, y1


def _scale_bbox(
    bbox: tuple[int, int, int, int],
    scale: float,
    width: int,
    height: int,
    *,
    pad: int = 4,
) -> tuple[int, int, int, int]:
    inv = 1.0 / scale
    x0 = max(0, int(np.floor(bbox[0] * inv)) - pad)
    y0 = max(0, int(np.floor(bbox[1] * inv)) - pad)
    x1 = min(width, int(np.ceil(bbox[2] * inv)) + pad)
    y1 = min(height, int(np.ceil(bbox[3] * inv)) + pad)
    return x0, y0, x1, y1


def _mask_to_polygon(mask: np.ndarray) -> np.ndarray | None:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if contour.shape[0] < 3:
        return None
    return contour.reshape(-1, 2).astype(np.float32)


def _extract_fragment(
    image_bgra: np.ndarray,
    local_mask: np.ndarray,
    params: DifficultyParams,
    *,
    bbox: tuple[int, int, int, int],
) -> tuple[np.ndarray, tuple[int, int, int, int]] | None:
    if not _is_valid_fragment_mask(local_mask, params):
        return None

    n_cc, _ = cv2.connectedComponents(local_mask)
    if n_cc > 2:
        return None

    x0, y0, x1, y1 = bbox
    crop = image_bgra[y0:y1, x0:x1].copy()
    crop[:, :, 3] = local_mask
    crop[local_mask == 0, :3] = 0
    return crop, bbox


def _load_prepared_canvas(image_path: str) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    bgra = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
    if bgra is None:
        raise FileNotFoundError(image_path)
    if bgra.ndim == 2:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_GRAY2BGRA)
    elif bgra.shape[2] == 3:
        bgra = cv2.cvtColor(bgra, cv2.COLOR_BGR2BGRA)

    content_mask, crop_box = detect_papyrus_mask(bgra[:, :, :3])
    x0, y0, x1, y1 = crop_box
    return bgra[y0:y1, x0:x1], content_mask[y0:y1, x0:x1], crop_box


def plan_fractures(
    image_path: str,
    *,
    difficulty: Literal["L1", "L2", "L3"] = "L2",
    seed: int | None = None,
) -> FracturePlan:
    """Compute fracture layout on the full prepared papyrus canvas."""
    params = DIFFICULTY_PRESETS[difficulty]
    resolved_seed = params.seed if seed is None else int(seed)
    rng = np.random.default_rng(resolved_seed)
    prepared_bgra, content_mask, crop_box = _load_prepared_canvas(image_path)
    height, width = prepared_bgra.shape[:2]
    papyrus_pixels = max(1, int((content_mask > 0).sum()))
    n_fragments = compute_n_fragments(papyrus_pixels, width, height, params)

    plan_scale = _fracture_plan_scale(width, height)
    if plan_scale < 1.0:
        plan_w = max(1, int(round(width * plan_scale)))
        plan_h = max(1, int(round(height * plan_scale)))
        plan_mask = cv2.resize(content_mask, (plan_w, plan_h), interpolation=cv2.INTER_NEAREST)
    else:
        plan_w, plan_h = width, height
        plan_mask = content_mask

    plan_min_area = max(
        int(params.min_fragment_area_px * plan_scale * plan_scale * 1.15),
        int(papyrus_pixels * plan_scale * plan_scale) // max(6, n_fragments * 5),
    )
    plan_gap = max(1, int(round(params.gap_px * plan_scale))) if params.gap_px > 0 else 0
    labels, cut_polylines = _fracture_bsp_labels(
        plan_w,
        plan_h,
        n_fragments,
        rng,
        content_mask=plan_mask,
        gap_px=plan_gap,
        edge_noise_px=params.edge_noise_px * plan_scale,
        min_split_pixels=plan_min_area,
    )
    labels, _ = _refine_labels_to_connected_fragments(
        labels,
        plan_mask,
        min_pixels=plan_min_area,
    )
    labels = _pack_label_ids(labels)
    join_labels = labels.copy()

    if plan_scale < 1.0:
        labels = cv2.resize(labels, (width, height), interpolation=cv2.INTER_NEAREST)
        scale_up = 1.0 / plan_scale
        cut_polylines = [
            poly * scale_up
            for poly in cut_polylines
        ]

    return FracturePlan(
        prepared_bgra=prepared_bgra,
        content_mask=content_mask,
        labels=labels,
        cut_polylines=cut_polylines,
        crop_box=crop_box,
        params=params,
        difficulty=difficulty,
        n_fragments_target=n_fragments,
        plan_scale=plan_scale,
        join_labels=join_labels,
        seed=resolved_seed,
    )


def _label_ids(labels: np.ndarray) -> list[int]:
    return [int(x) for x in np.unique(labels) if int(x) >= 0]


def _mask_centroid(mask: np.ndarray) -> tuple[int, int]:
    """Centroid guaranteed inside the largest closed region."""
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        ys, xs = np.where(mask > 0)
        if len(xs) == 0:
            return 0, 0
        return int(xs.mean()), int(ys.mean())
    contour = max(contours, key=cv2.contourArea)
    moments = cv2.moments(contour)
    if moments["m00"] > 0:
        return int(moments["m10"] / moments["m00"]), int(moments["m01"] / moments["m00"])
    pts = contour.reshape(-1, 2)
    return int(pts[:, 0].mean()), int(pts[:, 1].mean())


def render_fracture_schema(
    plan: FracturePlan,
    *,
    band_to_frag: dict[int, int] | None = None,
) -> np.ndarray:
    """Draw coloured regions with closed fragment outlines and fragment indices."""
    bgra = plan.prepared_bgra
    bgr = cv2.cvtColor(bgra, cv2.COLOR_BGRA2BGR) if bgra.shape[2] == 4 else bgra.copy()
    out = bgr.astype(np.float32)
    h, w = out.shape[:2]

    if band_to_frag is not None:
        band_ids = sorted(band_to_frag.keys())
    else:
        band_ids = _label_ids(plan.labels)

    for band_id in band_ids:
        mask = (plan.labels == band_id) & (plan.content_mask > 0)
        if not mask.any():
            continue
        display_id = band_to_frag[band_id] if band_to_frag is not None else band_id
        hue = int((display_id * 47) % 180)
        tint = cv2.cvtColor(
            np.uint8([[[hue, 170, 235]]]), cv2.COLOR_HSV2BGR
        )[0, 0].astype(np.float32)
        out[mask] = out[mask] * 0.58 + tint * 0.42

    gap_mask = (plan.labels < 0) & (plan.content_mask > 0)
    if gap_mask.any():
        out[gap_mask] = out[gap_mask] * 0.35 + np.array([30.0, 30.0, 220.0]) * 0.65

    vis = np.clip(out, 0, 255).astype(np.uint8)
    line_w = max(2, int(round(min(h, w) * 0.0018)))

    for band_id in band_ids:
        mask = ((plan.labels == band_id) & (plan.content_mask > 0)).astype(np.uint8) * 255
        if mask.sum() == 0:
            continue
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(vis, contours, -1, (0, 0, 255), line_w, lineType=cv2.LINE_AA)

    for band_id in band_ids:
        mask = ((plan.labels == band_id) & (plan.content_mask > 0)).astype(np.uint8) * 255
        if mask.sum() == 0:
            continue
        display_id = band_to_frag[band_id] if band_to_frag is not None else band_id
        cx, cy = _mask_centroid(mask)
        label = f"{display_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = max(0.6, min(h, w) / 1800.0)
        thick = max(1, int(round(scale * 2)))
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        cv2.rectangle(
            vis,
            (cx - tw // 2 - 6, cy - th // 2 - 6),
            (cx + tw // 2 + 6, cy + th // 2 + 6),
            (0, 0, 0),
            -1,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            vis,
            label,
            (cx - tw // 2, cy + th // 2),
            font,
            scale,
            (255, 255, 255),
            thick,
            lineType=cv2.LINE_AA,
        )

    return vis


def fragments_from_plan(
    plan: FracturePlan,
) -> tuple[list[np.ndarray], list[FragmentRecord], list[JoinRecord], dict]:
    bgra = plan.prepared_bgra
    height, width = bgra.shape[:2]

    if plan.plan_scale < 1.0:
        plan_mask = cv2.resize(
            plan.content_mask,
            (plan.join_labels.shape[1], plan.join_labels.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
    else:
        plan_mask = plan.content_mask

    fragments: list[np.ndarray] = []
    records: list[FragmentRecord] = []
    bboxes: list[tuple[int, int, int, int]] = []
    band_to_frag: dict[int, int] = {}

    edge_amplitude = _export_edge_amplitude(plan.params, plan.plan_scale)
    base_rng = np.random.default_rng(plan.seed)

    band_candidates: list[tuple[int, int, tuple[int, int, int, int], tuple[int, int, int, int]]] = []
    for band_id in _label_ids(plan.join_labels):
        plan_bbox = _band_bbox(plan.join_labels, band_id, plan_mask)
        if plan_bbox is None:
            continue
        px0, py0, px1, py1 = plan_bbox
        plan_area = int(
            ((plan.join_labels[py0:py1, px0:px1] == band_id) & (plan_mask[py0:py1, px0:px1] > 0)).sum()
        )
        full_equiv_area = int(plan_area / max(plan.plan_scale * plan.plan_scale, 1e-6))
        if full_equiv_area < int(plan.params.min_fragment_area_px * 1.1):
            continue
        if plan.plan_scale < 1.0:
            bbox = _scale_bbox(plan_bbox, plan.plan_scale, width, height)
        else:
            bbox = plan_bbox
        band_candidates.append((full_equiv_area, band_id, plan_bbox, bbox))

    band_candidates.sort(key=lambda item: item[0], reverse=True)
    band_candidates = band_candidates[: plan.params.max_fragments]

    for _area, band_id, plan_bbox, bbox in band_candidates:
        x0, y0, x1, y1 = bbox
        px0, py0, px1, py1 = plan_bbox
        if plan.plan_scale < 0.95:
            ideal = (
                (plan.join_labels[py0:py1, px0:px1] == band_id)
                & (plan_mask[py0:py1, px0:px1] > 0)
            ).astype(np.uint8) * 255
        else:
            ideal = (
                (plan.labels[y0:y1, x0:x1] == band_id) & (plan.content_mask[y0:y1, x0:x1] > 0)
            ).astype(np.uint8) * 255

        frag_rng = np.random.default_rng(base_rng.integers(0, 2**31 - 1) ^ (band_id * 1_000_003))
        local = _prepare_export_mask(
            ideal,
            plan_scale=plan.plan_scale,
            full_bbox=bbox,
            content_mask=plan.content_mask,
            rng=frag_rng,
            params=plan.params,
        )
        if local is None:
            continue
        extracted = _extract_fragment(bgra, local, plan.params, bbox=bbox)
        if extracted is None:
            continue
        frag, bbox = extracted
        local_mask = frag[:, :, 3]
        polygon = _mask_to_polygon(local_mask)
        if polygon is None:
            continue
        polygon[:, 0] += float(bbox[0])
        polygon[:, 1] += float(bbox[1])
        poly_shape = Polygon(polygon)
        cx, cy = float(poly_shape.centroid.x), float(poly_shape.centroid.y)

        idx = len(fragments)
        band_to_frag[band_id] = idx
        bboxes.append(bbox)
        records.append(
            FragmentRecord(
                id=idx,
                file=f"frag_{idx:02d}.png",
                centroid=(cx, cy),
                bbox=bbox,
                polygon=[(float(x), float(y)) for x, y in polygon],
            )
        )
        fragments.append(frag)

    if len(fragments) < 2:
        raise RuntimeError("Fracture split produced too few valid fragments")

    contact_radius = int(
        np.ceil(plan.params.gap_px + 2.0 * edge_amplitude + 2.0)
    )
    joins = _joins_from_exported_fragments(
        fragments,
        bboxes,
        contact_radius_px=contact_radius,
    )

    meta = {
        "difficulty": plan.difficulty,
        "width": width,
        "height": height,
        "n_fragments": len(fragments),
        "n_joins": len(joins),
        "crop_box": plan.crop_box,
        "params": plan.params.__dict__,
        "method": "fracture_organic_angled",
        "planned_fragments": plan.n_fragments_target,
        "target_fragment_area_px": plan.params.target_fragment_area_px,
        "min_fragment_area_px": plan.params.min_fragment_area_px,
        "edge_roughening_px": edge_amplitude,
        "plan_edge_roughening_px": _plan_edge_amplitude(plan.params),
        "plan_scale": plan.plan_scale,
        "cut_polylines": [line.tolist() for line in plan.cut_polylines],
        "band_to_frag": {str(k): v for k, v in band_to_frag.items()},
    }
    return fragments, records, joins, meta


def fragment_image(
    image_path: str,
    *,
    difficulty: Literal["L1", "L2", "L3"] = "L2",
    seed: int | None = None,
) -> tuple[list[np.ndarray], list[FragmentRecord], list[JoinRecord], dict]:
    """Split a papyrus scan into joinable strip-like fragments with ground truth."""
    plan = plan_fractures(image_path, difficulty=difficulty, seed=seed)
    return fragments_from_plan(plan)


def export_prepared_source(image_path: str) -> np.ndarray:
    """Return cropped papyrus canvas (scales/background removed from extent)."""
    prepared, _, _ = _load_prepared_canvas(image_path)
    return prepared
