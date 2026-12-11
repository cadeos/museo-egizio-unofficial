from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..models import SyntheticSample
from ..storage import DataPaths
from .dataset import load_synthetic_samples
from .intra_document import evaluate_thoth_sample


@dataclass(frozen=True)
class VizConfig:
    top_k: int = 5
    tile_px: int = 160
    pad_px: int = 10
    header_px: int = 46
    bg_bgr: tuple[int, int, int] = (245, 245, 245)


def _load_sample(paths: DataPaths, *, synthetic_id: str) -> SyntheticSample:
    samples = load_synthetic_samples(paths.synthetic)
    sample = next((item for item in samples if item.synthetic_id == synthetic_id), None)
    if sample is None:
        raise RuntimeError(f"Sample not found: {synthetic_id}")
    return sample


def _gt_neighbors(sample: SyntheticSample) -> dict[int, set[int]]:
    relevant: dict[int, set[int]] = {record.id: set() for record in sample.fragments}
    for join in sample.joins:
        relevant[join.a].add(join.b)
        relevant[join.b].add(join.a)
    return relevant


def _tile_from_rgba(rgba: np.ndarray, *, tile_px: int) -> np.ndarray:
    img = rgba
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    if img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)

    alpha = img[:, :, 3].astype(np.float32) / 255.0
    bgr = cv2.cvtColor(img[:, :, :3], cv2.COLOR_RGB2BGR) if False else img[:, :, :3]
    # Input is BGRA already (cv2), so keep BGR.
    bgr = bgr.astype(np.float32)
    bg = np.full_like(bgr, 255.0)
    comp = bgr * alpha[..., None] + bg * (1.0 - alpha[..., None])
    comp = comp.astype(np.uint8)

    h, w = comp.shape[:2]
    scale = tile_px / max(h, w)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    resized = cv2.resize(comp, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((tile_px, tile_px, 3), 255, dtype=np.uint8)
    y0 = (tile_px - nh) // 2
    x0 = (tile_px - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


def _draw_border(img: np.ndarray, *, color: tuple[int, int, int], thickness: int = 4) -> None:
    h, w = img.shape[:2]
    cv2.rectangle(img, (0, 0), (w - 1, h - 1), color, thickness=thickness)


def _put_label(img: np.ndarray, text: str) -> None:
    cv2.putText(
        img,
        text,
        (8, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (10, 10, 10),
        2,
        cv2.LINE_AA,
    )


def render_thoth_document_viz(
    *,
    paths: DataPaths,
    synthetic_id: str,
    candidates_per_fragment: int,
    top_k: int = 5,
    output: Path,
) -> Path:
    """
    Create a visual grid: one row per query fragment.
    Columns: query + top-k candidates (by Fragmenta score) with GT neighbors highlighted.
    """
    cfg = VizConfig(top_k=top_k)
    sample = _load_sample(paths, synthetic_id=synthetic_id)
    sample_dir = paths.synthetic / sample.synthetic_id / "fragments"
    images = [
        cv2.imread(str(sample_dir / record.file), cv2.IMREAD_UNCHANGED)
        for record in sample.fragments
    ]
    if any(img is None for img in images):
        raise FileNotFoundError(f"Missing fragment images for {sample.synthetic_id}")
    rgba_images = [img if img is not None else np.zeros((1, 1, 4), np.uint8) for img in images]

    run, _result = evaluate_thoth_sample(
        sample,
        synthetic_root=paths.synthetic,
        candidates_per_fragment=candidates_per_fragment,
    )
    relevant = _gt_neighbors(sample)

    # Build per-query top-k list using computed scores only.
    n = len(sample.fragments)
    ranked: dict[int, list[tuple[int, float]]] = {}
    for q in range(n):
        items: list[tuple[int, float]] = []
        for cand in range(n):
            if cand == q:
                continue
            edge = (min(q, cand), max(q, cand))
            if edge not in run.pair_scores:
                continue
            items.append((cand, float(run.pair_scores[edge])))
        items.sort(key=lambda x: x[1], reverse=True)
        ranked[q] = items[: cfg.top_k]

    rows = n
    cols = 1 + cfg.top_k
    W = cfg.pad_px * (cols + 1) + cfg.tile_px * cols
    H = cfg.header_px + cfg.pad_px * (rows + 1) + cfg.tile_px * rows
    canvas = np.full((H, W, 3), cfg.bg_bgr, dtype=np.uint8)

    title = f"{synthetic_id} | Fragmenta top-{cfg.top_k} | candidates={candidates_per_fragment}"
    cv2.putText(
        canvas,
        title,
        (cfg.pad_px, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (20, 20, 20),
        2,
        cv2.LINE_AA,
    )

    for r in range(rows):
        y = cfg.header_px + cfg.pad_px * (r + 1) + cfg.tile_px * r
        q_img = _tile_from_rgba(rgba_images[r], tile_px=cfg.tile_px)
        _draw_border(q_img, color=(40, 40, 40), thickness=4)
        _put_label(q_img, f"q={r}  |GT:{sorted(relevant[r])}")
        x = cfg.pad_px
        canvas[y : y + cfg.tile_px, x : x + cfg.tile_px] = q_img

        for c, (cand, score) in enumerate(ranked[r], start=1):
            x = cfg.pad_px * (c + 1) + cfg.tile_px * c
            tile = _tile_from_rgba(rgba_images[cand], tile_px=cfg.tile_px)
            is_gt = cand in relevant[r]
            _draw_border(tile, color=(40, 180, 40) if is_gt else (160, 160, 160), thickness=5 if is_gt else 3)
            _put_label(tile, f"{c}: id={cand}  s={score:+.3f}")
            canvas[y : y + cfg.tile_px, x : x + cfg.tile_px] = tile

    output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output), canvas)

    # Sidecar JSON for reproducibility.
    sidecar = output.with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "synthetic_id": synthetic_id,
                "candidates_per_fragment": candidates_per_fragment,
                "top_k": top_k,
                "note": "Rows are queries; candidates come from computed fine pairs only.",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return output

