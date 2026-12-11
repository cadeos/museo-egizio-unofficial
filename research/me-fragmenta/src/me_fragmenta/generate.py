from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2

from .config import Settings
from .models import CatalogEntry, SourceKind, SyntheticSample
from .storage import DataPaths, JsonlCatalog
from .synth import export_prepared_source, fragments_from_plan, plan_fractures, render_fracture_schema


def _catalog_entries_from_jsonl(path: Path) -> list[CatalogEntry]:
    rows = JsonlCatalog(path).load_all()
    return [CatalogEntry.model_validate(row) for row in rows]


def generate_synthetic_batch(
    settings: Settings,
    *,
    source: SourceKind,
    difficulty: str = "L2",
    limit: int = 10,
    seed: int | None = None,
    skip_existing: bool = False,
) -> list[SyntheticSample]:
    paths = DataPaths(settings)
    paths.ensure()

    catalog_name = (
        "apis_michigan" if source == SourceKind.APIS_MICHIGAN else "tpop_open"
    )
    catalog_path = paths.catalog_file(catalog_name)
    entries = _catalog_entries_from_jsonl(catalog_path)
    entries = [e for e in entries if e.image.downloaded and e.image.local_path]

    # One row per papyrus (catalog_id); keep first downloaded image per id.
    seen_ids: set[str] = set()
    unique_entries: list[CatalogEntry] = []
    for entry in entries:
        if entry.catalog_id in seen_ids:
            continue
        seen_ids.add(entry.catalog_id)
        unique_entries.append(entry)
    entries = unique_entries

    if not entries:
        raise RuntimeError(
            f"No downloaded images in {catalog_path}. Run harvest first."
        )

    samples: list[SyntheticSample] = []
    generated = 0
    for entry in entries:
        if generated >= limit:
            break
        local_path = entry.image.local_path
        assert local_path is not None
        synthetic_id = f"{entry.catalog_id}_{difficulty}"
        out_dir = paths.synthetic_dir(synthetic_id)
        if skip_existing and (out_dir / "ground_truth.json").exists():
            continue
        if out_dir.exists():
            shutil.rmtree(out_dir)
        frag_dir = out_dir / "fragments"
        frag_dir.mkdir(parents=True, exist_ok=True)

        source_copy = out_dir / "source_prepared.png"
        prepared = export_prepared_source(local_path)
        cv2.imwrite(str(source_copy), prepared)

        plan = plan_fractures(
            local_path,
            difficulty=difficulty,  # type: ignore[arg-type]
            seed=seed,
        )
        fragments, records, joins, meta = fragments_from_plan(plan)

        schema_copy = out_dir / "fracture_schema.png"
        band_to_frag = {int(k): int(v) for k, v in meta["band_to_frag"].items()}
        schema = render_fracture_schema(plan, band_to_frag=band_to_frag)
        cv2.imwrite(str(schema_copy), schema)

        for frag, record in zip(fragments, records, strict=True):
            dest = frag_dir / record.file
            cv2.imwrite(str(dest), frag)

        sample = SyntheticSample(
            synthetic_id=synthetic_id,
            source_catalog_id=entry.catalog_id,
            source=entry.source,
            difficulty=difficulty,  # type: ignore[arg-type]
            source_image=str(source_copy.relative_to(paths.root)),
            fracture_schema=str(schema_copy.relative_to(paths.root)),
            fragments=records,
            joins=joins,
            params=meta,
        )
        gt_path = out_dir / "ground_truth.json"
        gt_path.write_text(
            json.dumps(sample.model_dump(mode="json"), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        samples.append(sample)
        generated += 1
        print(
            f"[OK] {synthetic_id}: {len(records)} fragments, {len(joins)} joins"
        )
    return samples
