from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from .config import Settings
from .generate import generate_synthetic_batch
from .ground_truth import fix_all_ground_truths, fix_sample_ground_truth
from .benchmark import (
    run_benchmark,
    run_papyrus_matching_benchmark,
    run_papyrus_matching_benchmark_suite,
    run_thoth_benchmark,
    run_thoth_benchmark_suite,
    render_thoth_document_viz,
)
from .synth import fragments_from_plan, plan_fractures, render_fracture_schema
from .harvest import (
    build_apis_catalog,
    build_tpop_catalog,
    download_catalog_images,
    save_catalog,
)
from .models import SourceKind
from .storage import DataPaths, JsonlCatalog

app = typer.Typer(
    name="me-fragmenta",
    help="Fragmenta: synthetic papyrus fragment matching and benchmarks.",
)


def _parse_sample_ids(
    sample_id: Optional[str],
    sample_ids: Optional[str],
) -> list[str] | None:
    if sample_id and sample_ids:
        raise typer.BadParameter("Use either --sample-id or --sample-ids, not both.")
    if sample_id:
        return [sample_id.strip()]
    if sample_ids:
        values = [part.strip() for part in sample_ids.split(",") if part.strip()]
        if not values:
            raise typer.BadParameter("--sample-ids must list at least one sample.")
        return values
    return None


def _settings(data_root: Optional[Path]) -> Settings:
    return Settings.from_env(data_root=data_root)


@app.command("harvest-apis")
def harvest_apis(
    limit: int = typer.Option(50, help="Max Michigan APIS XML records to index."),
    download: bool = typer.Option(True, help="Download images after cataloging."),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Index Michigan APIS via papyri/idp.data and optionally download images."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    paths.ensure()

    typer.echo(f"Building APIS catalog (limit={limit})...")
    entries = build_apis_catalog(settings, limit=limit)
    typer.echo(f"Found {len(entries)} records with images.")

    if download and entries:
        typer.echo("Downloading images...")
        entries = download_catalog_images(entries, paths, settings)

    catalog = JsonlCatalog(paths.catalog_file("apis_michigan"))
    save_catalog(entries, catalog)
    downloaded = sum(1 for e in entries if e.image.downloaded)
    typer.echo(f"Catalog -> {catalog.path} ({downloaded} images on disk)")


@app.command("harvest-tpop")
def harvest_tpop(
    limit: Optional[int] = typer.Option(
        None, help="Max TPOP open documents (default: all from sitemap)."
    ),
    download: bool = typer.Option(True, help="Download images after cataloging."),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Harvest TPOP open-access papyrus images."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    paths.ensure()

    typer.echo(f"Building TPOP open catalog (limit={limit or 'all'})...")
    entries = build_tpop_catalog(settings, limit=limit)
    typer.echo(f"Found {len(entries)} images across documents.")

    if download and entries:
        typer.echo("Downloading images (polite rate limits)...")
        entries = download_catalog_images(entries, paths, settings)

    catalog = JsonlCatalog(paths.catalog_file("tpop_open"))
    save_catalog(entries, catalog)
    downloaded = sum(1 for e in entries if e.image.downloaded)
    typer.echo(f"Catalog -> {catalog.path} ({downloaded} images on disk)")


@app.command("preview-fracture")
def preview_fracture(
    image: Path = typer.Argument(..., help="Path to a harvested papyrus image."),
    difficulty: str = typer.Option("L2", help="L1 | L2 | L3"),
    seed: Optional[int] = typer.Option(None, help="RNG seed for reproducibility."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output PNG (default: fracture_schema.png beside image)."
    ),
) -> None:
    """Plot the fracture schema on the full prepared papyrus (no fragment export)."""
    import cv2

    plan = plan_fractures(str(image), difficulty=difficulty, seed=seed)  # type: ignore[arg-type]
    _, _, _, meta = fragments_from_plan(plan)
    band_to_frag = {int(k): int(v) for k, v in meta["band_to_frag"].items()}
    schema = render_fracture_schema(plan, band_to_frag=band_to_frag)
    out = output or image.with_name(f"{image.stem}_fracture_schema.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), schema)
    typer.echo(f"Schema -> {out}")


@app.command("generate")
def generate(
    source: str = typer.Option(
        "apis_michigan",
        help="Source catalog: apis_michigan | tpop_open",
    ),
    difficulty: str = typer.Option("L2", help="L1 | L2 | L3"),
    limit: int = typer.Option(5, help="Number of source images to fragment."),
    seed: Optional[int] = typer.Option(None, help="RNG seed for reproducibility."),
    skip_existing: bool = typer.Option(
        False, help="Skip papyri that already have synthetic output."
    ),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Generate synthetic fragment datasets from harvested images."""
    settings = _settings(data_root)
    kind = SourceKind(source)
    typer.echo(
        f"Generating {limit} synthetic samples ({kind.value}, {difficulty})..."
    )
    samples = generate_synthetic_batch(
        settings,
        source=kind,
        difficulty=difficulty,
        limit=limit,
        seed=seed,
        skip_existing=skip_existing,
    )
    typer.echo(f"Done: {len(samples)} samples in {settings.data_root / 'synthetic'}")


@app.command("fix-ground-truth")
def fix_ground_truth(
    sample_id: Optional[str] = typer.Option(
        None,
        help="Update one synthetic sample (e.g. tpop.17.unknown_L2). Default: all.",
    ),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Recompute join ground truth from exported fragment masks."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    synthetic_root = paths.synthetic
    if sample_id:
        sample_dir = synthetic_root / sample_id
        if not (sample_dir / "ground_truth.json").exists():
            raise typer.BadParameter(f"Missing ground truth: {sample_dir}")
        updates = [fix_sample_ground_truth(sample_dir)]
    else:
        updates = fix_all_ground_truths(synthetic_root)
    for update in updates:
        typer.echo(
            f"[OK] {update.synthetic_id}: "
            f"{update.fragments} fragments, joins {update.old_joins} -> {update.new_joins}"
        )
    typer.echo(f"Updated {len(updates)} sample(s).")


@app.command("benchmark")
def benchmark(
    test_ids: str = typer.Option(
        "tpop.9.unknown,tpop.24.unknown",
        help="Comma-separated catalog_ids held out for test (document-level split).",
    ),
    output: Path = typer.Option(
        "benchmark/join_retrieval_report.json",
        help="JSON report path (relative to data root).",
    ),
    seed: int = typer.Option(42, help="RNG seed for negative sampling."),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Benchmark join retrieval on the global fragment pool (PapySyn vs baselines)."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    catalog_ids = {part.strip() for part in test_ids.split(",") if part.strip()}
    out_path = Path(output)
    if not out_path.is_absolute():
        out_path = paths.root / out_path

    reports = run_benchmark(
        settings,
        test_catalog_ids=catalog_ids,
        global_pool=True,
        output=out_path,
        seed=seed,
    )
    typer.echo(f"Pool benchmark written to {out_path}")
    typer.echo(
        f"{'Matcher':<18} {'R@1':>6} {'R@5':>6} {'MRR':>6} {'F1':>6} {'s/query':>8} {'pairs/s':>10}"
    )
    for report in reports:
        r = report.retrieval
        p = report.pairwise
        perf = report.performance
        typer.echo(
            f"{report.matcher:<18} "
            f"{r['recall_at_1']:>6.3f} "
            f"{r['recall_at_5']:>6.3f} "
            f"{r['mrr']:>6.3f} "
            f"{p['f1']:>6.3f} "
            f"{perf['queries_per_s']:>8.1f} "
            f"{perf['pair_evaluations_per_s']:>10.0f}"
        )


@app.command("benchmark-pm")
def benchmark_pm(
    sample_id: Optional[str] = typer.Option(
        None,
        help="Single synthetic sample id (legacy single-document mode).",
    ),
    sample_ids: Optional[str] = typer.Option(
        None,
        help="Comma-separated sample ids. Default: all synthetic samples.",
    ),
    output: Path = typer.Option(
        "benchmark/papyrus_matching_report.json",
        help="JSON report path (relative to data root).",
    ),
    device: str = typer.Option(
        "auto",
        help="Torch device: auto | cpu | mps | cuda",
    ),
    num_workers: int = typer.Option(2, help="CPU workers for patch extraction."),
    force_recompute: bool = typer.Option(
        False, help="Re-run papyrus-matching compute even if HDF5 exists."
    ),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Benchmark join retrieval with mesnico/papyrus-matching (intra-document)."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    out_path = Path(output)
    if not out_path.is_absolute():
        out_path = paths.root / out_path

    selected = _parse_sample_ids(sample_id, sample_ids)
    if selected is not None and len(selected) == 1 and sample_ids is None:
        report = run_papyrus_matching_benchmark(
            settings,
            synthetic_id=selected[0],
            output=out_path,
            device=device,
            num_workers=num_workers,
            force_recompute=force_recompute,
        )
        r = report.retrieval
        typer.echo(f"Papyrus-matching report -> {out_path}")
        typer.echo(
            f"Sample {report.sample_id}: {report.n_fragments} frags, "
            f"{report.n_pairs_computed} pair HDF5, device={report.device}"
        )
        typer.echo(
            f"R@1={r['recall_at_1']:.3f} R@5={r['recall_at_5']:.3f} "
            f"MRR={r['mrr']:.3f} ({r['queries']} queries, {report.performance['wall_time_s']:.1f}s)"
        )
        return

    payload = run_papyrus_matching_benchmark_suite(
        settings,
        sample_ids=selected,
        output=out_path,
        device=device,
        num_workers=num_workers,
        force_recompute=force_recompute,
    )
    agg = payload["aggregate"]
    neighbor = agg["neighbor_retrieval_micro"]
    typer.echo(f"Papyrus-matching suite -> {out_path}")
    typer.echo(
        f"{agg['documents']} documents, {agg['fragments']} fragments, "
        f"{agg['joins']} joins, {agg['total_wall_time_s']:.1f}s total"
    )
    typer.echo(
        f"Micro R@1={neighbor['recall_at_1']:.3f} "
        f"R@5={neighbor['recall_at_5']:.3f} "
        f"MRR={neighbor['mrr_first_neighbor']:.3f}"
    )


@app.command("benchmark-thoth")
def benchmark_thoth(
    sample_id: Optional[str] = typer.Option(
        None,
        help="Single synthetic sample id (legacy single-document report).",
    ),
    sample_ids: Optional[str] = typer.Option(
        None,
        help="Comma-separated sample ids. Default: all synthetic samples.",
    ),
    candidates: int = typer.Option(
        5,
        min=1,
        help="Coarse candidates retained per fragment.",
    ),
    output: Path = typer.Option(
        "benchmark/fragmenta_report.json",
        help="JSON report path (relative to data root).",
    ),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Compare Fragmenta with cached papyrus-matching scores."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    out_path = output if output.is_absolute() else paths.root / output
    selected = _parse_sample_ids(sample_id, sample_ids)

    if selected is not None and len(selected) == 1 and sample_ids is None:
        payload = run_thoth_benchmark(
            settings,
            synthetic_id=selected[0],
            candidates_per_fragment=candidates,
            output=out_path,
        )
        thoth = payload["fragmenta"]
        metrics = thoth["neighbor_retrieval"]
        typer.echo(f"Fragmenta report -> {out_path}")
        typer.echo(
            f"{thoth['candidate_pairs']}/{thoth['possible_pairs']} fine pairs "
            f"({thoth['pair_reduction']:.1%} pruned), {thoth['wall_time_s']:.3f}s"
        )
        typer.echo(
            f"Neighbor R@1={metrics['recall_at_1']:.3f} "
            f"R@5={metrics['recall_at_5']:.3f} "
            f"MRR={metrics['mrr_first_neighbor']:.3f}"
        )
        return

    payload = run_thoth_benchmark_suite(
        settings,
        sample_ids=selected,
        candidates_per_fragment=candidates,
        output=out_path,
    )
    thoth = payload["fragmenta"]
    metrics = thoth["aggregate"]["neighbor_retrieval_micro"]
    pm = payload["papyrus_matching"]
    typer.echo(f"Fragmenta suite -> {out_path}")
    typer.echo(
        f"{thoth['documents']} documents, {thoth['fragments']} fragments, "
        f"{thoth['joins']} joins, {thoth['total_wall_time_s']:.1f}s total"
    )
    diag = thoth["aggregate"].get("diagnostics")
    typer.echo(
        f"Thoth micro R@1={metrics['recall_at_1']:.3f} "
        f"R@5={metrics['recall_at_5']:.3f} "
        f"MRR={metrics['mrr_first_neighbor']:.3f}"
    )
    if diag:
        typer.echo(
            f"Diagnostics: coarse_recall={diag['coarse_recall']:.3f} "
            f"query_hit@5={diag['query_hit_rate_at_5']:.3f} "
            f"precision@5={diag['precision_at_5']:.3f}"
        )
    if pm["aggregate"] is not None:
        pm_metrics = pm["aggregate"]["neighbor_retrieval_micro"]
        typer.echo(
            f"PM cached ({pm['documents_with_cache']}/{pm['documents_requested']} docs): "
            f"R@1={pm_metrics['recall_at_1']:.3f} "
            f"R@5={pm_metrics['recall_at_5']:.3f} "
            f"MRR={pm_metrics['mrr_first_neighbor']:.3f}"
        )


@app.command("benchmark-viz")
def benchmark_viz(
    sample_id: str = typer.Option(
        "tpop.17.unknown_L2",
        help="Synthetic sample id to visualize.",
    ),
    candidates: int = typer.Option(
        5,
        min=1,
        help="Coarse candidates retained per fragment (Fragmenta).",
    ),
    top_k: int = typer.Option(
        5,
        min=1,
        help="How many ranked candidates to show per query.",
    ),
    output: Path = typer.Option(
        "benchmark/viz/thoth_topk.png",
        help="Output PNG path (relative to data root).",
    ),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Render a visual grid of Fragmenta results on one document."""
    settings = _settings(data_root)
    paths = DataPaths(settings)
    out_path = output if output.is_absolute() else paths.root / output
    out = render_thoth_document_viz(
        paths=paths,
        synthetic_id=sample_id,
        candidates_per_fragment=candidates,
        top_k=top_k,
        output=out_path,
    )
    typer.echo(f"Viz -> {out}")


@app.command("status")
def status(
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Show harvest / synthetic dataset status."""
    settings = _settings(data_root)
    paths = DataPaths(settings)

    for name in ("apis_michigan", "tpop_open"):
        catalog = JsonlCatalog(paths.catalog_file(name))
        rows = catalog.load_all()
        downloaded = sum(1 for r in rows if r.get("image", {}).get("downloaded"))
        typer.echo(f"{name}: {len(rows)} cataloged, {downloaded} downloaded")

    synth_dirs = list(paths.synthetic.glob("*")) if paths.synthetic.exists() else []
    typer.echo(f"synthetic: {len(synth_dirs)} samples")


@app.command("ui")
def ui(
    host: str = typer.Option("127.0.0.1", help="Bind host."),
    port: int = typer.Option(8093, help="Bind port."),
    data_root: Optional[Path] = typer.Option(None, "--data-root"),
) -> None:
    """Avvia l'interfaccia web per esplorare i top-5 vicini Fragmenta."""
    from .interfaccia.serve import run_server

    run_server(host=host, port=port, data_root=data_root)


if __name__ == "__main__":
    app()
