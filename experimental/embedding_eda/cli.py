"""CLI orchestrator for experimental CXR vector-embedding EDA on DataHive staging + Modal GPU."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Sequence

from data.datahive_client import DataHiveClient

from .analysis import ModelAnalysisResult, analyze_model_embeddings
from .datahive_fetch import fetch_and_stage_cohort, post_staging_feedback
from .env_utils import EdaRuntimeConfig, assert_staging_url, is_staging_or_local_url, load_env_file
from .metadata import DEFAULT_CONDITIONS, read_metadata_jsonl, summarize_cohort
from .modal_worker import DEFAULT_MODAL_GPU, DEFAULT_MODAL_TIMEOUT_S, load_embedding_npz, run_modal_embedding_extraction
from .models import DEFAULT_MODELS, validate_model_names
from .plots import render_all_plots, write_eda_markdown_report

logger = logging.getLogger("radiant.eda")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="python -m experimental.embedding_eda",
        description=(
            "Exploratory Data Analysis of CXR vector embedding models (RAD-DINO, MedSigLIP, "
            "MedGemma 2, BioViL-T, BiomedCLIP, TXRV DenseNet-121, CheXzero, MAVL) on South Africa (ZA) "
            "DataHive staging studies using an ephemeral Modal serverless GPU worker."
        ),
    )
    p.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Path to owner validator .env file to recycle (DataHive, Modal, HF_TOKEN/HF_PIN_TOKEN).",
    )
    p.add_argument(
        "--stage",
        choices=("all", "fetch", "embed", "analyze"),
        default="all",
        help="Pipeline stage(s) to execute (default: all).",
    )
    p.add_argument(
        "--skip-fetch",
        action="store_true",
        help="Skip DataHive fetch and run embed + analyze directly on already-cached studies in --out-dir/cache.",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        default=Path("/tmp/radiant-embedding-eda-za"),
        help="Local output directory for cached .npy pixels, metadata.jsonl, embeddings, plots, and report.",
    )
    p.add_argument("--country", default="ZA", help="ISO-2 country filter (default: ZA / South Africa).")
    p.add_argument("--limit", type=int, default=3000, help="Maximum studies to fetch & analyze (default: 3000).")
    p.add_argument(
        "--sampling",
        choices=("stratified", "random"),
        default="stratified",
        help="Cohort selection strategy when pool > limit (default: stratified).",
    )
    p.add_argument(
        "--labels",
        default=",".join(DEFAULT_CONDITIONS),
        help="Comma-separated target conditions (default: tuberculosis,silicosis,pneumonia,fibrosis).",
    )
    p.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help=f"Comma-separated embedding models to run (default: {','.join(DEFAULT_MODELS)}).",
    )
    p.add_argument("--gpu", default=DEFAULT_MODAL_GPU, help=f"Modal GPU tier (default: {DEFAULT_MODAL_GPU}).")
    p.add_argument("--batch-size", type=int, default=32, help="Inference batch size on Modal GPU (default: 32).")
    p.add_argument("--timeout-s", type=int, default=DEFAULT_MODAL_TIMEOUT_S, help="Per-model Modal GPU timeout (s).")
    p.add_argument("--concurrency", type=int, default=0, help="DataHive download concurrency (0 = use DATAHIVE_FETCH_CONCURRENCY).")
    p.add_argument("--max-rpm", type=int, default=-1, help="DataHive RPM cap (-1 = use DATAHIVE_MAX_RPM).")
    p.add_argument("--date", default=None, help="Optional YYYY-MM-DD DataHive listing date filter.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for sampling, t-SNE, and 5-fold probes.")
    p.add_argument("--perplexity", type=float, default=30.0, help="t-SNE perplexity (default: 30.0).")
    p.add_argument("--knn-k", type=int, default=15, help="Neighborhood size k for cosine k-NN purity (default: 15).")
    p.add_argument("--umap", action="store_true", help="Also compute UMAP 2D coordinates (requires umap-learn).")
    p.add_argument("--no-plots", action="store_true", help="Skip matplotlib PNG rendering; still write metrics.json & eda_report.md.")
    p.add_argument(
        "--feedback",
        choices=("unused", "used", "none"),
        default="unused",
        help="DataHive staging /feedback status to post for newly fetched studies (default: unused).",
    )
    p.add_argument(
        "--reset-after",
        action="store_true",
        help="Call POST /reset on DataHive staging after fetch stage completes (staging hosts only).",
    )
    p.add_argument(
        "--allow-non-staging",
        action="store_true",
        help="Explicitly override the staging-host safety guard on DATAHIVE_API_BASE.",
    )
    p.add_argument("--keep-volume", action="store_true", help="Keep ephemeral Modal Volume v2 after embedding stage.")
    p.add_argument("--no-resume", action="store_true", help="Re-download images and re-extract embeddings even if cached.")
    p.add_argument("--chexzero-checkpoint", default="", help="Optional CheXzero checkpoint path, https:// URL, gdrive://<id>, or hf:// URI.")
    p.add_argument("--mavl-checkpoint", default="", help="Optional MAVL checkpoint path, https:// URL, gdrive://<id>, or hf:// URI.")
    p.add_argument("--medgemma2-model", default="", help="Optional Hugging Face repo override for medgemma2 (default: google/medgemma-2-E4B-it).")
    p.add_argument("--verbose", action="store_true", help="Enable DEBUG logging.")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    if args.env_file is not None:
        loaded = load_env_file(args.env_file)
        logger.info("Loaded %d environment variables from %s", len(loaded), args.env_file)

    cfg = EdaRuntimeConfig.from_env()
    models = validate_model_names(args.models.split(","))
    target_conditions = tuple(c.strip().lower() for c in args.labels.split(",") if c.strip())
    if not target_conditions:
        parser.error("--labels must contain at least one condition")

    out_dir: Path = args.out_dir
    cache_dir = out_dir / "cache"
    npy_dir = cache_dir / "npy"
    metadata_path = cache_dir / "metadata.jsonl"
    embeddings_dir = out_dir / "embeddings"
    plots_dir = out_dir / "plots"
    status_path = embeddings_dir / "model_statuses.json"

    do_fetch = args.stage in ("all", "fetch") and not args.skip_fetch
    do_embed = args.stage in ("all", "embed")
    do_analyze = args.stage in ("all", "analyze")

    # Stage 1: Fetch from DataHive staging (ZA region)
    if do_fetch:
        if not cfg.datahive_api_base or not cfg.datahive_api_key:
            raise RuntimeError(
                "DATAHIVE_API_BASE and DATAHIVE_API_KEY must be set (via shell or --env-file .env)."
            )
        assert_staging_url(cfg.datahive_api_base, allow_non_staging=args.allow_non_staging)
        concurrency = args.concurrency if args.concurrency > 0 else cfg.datahive_concurrency
        max_rpm = args.max_rpm if args.max_rpm >= 0 else cfg.datahive_max_rpm
        client = DataHiveClient(
            cfg.datahive_api_base,
            cfg.datahive_api_key,
            mode=cfg.datahive_api_mode,
            max_rpm=max_rpm,
        )
        cohort = fetch_and_stage_cohort(
            client,
            cache_dir=cache_dir,
            country=args.country,
            limit=args.limit,
            seed=args.seed,
            sampling=args.sampling,
            target_conditions=target_conditions,
            concurrency=concurrency,
            date=args.date,
            resume=not args.no_resume,
        )
        logger.info(
            "Staged %d studies in %s (%d newly served, %d invalid).",
            len(cohort.records),
            cohort.cache_dir,
            len(cohort.served_filenames),
            len(cohort.invalid_files),
        )
        if args.feedback != "none" and (cohort.served_filenames or cohort.invalid_files):
            accepted = post_staging_feedback(
                client,
                cohort.served_filenames,
                status=args.feedback,
                invalid_files=cohort.invalid_files,
            )
            logger.info("Posted DataHive /feedback (status=%s): accepted=%d.", args.feedback, accepted)
        if args.reset_after:
            if not is_staging_or_local_url(cfg.datahive_api_base):
                raise RuntimeError("Refusing POST /reset on non-staging DataHive host.")
            resp = client.reset()
            logger.info("DataHive staging POST /reset response: %s", resp)

    if not metadata_path.is_file():
        raise FileNotFoundError(f"Metadata file not found at {metadata_path}; run --stage fetch first.")
    records = read_metadata_jsonl(metadata_path)
    if not records:
        raise RuntimeError(f"No studies found in {metadata_path}")
    tokens = [r.token for r in records]

    # Stage 2: Extract vector embeddings on Modal serverless GPU
    model_statuses: dict[str, dict[str, Any]] = {}
    if status_path.is_file():
        model_statuses = json.loads(status_path.read_text(encoding="utf-8"))

    if do_embed:
        checkpoints = {
            "chexzero": args.chexzero_checkpoint or cfg.chexzero_checkpoint,
            "mavl": args.mavl_checkpoint or cfg.mavl_checkpoint,
        }
        model_overrides = {
            "medgemma2": args.medgemma2_model or cfg.medgemma2_model,
        }
        run_results = run_modal_embedding_extraction(
            npy_dir=npy_dir,
            tokens=tokens,
            models=models,
            embeddings_dir=embeddings_dir,
            gpu=args.gpu,
            batch_size=args.batch_size,
            timeout_s=args.timeout_s,
            modal_environment=cfg.modal_environment,
            hf_token=cfg.hf_token,
            checkpoints=checkpoints,
            model_overrides=model_overrides,
            keep_volume=args.keep_volume,
            resume=not args.no_resume,
        )
        model_statuses.update(run_results)
        status_path.parent.mkdir(parents=True, exist_ok=True)
        status_path.write_text(json.dumps(model_statuses, indent=2, sort_keys=True), encoding="utf-8")

    # Stage 3: Quantitative factor probing, 2D t-SNE/UMAP projections, plots & Markdown report
    if do_analyze:
        analyses: list[ModelAnalysisResult] = []
        for name in models:
            npz_path = embeddings_dir / f"{name}.npz"
            if not npz_path.is_file():
                logger.info("Skipping analysis for %s (no embeddings file at %s).", name, npz_path)
                continue
            emb, saved_tokens = load_embedding_npz(npz_path)
            if saved_tokens != tokens:
                token_to_row = {t: idx for idx, t in enumerate(saved_tokens)}
                if not all(t in token_to_row for t in tokens):
                    raise RuntimeError(f"Token mismatch between {npz_path} and {metadata_path}")
                emb = emb[[token_to_row[t] for t in tokens]]
            logger.info("Analyzing %s embeddings %s...", name, emb.shape)
            res = analyze_model_embeddings(
                name,
                emb,
                records,
                target_conditions=target_conditions,
                perplexity=args.perplexity,
                knn_k=args.knn_k,
                seed=args.seed,
                compute_umap=args.umap,
            )
            analyses.append(res)
            model_statuses.setdefault(name, {"model": name, "status": "ok", "dim": res.dim, "count": res.n_studies})

        plot_paths: list[Path] = []
        if not args.no_plots and analyses:
            plot_paths = render_all_plots(analyses, records, plots_dir, target_conditions=target_conditions)
            logger.info("Rendered %d EDA figures into %s", len(plot_paths), plots_dir)

        metrics_payload = {
            "cohort": summarize_cohort(records),
            "model_statuses": model_statuses,
            "analyses": {r.model_name: r.to_summary_dict() for r in analyses},
        }
        metrics_path = out_dir / "metrics.json"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(metrics_payload, indent=2, sort_keys=True), encoding="utf-8")

        report_path = write_eda_markdown_report(
            records=records,
            analyses=analyses,
            model_statuses=model_statuses,
            plot_paths=plot_paths,
            out_path=out_dir / "eda_report.md",
            target_conditions=target_conditions,
        )
        logger.info("Wrote EDA report to %s and metrics to %s", report_path, metrics_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
