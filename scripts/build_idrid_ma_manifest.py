"""Phase 0A: build the IDRiD microaneurysm (MA) dataset manifest and QC
report from the real files on disk. Does not train anything.

Usage:
    python scripts/build_idrid_ma_manifest.py \
        --config configs/experiments/phase0a_idrid_ma_qc.yaml
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

import _pathfix  # noqa: F401

from src.analysis.schema import SplitName
from src.data.idrid_manifest import (
    ManifestRow,
    assign_train_val_split,
    build_manifest_row,
    build_qc_report,
    discover_split,
    generate_qc_figures,
)
from src.data.preprocessing import PreprocessingConfig
from src.utils.env_utils import capture_environment
from src.utils.git_utils import get_git_provenance
from src.utils.io_utils import load_yaml, save_table
from src.utils.logging_utils import get_logger
from src.utils.seed import set_global_seed
from src.utils import paths

logger = get_logger("build_idrid_ma_manifest")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the IDRiD MA manifest and QC report (Phase 0A).")
    parser.add_argument("--config", default="configs/experiments/phase0a_idrid_ma_qc.yaml")
    args = parser.parse_args()

    run_config = load_yaml(args.config)
    data_config = load_yaml(run_config["data_config"])
    root_dir = paths.IDRID_SEG_DIR  # data_config["root_dir"] is documentation only
    preproc_config = PreprocessingConfig(**data_config["preprocessing"])

    seed = run_config["seed"]
    val_fraction = run_config.get("val_fraction", 0.15)
    n_qc_figures = run_config.get("n_qc_figures", 6)
    output_dir = Path(run_config.get("output_dir", "outputs/data_qc"))

    set_global_seed(seed)
    logger.info(f"Discovering IDRiD images under: {root_dir}")

    train_report = discover_split(root_dir, SplitName.TRAIN)
    test_report = discover_split(root_dir, SplitName.TEST)
    logger.info(f"Discovered {len(train_report.records)} train + {len(test_report.records)} test images "
                f"({len(train_report.unexpected_files)} + {len(test_report.unexpected_files)} unexpected files, "
                f"{len(train_report.duplicate_ids)} + {len(test_report.duplicate_ids)} duplicate ids)")

    train_ids = [r.image_id for r in train_report.records]
    split_labels = assign_train_val_split(train_ids, val_fraction=val_fraction, seed=seed)

    rows: list[ManifestRow] = []
    for record in train_report.records:
        rows.append(build_manifest_row(root_dir, record, split_labels[record.image_id], preproc_config))
    for record in test_report.records:
        rows.append(build_manifest_row(root_dir, record, "test", preproc_config))

    output_dir.mkdir(parents=True, exist_ok=True)

    manifest_df = pd.DataFrame([asdict(r) for r in rows])
    manifest_path = output_dir / "idrid_ma_manifest.csv"
    save_table(manifest_df, manifest_path)
    logger.info(f"Saved manifest with {len(manifest_df)} rows to {manifest_path}")

    qc_report = build_qc_report(
        rows,
        discovery={"train": train_report, "test": test_report},
        config=preproc_config,
        seed=seed,
        val_fraction=val_fraction,
    )
    qc_report["provenance"] = {
        **get_git_provenance(),
        "environment": capture_environment(),
        "dataset_root": str(root_dir),
    }
    qc_path = output_dir / "idrid_ma_qc.json"
    with open(qc_path, "w", encoding="utf-8") as f:
        json.dump(qc_report, f, indent=2, default=str)
    logger.info(f"Saved QC report to {qc_path}")

    figures_dir = output_dir / "figures"
    figure_paths = generate_qc_figures(rows, figures_dir, seed=seed, n_examples=n_qc_figures)
    logger.info(f"Saved {len(figure_paths)} QC figures to {figures_dir}")

    _report_readiness(qc_report)


def _report_readiness(qc_report: dict) -> None:
    counts = qc_report["counts"]
    discovery = qc_report["discovery"]
    blockers = []

    if counts["unreadable_images"] > 0:
        blockers.append(f"{counts['unreadable_images']} unreadable image(s)")
    if counts["unreadable_masks"] > 0:
        blockers.append(f"{counts['unreadable_masks']} unreadable mask(s)")
    if counts["dimension_mismatches"] > 0:
        blockers.append(f"{counts['dimension_mismatches']} image/mask dimension mismatch(es)")
    if counts["images_with_MA"] == 0:
        blockers.append("no images with a non-empty MA mask")
    for split, info in discovery.items():
        if info["duplicate_ids"]:
            blockers.append(f"duplicate image ids in split={split}: {list(info['duplicate_ids'])}")

    print("\n" + "=" * 70)
    if blockers:
        print("PHASE 0B READINESS: NOT READY")
        for b in blockers:
            print(f"  - {b}")
    else:
        print("PHASE 0B READINESS: READY")
        print(f"  - {counts['valid_images']}/{counts['total_images_discovered']} valid images "
              f"({counts['images_with_MA']} with MA, {counts['images_without_MA']} without)")
        for split, info in discovery.items():
            if info["unexpected_files"]:
                print(f"  - note: {len(info['unexpected_files'])} unexpected (non-.jpg) file(s) "
                      f"seen in split={split}, excluded from the manifest")
    print("=" * 70)


if __name__ == "__main__":
    main()
