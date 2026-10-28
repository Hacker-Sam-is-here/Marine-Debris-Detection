#!/usr/bin/env python3
"""Download NASA PlanetScope marine debris tiles, convert labels, and build deterministic splits."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.config import DatasetConfig, load_yaml_config
from marine_debris.data import (
    build_cv_folds,
    build_tile_inventory,
    download_dataset,
    export_yolo_dataset,
    group_split,
    random_split,
    summarize_splits,
    write_split_manifest,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/single_split.yaml", help="YAML config path.")
    ap.add_argument("--raw-dir", default="data/raw", help="Directory for raw Azure blobs.")
    ap.add_argument("--work-dir", default="work", help="Directory for prepared YOLO datasets.")
    ap.add_argument("--out-dir", default="outputs/prepared", help="Directory for manifests and stats.")
    ap.add_argument("--skip-download", action="store_true", help="Use existing files in --raw-dir.")
    ap.add_argument("--build-cv", action="store_true", help="Also materialize 5-fold CV datasets.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    sp_cfg = cfg.get("split", {})

    raw_dir = Path(args.raw_dir)
    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        dcfg = DatasetConfig(
            azure_base=ds_cfg.get("azure_base", DatasetConfig.azure_base),
            prefix=ds_cfg.get("prefix", DatasetConfig.prefix),
            tile_size=int(ds_cfg.get("tile_size", 256)),
            preferred_extensions=tuple(
                ds_cfg.get("preferred_extensions", DatasetConfig.preferred_extensions)
            ),
        )
        print("Downloading dataset from Radiant MLHub Azure container...")
        failures = download_dataset(raw_dir, config=dcfg)
        if failures:
            raise RuntimeError(f"{len(failures)} blobs failed to download: {failures[:5]}")

    tiles, stats = build_tile_inventory(
        raw_dir,
        work_dir / "all_labels",
        preferred_extensions=ds_cfg.get(
            "preferred_extensions", DatasetConfig.preferred_extensions
        ),
    )
    print("Dataset inventory:", stats)

    seed = int(sp_cfg.get("seed", 42))
    ratio = sp_cfg.get("ratio", {"train": 0.80, "val": 0.10, "test": 0.10})
    group_mode = sp_cfg.get("group_mode", "scene")
    trials = int(sp_cfg.get("trials", 2000))

    splits = {
        "random": random_split(tiles, seed=seed, ratio=ratio),
        "scene": group_split(tiles, seed=seed, group_mode=group_mode, ratio=ratio, trials=trials),
    }

    for name, assign in splits.items():
        export_yolo_dataset(
            tiles,
            assign,
            dataset_root=work_dir / f"ds_{name}",
            yaml_path=work_dir / f"data_{name}.yaml",
        )

    write_split_manifest(
        out_dir / "split_manifest.csv",
        tiles,
        splits["random"],
        splits["scene"],
        group_mode=group_mode,
    )

    summary_rows = summarize_splits(tiles, splits, group_mode=group_mode)
    with open(out_dir / "split_statistics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    if args.build_cv:
        _, roles = build_cv_folds(tiles, k=5, split_seed=seed, group_mode="pass_group")
        for unit in ("group", "random"):
            for fold_idx, role_map in enumerate(roles[unit]):
                export_yolo_dataset(
                    tiles,
                    role_map,
                    dataset_root=work_dir / f"cv_{unit}_f{fold_idx}",
                    yaml_path=work_dir / f"data_cv_{unit}_f{fold_idx}.yaml",
                )

    print(f"Prepared datasets in {work_dir} and manifests in {out_dir}.")


if __name__ == "__main__":
    main()
