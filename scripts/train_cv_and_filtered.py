#!/usr/bin/env python3
"""Run 5-fold grouped vs. random CV and the heuristic-filtered training experiment."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.config import DatasetConfig, load_yaml_config
from marine_debris.data import (
    apply_tile_filters,
    build_cv_folds,
    build_filter_report,
    build_tile_inventory,
    export_yolo_dataset,
    group_split,
)
from marine_debris.training import TrainingJob, schedule_jobs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/cv_and_filtered.yaml")
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--out-dir", default="outputs/cv_and_filtered")
    ap.add_argument("--runs-dir", default="runs/cv_and_filtered")
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--quick-test", action="store_true", help="3 epochs, fold 0 only.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    ds_cfg = cfg.get("dataset", {})
    cv_cfg = cfg.get("cv", {})
    flt_cfg = cfg.get("filter", {})
    tr_cfg = cfg.get("training", {})
    ev_cfg = cfg.get("evaluation", {})

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tiles, _ = build_tile_inventory(
        args.raw_dir,
        work_dir / "all_labels",
        preferred_extensions=ds_cfg.get(
            "preferred_extensions", DatasetConfig.preferred_extensions
        ),
    )

    n_folds = int(cv_cfg.get("n_folds", 5))
    split_seed = int(cv_cfg.get("split_seed", 42))
    cv_seed = int(cv_cfg.get("cv_seed", 0))
    val_fraction = float(cv_cfg.get("val_fraction", 0.125))
    folds_to_run = [0] if args.quick_test else list(range(n_folds))

    _, roles = build_cv_folds(
        tiles,
        k=n_folds,
        split_seed=split_seed,
        val_fraction=val_fraction,
        group_mode="pass_group",
        group_trials=int(cv_cfg.get("group_trials", 3000)),
        val_trials=int(cv_cfg.get("val_trials", 500)),
    )

    cv_yamls: dict[tuple[str, int], Path] = {}
    for unit in ("group", "random"):
        for fold in folds_to_run:
            yml = export_yolo_dataset(
                tiles,
                roles[unit][fold],
                dataset_root=work_dir / f"cv_{unit}_f{fold}",
                yaml_path=work_dir / f"data_cv_{unit}_f{fold}.yaml",
            )
            cv_yamls[(unit, fold)] = yml

    # Heuristic filter on the 80/10/10 scene split
    scene_assign = group_split(tiles, seed=split_seed, group_mode="scene")
    apply_tile_filters(
        tiles,
        small_px=float(flt_cfg.get("small_px", 43.0)),
        use_coast_filter=bool(flt_cfg.get("use_coast_filter", True)),
        coast_buffer_tiles=float(flt_cfg.get("coast_buffer_tiles", 1.0)),
    )
    filter_report = build_filter_report(
        tiles, scene_assign, use_coast_filter=bool(flt_cfg.get("use_coast_filter", True))
    )
    with open(out_dir / "filter_report.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(filter_report[0].keys()))
        writer.writeheader()
        writer.writerows(filter_report)

    kept_tiles = [t for t in tiles if t.keep]
    filt_yaml = export_yolo_dataset(
        kept_tiles,
        scene_assign,
        dataset_root=work_dir / "ds_scene_filtered",
        yaml_path=work_dir / "data_scene_filtered.yaml",
    )
    fulltest_yaml = export_yolo_dataset(
        tiles,
        scene_assign,
        dataset_root=work_dir / "ds_scene_fulltest",
        yaml_path=work_dir / "data_scene_fulltest.yaml",
    )

    epochs = 3 if args.quick_test else int(tr_cfg.get("epochs", 100))
    imgsz = int(tr_cfg.get("imgsz", 640))
    batch = int(tr_cfg.get("batch", 8))
    weights = tr_cfg.get("model_weights", "yolov8m.pt")
    conf = float(ev_cfg.get("conf", 0.001))
    iou = float(ev_cfg.get("iou", 0.70))

    jobs: list[TrainingJob] = []
    for fold in folds_to_run:
        jobs.append(
            TrainingJob(
                name=f"cv_grouped_fold{fold}",
                data_yaml=cv_yamls[("group", fold)],
                imgsz=imgsz,
                batch=batch,
                seed=cv_seed,
                epochs=epochs,
                weights=weights,
                eval_conf=conf,
                eval_iou=iou,
                save_weights=bool(cv_cfg.get("save_cv_weights", False)),
                metadata={"cv_type": "grouped", "fold": fold},
            )
        )
        jobs.append(
            TrainingJob(
                name=f"cv_random_fold{fold}",
                data_yaml=cv_yamls[("random", fold)],
                imgsz=imgsz,
                batch=batch,
                seed=cv_seed,
                epochs=epochs,
                weights=weights,
                eval_conf=conf,
                eval_iou=iou,
                save_weights=bool(cv_cfg.get("save_cv_weights", False)),
                metadata={"cv_type": "random", "fold": fold},
            )
        )

    for seed in flt_cfg.get("filtered_seeds", [0]):
        jobs.append(
            TrainingJob(
                name=f"filt_scene_seed{seed}",
                data_yaml=filt_yaml,
                imgsz=imgsz,
                batch=batch,
                seed=int(seed),
                epochs=epochs,
                weights=weights,
                eval_conf=conf,
                eval_iou=iou,
                save_weights=True,
                extra_data_yaml=fulltest_yaml,
                extra_tag="fulltest",
                metadata={"model": "filtered"},
            )
        )

    results, failed = schedule_jobs(
        jobs,
        out_dir=out_dir,
        runs_dir=args.runs_dir,
        num_gpus=args.num_gpus,
        stagger_seconds=int(tr_cfg.get("stagger_seconds", 90)),
    )

    if results:
        keys = sorted({k for r in results for k in r.keys()})
        with open(out_dir / "cv_and_filtered_results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(results)

    if failed:
        raise SystemExit(f"Some runs failed: {failed}")


if __name__ == "__main__":
    main()
