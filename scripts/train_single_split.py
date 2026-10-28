#!/usr/bin/env python3
"""Run the 80/10/10 single-split experiment: random vs. scene-grouped YOLOv8m training."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.config import load_yaml_config
from marine_debris.training import TrainingJob, schedule_jobs


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/single_split.yaml")
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--out-dir", default="outputs/single_split")
    ap.add_argument("--runs-dir", default="runs/single_split")
    ap.add_argument("--num-gpus", type=int, default=1)
    ap.add_argument("--quick-test", action="store_true", help="3 epochs, seed 0 only.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    tr = cfg.get("training", {})
    ev = cfg.get("evaluation", {})

    epochs = 3 if args.quick_test else int(tr.get("epochs", 100))
    seeds = [0] if args.quick_test else [int(s) for s in tr.get("seeds", [0, 1, 2])]
    imgsz = int(tr.get("imgsz", 640))
    batch = int(tr.get("batch", 8))
    weights = tr.get("model_weights", "yolov8m.pt")
    conf = float(ev.get("conf", 0.001))
    iou = float(ev.get("iou", 0.70))

    work_dir = Path(args.work_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    jobs: list[TrainingJob] = []
    for seed in seeds:
        for split_type in ("random", "scene"):
            jobs.append(
                TrainingJob(
                    name=f"{split_type}_{imgsz}_seed{seed}",
                    data_yaml=work_dir / f"data_{split_type}.yaml",
                    imgsz=imgsz,
                    batch=batch,
                    seed=seed,
                    epochs=epochs,
                    weights=weights,
                    eval_conf=conf,
                    eval_iou=iou,
                    metadata={"split_type": split_type, "quick_test": args.quick_test},
                )
            )

    if tr.get("run_320_baseline", True):
        jobs.append(
            TrainingJob(
                name="random_320_seed0",
                data_yaml=work_dir / "data_random.yaml",
                imgsz=320,
                batch=int(tr.get("batch_320", 16)),
                seed=0,
                epochs=epochs,
                weights=weights,
                eval_conf=conf,
                eval_iou=iou,
                metadata={"split_type": "random", "quick_test": args.quick_test},
            )
        )

    results, failed = schedule_jobs(
        jobs,
        out_dir=out_dir,
        runs_dir=args.runs_dir,
        num_gpus=args.num_gpus,
    )

    if results:
        with open(out_dir / "all_runs.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
            writer.writeheader()
            writer.writerows(results)

    if failed:
        raise SystemExit(f"Some runs failed: {failed}")


if __name__ == "__main__":
    main()
