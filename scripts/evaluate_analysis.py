#!/usr/bin/env python3
"""Post-hoc analysis: box-size quartiles, statistical tests, and false-positive export."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.config import load_yaml_config
from marine_debris.evaluation import (
    best_f1_threshold,
    coco_ap_by_size,
    compare_cv_arms,
    compute_quartile_bins,
    export_false_positives,
    load_yolo_test_gt,
    recall_by_size,
    summarize_false_positive_csv,
)
from marine_debris.evaluation.metrics import predict_all


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/eval_default.yaml")
    ap.add_argument("--weights", default="", help="Optional path to trained best.pt for box-size & FP export.")
    ap.add_argument("--dataset-root", default="work/ds_scene", help="YOLO dataset root for --weights.")
    ap.add_argument("--cv-results-csv", default="", help="Optional CSV of per-fold CV metrics for paired tests.")
    ap.add_argument("--fp-draft-csv", default="data/analysis/false_positives_DRAFT_labels.csv")
    ap.add_argument("--out-dir", default="outputs/analysis")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config).get("evaluation", {})
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.fp_draft_csv and Path(args.fp_draft_csv).exists():
        fp_summary = summarize_false_positive_csv(args.fp_draft_csv)
        with open(out_dir / "false_positive_summary.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["fp_type", "count", "share_pct"])
            writer.writeheader()
            writer.writerows(fp_summary)
        print("False-positive draft label summary:", fp_summary)

    if args.cv_results_csv and Path(args.cv_results_csv).exists():
        import pandas as pd

        df = pd.read_csv(args.cv_results_csv)
        metrics = ["precision", "recall", "f1", "map50", "map50_95"]
        stat_rows = []
        for metric in metrics:
            r_vals = df[df["cv_type"].str.contains("random")].sort_values("fold")[metric].tolist()
            g_vals = df[df["cv_type"].str.contains("group")].sort_values("fold")[metric].tolist()
            res = compare_cv_arms(r_vals, g_vals)
            res["metric"] = metric
            stat_rows.append(res)
        with open(out_dir / "cv_statistical_tests.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["metric"] + [k for k in stat_rows[0] if k != "metric"])
            writer.writeheader()
            writer.writerows(stat_rows)
        print(f"Wrote statistical tests to {out_dir / 'cv_statistical_tests.csv'}")

    if args.weights:
        from ultralytics import YOLO

        tile_size = int(cfg.get("tile_size", 256))
        imgsz = int(cfg.get("imgsz", 640))
        scale = int(cfg.get("fp_crop_scale", 3))

        items = load_yolo_test_gt(args.dataset_root, tile_size=tile_size, split="test")
        all_gts = [it[2] for it in items]
        all_sides = [max(b[2] - b[0], b[3] - b[1]) for gts in all_gts for b in gts]
        size_bins, size_labels = compute_quartile_bins(all_sides)

        model = YOLO(args.weights)
        all_preds = predict_all(model, items, imgsz=imgsz)
        thr, best_f1 = best_f1_threshold(all_preds, all_gts)
        hit, tot = recall_by_size(all_preds, all_gts, thr, size_bins, size_labels)
        ap_rows = coco_ap_by_size(items, all_preds, size_bins, size_labels, tile_size=tile_size)

        with open(out_dir / "ap_by_box_size.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["size_bin", "n_gt", "AP50", "AP50_95", "recall50_at_maxF1"])
            for label, n_gt, ap50, ap5095 in ap_rows:
                rec = hit[label] / tot[label] if tot[label] else float("nan")
                writer.writerow([label, n_gt, ap50, ap5095, rec])

        fp_stats = export_false_positives(
            items,
            all_preds,
            out_img_dir=out_dir / "false_positives",
            out_csv=out_dir / "false_positives.csv",
            scale=scale,
        )
        fp_stats["max_f1_conf_check"] = thr
        fp_stats["best_f1_check"] = best_f1
        (out_dir / "fp_export_summary.json").write_text(json.dumps(fp_stats, indent=2), encoding="utf-8")
        print("Evaluation analysis written to", out_dir)


if __name__ == "__main__":
    main()
