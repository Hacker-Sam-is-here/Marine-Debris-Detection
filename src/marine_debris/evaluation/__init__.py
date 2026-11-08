"""Evaluation metrics, statistical tests, and false-positive inspection helpers."""

from marine_debris.evaluation.false_positives import (
    export_false_positives,
    summarize_false_positive_csv,
)
from marine_debris.evaluation.metrics import (
    best_f1_threshold,
    coco_ap_by_size,
    compute_quartile_bins,
    iou_xyxy,
    load_yolo_test_gt,
    match_image,
    recall_by_size,
)
from marine_debris.evaluation.stats import (
    bootstrap_mean_diff_ci,
    compare_cv_arms,
    paired_t_test,
    welch_t_test,
)

__all__ = [
    "best_f1_threshold",
    "bootstrap_mean_diff_ci",
    "coco_ap_by_size",
    "compare_cv_arms",
    "compute_quartile_bins",
    "export_false_positives",
    "iou_xyxy",
    "load_yolo_test_gt",
    "match_image",
    "paired_t_test",
    "recall_by_size",
    "summarize_false_positive_csv",
    "welch_t_test",
]
