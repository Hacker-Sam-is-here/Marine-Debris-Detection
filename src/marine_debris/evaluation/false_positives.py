"""False-positive visualization export and provisional draft-label summarization."""

from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path
from typing import Sequence

from marine_debris.evaluation.metrics import (
    BoxXYXY,
    Prediction,
    best_f1_threshold,
    match_image,
)


def export_false_positives(
    items: Sequence[tuple[str, str, list[BoxXYXY]]],
    all_preds: Sequence[Sequence[Prediction]],
    out_img_dir: str | Path,
    out_csv: str | Path,
    scale: int = 3,
    iou_thr: float = 0.5,
) -> dict[str, object]:
    """Render 3x enlarged tiles with TP (green), FP (red), and missed GT (blue) boxes.

    Writes an editable CSV log of every false positive at the max-F1 threshold.
    """
    import cv2

    img_dir = Path(out_img_dir)
    img_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(out_csv)
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    all_gts = [it[2] for it in items]
    best_thr, best_f1 = best_f1_threshold(all_preds, all_gts, iou_thr=iou_thr)

    fp_rows: list[dict[str, object]] = []
    n_tp = n_fp = n_fn = 0

    for (ip, stem, gts), preds in zip(items, all_preds):
        kept = [p for p in preds if p[1] >= best_thr]
        flags, used = match_image(preds, gts, conf_thr=best_thr, iou_thr=iou_thr)
        img = cv2.imread(ip)
        if img is None:
            continue
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

        for ((x1, y1, x2, y2), conf), is_hit in zip(kept, flags):
            color = (0, 200, 0) if is_hit else (0, 0, 220)
            cv2.rectangle(
                img,
                (int(x1 * scale), int(y1 * scale)),
                (int(x2 * scale), int(y2 * scale)),
                color,
                2,
            )
            cv2.putText(
                img,
                f"{conf:.2f}",
                (int(x1 * scale), max(int(y1 * scale) - 4, 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
            )
            if is_hit:
                n_tp += 1
            else:
                n_fp += 1
                fp_rows.append(
                    {
                        "tile": stem,
                        "scene": "_".join(stem.split("_")[:3]),
                        "x1": round(x1, 1),
                        "y1": round(y1, 1),
                        "x2": round(x2, 1),
                        "y2": round(y2, 1),
                        "conf": round(conf, 4),
                        "longest_side_px": round(max(x2 - x1, y2 - y1), 1),
                        "fp_type": "",
                        "notes": "",
                    }
                )

        for gi, (x1, y1, x2, y2) in enumerate(gts):
            if gi not in used:
                n_fn += 1
                cv2.rectangle(
                    img,
                    (int(x1 * scale), int(y1 * scale)),
                    (int(x2 * scale), int(y2 * scale)),
                    (220, 0, 0),
                    2,
                )

        if kept or len(used) < len(gts):
            cv2.imwrite(str(img_dir / f"{stem}.jpg"), img)

    fieldnames = [
        "tile",
        "scene",
        "x1",
        "y1",
        "x2",
        "y2",
        "conf",
        "longest_side_px",
        "fp_type",
        "notes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(fp_rows)

    return {
        "max_f1_conf": best_thr,
        "f1_at_iou05": best_f1,
        "n_tp": n_tp,
        "n_fp": n_fp,
        "n_fn": n_fn,
    }


def summarize_false_positive_csv(csv_path: str | Path) -> list[dict[str, object]]:
    """Aggregate provisional false-positive category counts and shares (Paper Table VII)."""
    counts: Counter[str] = Counter()
    total = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = (row.get("fp_type") or "unlabelled").strip()
            counts[label] += 1
            total += 1

    rows = []
    for category, count in counts.most_common():
        rows.append(
            {
                "fp_type": category,
                "count": count,
                "share_pct": round(100.0 * count / max(total, 1), 1),
            }
        )
    return rows
