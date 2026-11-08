"""Detection evaluation helpers: IoU matching, max-F1 sweep, and box-size COCO AP."""

from __future__ import annotations

import contextlib
import glob
import io
import os
from pathlib import Path
from typing import Sequence


BoxXYXY = tuple[float, float, float, float]
Prediction = tuple[BoxXYXY, float]


def iou_xyxy(box_a: BoxXYXY, box_b: BoxXYXY) -> float:
    """Compute Intersection-over-Union between two ``(x1, y1, x2, y2)`` boxes."""
    ix = max(0.0, min(box_a[2], box_b[2]) - max(box_a[0], box_b[0]))
    iy = max(0.0, min(box_a[3], box_b[3]) - max(box_a[1], box_b[1]))
    inter = ix * iy
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def match_image(
    preds: Sequence[Prediction],
    gts: Sequence[BoxXYXY],
    conf_thr: float = 0.0,
    iou_thr: float = 0.5,
) -> tuple[list[bool], set[int]]:
    """Greedily match confidence-sorted predictions against ground-truth boxes.

    Assumes ``preds`` are sorted in descending order of confidence.
    Returns ``(tp_flags_for_kept_preds, matched_gt_indices)``.
    """
    used: set[int] = set()
    flags: list[bool] = []
    for box, conf in preds:
        if conf < conf_thr:
            break
        best_iou = 0.0
        best_idx = -1
        for gi, gt_box in enumerate(gts):
            if gi in used:
                continue
            val = iou_xyxy(box, gt_box)
            if val > best_iou:
                best_iou = val
                best_idx = gi
        if best_idx >= 0 and best_iou >= iou_thr:
            used.add(best_idx)
            flags.append(True)
        else:
            flags.append(False)
    return flags, used


def best_f1_threshold(
    all_preds: Sequence[Sequence[Prediction]],
    all_gts: Sequence[Sequence[BoxXYXY]],
    iou_thr: float = 0.5,
) -> tuple[float, float]:
    """Find the confidence threshold maximizing F1 over the evaluated split."""
    n_gt = sum(len(g) for g in all_gts)
    scored: list[tuple[float, bool]] = []
    for preds, gts in zip(all_preds, all_gts):
        flags, _ = match_image(preds, gts, conf_thr=0.0, iou_thr=iou_thr)
        for (_, conf), is_tp in zip(preds, flags):
            scored.append((conf, is_tp))
    scored.sort(key=lambda item: -item[0])

    tp = 0
    fp = 0
    best_f1 = 0.0
    best_conf = 0.25
    for conf, is_tp in scored:
        if is_tp:
            tp += 1
        else:
            fp += 1
        precision = tp / (tp + fp)
        recall = tp / max(n_gt, 1)
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0.0 else 0.0
        if f1 > best_f1:
            best_f1 = f1
            best_conf = conf
    return best_conf, best_f1


def compute_quartile_bins(
    longest_sides: Sequence[float],
) -> tuple[list[float], list[str]]:
    """Compute quartile boundaries and labels from bounding-box longest sides."""
    if not longest_sides:
        raise ValueError("Cannot compute quartiles from an empty sequence.")
    sorted_vals = sorted(float(v) for v in longest_sides)
    n = len(sorted_vals)

    def _quantile(q: float) -> float:
        pos = q * (n - 1)
        lo = int(pos)
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac

    edges = sorted({round(_quantile(q)) for q in (0.25, 0.50, 0.75)})
    bins = [0.0] + [float(e) for e in edges] + [9999.0]
    labels = (
        [f"<{edges[0]} px"]
        + [f"{a}-{b} px" for a, b in zip(edges[:-1], edges[1:])]
        + [f">{edges[-1]} px"]
    )
    return bins, labels


def recall_by_size(
    all_preds: Sequence[Sequence[Prediction]],
    all_gts: Sequence[Sequence[BoxXYXY]],
    conf_thr: float,
    size_bins: Sequence[float],
    size_labels: Sequence[str],
    iou_thr: float = 0.5,
) -> tuple[dict[str, int], dict[str, int]]:
    """Compute matched-box hits and total ground-truth counts per box-size bin."""
    hit = {label: 0 for label in size_labels}
    tot = {label: 0 for label in size_labels}
    for preds, gts in zip(all_preds, all_gts):
        _, used = match_image(preds, gts, conf_thr=conf_thr, iou_thr=iou_thr)
        for gi, g in enumerate(gts):
            longest_side = max(g[2] - g[0], g[3] - g[1])
            for label, lo, hi in zip(size_labels, size_bins[:-1], size_bins[1:]):
                if lo <= longest_side < hi:
                    tot[label] += 1
                    hit[label] += int(gi in used)
    return hit, tot


def load_yolo_test_gt(
    dataset_root: str | Path,
    tile_size: int = 256,
    split: str = "test",
) -> list[tuple[str, str, list[BoxXYXY]]]:
    """Load ``(image_path, stem, boxes_xyxy)`` for a YOLO dataset split."""
    root = Path(dataset_root)
    img_dir = root / split / "images"
    lbl_dir = root / split / "labels"
    items: list[tuple[str, str, list[BoxXYXY]]] = []
    for img_path in sorted(glob.glob(str(img_dir / "*"))):
        stem = Path(img_path).stem
        boxes: list[BoxXYXY] = []
        lbl_path = lbl_dir / f"{stem}.txt"
        if lbl_path.exists():
            for line in lbl_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                _, xc, yc, bw, bh = map(float, line.split())
                boxes.append(
                    (
                        (xc - bw / 2.0) * tile_size,
                        (yc - bh / 2.0) * tile_size,
                        (xc + bw / 2.0) * tile_size,
                        (yc + bh / 2.0) * tile_size,
                    )
                )
        items.append((img_path, stem, boxes))
    return items


def predict_all(model, items: Sequence[tuple[str, str, list[BoxXYXY]]], imgsz: int) -> list[list[Prediction]]:
    """Run Ultralytics prediction down to ``conf=0.001, iou=0.7`` sorted by confidence."""
    import numpy as np

    results = model.predict(
        source=[it[0] for it in items],
        imgsz=imgsz,
        conf=0.001,
        iou=0.70,
        verbose=False,
    )
    out: list[list[Prediction]] = []
    for res in results:
        if res.boxes is None or len(res.boxes) == 0:
            out.append([])
            continue
        xyxy = res.boxes.xyxy.cpu().numpy()
        conf = res.boxes.conf.cpu().numpy()
        order = np.argsort(-conf)
        out.append([(tuple(float(v) for v in xyxy[i]), float(conf[i])) for i in order])
    return out


def coco_ap_by_size(
    items: Sequence[tuple[str, str, list[BoxXYXY]]],
    all_preds: Sequence[Sequence[Prediction]],
    size_bins: Sequence[float],
    size_labels: Sequence[str],
    tile_size: int = 256,
) -> list[tuple[str, int, float, float]]:
    """Compute COCO AP@0.5 and AP@0.5:0.95 per longest-side size bin."""
    import math
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    gt: dict[str, object] = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": "marine_debris"}],
    }
    aid = 1
    for iid, (ip, _, gts) in enumerate(items, 1):
        gt["images"].append(
            {"id": iid, "file_name": os.path.basename(ip), "width": tile_size, "height": tile_size}
        )
        for x1, y1, x2, y2 in gts:
            w, h = x2 - x1, y2 - y1
            gt["annotations"].append(
                {
                    "id": aid,
                    "image_id": iid,
                    "category_id": 1,
                    "bbox": [x1, y1, w, h],
                    "area": max(w, h),
                    "iscrowd": 0,
                }
            )
            aid += 1

    dt = []
    for iid, preds in enumerate(all_preds, 1):
        for (x1, y1, x2, y2), conf in preds:
            dt.append(
                {
                    "image_id": iid,
                    "category_id": 1,
                    "bbox": [x1, y1, x2 - x1, y2 - y1],
                    "score": conf,
                }
            )

    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = gt
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(dt) if dt else None

    if coco_dt is not None:
        for ann in coco_dt.dataset["annotations"]:
            ann["area"] = max(ann["bbox"][2], ann["bbox"][3])

    rows: list[tuple[str, int, float, float]] = []
    for label, lo, hi in zip(size_labels, size_bins[:-1], size_bins[1:]):
        n_gt = sum(1 for ann in gt["annotations"] if lo <= ann["area"] < hi)
        if n_gt == 0:
            rows.append((label, 0, math.nan, math.nan))
            continue
        if coco_dt is None:
            rows.append((label, n_gt, 0.0, 0.0))
            continue
        ev = COCOeval(coco_gt, coco_dt, "bbox")
        ev.params.areaRng = [[lo, hi - 1e-6]]
        ev.params.areaRngLbl = ["all"]
        with contextlib.redirect_stdout(io.StringIO()):
            ev.evaluate()
            ev.accumulate()
            ev.summarize()
        rows.append((label, n_gt, float(ev.stats[1]), float(ev.stats[0])))
    return rows
