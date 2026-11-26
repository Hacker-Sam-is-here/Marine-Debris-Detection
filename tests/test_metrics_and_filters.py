"""Unit tests for evaluation geometry, threshold sweep, statistics, and tile filtering."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.data.filters import is_small_only_tile, tile_bounds
from marine_debris.evaluation.metrics import (
    best_f1_threshold,
    compute_quartile_bins,
    iou_xyxy,
    match_image,
    recall_by_size,
)
from marine_debris.evaluation.stats import bootstrap_mean_diff_ci


class TestMetricsAndFilters(unittest.TestCase):
    def test_iou_and_matching(self) -> None:
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (0, 0, 10, 10)), 1.0)
        self.assertAlmostEqual(iou_xyxy((0, 0, 10, 10), (20, 20, 30, 30)), 0.0)

        preds = [((0, 0, 10, 10), 0.9), ((0, 0, 10, 10), 0.7), ((50, 50, 60, 60), 0.4)]
        gts = [(0, 0, 10, 10)]
        flags, used = match_image(preds, gts, conf_thr=0.0, iou_thr=0.5)
        self.assertEqual(flags, [True, False, False])
        self.assertEqual(used, {0})

    def test_best_f1_threshold_and_size_recall(self) -> None:
        all_gts = [[(0, 0, 20, 20)], [(0, 0, 80, 80)]]
        all_preds = [
            [((0, 0, 20, 20), 0.8), ((100, 100, 120, 120), 0.2)],
            [((0, 0, 80, 80), 0.6)],
        ]
        thr, best_f1 = best_f1_threshold(all_preds, all_gts, iou_thr=0.5)
        self.assertAlmostEqual(best_f1, 1.0)
        self.assertGreaterEqual(thr, 0.59)

        bins, labels = compute_quartile_bins([10, 20, 40, 60, 80, 100, 120])
        self.assertEqual(len(bins), len(labels) + 1)

        hit, tot = recall_by_size(all_preds, all_gts, thr, [0, 43, 9999], ["<43 px", ">=43 px"])
        self.assertEqual(hit, {"<43 px": 1, ">=43 px": 1})
        self.assertEqual(tot, {"<43 px": 1, ">=43 px": 1})

    def test_filters_and_bootstrap(self) -> None:
        self.assertTrue(is_small_only_tile([10.0, 42.9], small_px=43.0))
        self.assertFalse(is_small_only_tile([10.0, 43.0], small_px=43.0))
        self.assertFalse(is_small_only_tile([], small_px=43.0))

        lw, le, ls, ln = tile_bounds(0, 0, 1)
        self.assertAlmostEqual(lw, -180.0)
        self.assertAlmostEqual(le, 0.0)
        self.assertGreater(ln, ls)

        diff, lo, hi = bootstrap_mean_diff_ci([0.5, 0.52, 0.48], [0.4, 0.42, 0.38], n_resamples=500)
        self.assertAlmostEqual(diff, 0.10, places=5)
        self.assertLessEqual(lo, diff)
        self.assertGreaterEqual(hi, diff)


if __name__ == "__main__":
    unittest.main()
