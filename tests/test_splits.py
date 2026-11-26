"""Unit tests for deterministic splits and zero-leakage grouped cross-validation."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.data.labels import TileRecord
from marine_debris.data.splits import build_cv_folds, group_split, random_split


def _make_synthetic_tiles(n_groups: int = 15, tiles_per_group: int = 6) -> list[TileRecord]:
    tiles: list[TileRecord] = []
    for g_idx in range(n_groups):
        date = f"201801{g_idx + 1:02d}"
        sat = f"sat{g_idx % 5}"
        scene = f"{date}_120000_{sat}"
        pass_group = f"{date}_{sat}"
        for t_idx in range(tiles_per_group):
            stem = f"{scene}_{16800 + t_idx}-{29800 + g_idx}-16"
            boxes = [(10.0, 10.0, 60.0, 60.0)] if (t_idx % 2 == 0) else []
            tiles.append(
                TileRecord(
                    stem=stem,
                    img_path=Path(f"{stem}.jpg"),
                    lbl_path=None,
                    date=date,
                    satellite=sat,
                    scene=scene,
                    pass_group=pass_group,
                    tx=16800 + t_idx,
                    ty=29800 + g_idx,
                    tz=16,
                    boxes_px=boxes,
                )
            )
    return tiles


class TestSplits(unittest.TestCase):
    def test_random_and_group_split_determinism_and_isolation(self) -> None:
        tiles = _make_synthetic_tiles(n_groups=12, tiles_per_group=8)
        r1 = random_split(tiles, seed=42)
        r2 = random_split(tiles, seed=42)
        self.assertEqual(r1, r2)
        self.assertEqual(sum(v == "test" for v in r1.values()), round(len(tiles) * 0.10))

        g1 = group_split(tiles, seed=42, group_mode="scene")
        g2 = group_split(tiles, seed=42, group_mode="scene")
        self.assertEqual(g1, g2)

        by_stem = {t.stem: t for t in tiles}
        groups_by_part = {
            part: {by_stem[s].scene for s, p in g1.items() if p == part}
            for part in ("train", "val", "test")
        }
        self.assertFalse(groups_by_part["train"] & groups_by_part["test"])
        self.assertFalse(groups_by_part["train"] & groups_by_part["val"])
        self.assertFalse(groups_by_part["val"] & groups_by_part["test"])

    def test_five_fold_grouped_cv_has_zero_leakage(self) -> None:
        tiles = _make_synthetic_tiles(n_groups=15, tiles_per_group=5)
        fold_of, roles = build_cv_folds(tiles, k=5, split_seed=42, group_mode="pass_group")
        by_stem = {t.stem: t for t in tiles}

        self.assertEqual(len(roles["group"]), 5)
        self.assertEqual(len(roles["random"]), 5)

        seen_test = set()
        for fold_idx, role_map in enumerate(roles["group"]):
            test_stems = {s for s, r in role_map.items() if r == "test"}
            self.assertEqual(test_stems, {s for s, f in fold_of["group"].items() if f == fold_idx})
            seen_test |= test_stems
            groups = {
                part: {by_stem[s].pass_group for s, r in role_map.items() if r == part}
                for part in ("train", "val", "test")
            }
            self.assertFalse(groups["train"] & groups["test"])
            self.assertFalse(groups["val"] & groups["test"])
            self.assertFalse(groups["train"] & groups["val"])
        self.assertEqual(seen_test, set(by_stem))


if __name__ == "__main__":
    unittest.main()
