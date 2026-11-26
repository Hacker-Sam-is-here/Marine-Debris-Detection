"""Unit tests for PlanetScope filename parsing and .npy-to-YOLO box conversion."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.data.labels import (
    TileRecord,
    convert_npy_boxes_to_yolo,
    parse_tile_stem,
)


class TestLabels(unittest.TestCase):
    def test_parse_standard_filename(self) -> None:
        parsed = parse_tile_stem("20161008_153105_0e3a_16927-29809-16")
        self.assertEqual(parsed.date, "20161008")
        self.assertEqual(parsed.time_str, "153105")
        self.assertEqual(parsed.satellite, "0e3a")
        self.assertEqual(parsed.scene, "20161008_153105_0e3a")
        self.assertEqual(parsed.pass_group, "20161008_0e3a")
        self.assertEqual((parsed.tx, parsed.ty, parsed.tz), (16927, 29809, 16))

    def test_parse_extra_numeric_token_filename(self) -> None:
        # 10 files in the NASA PlanetScope dataset have an extra '1' token before satellite ID
        parsed = parse_tile_stem("20171015_153720_1_100c_16963-29820-16")
        self.assertEqual(parsed.date, "20171015")
        self.assertEqual(parsed.satellite, "100c")
        self.assertEqual(parsed.pass_group, "20171015_100c")
        self.assertEqual((parsed.tx, parsed.ty, parsed.tz), (16963, 29820, 16))

    def test_convert_npy_boxes_clamps_and_drops_invalid(self) -> None:
        rows = [
            [-10.0, 20.0, 100.0, 140.0, 0],  # clamped x1 -> 0.0
            [50.0, 50.0, 50.0, 90.0, 0],     # zero width -> dropped
            [80.0, 90.0, 40.0, 120.0, 0],    # inverted x -> dropped
        ]
        boxes, lines, dropped = convert_npy_boxes_to_yolo(rows, width=256, height=256)
        self.assertEqual(dropped, 2)
        self.assertEqual(len(boxes), 1)
        self.assertEqual(boxes[0], (0.0, 20.0, 100.0, 140.0))
        self.assertTrue(lines[0].startswith("0 "))
        parts = [float(v) for v in lines[0].split()]
        self.assertAlmostEqual(parts[1], 50.0 / 256.0, places=5)
        self.assertAlmostEqual(parts[2], 80.0 / 256.0, places=5)
        self.assertAlmostEqual(parts[3], 100.0 / 256.0, places=5)
        self.assertAlmostEqual(parts[4], 120.0 / 256.0, places=5)

    def test_tile_record_sides_and_group_key(self) -> None:
        tile = TileRecord(
            stem="20160928_153233_0e16_16816-29824-16",
            img_path=Path("dummy.jpg"),
            lbl_path=None,
            date="20160928",
            satellite="0e16",
            scene="20160928_153233_0e16",
            pass_group="20160928_0e16",
            tx=16816,
            ty=29824,
            tz=16,
            boxes_px=[(10.0, 20.0, 50.0, 100.0)],
        )
        self.assertEqual(tile.sides, [80.0])
        self.assertEqual(tile.group_key("scene"), "20160928_153233_0e16")
        self.assertEqual(tile.group_key("pass_group"), "20160928_0e16")
        self.assertEqual(tile.group_key("satellite"), "0e16")


if __name__ == "__main__":
    unittest.main()
