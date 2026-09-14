"""Filename parsing, .npy-to-YOLO label conversion, and raw tile inventory."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Iterable

from PIL import Image


DEFAULT_PREFERRED_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


@dataclass(frozen=True)
class ParsedTileName:
    """Metadata encoded in a PlanetScope marine debris tile filename."""

    stem: str
    date: str
    time_str: str
    satellite: str
    scene: str
    pass_group: str
    tx: int
    ty: int
    tz: int


@dataclass
class TileRecord:
    """Resolved image, converted YOLO label, and bounding-box metadata for one tile."""

    stem: str
    img_path: Path
    lbl_path: Path | None
    date: str
    satellite: str
    scene: str
    pass_group: str
    tx: int
    ty: int
    tz: int
    boxes_px: list[tuple[float, float, float, float]] = field(default_factory=list)
    coastal: bool = False
    small_only: bool = False
    keep: bool = True
    lat: float | None = None
    lon: float | None = None

    @property
    def has_label(self) -> bool:
        return bool(self.boxes_px)

    @property
    def n_boxes(self) -> int:
        return len(self.boxes_px)

    @property
    def sides(self) -> list[float]:
        """Longest side ``max(x2 - x1, y2 - y1)`` in original tile pixels for each box."""
        return [max(x2 - x1, y2 - y1) for (x1, y1, x2, y2) in self.boxes_px]

    def group_key(self, mode: str) -> str:
        """Return the grouping identifier for ``mode`` ('scene', 'pass_group', or 'satellite')."""
        if mode == "scene":
            return self.scene
        if mode == "pass_group":
            return self.pass_group
        if mode == "satellite":
            return self.satellite
        raise ValueError(f"Unsupported group_mode={mode!r}; expected 'scene', 'pass_group', or 'satellite'.")


def parse_tile_stem(stem: str) -> ParsedTileName:
    """Parse a PlanetScope tile filename stem.

    Filenames follow ``YYYYMMDD_HHMMSS_[1_]satelliteID_tx-ty-tz``.
    Ten files in the NASA PlanetScope release include an extra ``1`` token right
    before the satellite ID; reading ``parts[-2]`` avoids misinterpreting ``1``
    as a satellite identifier.
    """
    parts = stem.split("_")
    if len(parts) < 4:
        raise ValueError(f"Unexpected tile filename format (expected >= 4 '_' fields): {stem!r}")

    coord_parts = parts[-1].split("-")
    if len(coord_parts) != 3:
        raise ValueError(f"Unexpected tile coordinate token {parts[-1]!r} in {stem!r}")

    tx, ty, tz = (int(v) for v in coord_parts)
    date = parts[0]
    time_str = parts[1]
    satellite = parts[-2]
    scene = "_".join(parts[:3])
    pass_group = f"{date}_{satellite}"
    return ParsedTileName(
        stem=stem,
        date=date,
        time_str=time_str,
        satellite=satellite,
        scene=scene,
        pass_group=pass_group,
        tx=tx,
        ty=ty,
        tz=tz,
    )


def discover_raw_files(
    raw_dir: str | Path,
    preferred_extensions: Iterable[str] = DEFAULT_PREFERRED_EXTENSIONS,
) -> tuple[dict[str, Path], dict[str, Path], dict[str, list[Path]]]:
    """Walk ``raw_dir`` and index preferred image files, ``.npy`` labels, and multi-format pairs.

    Returns ``(images_by_stem, npy_by_stem, all_images_by_stem)``.
    """
    pref = tuple(ext.lower() for ext in preferred_extensions)
    pref_rank = {ext: idx for idx, ext in enumerate(pref)}

    images_by_stem: dict[str, Path] = {}
    npy_by_stem: dict[str, Path] = {}
    all_images_by_stem: dict[str, list[Path]] = defaultdict(list)

    for root, _, files in os.walk(raw_dir):
        for fname in files:
            path = Path(root) / fname
            stem = path.stem
            ext = path.suffix.lower()
            if ext in pref_rank:
                all_images_by_stem[stem].append(path)
                prev = images_by_stem.get(stem)
                if prev is None or pref_rank[ext] < pref_rank[prev.suffix.lower()]:
                    images_by_stem[stem] = path
            elif ext == ".npy":
                npy_by_stem[stem] = path

    return images_by_stem, npy_by_stem, dict(all_images_by_stem)


def convert_npy_boxes_to_yolo(
    rows: Iterable[Iterable[float]],
    width: int,
    height: int,
) -> tuple[list[tuple[float, float, float, float]], list[str], int]:
    """Clamp ``[x1, y1, x2, y2, ...]`` boxes to image bounds and format YOLO lines.

    Returns ``(boxes_px, yolo_lines, dropped_count)``.
    """
    boxes_px: list[tuple[float, float, float, float]] = []
    yolo_lines: list[str] = []
    dropped = 0

    for row in rows:
        vals = [float(v) for v in row]
        if len(vals) < 4:
            dropped += 1
            continue
        x1, y1, x2, y2 = vals[:4]
        x1 = max(0.0, min(float(width), x1))
        x2 = max(0.0, min(float(width), x2))
        y1 = max(0.0, min(float(height), y1))
        y2 = max(0.0, min(float(height), y2))
        if x2 <= x1 or y2 <= y1:
            dropped += 1
            continue
        xc = ((x1 + x2) / 2.0) / width
        yc = ((y1 + y2) / 2.0) / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        boxes_px.append((x1, y1, x2, y2))
        yolo_lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    return boxes_px, yolo_lines, dropped


def _load_npy_rows(npy_path: Path) -> list[list[float]]:
    import numpy as np

    arr = np.asarray(np.load(npy_path, allow_pickle=True))
    if arr.size == 0:
        return []
    arr = arr.reshape(-1, arr.shape[-1])
    return arr.tolist()


def build_tile_inventory(
    raw_dir: str | Path,
    labels_out_dir: str | Path,
    preferred_extensions: Iterable[str] = DEFAULT_PREFERRED_EXTENSIONS,
    stems_subset: Iterable[str] | None = None,
) -> tuple[list[TileRecord], dict[str, int]]:
    """Parse all tiles under ``raw_dir``, convert ``.npy`` annotations to YOLO ``.txt``,
    and return ``(tile_records, summary_stats)``.
    """
    images_by_stem, npy_by_stem, _ = discover_raw_files(
        raw_dir, preferred_extensions=preferred_extensions
    )
    lbl_dir = Path(labels_out_dir)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    stems = sorted(stems_subset) if stems_subset is not None else sorted(images_by_stem)
    tiles: list[TileRecord] = []
    total_boxes = 0
    dropped_boxes = 0

    for stem in stems:
        if stem not in images_by_stem:
            raise FileNotFoundError(f"Image file missing for tile stem {stem!r}")
        img_path = images_by_stem[stem]
        parsed = parse_tile_stem(stem)
        with Image.open(img_path) as im:
            width, height = im.size

        boxes_px: list[tuple[float, float, float, float]] = []
        yolo_lines: list[str] = []
        if stem in npy_by_stem:
            rows = _load_npy_rows(npy_by_stem[stem])
            boxes_px, yolo_lines, dropped = convert_npy_boxes_to_yolo(rows, width, height)
            dropped_boxes += dropped

        lbl_path: Path | None = None
        if yolo_lines:
            lbl_path = lbl_dir / f"{stem}.txt"
            lbl_path.write_text("\n".join(yolo_lines), encoding="utf-8")

        total_boxes += len(boxes_px)
        tiles.append(
            TileRecord(
                stem=stem,
                img_path=img_path,
                lbl_path=lbl_path,
                date=parsed.date,
                satellite=parsed.satellite,
                scene=parsed.scene,
                pass_group=parsed.pass_group,
                tx=parsed.tx,
                ty=parsed.ty,
                tz=parsed.tz,
                boxes_px=boxes_px,
            )
        )

    stats = {
        "n_tiles": len(tiles),
        "n_labelled_tiles": sum(t.has_label for t in tiles),
        "n_empty_tiles": sum(not t.has_label for t in tiles),
        "n_boxes": total_boxes,
        "dropped_boxes": dropped_boxes,
        "n_scenes": len({t.scene for t in tiles}),
        "n_pass_groups": len({t.pass_group for t in tiles}),
        "n_satellites": len({t.satellite for t in tiles}),
        "n_dates": len({t.date for t in tiles}),
    }
    return tiles, stats
