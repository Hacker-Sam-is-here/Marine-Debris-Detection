"""Heuristic tile filtering: small-debris-only exclusion and coarse coastal land-mask proxy."""

from __future__ import annotations

import math
from typing import Mapping, Sequence

from marine_debris.data.labels import TileRecord


def tile_bounds(tx: int, ty: int, tz: int) -> tuple[float, float, float, float]:
    """Convert Web Mercator slippy-tile indices ``(x, y, z)`` to ``(lon_w, lon_e, lat_s, lat_n)``."""
    n = 2.0**tz
    lon_w = tx / n * 360.0 - 180.0
    lon_e = (tx + 1) / n * 360.0 - 180.0
    lat_s = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * (ty + 1) / n))))
    lat_n = math.degrees(math.atan(math.sinh(math.pi * (1.0 - 2.0 * ty / n))))
    return lon_w, lon_e, lat_s, lat_n


def is_small_only_tile(sides: Sequence[float], small_px: float = 43.0) -> bool:
    """Return True iff the tile has at least one box and all boxes have longest side < ``small_px``."""
    return bool(sides) and all(s < small_px for s in sides)


def is_coastal_tile(
    tx: int,
    ty: int,
    tz: int,
    buffer_tiles: float = 1.0,
    grid_points: int = 9,
) -> tuple[bool, float, float]:
    """Flag whether land falls inside a tile plus ``buffer_tiles`` using ``global_land_mask``.

    Returns ``(coastal, center_lat, center_lon)``. Raises ``ImportError`` if
    ``global-land-mask`` is requested when not installed.
    """
    import numpy as np
    from global_land_mask import globe

    lw, le, ls, ln = tile_bounds(tx, ty, tz)
    center_lon = (lw + le) / 2.0
    center_lat = (ls + ln) / 2.0
    dlon = (le - lw) * buffer_tiles
    dlat = (ln - ls) * buffer_tiles
    lat_grid, lon_grid = np.meshgrid(
        np.linspace(ls - dlat, ln + dlat, grid_points),
        np.linspace(lw - dlon, le + dlon, grid_points),
        indexing="ij",
    )
    coastal = bool(globe.is_land(lat_grid, lon_grid).any())
    return coastal, center_lat, center_lon


def apply_tile_filters(
    tiles: Sequence[TileRecord],
    small_px: float = 43.0,
    use_coast_filter: bool = True,
    coast_buffer_tiles: float = 1.0,
) -> bool:
    """Annotate ``coastal``, ``small_only``, ``keep``, ``lat``, and ``lon`` on each tile in-place.

    Returns whether the land mask was available and applied.
    """
    mask_available = False
    if use_coast_filter:
        try:
            import global_land_mask  # noqa: F401
            mask_available = True
        except ImportError:
            mask_available = False

    for tile in tiles:
        lw, le, ls, ln = tile_bounds(tile.tx, tile.ty, tile.tz)
        tile.lon = (lw + le) / 2.0
        tile.lat = (ls + ln) / 2.0
        if use_coast_filter and mask_available:
            coastal, lat, lon = is_coastal_tile(
                tile.tx, tile.ty, tile.tz, buffer_tiles=coast_buffer_tiles
            )
            tile.coastal = coastal
            tile.lat = lat
            tile.lon = lon
        else:
            tile.coastal = False

        tile.small_only = is_small_only_tile(tile.sides, small_px=small_px)
        tile.keep = not (tile.small_only or (use_coast_filter and tile.coastal))

    return mask_available


def build_filter_report(
    tiles: Sequence[TileRecord],
    role_by_stem: Mapping[str, str],
    use_coast_filter: bool = True,
) -> list[dict[str, int | str]]:
    """Summarize retained vs. dropped tiles and boxes per split role."""
    rows: list[dict[str, int | str]] = []
    for role in ("train", "val", "test"):
        subset = [t for t in tiles if role_by_stem.get(t.stem) == role]
        rows.append(
            {
                "scene_split_role": role,
                "tiles": len(subset),
                "dropped_small_only": sum(t.small_only for t in subset),
                "dropped_coastal": sum(use_coast_filter and t.coastal for t in subset),
                "kept": sum(t.keep for t in subset),
                "boxes_kept": sum(t.n_boxes for t in subset if t.keep),
            }
        )
    return rows
