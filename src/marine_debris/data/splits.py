"""Deterministic 80/10/10 splits and 5-fold random vs. pass-grouped cross-validation."""

from __future__ import annotations

from collections import Counter
import csv
from pathlib import Path
import random
import shutil
from typing import Mapping, Sequence

import yaml

from marine_debris.data.labels import TileRecord


DEFAULT_SPLIT_RATIO: dict[str, float] = {"train": 0.80, "val": 0.10, "test": 0.10}


def random_split(
    tiles: Sequence[TileRecord],
    seed: int = 42,
    ratio: Mapping[str, float] | None = None,
) -> dict[str, str]:
    """Deterministically shuffle sorted tile stems and partition into train/val/test."""
    rat = dict(ratio or DEFAULT_SPLIT_RATIO)
    stems = sorted(t.stem for t in tiles)
    random.Random(seed).shuffle(stems)
    n = len(stems)
    n_val = round(n * rat["val"])
    n_test = round(n * rat["test"])

    assign: dict[str, str] = {}
    for idx, stem in enumerate(stems):
        if idx < n_test:
            assign[stem] = "test"
        elif idx < n_test + n_val:
            assign[stem] = "val"
        else:
            assign[stem] = "train"
    return assign


def group_split(
    tiles: Sequence[TileRecord],
    seed: int = 42,
    group_mode: str = "scene",
    ratio: Mapping[str, float] | None = None,
    trials: int = 2000,
) -> dict[str, str]:
    """Assign whole groups to train/val/test while matching target tile & positive ratios."""
    rat = dict(ratio or DEFAULT_SPLIT_RATIO)
    groups: dict[str, list[TileRecord]] = {}
    for tile in tiles:
        groups.setdefault(tile.group_key(group_mode), []).append(tile)

    keys = sorted(groups)
    if len(keys) < 6:
        raise ValueError(f"Only {len(keys)} groups found; too few to split into train/val/test.")

    n_total = len(tiles)
    n_pos = max(sum(t.has_label for t in tiles), 1)
    size = {k: len(groups[k]) for k in keys}
    pos = {k: sum(t.has_label for t in groups[k]) for k in keys}

    best: dict[str, str] | None = None
    best_score = 1e18

    for trial in range(trials):
        rng = random.Random(seed * 100003 + trial)
        order = keys[:]
        rng.shuffle(order)

        cnt = {s: 0 for s in rat}
        pc = {s: 0 for s in rat}
        asg: dict[str, str] = {}
        for k in order:
            split_name = max(rat, key=lambda s: rat[s] * n_total - cnt[s])
            asg[k] = split_name
            cnt[split_name] += size[k]
            pc[split_name] += pos[k]

        if cnt["val"] == 0 or cnt["test"] == 0 or pc["val"] == 0 or pc["test"] == 0:
            continue

        score = sum(
            abs(cnt[s] / n_total - rat[s]) + abs(pc[s] / n_pos - rat[s])
            for s in rat
        )
        if score < best_score:
            best = asg
            best_score = score

    if best is None:
        raise RuntimeError("Could not find a valid non-empty group split.")
    return {t.stem: best[t.group_key(group_mode)] for t in tiles}


def group_folds(
    tiles: Sequence[TileRecord],
    k: int = 5,
    seed: int = 42,
    group_mode: str = "pass_group",
    trials: int = 3000,
) -> dict[str, int]:
    """Partition whole groups into ``k`` balanced folds (minimizing tile & box imbalance)."""
    groups: dict[str, list[TileRecord]] = {}
    for tile in tiles:
        groups.setdefault(tile.group_key(group_mode), []).append(tile)

    keys = sorted(groups)
    if len(keys) < 2 * k:
        raise ValueError(f"Only {len(keys)} groups for {k}-fold grouped CV; need >= {2 * k}.")

    size = {g: len(groups[g]) for g in keys}
    nbox = {g: sum(t.n_boxes for t in groups[g]) for g in keys}
    n_total = sum(size.values())
    b_total = max(sum(nbox.values()), 1)

    best: dict[str, int] | None = None
    best_score = 1e18

    for trial in range(trials):
        rng = random.Random(seed * 100003 + trial)
        order = sorted(keys, key=lambda g: -size[g] * rng.uniform(0.7, 1.3))
        tile_loads = [0] * k
        box_loads = [0] * k
        asg: dict[str, int] = {}
        for g in order:
            fold_idx = min(range(k), key=lambda i: (tile_loads[i], box_loads[i]))
            asg[g] = fold_idx
            tile_loads[fold_idx] += size[g]
            box_loads[fold_idx] += nbox[g]
        if min(tile_loads) == 0:
            continue
        score = sum(
            abs(tile_loads[i] - n_total / k) / n_total
            + abs(box_loads[i] - b_total / k) / b_total
            for i in range(k)
        )
        if score < best_score:
            best = asg
            best_score = score

    if best is None:
        raise RuntimeError("Could not find a balanced group k-fold assignment.")
    return {t.stem: best[t.group_key(group_mode)] for t in tiles}


def random_folds(stems_sorted: Sequence[str], k: int = 5, seed: int = 42) -> dict[str, int]:
    """Randomly deal sorted tile stems into ``k`` folds."""
    stems = sorted(stems_sorted)
    random.Random(seed).shuffle(stems)
    return {stem: idx % k for idx, stem in enumerate(stems)}


def make_cv_roles(
    test_fold_of: Mapping[str, int],
    tile_by_stem: Mapping[str, TileRecord],
    k: int = 5,
    unit: str = "group",
    group_mode: str = "pass_group",
    seed: int = 42,
    val_fraction: float = 0.125,
    val_trials: int = 500,
) -> list[dict[str, str]]:
    """Build per-fold ``{stem: 'train'|'val'|'test'}`` dictionaries.

    When ``unit == 'group'``, validation is formed from whole groups drawn from the
    non-test tiles so no group ever crosses train/val/test boundaries.
    """
    stems_sorted = sorted(tile_by_stem)
    roles_per_fold: list[dict[str, str]] = []

    for fold in range(k):
        test_set = {s for s, f in test_fold_of.items() if f == fold}
        rest = [s for s in stems_sorted if s not in test_set]
        target = max(1, round(val_fraction * len(rest)))

        if unit == "group":
            group_counts = Counter(tile_by_stem[s].group_key(group_mode) for s in rest)
            keys = sorted(group_counts)
            best_groups: set[str] | None = None
            best_gap = 1e9
            for trial in range(val_trials):
                rng = random.Random(seed * 7919 + fold * 131 + trial)
                order = keys[:]
                rng.shuffle(order)
                chosen: list[str] = []
                tot = 0
                for g in order:
                    if tot >= target:
                        break
                    chosen.append(g)
                    tot += group_counts[g]
                if 0 < len(chosen) < len(keys) and abs(tot - target) < best_gap:
                    best_groups = set(chosen)
                    best_gap = abs(tot - target)
            if best_groups is None:
                raise RuntimeError(f"Could not select validation groups for fold {fold}.")
            val_set = {s for s in rest if tile_by_stem[s].group_key(group_mode) in best_groups}
        elif unit == "random":
            shuffled = rest[:]
            random.Random(seed * 7919 + fold).shuffle(shuffled)
            val_set = set(shuffled[:target])
        else:
            raise ValueError(f"Unsupported CV unit={unit!r}; expected 'group' or 'random'.")

        fold_roles = {
            s: ("test" if s in test_set else "val" if s in val_set else "train")
            for s in stems_sorted
        }
        roles_per_fold.append(fold_roles)

    return roles_per_fold


def build_cv_folds(
    tiles: Sequence[TileRecord],
    k: int = 5,
    split_seed: int = 42,
    val_fraction: float = 0.125,
    group_mode: str = "pass_group",
    group_trials: int = 3000,
    val_trials: int = 500,
) -> tuple[dict[str, dict[str, int]], dict[str, list[dict[str, str]]]]:
    """Build both grouped and random k-fold CV role tables and verify zero group leakage."""
    tile_by_stem = {t.stem: t for t in tiles}
    stems_sorted = sorted(tile_by_stem)

    fold_of = {
        "group": group_folds(
            tiles, k=k, seed=split_seed, group_mode=group_mode, trials=group_trials
        ),
        "random": random_folds(stems_sorted, k=k, seed=split_seed),
    }
    roles = {
        unit: make_cv_roles(
            fold_of[unit],
            tile_by_stem,
            k=k,
            unit=unit,
            group_mode=group_mode,
            seed=split_seed,
            val_fraction=val_fraction,
            val_trials=val_trials,
        )
        for unit in ("group", "random")
    }

    # Verify strict group isolation on grouped CV
    for fold_idx, fold_roles in enumerate(roles["group"]):
        groups_by_role = {
            role: {tile_by_stem[s].group_key(group_mode) for s, r in fold_roles.items() if r == role}
            for role in ("train", "val", "test")
        }
        if groups_by_role["train"] & groups_by_role["test"]:
            raise AssertionError(f"Group leakage between train and test in fold {fold_idx}")
        if groups_by_role["val"] & groups_by_role["test"]:
            raise AssertionError(f"Group leakage between val and test in fold {fold_idx}")
        if groups_by_role["train"] & groups_by_role["val"]:
            raise AssertionError(f"Group leakage between train and val in fold {fold_idx}")

    return fold_of, roles


def summarize_splits(
    tiles: Sequence[TileRecord],
    splits: Mapping[str, Mapping[str, str]],
    group_mode: str = "scene",
) -> list[dict[str, object]]:
    """Compute tile, labelled-tile, box, and group counts per split strategy."""
    rows: list[dict[str, object]] = []
    for split_type, assign in splits.items():
        for part in ("train", "val", "test"):
            subset = [t for t in tiles if assign[t.stem] == part]
            rows.append(
                {
                    "split_type": split_type,
                    "split": part,
                    "tiles": len(subset),
                    "tiles_with_debris": sum(t.has_label for t in subset),
                    "boxes": sum(t.n_boxes for t in subset),
                    "groups": len({t.group_key(group_mode) for t in subset}),
                }
            )
    return rows


def write_split_manifest(
    out_csv: str | Path,
    tiles: Sequence[TileRecord],
    random_assign: Mapping[str, str],
    scene_assign: Mapping[str, str],
    group_mode: str = "scene",
) -> Path:
    """Write ``split_manifest.csv`` recording each tile's group and split assignments."""
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "tile",
                "scene",
                "satellite",
                "pass_group",
                "group_used",
                "has_debris",
                "n_boxes",
                "random_split",
                "scene_split",
            ]
        )
        for t in tiles:
            writer.writerow(
                [
                    t.stem,
                    t.scene,
                    t.satellite,
                    t.pass_group,
                    t.group_key(group_mode),
                    int(t.has_label),
                    t.n_boxes,
                    random_assign[t.stem],
                    scene_assign[t.stem],
                ]
            )
    return out_path


def export_yolo_dataset(
    tiles: Sequence[TileRecord],
    assign: Mapping[str, str],
    dataset_root: str | Path,
    yaml_path: str | Path,
    class_name: str = "marine_debris",
) -> Path:
    """Copy images and YOLO labels into ``train/val/test`` directories and write ``data.yaml``."""
    root = Path(dataset_root)
    if root.exists():
        shutil.rmtree(root)

    for role in ("train", "val", "test"):
        (root / role / "images").mkdir(parents=True, exist_ok=True)
        (root / role / "labels").mkdir(parents=True, exist_ok=True)

    for t in tiles:
        if t.stem not in assign:
            continue
        role = assign[t.stem]
        shutil.copy2(t.img_path, root / role / "images" / f"{t.stem}{t.img_path.suffix}")
        if t.lbl_path is not None and t.lbl_path.exists():
            shutil.copy2(t.lbl_path, root / role / "labels" / f"{t.stem}.txt")

    yml = Path(yaml_path)
    yml.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(root.resolve()),
        "train": "train/images",
        "val": "val/images",
        "test": "test/images",
        "names": {0: class_name},
    }
    with open(yml, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)
    return yml
