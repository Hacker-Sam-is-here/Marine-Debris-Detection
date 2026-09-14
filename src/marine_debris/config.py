"""Configuration dataclasses and YAML loaders for the marine debris pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class DatasetConfig:
    """Configuration for downloading and parsing the NASA PlanetScope marine debris dataset."""

    azure_base: str = "https://radiantearth.blob.core.windows.net/mlhub"
    prefix: str = "nasa-marine-debris"
    tile_size: int = 256
    preferred_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".tif", ".tiff")


@dataclass(frozen=True)
class SplitConfig:
    """Configuration for deterministic 80/10/10 random and grouped splits."""

    seed: int = 42
    ratio: dict[str, float] = field(
        default_factory=lambda: {"train": 0.80, "val": 0.10, "test": 0.10}
    )
    group_mode: str = "scene"  # "scene" | "pass_group" | "satellite"
    trials: int = 2000


@dataclass(frozen=True)
class CVConfig:
    """Configuration for 5-fold random vs. pass-grouped cross-validation."""

    n_folds: int = 5
    split_seed: int = 42
    cv_seed: int = 0
    val_fraction: float = 0.125
    group_trials: int = 3000
    val_trials: int = 500
    save_cv_weights: bool = False


@dataclass(frozen=True)
class FilterConfig:
    """Configuration for heuristic small-debris and coastal filtering."""

    small_px: float = 43.0
    use_coast_filter: bool = True
    coast_buffer_tiles: float = 1.0
    filtered_seeds: tuple[int, ...] = (0,)


@dataclass(frozen=True)
class TrainConfig:
    """Configuration for YOLOv8m fine-tuning runs."""

    model_weights: str = "yolov8m.pt"
    epochs: int = 100
    imgsz: int = 640
    batch: int = 8
    seeds: tuple[int, ...] = (0, 1, 2)
    run_320_baseline: bool = True
    batch_320: int = 16
    stagger_seconds: int = 90


@dataclass(frozen=True)
class EvalConfig:
    """Configuration for Ultralytics evaluation and post-hoc analyses."""

    conf: float = 0.001
    iou: float = 0.70
    imgsz: int = 640
    batch: int = 16
    tile_size: int = 256
    use_quartile_bins: bool = True
    fp_model: str = "scene_640_seed0"
    fp_crop_scale: int = 3


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration file into a plain dictionary."""
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of config {path}, got {type(data).__name__}")
    return data
