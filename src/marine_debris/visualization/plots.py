"""Matplotlib plotting utilities matching Figures 1–5 in the manuscript."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


def _save_or_close(fig, out_path: str | Path, dpi: int = 200) -> Path:
    import matplotlib.pyplot as plt

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)
    return path


def plot_cv_comparison(
    random_means: Sequence[float],
    random_stds: Sequence[float],
    grouped_means: Sequence[float],
    grouped_stds: Sequence[float],
    out_path: str | Path,
    metric_labels: Sequence[str] = ("Precision", "Recall", "F1-Score", "mAP@0.5", "mAP@0.5:0.95"),
) -> Path:
    """Plot Fig. 1: Five-fold CV mean +- std comparison (random tiles vs. grouped passes)."""
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(metric_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.5, 4.5))
    ax.bar(
        x - width / 2,
        random_means,
        width,
        yerr=random_stds,
        capsize=4,
        color="#555555",
        edgecolor="black",
        label="Normal CV (Random Tiles)",
    )
    ax.bar(
        x + width / 2,
        grouped_means,
        width,
        yerr=grouped_stds,
        capsize=4,
        color="#d9d9d9",
        edgecolor="black",
        hatch="..",
        label="Grouped CV (Date + Satellite)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.0, 0.68)
    ax.set_ylabel("Score")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    return _save_or_close(fig, out_path)


def plot_cv_per_fold(
    random_f1: Sequence[float],
    grouped_f1: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot Fig. 2: Per-fold F1-score trajectory across five cross-validation folds."""
    import matplotlib.pyplot as plt

    folds = [f"Fold {i}" for i in range(len(random_f1))]
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.plot(folds, random_f1, marker="s", color="black", linewidth=1.8, label="Normal CV (Random)")
    ax.plot(
        folds,
        grouped_f1,
        marker="o",
        linestyle="--",
        color="#666666",
        linewidth=1.8,
        label="Grouped CV (Pass)",
    )
    for idx, (rv, gv) in enumerate(zip(random_f1, grouped_f1)):
        ax.annotate(f"{rv:.3f}", (idx, rv), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
        ax.annotate(f"{gv:.3f}", (idx, gv), textcoords="offset points", xytext=(0, -12), ha="center", fontsize=8)
    ax.set_ylim(0.35, 0.56)
    ax.set_xlabel("Fold Index")
    ax.set_ylabel("F1-Score")
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.legend(loc="lower left")
    return _save_or_close(fig, out_path)


def plot_box_size_comparison(
    bin_labels: Sequence[str],
    random_means: Sequence[float],
    random_stds: Sequence[float],
    scene_means: Sequence[float],
    scene_stds: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot Fig. 3: mAP@0.5 across bounding-box longest-side quartile bins."""
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(bin_labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(
        x - width / 2,
        random_means,
        width,
        yerr=random_stds,
        capsize=4,
        color="#555555",
        edgecolor="black",
        label="Random Split (640 px)",
    )
    ax.bar(
        x + width / 2,
        scene_means,
        width,
        yerr=scene_stds,
        capsize=4,
        color="#d9d9d9",
        edgecolor="black",
        hatch="..",
        label="Scene Split (640 px)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(bin_labels)
    ax.set_ylim(0.0, 0.80)
    ax.set_xlabel("Box Size Bin (Original Pixels)")
    ax.set_ylabel("mAP@0.5")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    return _save_or_close(fig, out_path)


def plot_per_scene_f1(
    scene_labels: Sequence[str],
    f1_means: Sequence[float],
    f1_stds: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot Fig. 4: F1-score for each held-out test scene in the 80/10/10 scene split."""
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(scene_labels))
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    bars = ax.bar(x, f1_means, width=0.45, yerr=f1_stds, capsize=4, color="#666666", edgecolor="black")
    for bar, val in zip(bars, f1_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.04, f"{val:.2f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels(scene_labels)
    ax.set_ylim(0.0, 0.65)
    ax.set_ylabel("F1-Score")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    return _save_or_close(fig, out_path)


def plot_filtered_comparison(
    test_labels: Sequence[str],
    unfiltered_means: Sequence[float],
    unfiltered_stds: Sequence[float],
    filtered_vals: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot Fig. 5: Unfiltered (3 seeds) vs. Filtered (1 seed) F1 on filtered and full test sets."""
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(test_labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(6.8, 4.2))
    ax.bar(
        x - width / 2,
        unfiltered_means,
        width,
        yerr=unfiltered_stds,
        capsize=4,
        color="#666666",
        edgecolor="black",
        label="Unfiltered Models (3 Seeds)",
    )
    ax.bar(
        x + width / 2,
        filtered_vals,
        width,
        color="#d9d9d9",
        edgecolor="black",
        hatch="..",
        label="Filtered Model (1 Seed)",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(test_labels)
    ax.set_ylim(0.0, 0.58)
    ax.set_ylabel("F1-Score")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    return _save_or_close(fig, out_path)


def plot_single_split_comparison(
    metric_labels: Sequence[str],
    random_means: Sequence[float],
    random_stds: Sequence[float],
    scene_means: Sequence[float],
    scene_stds: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot 80/10/10 single-split 640px random vs. scene comparison."""
    import matplotlib.pyplot as plt
    import numpy as np

    x = np.arange(len(metric_labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    ax.bar(x - width / 2, random_means, width, yerr=random_stds, capsize=4, color="#555555", label="Random split")
    ax.bar(x + width / 2, scene_means, width, yerr=scene_stds, capsize=4, color="#aaaaaa", label="Scene split")
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("YOLOv8m at 640px: Random Split vs. Scene Split (3-Seed Mean ± Std)")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()
    return _save_or_close(fig, out_path)
