"""Publication-grade figure generation for marine debris detection experiments."""

from marine_debris.visualization.plots import (
    plot_box_size_comparison,
    plot_cv_comparison,
    plot_cv_per_fold,
    plot_filtered_comparison,
    plot_per_scene_f1,
    plot_single_split_comparison,
)

__all__ = [
    "plot_box_size_comparison",
    "plot_cv_comparison",
    "plot_cv_per_fold",
    "plot_filtered_comparison",
    "plot_per_scene_f1",
    "plot_single_split_comparison",
]
