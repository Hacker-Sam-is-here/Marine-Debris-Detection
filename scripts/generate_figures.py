#!/usr/bin/env python3
"""Generate publication figures (Figures 1–5) from experimental CSVs or paper values."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from marine_debris.visualization import (
    plot_box_size_comparison,
    plot_cv_comparison,
    plot_cv_per_fold,
    plot_filtered_comparison,
    plot_per_scene_f1,
)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default="outputs/figures")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Paper Table II & Fig. 1
    plot_cv_comparison(
        random_means=[0.487, 0.485, 0.486, 0.442, 0.194],
        random_stds=[0.036, 0.014, 0.022, 0.050, 0.024],
        grouped_means=[0.430, 0.424, 0.426, 0.354, 0.145],
        grouped_stds=[0.018, 0.052, 0.034, 0.045, 0.014],
        out_path=out / "fig1_cv_comparison.png",
    )

    # Paper Section III.A & Fig. 2
    plot_cv_per_fold(
        random_f1=[0.481, 0.519, 0.476, 0.460, 0.494],
        grouped_f1=[0.394, 0.418, 0.436, 0.481, 0.403],
        out_path=out / "fig2_cv_per_fold_f1.png",
    )

    # Paper Table IV & Fig. 3
    plot_box_size_comparison(
        bin_labels=["<43 px", "43-65 px", "65-109 px", ">109 px"],
        random_means=[0.250, 0.475, 0.542, 0.452],
        random_stds=[0.008, 0.039, 0.032, 0.058],
        scene_means=[0.538, 0.647, 0.326, 0.295],
        scene_stds=[0.033, 0.017, 0.037, 0.032],
        out_path=out / "fig3_box_size_map50.png",
    )

    # Paper Table V & Fig. 4
    plot_per_scene_f1(
        scene_labels=["0e16 (23 tiles)", "100c (18 tiles)", "0f2b (33 tiles)"],
        f1_means=[0.46, 0.31, 0.50],
        f1_stds=[0.03, 0.02, 0.01],
        out_path=out / "fig4_per_scene_f1.png",
    )

    # Paper Table VI & Fig. 5
    plot_filtered_comparison(
        test_labels=["Filtered Test (41 tiles)", "Full Test (74 tiles)"],
        unfiltered_means=[0.401, 0.451],
        unfiltered_stds=[0.011, 0.018],
        filtered_vals=[0.383, 0.404],
        out_path=out / "fig5_filtered_vs_unfiltered.png",
    )
    print(f"Generated Figures 1-5 in {out}")


if __name__ == "__main__":
    main()
