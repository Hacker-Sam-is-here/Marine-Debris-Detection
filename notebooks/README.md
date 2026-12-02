# Notebooks Guide

- [`01_single_split_colab.ipynb`](01_single_split_colab.ipynb) — Canonical Google Colab pipeline for the deterministic 80/10/10 random vs. scene-grouped split experiments (seeds 0, 1, 2 at 640px + 320px baseline).
- [`02_single_split_kaggle.ipynb`](02_single_split_kaggle.ipynb) — Dual-GPU Kaggle port of the deterministic 80/10/10 single-split pipeline.
- [`03_grouped_cv_and_filtered.ipynb`](03_grouped_cv_and_filtered.ipynb) — Dual-GPU Kaggle notebook for 5-fold grouped (`date + satellite`) vs. random CV and the heuristic small-box + coastal-mask filtering experiment.
- [`04_posthoc_analysis.ipynb`](04_posthoc_analysis.ipynb) — Post-hoc evaluation notebook: `conf=0.001, iou=0.7` re-evaluation, `.jpg` vs. `.tif` pixel/score checks, COCO AP by box-size quartiles, per-scene test breakdown, and 3x enlarged false-positive export.
- [`archive/`](archive/) — Earlier developmental notebooks (`Baseline_640_Retrain.ipynb`, `Marine_Debris_YOLOv8_Pipeline.ipynb`, `v2`, `v3`) kept for historical reference.
