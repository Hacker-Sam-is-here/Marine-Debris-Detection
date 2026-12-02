# How Much Does a Random Split Overstate Marine Debris Detection? Grouped Versus Random Cross-Validation on PlanetScope Imagery

**Authors:** Sameer Pasi, Priyanshu Attri, Kavish Sethi (IIIT-Delhi, supervised by Prof. D.K. Sharma)

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-blue)](paper/Marine_Debris_Final_Clean.pdf)

---

## Overview

When large satellite strips are cut into image chips before splitting into training and test sets, random tile assignment places adjacent tiles from the same satellite pass into both training and test partitions. Those tiles share sun glint, atmospheric haze, water state, and sensor response, allowing an object detector to exploit pass-specific background cues that disappear on unseen acquisitions.

This repository provides the modular Python pipeline, deterministic split generators, evaluation scripts, notebooks, false-positive review artifacts, and manuscript accompanying our study on the public **NASA PlanetScope Marine Debris** dataset using **YOLOv8m**.

### Key Findings

1. **Five-fold cross-validation (`conf=0.001`, `iou=0.70`, `640×640`):** Grouping tiles by acquisition date and satellite ID (27 pass groups) significantly reduces measured performance compared to random tile assignment:
   - **F1-score:** drops from `0.486 ± 0.022` to `0.426 ± 0.034` (paired *t*-test `p = 0.014`).
   - **mAP@0.5:0.95:** drops from `0.194 ± 0.024` to `0.145 ± 0.014` (`p = 0.006`, a 25.1% relative reduction).
   - **mAP@0.5:** drops from `0.442 ± 0.050` to `0.354 ± 0.045` (`p = 0.020`).
   - **Precision / Recall:** drop from `0.487 ± 0.036` / `0.485 ± 0.014` to `0.430 ± 0.018` / `0.424 ± 0.052` (`p = 0.020` / `0.058`).
2. **Single 80/10/10 split:** Shows a smaller F1 gap (`0.465 ± 0.019` random vs. `0.451 ± 0.018` scene-grouped across 3 seeds), because only 3 scenes (`0e16`, `100c`, `0f2b`) appear in the scene-split test set (`F1 = 0.46, 0.31, 0.50`). Repeated grouped CV is therefore far more informative than a single held-out split.
3. **Box-size & heuristic filtering:** Apparent box-size trends depend strongly on test-set composition across splits. Dropping small-only tiles (`< 43 px`) and coarse coastal proxy tiles (`global-land-mask`, ~1 km) did not improve detection (`F1 = 0.404` filtered vs. `0.451 ± 0.018` unfiltered on the full 74-tile test set).

---

## Results Summary (Paper Tables II & III)

### Five-Fold Cross-Validation (`YOLOv8m`, `640×640`, 100 epochs)

| Metric | Random Tiles | Grouped Passes (Date + Satellite) | Paired *p*-value |
| :--- | :---: | :---: | :---: |
| Precision | `0.487 ± 0.036` | `0.430 ± 0.018` | `0.020` |
| Recall | `0.485 ± 0.014` | `0.424 ± 0.052` | `0.058` |
| F1-score | `0.486 ± 0.022` | `0.426 ± 0.034` | `0.014` |
| mAP@0.5 | `0.442 ± 0.050` | `0.354 ± 0.045` | `0.020` |
| mAP@0.5:0.95 | `0.194 ± 0.024` | `0.145 ± 0.014` | `0.006` |

### Single 80/10/10 Split (`591 / 74 / 74` tiles)

| Split | Input Size | Precision | Recall | F1 | mAP@0.5 | mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Random (3 seeds) | `640` | `0.453 ± 0.054` | `0.483 ± 0.020` | `0.465 ± 0.019` | `0.403 ± 0.026` | `0.156 ± 0.012` |
| Scene (3 seeds) | `640` | `0.461 ± 0.021` | `0.441 ± 0.015` | `0.451 ± 0.018` | `0.373 ± 0.022` | `0.158 ± 0.004` |
| Random (1 seed) | `320` | `0.451` | `0.437` | `0.444` | `0.401` | `0.142` |

---

## Repository Structure

```text
├── configs/                                # Experiment & evaluation YAML configs
│   ├── single_split.yaml
│   ├── cv_and_filtered.yaml
│   └── eval_default.yaml
├── src/marine_debris/                      # Modular Python package
│   ├── config.py                           # Configuration dataclasses & YAML loader
│   ├── data/
│   │   ├── download.py                     # Radiant MLHub Azure Blob downloader
│   │   ├── labels.py                       # Filename parsing & .npy -> YOLO conversion
│   │   ├── splits.py                       # Deterministic 80/10/10 & 5-fold CV splitters
│   │   └── filters.py                      # Small-debris & coarse coastal mask filtering
│   ├── training/
│   │   └── runner.py                       # Single & multi-GPU YOLOv8m training runner
│   ├── evaluation/
│   │   ├── metrics.py                      # IoU matching, max-F1 sweep, COCO size AP
│   │   ├── stats.py                        # Paired t-test, Welch t-test, bootstrap CI
│   │   └── false_positives.py              # Annotated FP crop exporter & CSV summary
│   └── visualization/
│       └── plots.py                        # Publication figures (Figs. 1-5)
├── scripts/                                # Reproducible CLI entrypoints
│   ├── prepare_data.py
│   ├── train_single_split.py
│   ├── train_cv_and_filtered.py
│   ├── evaluate_analysis.py
│   └── generate_figures.py
├── tests/                                  # Unit tests for parsing, splits, & metrics
├── notebooks/                              # Canonical Colab/Kaggle & analysis notebooks
│   └── archive/                            # Earlier iterative pipeline notebooks
├── paper/
│   └── Marine_Debris_Final_Clean.pdf       # Final manuscript
├── docs/
│   ├── proposal/                           # Project proposal PDF
│   └── weekly_reports/                     # Weekly progress reports (Weeks 2-6)
└── data/analysis/
    ├── false_positives_DRAFT_labels.csv    # Unverified provisional FP categorization (72 FPs)
    └── false_positive_review_sheets/       # 6 visual review contact sheets (sheet_0..5.jpg)
```

---

## Dataset Details

- **Source:** Public NASA PlanetScope Marine Debris Dataset (`nasa-marine-debris` on Radiant MLHub / [Source Cooperative](https://source.coop/nasa/marine-debris)).
- **Size:** `739` unique `256×256` RGB tiles (`1,625` bounding boxes, every tile has at least one annotated debris box; no debris-free background tiles are available).
- **File Formats:** Each tile exists as both `.jpg` and uncompressed `.tif`. Pixel-level checks across 12 pairs showed a mean absolute difference of `0.04` (range `0.01–0.07` on a `0–255` scale) and checkpoint score shifts `<= 0.011` F1, so `.jpg` tiles are selected by default.
- **Filename Parsing:** Filenames follow `YYYYMMDD_HHMMSS_[1_]satelliteID_tx-ty-tz`. Ten tiles contain an extra `1` token immediately before the satellite ID; [`parse_tile_stem`](src/marine_debris/data/labels.py) reads `parts[-2]` for the satellite ID (`26` satellites, `22` dates, `27` date+satellite pass groups) and `parts[:3]` for the scene (`43` scenes).

---

## Installation & Quickstart

```bash
pip install -r requirements.txt
pip install -e .
```

### 1. Download Dataset & Build Deterministic Splits

```bash
python scripts/prepare_data.py --config configs/single_split.yaml --build-cv
```

This downloads raw tiles from Azure Blob Storage into `data/raw/`, converts `.npy` annotations to YOLO `.txt`, generates `work/ds_random/`, `work/ds_scene/`, and 5-fold CV datasets, and saves `outputs/prepared/split_manifest.csv` and `split_statistics.csv`.

### 2. Train & Evaluate (Single 80/10/10 Split)

```bash
# Quick smoke test (3 epochs, seed 0)
python scripts/train_single_split.py --quick-test

# Full run (100 epochs, seeds 0, 1, 2 + 320px baseline)
python scripts/train_single_split.py --num-gpus 2
```

### 3. Train & Evaluate (5-Fold Grouped vs. Random CV + Filtered Run)

```bash
# Quick smoke test (3 epochs, fold 0)
python scripts/train_cv_and_filtered.py --quick-test

# Full run (100 epochs, 5 folds x 2 arms + filtered scene run)
python scripts/train_cv_and_filtered.py --num-gpus 2
```

### 4. Post-Hoc Analysis & Figures

```bash
python scripts/evaluate_analysis.py --fp-draft-csv data/analysis/false_positives_DRAFT_labels.csv
python scripts/generate_figures.py --out-dir outputs/figures
```

### 5. Run Unit Tests

```bash
python -m unittest discover -s tests -v
```

---

## Limitations & Caveats

- Each 5-fold CV fold uses a single training seed (`seed = 0`), and grouped CV validation sets contain only 1–2 full passes.
- Precision, recall, and F1 are evaluated at the confidence threshold maximizing F1 on the evaluated split (Ultralytics `val()` convention); production deployments should calibrate thresholds on validation data.
- Every tile in the dataset contains at least one debris label, so false-alarm rates on pure open-ocean background imagery cannot be measured from this dataset alone.
- The coastal filter uses a coarse ~1 km `global-land-mask` proxy, and the provisional false-positive labels in [`false_positives_DRAFT_labels.csv`](data/analysis/false_positives_DRAFT_labels.csv) were generated as exploratory draft annotations and were not independently verified.

---

## Citation

```bibtex
@misc{pasi2026marinedebris,
  title={How Much Does a Random Split Overstate Marine Debris Detection? Grouped Versus Random Cross-Validation on PlanetScope Imagery},
  author={Sameer and Attri, Priyanshu and Sethi, Kavish},
  year={2026},
  note={IIIT-Delhi Independent Project}
}
```
