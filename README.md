# Mixture-level leakage and conformal interval validity for concrete strength prediction

This repository holds the code and results for a reproducible study of how *mixture-level data leakage* affects machine-learning predictions of concrete compressive strength. It covers both:

1. **Point accuracy:** random vs mixture-grouped cross-validation, six models from a physics-motivated Abrams-law baseline to gradient-boosted trees.
2. **Uncertainty:** coverage of conformal prediction intervals (split, normalised, CQR) on *unseen* mixtures when the calibration split is mixture-disjoint vs record-level random.

It also includes a near-duplicate sensitivity analysis that groups similar mixtures into families. The analysis runs on two public datasets: one from a laboratory (UCI) and one from industrial production records (Guangxi).

## Repository structure

```
.
├── src/
│   └── pipeline.py          # complete analysis: data → experiments → tables → figures
├── scripts/
│   └── download_data.py     # fetches both datasets and verifies SHA-256 checksums
├── data/
│   ├── README.md            # dataset sources, licences, checksums
│   └── raw/                 # created by download_data.py (not tracked)
├── results/
│   ├── uci/                 # outputs for the UCI laboratory dataset
│   └── guangxi/             # outputs for the Guangxi production dataset
├── requirements.txt
├── LICENSE
└── README.md
```

## Reproducing the results

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py
python src/pipeline.py uci guangxi      # or a single dataset: python src/pipeline.py uci
```

The master seed is fixed (`SEED = 2026`). The full run takes about 2 h per dataset on an 8-thread desktop CPU. Small numerical differences can appear with other library versions or hardware.

## Experiments

| Experiment | Protocol | Main outputs (per dataset folder) |
|---|---|---|
| 1. Random vs grouped CV | 10-fold × 5 repeats; `KFold` vs `GroupKFold` on mixture ID; Abrams-OLS, Ridge, MLP, RF, HGB, XGB | `cv_folds.csv`, `table_cv.csv`, `table_gap.csv`, `table_rank.csv`, `fig1_cv_rmse.png` |
| Feature ablation | raw inputs vs raw + 5 mix-design ratios (grouped CV) | `table_ablation_features.csv` |
| 2. Calibration split | 30 repeats; mixture-disjoint 20% test set; grouped vs random calibration; Split-ABS, Split-NORM, CQR, uncalibrated QR; α = 0.10 | `conformal_reps.csv`, `table_conformal.csv`, `table_paired_calibration.csv`, `table_conformal_age.csv`, `fig2_coverage.png` |
| Nominal-level sensitivity | α ∈ {0.05, 0.10, 0.20}, grouped calibration, 10 repeats | `table_alpha_sensitivity.csv` |
| 3. Near-duplicate families | single-linkage families at tolerance τ ∈ {0, 0.02, 0.05} of each component's range | `table_neardup_cv.csv`, `table_neardup_conformal.csv` |
| Run metadata | dataset audit, best-model paired test, runtime | `summary.json` |

## Key results

Figures come from `results/*/table_*.csv`; RMSE is in MPa.

| | UCI (lab) | Guangxi (production) |
|---|---|---|
| Records / distinct mixtures | 1030 / 428 | 1670 / 717 |
| XGB RMSE, random → grouped CV | 3.66 → 5.15 | 3.30 → 5.07 |
| 90% interval coverage on unseen mixes, grouped calibration | 0.905–0.909 | 0.902–0.919 |
| Same, random calibration | 0.823–0.852 | 0.803–0.860 |

## Data

See [data/README.md](data/README.md). Both datasets are CC BY 4.0; please cite their creators.

## Citation

If you use this code, please cite this repository. Citation details will be added on publication.

## License

Code: see [LICENSE](LICENSE). Datasets keep their original licences.
