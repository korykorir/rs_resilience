# Pipeline Development Log

## RS Classification: Malawi Smallholder Farm Classification from Remote Sensing

---

## 1. Project Overview

| Item | Detail |
|------|--------|
| **Study area** | 351 smallholder farms, Malawi (2022-2023 growing season) |
| **Data sources** | Sentinel-1 (C-band SAR), Sentinel-2 (optical), SRTM (topography) |
| **Targets** | `y_LandDegradation` (binary: 299 degraded vs 52 not, 5.75:1 imbalance) |
| | `y_CroppingSystem` (binary: 229 monocrop vs 122 intercrop, 1.9:1 imbalance) |
| **Features** | 20 selected from 44 seasonal RS features (11 base x 4 seasons) |
| **Algorithm** | Logistic Regression (both targets) |
| **Random seed** | 42 throughout |

### Seasonal Definitions (Malawi 2022-2023)

Based on observed phenology (NDVI peak around Feb-May, harvest late May-Jun):

| Season | Months | Role |
|--------|--------|------|
| Early | Oct - Dec | Planting / early growth |
| Peak | Jan - Apr | Peak vegetation / maximum greenness |
| Harvest | May - Jun | Senescence / harvest activity |
| PostHarvest | Jul - Sep | Dry season / bare soil |

### Pipeline Structure

```
00_polygon_data_cleaning.ipynb   Raw survey (473 rows) -> clean polygons + binary targets (351 rows)
01_feature_engineering.ipynb     S1/S2/Topo CSVs -> smoothing -> seasonal aggregation -> master dataset
02_data_preparation.ipynb        Drop climate/irrelevant cols, EDA, correlation heatmap
03_baseline_modeling.ipynb       Feature selection (corr filter + RF importance) -> 5-fold CV baselines
04_smote_tuning.ipynb            SMOTE CV -> data-driven model selection -> hyperparameter tuning
05_ensembles_evaluation.ipynb    Ensembles -> final model selection -> CIs, confusion matrices, ROC
```

---

## 2. Bugs Found and Fixed

Three bugs were identified and fixed across the pipeline. Each caused progressively more subtle issues.

### Bug #1: Confidence Interval Data Leakage

**Symptom:** `y_CroppingSystem` reported 95% CI of **[1.000, 1.000]** — mathematically impossible for a model with test balanced accuracy of 0.626.

**Root cause:** `select_final_models()` fits the pipeline on the **full dataset** at the end (for export). The evaluation functions (`compute_confidence_intervals`, `save_confusion_matrices`, `save_roc_curves`) then used that leaked model to predict on a "test" split the model had already trained on.

```
select_final_models():
    pipeline.fit(X, y)                    # Fits on ALL 351 samples
    final_selection[target] = {"model": pipeline, ...}

compute_confidence_intervals():
    model = model_info["model"]           # This saw ALL data
    X_tr, X_te, ... = train_test_split()
    y_pred = model.predict(X_te)          # Predicting data it trained on!
```

Random Forest memorized the training data perfectly, producing balanced accuracy = 1.0 on every bootstrap sample. LogReg was less affected due to regularization but still biased upward.

**Fix:** Added `eval_model = clone(model); eval_model.fit(X_tr, y_tr)` in all three evaluation functions — creating a fresh model fitted only on the training split before predicting on the held-out test set.

**Files changed:** `utils.py` — `compute_confidence_intervals()`, `save_confusion_matrices()`, `save_roc_curves()`

---

### Bug #2: Feature Dimensionality (No-Op Selection)

**Symptom:** 33 features for 351 samples — poor samples-to-features ratio (~10:1), especially problematic for LogReg.

**Root cause:** `N_TOP_FEATURES = 33` in notebook 03 was effectively keeping all features that survived correlation filtering. The importance-based selection step was a no-op.

**Fix:** Changed `N_TOP_FEATURES = 33` to `N_TOP_FEATURES = 20`, improving the ratio to ~17:1.

**Files changed:** `notebooks/03_baseline_modeling.ipynb`

---

### Bug #3: Hardcoded Hyperparameters (The Overfitting Bug)

**Symptom:** After fixing bugs #1 and #2, `y_LandDegradation` showed severe overfitting — CV balanced accuracy of 0.664 but test balanced accuracy of **0.465** (worse than random guessing). A 20-point gap between CV and test performance.

**Root cause:** `select_final_models()` in `utils.py` **ignored the tuned hyperparameters** from `tune_hyperparameters()`. It rebuilt models from scratch with hardcoded generic defaults.

The tuning step (notebook 04) found optimal parameters and saved them to `best_estimators.pkl`:
- LogReg for degradation: `C=0.1, penalty=l1, solver=saga` (test balanced accuracy: **0.639**)

But `select_final_models()` created a fresh LogReg with hardcoded defaults:
```python
# What the code was doing (WRONG):
base = LogisticRegression(C=1, penalty="l2", ...)   # test bal acc: 0.465

# What the tuning found (CORRECT):
# C=0.1, penalty=l1, solver=saga                     # test bal acc: 0.639
```

The tuned `best_estimators` dict was loaded in notebook 05 but only passed to `create_ensemble_models()` — never to `select_final_models()`.

**Fix:** Added a `best_estimators` parameter to `select_final_models()`. The function now looks up the matching tuned estimator by key (`{target}_{model_name}` or `{target}_{model_name}_SMOTE`), clones it, and uses it. Falls back to hardcoded defaults for backwards compatibility.

**Files changed:**
- `utils.py` — `select_final_models()` signature and model construction block
- `notebooks/05_ensembles_evaluation.ipynb` — pass `best_estimators=best_estimators` to the call

---

## 3. Performance Evolution

### y_LandDegradation

| Metric | Run 1 (all bugs) | Run 2 (CI + features fixed) | Run 3 (all fixed) |
|--------|:-:|:-:|:-:|
| CV Balanced Accuracy | 0.561 | 0.664 | **0.698** |
| Test Balanced Accuracy | — | 0.465 | **0.639** |
| Test Macro F1 | — | 0.434 | **0.518** |
| 95% CI | — | [0.314, 0.622] | **[0.486, 0.786]** |
| CV-Test Gap | — | -0.199 (overfitting) | **-0.059 (healthy)** |
| Status | Weak signal | Severe overfitting | Generalizing |

### y_CroppingSystem

| Metric | Run 1 (all bugs) | Run 2 (CI + features fixed) | Run 3 (all fixed) |
|--------|:-:|:-:|:-:|
| Model | RF (no SMOTE) | LogReg + SMOTE | **LogReg + SMOTE** |
| CV Balanced Accuracy | 0.601 | 0.572 | **0.599** |
| Test Balanced Accuracy | 0.626 | 0.624 | **0.704** |
| Test Macro F1 | — | 0.609 | **0.672** |
| 95% CI | [1.000, 1.000] | [0.507, 0.740] | **[0.596, 0.804]** |
| Status | CI bug (leaked) | Stable | Stable + improved |

---

## 4. Final Model Configuration

### y_LandDegradation

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| SMOTE | No (data-driven decision: baseline LogReg outperformed SMOTE variants) |
| Regularization | L1 (Lasso) |
| C | 0.1 |
| Solver | saga |
| class_weight | balanced |
| Scaler | StandardScaler |
| N features | 20 |

### y_CroppingSystem

| Parameter | Value |
|-----------|-------|
| Algorithm | Logistic Regression |
| SMOTE | Yes (data-driven: marginally better than baseline) |
| Regularization | L2 (Ridge) |
| C | 0.01 |
| Solver | liblinear |
| class_weight | Not set (SMOTE handles imbalance) |
| Scaler | StandardScaler |
| N features | 20 |

---

## 5. Key Design Decisions

1. **Data-driven SMOTE selection:** Baseline and SMOTE results are pooled and ranked. SMOTE is only applied when it actually improves balanced accuracy — not forced. For degradation, the 5.75:1 imbalance is handled by `class_weight="balanced"` alone; for cropping system, SMOTE + L2 slightly outperformed the baseline.

2. **Upper-envelope smoothing:** Optical indices use a rolling 90th percentile (30-day window) followed by Savitzky-Golay smoothing (window=45, polyorder=2). This reduces cloud contamination while preserving phenological peaks. Radar features use interpolation + SavGol (window=31).

3. **Feature selection:** Two-stage approach — first remove features with pairwise correlation > 0.85, then rank by Random Forest importance and keep the top 20. This reduces multicollinearity and improves LogReg stability.

4. **Clone+refit for honest evaluation:** All evaluation functions (CIs, confusion matrices, ROC curves) use `sklearn.base.clone()` to create a fresh model instance, then fit on train-only data before predicting on the test set. The full-data model is kept separately for export/deployment.

5. **Tuned estimator passthrough:** `select_final_models()` accepts the tuned pipelines from `tune_hyperparameters()` and reuses them via `clone()`, ensuring the carefully optimized hyperparameters are not discarded.

---

## 6. Artifacts Produced

```
outputs/
  artifacts/
    baseline_cv.csv              5-fold CV results for 5 baseline models x 2 targets
    smote_summary.csv            SMOTE CV results
    smote_vs_baseline.csv        Side-by-side comparison
    model_picks.json             Data-driven best model + SMOTE decision per target
    selected_features.json       20 selected features + task mapping
    tuning_results.json          Best hyperparameters from RandomizedSearchCV
    confidence_intervals.csv     Bootstrap 95% CIs for balanced accuracy
    *_confusion_matrix.{csv,png} Confusion matrices per target
    *_roc_curve.png              ROC curves per target
  saved_models/
    best_estimators.pkl          Tuned pipelines from hyperparameter search
    *_final_model.pkl            Final fitted models (on full data, for deployment)
    model_metadata.json          Final metrics summary
  feature_importance/
    *_importance.{csv,png}       Per-target feature importance (coefficient magnitude)
    feature_usage_matrix.csv     Cross-target feature importance comparison
```

---

## 7. Summary

The pipeline went from producing unreliable metrics (leaked CIs, overfitting models) to two stable, generalizing Logistic Regression models. Three bugs were fixed:

1. **Data leakage in evaluation** — model trained on full data was used to "evaluate" on test splits it already saw
2. **No-op feature selection** — keeping all 33 features instead of the intended top-N
3. **Hardcoded hyperparameters** — tuned parameters were computed but never used in the final model

The final models achieve:
- **y_LandDegradation:** 0.639 test balanced accuracy (95% CI: 0.486-0.786) — detecting land degradation from spectral/radar signatures
- **y_CroppingSystem:** 0.704 test balanced accuracy (95% CI: 0.596-0.804) — distinguishing monocrop from intercrop patterns

Both models use Logistic Regression, which provides full interpretability through coefficient inspection — a natural next step for understanding which remote sensing features drive the classifications.
