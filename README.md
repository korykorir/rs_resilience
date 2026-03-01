# RS Classification: Inferring Cropping Patterns & Land Degradation from Remote Sensing

A minimalistic, reproducible ML pipeline for classifying Malawi smallholder farms using **remote sensing features only** (no climate variables). Built as a series of Jupyter notebooks with a lean utility module.

---

## Research Context

As a geospatial data scientist, we want to:
1. **Infer cropping patterns** (monocrop vs. intercrop) from spectral signatures — monocrops show more uniform pixel signatures while intercrops produce mixed spectral responses
2. **Detect land degradation** using indicators like slope, bare soil index, and vegetation decline patterns

The study area covers 351 smallholder farms in Malawi, observed during the **2022–2023 growing season** using Sentinel-1 (radar), Sentinel-2 (optical), and SRTM (topography).

---

## Target Variables

| Target | Type | Description | Imbalance |
|--------|------|-------------|-----------|
| `y_LandDegradation` | Binary | Signs of land degradation (0 = no, 1 = yes) | 5.8:1 |
| `y_CroppingSystem` | Binary | Monocropping (0) vs. intercropping/mixed (1) | 1.9:1 |

## Feature Groups (Remote Sensing Only)

| Group | Features | Source | Seasonal Role |
|-------|----------|--------|---------------|
| Vegetation | NDVI, NDMI, NDVI_stdDev | Sentinel-2 | Canopy greenness, moisture, variability |
| Soil | BSI, SAM_Sim | Sentinel-2 | Bare soil exposure, spectral similarity |
| Radar | VH, VV, RVI, VH_stdDev | Sentinel-1 | Structure, biomass, backscatter variability |
| Topography | RS_Slope | SRTM | Terrain gradient |
| Biomass | Biomass_Index (RVI × NDVI) | Derived | Radar-optical fusion |

**Total:** 11 base features × 4 seasons = **44 seasonal features**

## Malawi Agricultural Calendar (2022–2023)

| Season | Months | Phase | RS Signature |
|--------|--------|-------|--------------|
| **Early** | Oct–Dec | Planting, early vegetative | Low NDVI, soil exposed |
| **Peak** | Jan–Apr | Peak greenness, flowering | Max NDVI, species-specific signals |
| **Harvest** | May–Jun | Senescence, harvest | Declining NDVI, mixed signals |
| **PostHarvest** | Jul–Sep | Dry season, fallow | Bare soil dominates |

---

## Project Structure

```
rs_classification/
├── data/
│   ├── raw/                               # Raw GEE exports (S2, S1, Topo, Polygons)
│   ├── ML_Ready_Farm_Data.csv             # Daily time-series (from feature engineering)
│   ├── Parcel_Polygons_Malawi_*.csv       # Cleaned polygon/survey data
│   ├── master_dataset.csv                 # Seasonal features + targets (from NB 01)
│   └── rs_features_only.csv              # RS-only subset (from NB 02)
├── outputs/
│   ├── artifacts/                         # CSVs, JSONs, confusion matrices, ROC curves
│   ├── feature_importance/                # Importance plots and CSVs
│   └── saved_models/                      # Pickled final model pipelines
├── notebooks/
│   ├── 00_polygon_data_cleaning.ipynb     # Survey data → clean polygons + targets
│   ├── 01_feature_engineering.ipynb       # Raw CSVs → smoothing → seasonal → master_dataset
│   ├── 02_data_preparation.ipynb          # Drop climate, EDA, save RS-only
│   ├── 03_baseline_modeling.ipynb         # Feature selection + baseline CV
│   ├── 04_smote_tuning.ipynb             # SMOTE eval + data-driven model selection + tuning
│   └── 05_ensembles_evaluation.ipynb      # Ensembles + final eval + CIs + ROC
├── utils.py                               # Reusable ML helper functions (~700 lines)
├── requirements.txt                       # Python dependencies
└── README.md
```

---

## Pipeline

```
Raw GEE Exports (S2, S1, Topo)
  → [00] Clean polygons, create binary targets
  → [01] Load & merge → smooth (upper-envelope + SavGol) → engineer features → seasonal aggregation
  → [02] Drop climate features → EDA → rs_features_only.csv
  → [03] Correlation filter + RF importance → baseline CV (Dummy, RF, GB, SVM, LogReg)
  → [04] SMOTE CV → data-driven best model selection → hyperparameter tuning
  → [05] Voting + Stacking ensembles → final selection → feature importance → CIs → ROC
```

### Notebook 00: Polygon Data Cleaning
- Load raw SHARP survey (473 rows × 224 cols)
- Select 17 relevant columns, remove `.a` skip codes
- Aggregate multi-parcel households (mode), attach WKT geometries
- Create binary targets: `y_LandDegradation`, `y_CroppingSystem`

### Notebook 01: Feature Engineering
- **Load & Merge:** 3 GEE exports → unified daily grid per farm
- **Smoothing:** Upper-envelope (Q90, window=30) + SavGol for optical; interpolate + SavGol for radar
- **Engineering:** Rate, acceleration, cumulative, lags (7d, 14d), Biomass_Index (RVI × NDVI)
- **Seasonal Aggregation:** Assign months to 4 seasons, compute mean per farm per season
- **Merge Targets:** Join with polygon data → `master_dataset.csv`

### Notebook 02: Data Preparation
- Drop 16 climate columns, `y_ResidualRemoved`, raw `Slope`
- EDA: class distributions, missing values, correlation heatmap, seasonal boxplots

### Notebook 03: Baseline Modeling
- Feature selection: correlation filtering (r > 0.85) + RF importance
- Baseline comparison: Dummy, RF, GB, SVM, LogReg (holdout + 5-fold CV)
- All baselines use `class_weight="balanced"` (except Dummy)

### Notebook 04: SMOTE & Tuning
- SMOTE 5-fold CV with per-fold tracking (no `class_weight` to avoid double-compensating)
- **Data-driven model selection:** Pool ALL baseline + SMOTE results, pick actual best per target
- RandomizedSearchCV (15 iterations) for selected models

### Notebook 05: Ensembles & Evaluation
- Voting + Stacking ensembles from tuned models
- Final model selection based on data-driven recommendations
- Permutation feature importance (top 15)
- Bootstrap confidence intervals (1000 iterations, 95% CI)
- Confusion matrices + ROC curves

---

## Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| RS-only (no climate) | Focus on spectral signatures for cropping patterns and degradation |
| Updated seasons (Peak = Jan–Apr) | Based on observed NDVI phenology, peak greenness Feb–May |
| Data-driven SMOTE | SMOTE only used when it genuinely improves metrics |
| `class_weight="balanced"` for baselines | Handles imbalance natively; SMOTE models don't use it (avoid double-compensating) |
| Notebook-based pipeline | Transparent, reproducible, easy to audit |

---

## Quickstart

```bash
pip install -r requirements.txt
cd notebooks
jupyter lab
# Execute: 00 → 01 → 02 → 03 → 04 → 05
```

---

## Reproducibility

- Random seed: `42` (fixed throughout)
- Run notebooks 00–05 in sequence
- All intermediate artifacts saved to `outputs/` for cross-notebook reproducibility
- Feature engineering parameters documented in Notebook 01
