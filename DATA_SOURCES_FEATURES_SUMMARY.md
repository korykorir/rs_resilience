# Data Sources and Feature Summary

## 1) Survey Data Used

| Item | Details |
|---|---|
| Survey framework | SHARP (Self-evaluation and Holistic Assessment of climate Resilience of farmers and Pastoralists) |
| Raw survey file | `data/raw/Parcel_Polygons_Malawi_MIFS.csv` |
| Raw size | 473 rows x 224 columns |
| Final cleaned file | `data/Parcel_Polygons_Malawi_cleaned.csv` |
| Final size used for modeling | 351 rows x 20 columns |
| Selected survey columns (17) | `baseline hhid`, `totalParcels`, `LD_sign`, `Erosion_wind`, `Land use`, `crop grown`, `crop variety`, `Cropping System`, `Sol conservation pratice`, `fertlizer used main`, `second fertlizer`, `major organic compound`, `total produce`, `unit dry produce`, `residualRemoved`, `SoilColor`, `Slope` |
| Added columns after cleaning | `WKT`, `y_LandDegradation`, `y_CroppingSystem` |

## 2) Features Used

| Feature set | Details |
|---|---|
| Base remote sensing feature families | Vegetation: `NDVI`, `NDMI`, `NDVI_stdDev`; Soil: `BSI`, `SAM_Sim`; Radar: `VH`, `VV`, `RVI`, `VH_stdDev`; Topography: `RS_Slope`; Derived: `Biomass_Index (RVI x NDVI)` |
| Seasonal design | 4 seasons: `Planting (Oct-Dec)`, `Peak (Jan-Apr)`, `Harvest (May-Jun)`, `PostHarvest (Jul-Sep)` |
| Seasonal RS feature space | 11 base RS features x 4 seasons = 44 seasonal RS features |
| Model-selected features (union) | 36 selected features (from `outputs/artifacts/selected_features.json`) |
| Per-target selected features | 25 for `y_LandDegradation`, 25 for `y_CroppingSystem` (14 overlap; 36 union) |

### 2.1 Union List of 36 Selected Features

| # | Feature |
|---|---|
| 1 | `Peak_NDMI_mean_smooth` |
| 2 | `PostHarvest_wind_speed_10m_ms_mean` |
| 3 | `PostHarvest_NDMI_mean_cum` |
| 4 | `Peak_SAM_Sim_mean_smooth` |
| 5 | `PostHarvest_VV_mean_smooth` |
| 6 | `PostHarvest_temperature_2m_C_mean` |
| 7 | `Peak_RVI_mean_smooth` |
| 8 | `Planting_NDVI_mean_smooth` |
| 9 | `PostHarvest_RVI_mean_smooth` |
| 10 | `Planting_VH_stdDev` |
| 11 | `PostHarvest_SAM_Sim_mean_smooth` |
| 12 | `Harvest_NDVI_stdDev` |
| 13 | `Planting_VV_mean_smooth` |
| 14 | `Peak_VH_mean_smooth` |
| 15 | `Planting_NDVI_stdDev` |
| 16 | `PostHarvest_precipitation_mm_total` |
| 17 | `PostHarvest_VH_stdDev` |
| 18 | `Peak_VV_mean_smooth` |
| 19 | `Harvest_SAM_Sim_mean_smooth` |
| 20 | `Harvest_VH_mean_smooth` |
| 21 | `PostHarvest_NDVI_stdDev` |
| 22 | `Harvest_VV_mean_smooth` |
| 23 | `Planting_BSI_mean` |
| 24 | `PostHarvest_NDMI_mean_smooth` |
| 25 | `Planting_SAM_Sim_mean_smooth` |
| 26 | `Harvest_VH_stdDev` |
| 27 | `Peak_precipitation_mm_total` |
| 28 | `Peak_BSI_mean` |
| 29 | `Peak_SAM_Sim_mean_cum` |
| 30 | `Planting_VH_mean_smooth` |
| 31 | `Harvest_RVI_mean_smooth` |
| 32 | `Planting_precipitation_mm_total` |
| 33 | `PostHarvest_VH_mean_smooth` |
| 34 | `Peak_VH_stdDev` |
| 35 | `Planting_Biomass_Index` |
| 36 | `Planting_RVI_mean_smooth` |

## 3) Climate Variables and Resolutions

| Variable | GEE source | Spatial resolution used | Temporal resolution used | Notes |
|---|---|---|---|---|
| `temperature_2m_C` | `ECMWF/ERA5_LAND/DAILY_AGGR` | 11,132 m (`scale: 11132`; ~0.1 degree) | Daily (`2022-10-01` to `2023-09-30`) | Converted from Kelvin to degC |
| `wind_speed_10m_ms` | `ECMWF/ERA5_LAND/DAILY_AGGR` | 11,132 m (`scale: 11132`; ~0.1 degree) | Daily (`2022-10-01` to `2023-09-30`) | Derived from u/v components |
| `precipitation_mm` | `ECMWF/ERA5_LAND/DAILY_AGGR` | 11,132 m (`scale: 11132`; ~0.1 degree) | Daily (`2022-10-01` to `2023-09-30`) | Converted from m/day to mm/day |

## 4) Sentinel Imagery and SRTM Resolutions

| Data source | GEE dataset ID | Variables used | Spatial resolution used | Temporal resolution used | Date window |
|---|---|---|---|---|---|
| Sentinel-2 (optical) | `COPERNICUS/S2_SR_HARMONIZED` | `NDVI`, `NDMI`, `BSI`, `NDRE`, `SAM` | 10 m (`scale: 10`) | Daily per-date farm extraction over available images | `2022-10-01` to `2023-09-30` |
| Sentinel-1 (SAR, ascending pass) | `COPERNICUS/S1_GRD` | `VH`, `VV`, `RVI` | 10 m (`scale: 10`) | Daily per-date farm extraction over available images | `2022-10-01` to `2023-09-30` |
| SRTM topography | `USGS/SRTMGL1_003` | `Slope` | 30 m (`scale: 30`) | Static (single value per farm) | Static |

## 5) Source Files Used for This Summary

- `notebooks/00_polygon_data_cleaning.ipynb`
- `notebooks/01_feature_engineering.ipynb`
- `notebooks/07_inference.ipynb`
- `outputs/artifacts/selected_features.json`
- `README.md`
