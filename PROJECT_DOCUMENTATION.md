# CropAdvisor — Technical Documentation

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Datasets](#2-datasets)
3. [Data Pipeline](#3-data-pipeline)
4. [Feature Engineering](#4-feature-engineering)
5. [Machine Learning Model](#5-machine-learning-model)
6. [Crop Compatibility Engine](#6-crop-compatibility-engine)
7. [SHAP Explainability](#7-shap-explainability)
8. [Live Weather & Soil Integration](#8-live-weather--soil-integration)
9. [Application Architecture](#9-application-architecture)
10. [File Structure](#10-file-structure)

---

## 1. Project Overview

CropAdvisor is an AI-powered crop recommendation system for Indian agriculture. Given a farmer's geographic location (state, district), growing season, and real-time climate conditions, the system predicts the most suitable crops to cultivate using a trained XGBoost multi-class classifier. It additionally supports multi-cultivation (intercropping) recommendations by combining model confidence scores with a historically derived crop compatibility matrix.

**Key capabilities:**
- Multi-class crop classification across 15 major Indian crops
- Real-time weather and soil data integration via Open-Meteo API
- SHAP-based explainability for the top recommendation
- Intercropping compatibility scoring derived from co-occurrence analysis
- District-level geographic filtering with state-scoped dropdowns

---

## 2. Datasets

### 2.1 Primary Dataset — `prepared_dataset_2.csv`

The base dataset was assembled from three separate government agricultural sources and covers the period **2010–2015**.

| Attribute | Value |
|---|---|
| Rows | 65,619 |
| Columns | 13 |
| Time period | 2010–2015 (6 years) |
| States | 31 |
| Districts | 627 |
| Unique crops | 80 |
| Seasons | Autumn, Kharif, Rabi, Summer, Whole Year, Winter |

**Columns:**

| Column | Type | Description |
|---|---|---|
| `State_Name` | string | Indian state name |
| `District_Name` | string | District name (ALL CAPS) |
| `Year` | int | Calendar year (2010–2015) |
| `Season` | string | Agricultural season |
| `Crop` | string | Crop name |
| `Area` | float | Cultivated area in hectares |
| `Production` | float | Total output in tonnes |
| `Rainfall_mm` | float | Annual district-level rainfall (mm) |
| `Temperature_C` | float | Average district-level temperature (°C) |
| `Yield` | float | Production / Area (tonnes/hectare) |
| `Season_enc` | int | Label-encoded season (pre-computed) |
| `State_enc` | int | Label-encoded state (pre-computed) |
| `Crop_enc` | int | Label-encoded crop (pre-computed) |

**Note:** `Rainfall_mm` and `Temperature_C` in this dataset are static district-level averages, not year-specific measurements. The same district shows identical weather values across all 6 years.

---

### 2.2 Extended Dataset — `India Agriculture Crop Production.csv`

A larger dataset sourced from the Ministry of Agriculture's CPSIS portal, covering **1997–98 to 2020–21**.

| Attribute | Value |
|---|---|
| Rows | 345,407 |
| Columns | 10 |
| Time period | 1997–2020 (24 years, financial year format) |
| States | 36 (includes Delhi, Manipur, Mizoram, Laddakh, Daman & Diu) |
| Unique crops | 56 |

**Columns:**

| Column | Description |
|---|---|
| `State` | State name |
| `District` | District name (ALL CAPS, matches primary dataset) |
| `Crop` | Crop name |
| `Year` | Financial year string e.g. `"2015-16"` |
| `Season` | Agricultural season (identical vocabulary to primary dataset) |
| `Area` | Cultivated area (hectares) |
| `Area Units` | Unit label (always "Hectare") |
| `Production` | Total output (tonnes) |
| `Production Units` | Unit label (always "Tonnes") |
| `Yield` | Production / Area |

**Key difference from primary dataset:** No `Rainfall_mm` or `Temperature_C` columns. Weather data was backfilled using district-level averages from the primary dataset during the merge step.

---

### 2.3 Advance Estimates — `DES-District-Data-For-2024-25.csv`

Single-year advance estimates from the Directorate of Economics & Statistics for **2024–25**.

| Attribute | Value |
|---|---|
| Rows | 23,282 |
| Columns | 7 |
| Time period | 2024–25 only |
| States | 29 |
| Districts | 669 |
| Crops | 19 (aggregate categories only) |

**Limitation:** Crops are aggregate categories (e.g., "Cereals", "Total Food Grains") rather than individual crop names. This dataset was not used for model training due to insufficient crop granularity, but is available for future integration.

---

### 2.4 Combined Dataset — `combined_dataset.csv` (generated)

The merged output of datasets 2.1 and 2.2, produced by `merge_and_retrain.py`.

| Attribute | Value |
|---|---|
| Rows | 309,431 |
| Columns | 10 |
| Time period | 1997–2020 (24 years) |
| States | 31 |
| Districts | 710 |
| Unique crops | 84 |

---

### 2.5 Supporting Files

| File | Description |
|---|---|
| `district_coords.json` | Maps `"DISTRICT\|State"` keys to `{lat, lon}` coordinates for 642 districts. Generated via Nominatim (OpenStreetMap geocoding API). |
| `state_districts.json` | Maps each state name to its list of district names. Used for UI filtering. |
| `crop_compatibility.json` | Pairwise crop compatibility scores (0–1) derived from co-occurrence analysis. 107 unique crop pairs. |
| `weather_cache.json` | Cache of Open-Meteo historical API responses keyed by `lat_lon_year`. Prevents redundant API calls. |

---

## 3. Data Pipeline

### 3.1 Merge Process (`merge_and_retrain.py`)

**Step 1 — Year normalization**

The extended dataset uses financial year strings. These are converted to integer calendar years:
```
"2015-16" → 2015
"2020-21" → 2020
```

**Step 2 — Overlap removal**

Years already present in the primary dataset (2010–2015) are excluded from the extended dataset to prevent duplication:
```python
df_new_extra = df_new[~df_new["Year"].isin(old_years)]
# Adds: 1997–2009 and 2016–2020
```

**Step 3 — State filtering**

Only the 31 states present in the primary dataset are retained for model consistency. The 5 additional states in the extended dataset (Delhi, Manipur, Mizoram, Laddakh, Daman & Diu) are excluded.

**Step 4 — Weather backfill**

Since the extended dataset has no weather columns, `Rainfall_mm` and `Temperature_C` are backfilled using district-level averages computed from the primary dataset:
```python
district_weather = df_old.groupby("District_Name")[["Rainfall_mm","Temperature_C"]].mean()
```
Districts not present in the primary dataset fall back to the global mean (rain=1147mm, temp=25.26°C).

**Step 5 — Concatenation**

Both datasets are concatenated and rows with null values in critical columns are dropped.

---

### 3.2 Root Cause Fix — Dominant Crop Grouping

The raw dataset contains multiple crops per `(State, District, Year, Season)` group. For example, Nashik in Kharif 2015 may have rows for Rice, Maize, and Cotton simultaneously. Training a classifier on this data creates contradictory labels — the same input vector maps to multiple target classes — which caps accuracy at approximately 58%.

**Fix:** For each `(State, District, Year, Season)` group, retain only the crop with the highest cultivated `Area`. This represents the dominant crop for that location-season combination.

```python
df_sorted = df_combined.sort_values("Area", ascending=False)
df_grouped = df_sorted.groupby(
    ["State_Name", "District_Name", "Year", "Season"],
    as_index=False
).first()
```

**Result:**
- Raw rows: 309,431
- After groupby: 45,228 (one unambiguous label per group)
- Accuracy improvement: 58% → 92.44%

---

### 3.3 Top-N Crop Filtering

After grouping, 84 unique crops remain. Many have fewer than 50 samples, which is insufficient for reliable classification. The top 15 crops by frequency are retained:

| Crop | Training samples |
|---|---|
| Rice | ~11,352 |
| Wheat | ~4,584 |
| Sugarcane | ~3,004 |
| Maize | ~2,464 |
| Potato | ~1,420 |
| Rapeseed & Mustard | ~1,400 |
| Groundnut | ~912 |
| Moong (Green Gram) | ~952 |
| Bajra | ~744 |
| Coconut | ~712 |
| Gram | ~824 |
| Jowar | ~688 |
| Cotton (lint) | ~636 |
| Jute | ~640 |
| Urad | ~636 |

Final training set: **37,113 rows** across 15 crop classes.

---

## 4. Feature Engineering

### 4.1 Label Encoding

All categorical features are ordinally encoded using scikit-learn's `LabelEncoder`. Four encoders are fitted and saved in the model bundle:

| Encoder | Classes | Example |
|---|---|---|
| `le_season` | 6 | "Kharif" → 1 |
| `le_state` | 31 | "Maharashtra" → 18 |
| `le_district` | 708 | "NASHIK" → 412 |
| `le_crop` | 15 | "Rice" → 9 |

**Limitation:** Label encoding imposes an ordinal relationship between categories that does not exist (e.g., state 18 is not "greater than" state 17). A production-grade system would use learned embeddings instead.

### 4.2 Feature Vector

Each training sample is represented as a 6-dimensional feature vector:

```
[Rainfall_mm, Temperature_C, Season_enc, State_enc, District_enc, Year]
```

| Feature | Range | Significance |
|---|---|---|
| `Rainfall_mm` | 100–3500 mm | Water availability for crop growth |
| `Temperature_C` | -5.6–28.4°C | Thermal suitability |
| `Season_enc` | 0–5 | Determines planting/harvest cycle |
| `State_enc` | 0–30 | Regional agricultural patterns |
| `District_enc` | 0–707 | Local micro-climate and soil proxy |
| `Year` | 1997–2020 | Temporal trend capture |

`District_enc` consistently emerges as the highest-importance feature in SHAP analysis, acting as an implicit proxy for soil type, micro-climate, irrigation infrastructure, and local farming tradition.

### 4.3 Train/Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Train: 29,690 samples | Test: 7,423 samples
```

`stratify=y` ensures proportional class representation in both splits, critical given the class imbalance (Rice has ~7x more samples than Urad).

---

## 5. Machine Learning Model

### 5.1 Algorithm — XGBoost Classifier

XGBoost (Extreme Gradient Boosting) is an ensemble method that builds an additive model of decision trees sequentially, where each tree corrects the residual errors of the previous ensemble. For multi-class classification, it uses a softmax objective (`mlogloss`) and outputs a probability distribution over all 15 crop classes.

### 5.2 Hyperparameters

```python
XGBClassifier(
    n_estimators     = 400,    # number of boosting rounds
    max_depth        = 10,     # maximum tree depth
    learning_rate    = 0.08,   # shrinkage factor per round
    subsample        = 0.85,   # row subsampling ratio per tree
    colsample_bytree = 0.85,   # feature subsampling ratio per tree
    min_child_weight = 2,      # minimum sum of instance weight in a leaf
    gamma            = 0,      # minimum loss reduction for split
    random_state     = 42,
    n_jobs           = -1,     # use all CPU cores
    eval_metric      = "mlogloss",
    verbosity        = 0
)
```

`subsample` and `colsample_bytree` at 0.85 introduce stochasticity that reduces overfitting. `min_child_weight=2` prevents splits on very small leaf nodes.

### 5.3 Performance

| Metric | Value |
|---|---|
| Test accuracy | **92.44%** |
| Macro avg F1 | 0.88 |
| Weighted avg F1 | 0.92 |

**Per-class performance (test set):**

| Crop | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Rice | 0.96 | 0.97 | 0.97 | 2,677 |
| Wheat | 0.95 | 0.97 | 0.96 | 1,188 |
| Sugarcane | 0.95 | 0.94 | 0.95 | 664 |
| Jute | 0.96 | 0.97 | 0.97 | 160 |
| Rapeseed & Mustard | 0.90 | 0.92 | 0.91 | 350 |
| Potato | 0.93 | 0.92 | 0.92 | 355 |
| Coconut | 0.93 | 0.94 | 0.94 | 178 |
| Maize | 0.88 | 0.86 | 0.87 | 573 |
| Bajra | 0.93 | 0.84 | 0.88 | 186 |
| Cotton (lint) | 0.91 | 0.84 | 0.87 | 170 |
| Gram | 0.81 | 0.72 | 0.76 | 176 |
| Groundnut | 0.84 | 0.81 | 0.83 | 228 |
| Jowar | 0.82 | 0.83 | 0.82 | 172 |
| Moong (Green Gram) | 0.76 | 0.74 | 0.75 | 187 |
| Urad | 0.76 | 0.74 | 0.75 | 159 |

### 5.4 Model Bundle

The trained model is serialized using `joblib.dump` into a single `.pkl` file containing:

```python
bundle = {
    "model":       XGBClassifier,     # trained model
    "le_season":   LabelEncoder,      # season encoder
    "le_state":    LabelEncoder,      # state encoder
    "le_district": LabelEncoder,      # district encoder
    "le_crop":     LabelEncoder,      # crop decoder
    "top_crops":   list[str],         # 15 crop names
    "features":    list[str],         # feature column order
    "accuracy":    float,             # test accuracy
    "model_type":  str,               # "XGBClassifier"
    "top_n":       int,               # 15
    "year_range":  str,               # "1997–2020"
    "total_rows":  int,               # 309431
}
```

---

## 6. Crop Compatibility Engine

### 6.1 Co-occurrence Analysis (`build_compatibility.py`)

The compatibility matrix is derived from the raw `India Agriculture Crop Production.csv` dataset **before** the dominant-crop grouping step. At this stage, each `(District, Season, Year)` group may contain multiple crops — these co-occurring crops are considered historically compatible.

**Algorithm:**

```python
for each (State, District, Year, Season) group:
    unique_crops = set of crops in this group
    for each pair (A, B) in unique_crops:
        cooccur[(A, B)] += 1
        total[A] += 1
        total[B] += 1
```

**Normalization:**

The raw co-occurrence count is normalized by the minimum individual frequency of the two crops:

```
compatibility(A, B) = cooccur(A, B) / min(total(A), total(B))
```

This produces a score in [0, 1] where 1.0 means the rarer crop always appears alongside the other.

**Result:** 104 unique co-occurrence pairs across 15 crops.

### 6.2 Agronomic Fallback Rules

For crop pairs with no co-occurrence data, a base compatibility score of 0.3 is assigned based on established agronomic principles:

- **Legumes with cereals:** Gram + Wheat, Moong + Maize, Groundnut + Jowar — legumes fix atmospheric nitrogen, benefiting adjacent cereal crops
- **Short-duration intercrops:** Moong + Sugarcane, Moong + Cotton — Moong matures in 60–70 days and can be harvested before the main crop canopy closes
- **Root + cereal combinations:** Potato + Wheat, Potato + Maize — different root depths minimize competition

### 6.3 Intercropping Score Computation

When a user specifies an existing crop, the final recommendation score is a weighted combination:

```
combined_score = 0.7 × model_probability + 0.3 × compatibility_score
```

The existing crop itself is assigned a combined score of 0.0 and excluded from recommendations. Crops below 15% model confidence are filtered out regardless of compatibility score.

---

## 7. SHAP Explainability

### 7.1 TreeExplainer

SHAP (SHapley Additive exPlanations) values are computed using `shap.TreeExplainer`, which is optimized for tree-based models and computes exact Shapley values in polynomial time by exploiting the tree structure.

```python
explainer = shap.TreeExplainer(model)
shap_vals = explainer.shap_values(X_input)
# Output shape: (n_samples, n_features, n_classes) = (1, 6, 15)
```

For a given prediction, the SHAP value for feature `f` and class `c` represents the marginal contribution of feature `f` to the log-odds of predicting class `c`, relative to the expected model output.

### 7.2 Class-Specific Extraction

For the top recommended crop at index `idx`:

```python
sv = shap_vals[0, :, idx]  # shape: (6,) — one value per feature
```

Positive SHAP values push the prediction toward this crop; negative values push away from it.

### 7.3 Natural Language Generation

SHAP values are converted to human-readable explanations using threshold-based rules:

```python
for feat, val in sorted_by_abs_shap:
    if abs(val) < 0.05:
        continue  # negligible contribution
    if feat == "District_enc" and val > 0:
        → "{district} has a strong historical record of growing {crop}."
    if feat == "Rainfall_mm" and val > 0:
        → "Rainfall of {X}mm ({context}) is favorable for {crop}."
    ...
```

Context strings are generated from value thresholds:
- Rainfall: `< 400mm` → "very low (arid)", `< 700mm` → "low (semi-arid)", etc.
- Temperature: `< 15°C` → "cool", `< 22°C` → "mild", `< 30°C` → "warm", else "hot"

### 7.4 Feature Importance Bar Chart

Normalized absolute SHAP values are displayed as a horizontal bar chart:

```python
importance[feature] = abs(shap_val[feature]) / sum(abs(shap_vals))
```

This shows the relative contribution of each feature to the specific prediction (not global feature importance).

---

## 8. Live Weather & Soil Integration

### 8.1 District Geocoding (`district_coords.json`)

District names are mapped to WGS84 coordinates using the Nominatim geocoding API (OpenStreetMap). The query format is:

```
"{District Title Case} district, {State}, India"
```

642 of 633 unique districts were successfully geocoded. Districts without coordinates fall back to manual slider input.

### 8.2 Weather Data — Open-Meteo Archive API

Annual rainfall and temperature are fetched from the Open-Meteo historical archive endpoint:

```
GET https://archive-api.open-meteo.com/v1/archive
    ?latitude={lat}&longitude={lon}
    &start_date={today - 365 days}
    &end_date={today}
    &daily=temperature_2m_max,temperature_2m_min,precipitation_sum
    &timezone=Asia/Kolkata
```

**Annual rainfall** = sum of all daily `precipitation_sum` values over 365 days (true annual total, not extrapolated from a short window).

**Average temperature** = mean of `(daily_max + daily_min) / 2` over 365 days.

This approach avoids the seasonal bias problem of extrapolating from a 30-day window (e.g., fetching in May during dry season would give near-zero rainfall if annualised from 30 days).

Current conditions (temperature, humidity, wind, precipitation) are fetched separately from the forecast API for real-time display.

### 8.3 Soil Data — Open-Meteo Forecast API

Soil variables are fetched from the forecast API's hourly soil model:

```
GET https://api.open-meteo.com/v1/forecast
    ?latitude={lat}&longitude={lon}
    &hourly=soil_temperature_0cm,soil_temperature_6cm,
            soil_moisture_0_to_1cm,soil_moisture_1_to_3cm,soil_moisture_3_to_9cm
    &past_days=1&forecast_days=1
```

Values are averaged across all hourly readings for the day. Soil moisture is expressed as volumetric water content (m³/m³).

---

## 9. Application Architecture

### 9.1 Stack

| Component | Technology |
|---|---|
| Frontend + Backend | Streamlit (Python) |
| ML Model | XGBoost via scikit-learn API |
| Explainability | SHAP TreeExplainer |
| Weather API | Open-Meteo (free, no API key) |
| Geocoding | Nominatim / OpenStreetMap |
| Serialization | joblib |
| Data processing | pandas, numpy |

### 9.2 Application Flow

```
User selects State
    → district dropdown filters to state-specific districts (state_districts.json)

User selects District
    → coordinates looked up from district_coords.json
    → Open-Meteo archive API called for 365-day rainfall + temperature
    → Open-Meteo forecast API called for current conditions + soil data
    → Sliders auto-populated with live values

User clicks "Get Crop Recommendations"
    → Input vector constructed: [rainfall, temp, season_enc, state_enc, district_enc, 2020]
    → model.predict_proba(X) → probability distribution over 15 crops
    → If intercrop mode: combined_score = 0.7 * prob + 0.3 * compat_score
    → Filter: remove crops with model confidence < 15%
    → Top 1–3 results displayed in columns
    → SHAP TreeExplainer run on X for top crop class
    → SHAP values converted to natural language reasons + bar chart
```

### 9.3 Caching Strategy

Streamlit's caching decorators are used to prevent redundant computation:

```python
@st.cache_resource   # persists across reruns, not serializable
def load_bundle()    # model + encoders (heavy, load once)
def load_explainer() # SHAP TreeExplainer (expensive to init)

@st.cache_data       # serializable, can be cleared
def load_state_districts()   # JSON file
def load_compatibility()     # JSON file
```

Weather API calls are **not cached** at the Streamlit level — they execute on every district change. A production system would add Redis caching with a 6-hour TTL.

---

## 10. File Structure

```
CropAdvisor/
│
├── Data
│   ├── prepared_dataset_2.csv          # Primary dataset (2010–2015)
│   ├── India Agriculture Crop          # Extended dataset (1997–2020)
│   │   Production.csv
│   ├── DES-District-Data-For-          # Advance estimates (2024–25)
│   │   2024-25.csv
│   └── combined_dataset.csv            # Merged output (generated)
│
├── Model
│   ├── crop_recommendation_model.pkl   # Active model bundle
│   └── crop_recommendation_model       # Previous model (backup)
│       _backup.pkl
│
├── Supporting Data
│   ├── district_coords.json            # District → lat/lon mapping
│   ├── state_districts.json            # State → district list mapping
│   ├── crop_compatibility.json         # Pairwise compatibility scores
│   └── weather_cache.json              # Open-Meteo response cache
│
├── Application
│   ├── app.py                          # Streamlit application
│   └── weather_utils.py               # Open-Meteo API wrapper
│
├── Training & Processing
│   ├── crop_recommendation_FINAL.ipynb # Original training notebook
│   ├── merge_and_retrain.py            # Dataset merge + retrain script
│   └── build_compatibility.py         # Compatibility matrix builder
│
└── Documentation
    ├── PROJECT_DOCUMENTATION.md        # This file
    ├── confusion_matrix.png            # Model confusion matrix
    └── readme.txt                      # Original readme
```

---

*Model accuracy: 92.44% | Training data: 1997–2020 | 309,431 rows | 31 states | 710 districts*
