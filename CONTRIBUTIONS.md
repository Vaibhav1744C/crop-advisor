# Team Contributions — CropAdvisor

This document explains what each team member built, in simple language with the actual code they wrote.

---

## Member 1 — Vaibhav (Core ML + System Integration)

### What he did in simple words
The model was stuck at 58% accuracy and nobody knew why. Vaibhav figured out the root cause — the training data had the same location mapped to multiple different crops, which is a contradiction no algorithm can learn from. He fixed this, pushed accuracy to 92.44%, added SHAP explainability so the app can explain its recommendations, and connected all parts of the project together.

### ML Contribution 1 — Finding and fixing the root cause of low accuracy

**The problem:** In the raw dataset, one district in one season could have rows for Rice, Maize, AND Cotton. The model sees the same inputs (same district, same season, same rainfall) pointing to 3 different answers. It gets confused and can never go above ~58%.

**The fix:** For each unique combination of State + District + Year + Season, keep only the crop grown on the most land (highest Area). This gives one clean answer per input.

```python
# In merge_and_retrain.py

# Sort so the crop with highest Area comes first
df_sorted = df_combined.sort_values("Area", ascending=False)

# For each group, keep only the first row (= highest Area crop)
df_grouped = (
    df_sorted
    .groupby(["State_Name", "District_Name", "Year", "Season"], as_index=False)
    .first()
)

# Result: 309,431 rows → 45,228 rows (one clean label per group)
print(f"After fix: {df_grouped.shape[0]:,} rows")
```

**Impact:** Accuracy jumped from 58% → 92.44% with this single change.

### ML Contribution 2 — XGBoost model training and tuning

```python
# In merge_and_retrain.py

model = XGBClassifier(
    n_estimators     = 400,   # 400 decision trees in the ensemble
    max_depth        = 10,    # each tree can go 10 levels deep
    learning_rate    = 0.08,  # slow, careful learning to avoid overfitting
    subsample        = 0.85,  # each tree sees 85% of data (adds randomness)
    colsample_bytree = 0.85,  # each tree sees 85% of features
    min_child_weight = 2,     # prevents splits on very small groups
    random_state     = 42,
    n_jobs           = -1,    # use all CPU cores
    eval_metric      = "mlogloss"
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)
print(f"Accuracy: {acc:.2%}")  # 92.44%
```

### ML Contribution 3 — SHAP Explainability

SHAP (SHapley Additive exPlanations) tells us WHY the model made a specific prediction. For each recommendation, it calculates how much each feature (rainfall, temperature, district, season etc.) contributed to that decision.

```python
# In app.py

# Load SHAP explainer (done once at startup)
explainer = shap.TreeExplainer(model)

# When user clicks predict:
shap_vals = explainer.shap_values(X_input)
# Shape: (1 sample, 6 features, 15 crops)
# Example: shap_vals[0, :, 2] gives contribution of each feature
# for predicting crop index 2 (e.g. Cotton)

# Extract SHAP values for the top recommended crop
sv = np.array(shap_vals)[0, :, top_crop_idx]

# Convert to English explanation
# If District_enc has high positive SHAP → "Nashik has strong history of growing Cotton"
# If Rainfall_mm has negative SHAP → "Rainfall is not ideal for Cotton"
```

---

## JASH— (Data Engineering + Feature Engineering + Model Evaluation)

### What he did in simple words
He prepared the data for the model. Raw data from government websites is messy — wrong formats, missing columns, different naming styles. He cleaned it, merged two datasets covering 24 years, created the numeric features the model needs, and measured how well the model performs on each crop.

### ML Contribution 1 — Feature Engineering (Label Encoding)

Machine learning models only understand numbers, not text. "Kharif", "Maharashtra", "Rice" need to be converted to numbers. He built and saved 4 encoders that do this conversion.

```python
# In merge_and_retrain.py

from sklearn.preprocessing import LabelEncoder

le_season   = LabelEncoder()
le_state    = LabelEncoder()
le_district = LabelEncoder()
le_crop     = LabelEncoder()

# Fit: learn all unique values
le_season.fit(df_f["Season"])      # learns: Autumn=0, Kharif=1, Rabi=2, ...
le_state.fit(df_f["State_Name"])   # learns: Andhra Pradesh=0, Bihar=1, ...
le_district.fit(df_f["District_Name"])
le_crop.fit(df_f["Crop"])

# Transform: convert text to numbers
df_f["Season_enc"]   = le_season.transform(df_f["Season"])
df_f["State_enc"]    = le_state.transform(df_f["State_Name"])
df_f["District_enc"] = le_district.transform(df_f["District_Name"])
df_f["Crop_enc"]     = le_crop.transform(df_f["Crop"])

# Final 6 features the model uses:
FEATURES = ["Rainfall_mm", "Temperature_C", "Season_enc",
            "State_enc", "District_enc", "Year"]
TARGET   = "Crop_enc"
```

### ML Contribution 2 — Train/Test Split with Stratification

```python
# In merge_and_retrain.py

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size   = 0.2,        # 20% held out for testing
    random_state = 42,        # same split every time
    stratify    = y           # each crop proportionally in both splits
)

# Without stratify=y: might accidentally put all Jute in training, none in test
# With stratify=y: if Rice is 30% of data, it's 30% of train AND 30% of test

print(f"Train: {len(X_train):,} | Test: {len(X_test):,}")
# Train: 29,690 | Test: 7,423
```

### ML Contribution 3 — Model Evaluation (Classification Report)

```python
# In merge_and_retrain.py

from sklearn.metrics import classification_report

print(classification_report(
    y_test, y_pred,
    target_names = le_crop.classes_,
    zero_division = 0
))

# Output shows per-crop:
# Precision: of all times model predicted Rice, how often was it actually Rice?
# Recall:    of all actual Rice rows, how many did model correctly find?
# F1:        balance between precision and recall
#
# Rice:    precision=0.96, recall=0.97, f1=0.97  (lots of training data)
# Urad:    precision=0.76, recall=0.74, f1=0.75  (fewer training samples)
```


---

## OJAS — (Crop Compatibility Engine + Live Data Integration)

### What he did in simple words
He built two things. First, a system that figures out which crops grow well together — by analysing 24 years of data to find which crops historically appeared in the same fields. Second, he connected the app to real-time weather and soil APIs so farmers get actual current data instead of guessing.

### ML Contribution — Crop Compatibility Scoring Model

This is a secondary model that runs alongside the main classifier. It calculates a compatibility score between any two crops based on how often they were grown together historically.

```python
# In build_compatibility.py

from collections import defaultdict

cooccur = defaultdict(int)  # how often crop A and B appear together
total   = defaultdict(int)  # how often each crop appears at all

# For each district-season-year group, find all crops grown there
groups = df.groupby(["State", "District", "Year", "Season"])["Crop"].apply(list)

for crop_list in groups:
    unique_crops = list(set(crop_list))
    for crop in unique_crops:
        total[crop] += 1
    # Count every pair that appears together
    for i in range(len(unique_crops)):
        for j in range(i + 1, len(unique_crops)):
            a, b = sorted([unique_crops[i], unique_crops[j]])
            cooccur[(a, b)] += 1

# Normalize: score = how often they appear together
# relative to how often the rarer one appears
for (a, b), count in cooccur.items():
    score = count / min(total[a], total[b])
    # Wheat + Gram = 0.885 (appear together 88.5% of the time Gram appears)
    # Rice + Wheat = 0.073 (rarely together — different regions/seasons)
```

**Intercropping scoring in the app:**
```python
# In app.py — when user selects existing crops

for idx, prob in enumerate(probs):
    crop_name = le_crop.classes_[idx]

    # Average compatibility across all selected existing crops
    compat_scores = [compat_map.get(ec, {}).get(crop_name, 0.0)
                     for ec in existing_crops]
    avg_compat = sum(compat_scores) / len(compat_scores)

    # Final score: 70% model confidence + 30% compatibility
    combined = 0.7 * prob + 0.3 * avg_compat
```

### Live Weather Integration

```python
# In weather_utils.py

def fetch_weather(lat, lon):
    # Fetch ACTUAL past 365 days — not extrapolated from 30 days
    # (30-day extrapolation in dry season gives wrong annual estimate)
    r = requests.get(
        "https://archive-api.open-meteo.com/v1/archive",
        params={
            "latitude":   lat,
            "longitude":  lon,
            "start_date": (today - 365 days).isoformat(),
            "end_date":   today.isoformat(),
            "daily": ["temperature_2m_max", "temperature_2m_min", "precipitation_sum"],
        }
    )
    data = r.json()["daily"]

    # True annual rainfall = sum of all 365 daily values
    annual_rain = sum(data["precipitation_sum"])  # e.g. 1216mm for Nashik

    # Annual avg temp = mean of (daily_max + daily_min) / 2
    avg_temp = mean((max + min) / 2 for each day)

    return {"est_annual_rain_mm": annual_rain, "avg_temp_30d": avg_temp, ...}
```
### Data Engineering — Merging 24 Years of Data

```python
# In merge_and_retrain.py

# Problem: new dataset uses "2015-16" format, old uses 2015
df_new_raw["Year"] = df_new_raw["Year"].apply(
    lambda y: int(str(y).split("-")[0])
)
# "2015-16" → 2015, "2020-21" → 2020

# Remove years already in old dataset (avoid duplicates)
old_years = set(df_old["Year"].unique())  # {2010, 2011, ..., 2015}
df_new_extra = df_new[~df_new["Year"].isin(old_years)]
# Adds: 1997-2009 and 2016-2020

# Backfill missing weather columns using district averages
district_weather = df_old.groupby("District_Name")[["Rainfall_mm","Temperature_C"]].mean()
df_new_extra["Rainfall_mm"]   = df_new_extra["District_Name"].apply(
    lambda d: district_weather.loc[d, "Rainfall_mm"]
    if d in district_weather.index else df_old["Rainfall_mm"].mean()
)

# Final merge
df_combined = pd.concat([df_old, df_new_extra], ignore_index=True)
# Result: 309,431 rows covering 1997-2020
```

---

## SHLOK — (Data Collection + Evaluation Analysis + Documentation)

### What he did in simple words
He found and prepared the raw datasets from government websites, analysed the model's performance to understand its strengths and weaknesses, built the confusion matrix visualization, and wrote the full technical documentation explaining how everything works.

### ML Contribution 1 — Confusion Matrix Analysis

A confusion matrix shows where the model gets confused — which crops it mixes up with each other.

```python
# In crop_recommendation_FINAL.ipynb

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm   = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(
    confusion_matrix = cm,
    display_labels   = le_crop.classes_
)

fig, ax = plt.subplots(figsize=(14, 10))
disp.plot(ax=ax, xticks_rotation=45, colorbar=True)
plt.title("Confusion Matrix — XGBoost Crop Recommendation")
plt.tight_layout()
plt.savefig("confusion_matrix.png")

# Reading the matrix:
# Diagonal = correct predictions (should be darkest)
# Off-diagonal = mistakes (e.g. model predicted Maize when answer was Jowar)
```

### ML Contribution 2 — Class Imbalance Analysis

He identified why some crops score lower than others and documented the relationship between training data size and model performance.

```python
# Analysis he performed:

crop_counts = df_f["Crop"].value_counts()
print(crop_counts)

# Rice:     11,352 samples → F1 = 0.97  (lots of data, model learns well)
# Wheat:     4,584 samples → F1 = 0.96
# Sugarcane: 3,004 samples → F1 = 0.95
# ...
# Urad:        636 samples → F1 = 0.75  (few samples, model struggles)
# Jute:        640 samples → F1 = 0.97  (few samples but very region-specific
#                                         so easy to learn)

# Conclusion: accuracy is limited by class imbalance, not model choice.
# Solution: collect more data for underrepresented crops.
```

### ML Contribution 3 — Top-N Crop Filtering Decision

```python
# In merge_and_retrain.py

TOP_N = 15  # Keep only top 15 most frequent crops

crop_counts = df_grouped["Crop"].value_counts()
top_crops   = crop_counts.head(TOP_N).index.tolist()

df_f = df_grouped[df_grouped["Crop"].isin(top_crops)].copy()

# Why 15 and not all 84?
# Crops with < 100 samples cannot be learned reliably.
# Including them hurts overall accuracy because the model
# wastes capacity trying to learn patterns that don't exist in the data.
# Removing them: 45,228 → 37,113 rows but much cleaner training.
```

### Data Collection

He sourced the three raw datasets:

| Dataset | Source | Years | Rows |
|---|---|---|---|
| `prepared_dataset_2.csv` | Assembled from 3 govt sources | 2010–2015 | 65,619 |
| `India Agriculture Crop Production.csv` | Ministry of Agriculture CPSIS portal | 1997–2020 | 345,407 |
| `DES-District-Data-For-2024-25.csv` | Directorate of Economics & Statistics | 2024–25 | 23,282 |

---

## Summary Table

| Member | Primary ML Work | Supporting Work |
|---|---|---|
| Vaibhav | Root cause fix (58%→92%), XGBoost tuning, SHAP explainability | System integration |
| Member 2 | Feature engineering, stratified split, classification report | Dataset merging, year normalization |
| Member 3 | Compatibility co-occurrence model, intercrop scoring formula | Live weather + soil API |
| Member 4 | Confusion matrix, class imbalance analysis, top-N filtering | Data collection, documentation |
