"""
merge_and_retrain.py  —  fast version
No API calls. Uses district-level weather averages from the existing dataset.
"""

import pandas as pd
import numpy as np
import os, joblib, warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report

try:
    from xgboost import XGBClassifier
    USE_XGB = True
    print("✅ XGBoost available")
except ImportError:
    from sklearn.ensemble import RandomForestClassifier
    USE_XGB = False
    print("⚠️  XGBoost not found, using Random Forest")

TOP_N       = 15
OUT_DATASET = "combined_dataset.csv"
OUT_MODEL   = "crop_recommendation_model.pkl"

# ── Step 1: Load ──────────────────────────────────────────────────────────────
print("\n── Step 1: Loading datasets ─────────────────────────────")

df_old = pd.read_csv("prepared_dataset_2.csv")
df_old = df_old[["State_Name","District_Name","Year","Season",
                  "Crop","Area","Production","Rainfall_mm","Temperature_C","Yield"]]
print(f"  Old : {df_old.shape[0]:,} rows | {df_old['Year'].min()}–{df_old['Year'].max()}")

df_new_raw = pd.read_csv("India Agriculture Crop Production.csv")
df_new_raw = df_new_raw.dropna(subset=["Season","Crop","Area"])
print(f"  New : {df_new_raw.shape[0]:,} rows | {df_new_raw['Year'].min()}–{df_new_raw['Year'].max()}")

# ── Step 2: Normalize new dataset ────────────────────────────────────────────
print("\n── Step 2: Normalizing ──────────────────────────────────")

df_new_raw["Year"] = df_new_raw["Year"].apply(lambda y: int(str(y).split("-")[0]))
df_new = df_new_raw.rename(columns={"State": "State_Name", "District": "District_Name"})
df_new = df_new[["State_Name","District_Name","Year","Season","Crop","Area","Production","Yield"]]

# Only keep years NOT in old dataset
old_years    = set(df_old["Year"].unique())
valid_states = set(df_old["State_Name"].unique())

df_new_extra = df_new[
    (~df_new["Year"].isin(old_years)) &
    (df_new["State_Name"].isin(valid_states))
].copy()

print(f"  New rows (non-overlapping years): {df_new_extra.shape[0]:,}")
print(f"  New years: {sorted(df_new_extra['Year'].unique())}")

# ── Step 3: Backfill weather using district averages (instant, no API) ────────
print("\n── Step 3: Backfilling weather from district averages ───")

# Build lookup: district → (avg_rainfall, avg_temp) from old dataset
district_weather = (
    df_old.groupby("District_Name")[["Rainfall_mm","Temperature_C"]]
    .mean()
    .round(2)
)
global_rain = round(df_old["Rainfall_mm"].mean(), 2)
global_temp = round(df_old["Temperature_C"].mean(), 2)

def lookup_rain(district):
    if district in district_weather.index:
        return district_weather.loc[district, "Rainfall_mm"]
    return global_rain

def lookup_temp(district):
    if district in district_weather.index:
        return district_weather.loc[district, "Temperature_C"]
    return global_temp

df_new_extra["Rainfall_mm"]   = df_new_extra["District_Name"].apply(lookup_rain)
df_new_extra["Temperature_C"] = df_new_extra["District_Name"].apply(lookup_temp)

covered = df_new_extra["District_Name"].isin(district_weather.index).sum()
print(f"  {covered:,}/{len(df_new_extra):,} rows got district-specific weather")
print(f"  Remaining used global average (rain={global_rain}mm, temp={global_temp}°C)")

# ── Step 4: Merge ─────────────────────────────────────────────────────────────
print("\n── Step 4: Merging ──────────────────────────────────────")

df_combined = pd.concat([df_old, df_new_extra], ignore_index=True)
df_combined = df_combined.dropna(subset=["Area","Production","Rainfall_mm","Temperature_C"])
df_combined.to_csv(OUT_DATASET, index=False)

print(f"  Combined : {df_combined.shape[0]:,} rows")
print(f"  Years    : {df_combined['Year'].min()}–{df_combined['Year'].max()}")
print(f"  Saved    : {OUT_DATASET}")

# ── Step 5: Retrain ───────────────────────────────────────────────────────────
print("\n── Step 5: Retraining model ─────────────────────────────")

# Root cause fix: one dominant crop per group
df_sorted  = df_combined.sort_values("Area", ascending=False)
df_grouped = (
    df_sorted
    .groupby(["State_Name","District_Name","Year","Season"], as_index=False)
    .first()
)
print(f"  After groupby fix : {df_grouped.shape[0]:,} rows")

# Top N crops
crop_counts = df_grouped["Crop"].value_counts()
top_crops   = crop_counts.head(TOP_N).index.tolist()
df_f = df_grouped[df_grouped["Crop"].isin(top_crops)].copy().reset_index(drop=True)
print(f"  After top-{TOP_N} filter : {df_f.shape[0]:,} rows")
print(f"  Crops : {top_crops}")

# Encode
le_season   = LabelEncoder()
le_state    = LabelEncoder()
le_district = LabelEncoder()
le_crop     = LabelEncoder()

le_season.fit(df_f["Season"])
le_state.fit(df_f["State_Name"])
le_district.fit(df_f["District_Name"])
le_crop.fit(df_f["Crop"])

df_f["Season_enc"]   = le_season.transform(df_f["Season"])
df_f["State_enc"]    = le_state.transform(df_f["State_Name"])
df_f["District_enc"] = le_district.transform(df_f["District_Name"])
df_f["Crop_enc"]     = le_crop.transform(df_f["Crop"])

FEATURES = ["Rainfall_mm","Temperature_C","Season_enc","State_enc","District_enc","Year"]
TARGET   = "Crop_enc"

X = df_f[FEATURES]
y = df_f[TARGET]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"  Train: {len(X_train):,} | Test: {len(X_test):,}")

if USE_XGB:
    print("  Training XGBoost...")
    model = XGBClassifier(
        n_estimators=400, max_depth=10, learning_rate=0.08,
        subsample=0.85, colsample_bytree=0.85, min_child_weight=2,
        gamma=0, random_state=42, n_jobs=-1,
        eval_metric="mlogloss", verbosity=0
    )
else:
    from sklearn.ensemble import RandomForestClassifier
    print("  Training Random Forest...")
    model = RandomForestClassifier(n_estimators=400, random_state=42, n_jobs=-1)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)
acc    = accuracy_score(y_test, y_pred)

print(f"\n  ✅ Accuracy : {acc:.2%}")
if acc >= 0.85:
    print("  🎯 Target (85%) REACHED!")

print("\n── Classification Report ────────────────────────────────")
print(classification_report(y_test, y_pred, target_names=le_crop.classes_, zero_division=0))

# ── Step 6: Save ──────────────────────────────────────────────────────────────
print("── Step 6: Saving model ─────────────────────────────────")

if os.path.exists(OUT_MODEL):
    os.rename(OUT_MODEL, OUT_MODEL.replace(".pkl","_backup.pkl"))
    print("  Old model → crop_recommendation_model_backup.pkl")

bundle = {
    "model":       model,
    "le_season":   le_season,
    "le_state":    le_state,
    "le_district": le_district,
    "le_crop":     le_crop,
    "top_crops":   top_crops,
    "features":    FEATURES,
    "accuracy":    round(acc, 4),
    "model_type":  type(model).__name__,
    "top_n":       TOP_N,
    "year_range":  f"{df_combined['Year'].min()}–{df_combined['Year'].max()}",
    "total_rows":  df_combined.shape[0],
}

joblib.dump(bundle, OUT_MODEL)
size_kb = os.path.getsize(OUT_MODEL) / 1024
print(f"\n✅ Done!")
print(f"  Model    : {OUT_MODEL} ({size_kb:.0f} KB)")
print(f"  Accuracy : {acc:.2%}")
print(f"  Crops    : {len(le_crop.classes_)}")
print(f"  States   : {len(le_state.classes_)}")
print(f"  Districts: {len(le_district.classes_)}")
print(f"  Data     : {df_combined['Year'].min()}–{df_combined['Year'].max()} ({df_combined.shape[0]:,} rows)")
print("\nRestart the Streamlit app to use the new model.")
