"""
build_compatibility.py
Builds crop_compatibility.json from raw co-occurrence data.
For each (District, Season, Year) group with multiple crops,
those crops are considered compatible. We count co-occurrences
and normalize into a 0-1 compatibility score.
"""
import pandas as pd
import numpy as np
import json
from collections import defaultdict

print("Loading raw dataset...")
df = pd.read_csv("India Agriculture Crop Production.csv")
df = df.dropna(subset=["Season", "Crop", "Area"])

# Only keep the 15 crops the model knows about
TOP_CROPS = [
    'Rice', 'Wheat', 'Sugarcane', 'Maize', 'Potato',
    'Rapeseed &Mustard', 'Groundnut', 'Moong(Green Gram)',
    'Bajra', 'Coconut', 'Gram', 'Jowar', 'Cotton(lint)', 'Jute', 'Urad'
]
df = df[df["Crop"].isin(TOP_CROPS)]

print(f"Rows after crop filter: {len(df):,}")

# Group by district+season+year, collect all crops in that group
groups = df.groupby(["State", "District", "Year", "Season"])["Crop"].apply(list)

# Count co-occurrences
cooccur = defaultdict(int)
total   = defaultdict(int)  # how many groups each crop appears in

for crop_list in groups:
    unique_crops = list(set(crop_list))
    for crop in unique_crops:
        total[crop] += 1
    if len(unique_crops) < 2:
        continue
    for i in range(len(unique_crops)):
        for j in range(i + 1, len(unique_crops)):
            a, b = sorted([unique_crops[i], unique_crops[j]])
            cooccur[(a, b)] += 1

print(f"Unique co-occurrence pairs: {len(cooccur)}")

# Build normalized compatibility matrix
# Score = co-occurrences / min(total_a, total_b)  → how often they appear together
# relative to how often the rarer one appears
compat = defaultdict(dict)

for (a, b), count in cooccur.items():
    score = round(count / min(total[a], total[b]), 4)
    compat[a][b] = score
    compat[b][a] = score

# Also add agronomic fallback rules for pairs with no data
# Legumes fix nitrogen → good with cereals
AGRONOMIC = {
    "Gram":              ["Wheat", "Barley", "Mustard"],
    "Moong(Green Gram)": ["Maize", "Sugarcane", "Cotton(lint)", "Jowar"],
    "Urad":              ["Maize", "Jowar", "Rice"],
    "Groundnut":         ["Maize", "Sugarcane", "Cotton(lint)", "Jowar"],
    "Jute":              ["Rice"],
    "Potato":            ["Wheat", "Maize"],
    "Bajra":             ["Moong(Green Gram)", "Groundnut", "Urad"],
    "Jowar":             ["Moong(Green Gram)", "Groundnut", "Urad"],
    "Maize":             ["Moong(Green Gram)", "Groundnut", "Potato"],
    "Sugarcane":         ["Moong(Green Gram)", "Groundnut", "Potato", "Wheat"],
    "Cotton(lint)":      ["Moong(Green Gram)", "Groundnut"],
    "Rice":              ["Jute", "Urad"],
    "Coconut":           ["Groundnut", "Banana"],
    "Rapeseed &Mustard": ["Gram", "Wheat"],
    "Wheat":             ["Gram", "Rapeseed &Mustard", "Potato"],
}

# Add agronomic rules with a base score of 0.3 if no data exists
for crop_a, companions in AGRONOMIC.items():
    for crop_b in companions:
        if crop_b not in compat.get(crop_a, {}):
            compat[crop_a][crop_b] = 0.3
        if crop_a not in compat.get(crop_b, {}):
            compat[crop_b][crop_a] = 0.3

# Save
with open("crop_compatibility.json", "w") as f:
    json.dump(dict(compat), f, indent=2)

print("\n✅ Saved crop_compatibility.json")
print("\nTop compatible pairs:")
pairs = []
for a, companions in compat.items():
    for b, score in companions.items():
        if a < b:
            pairs.append((score, a, b))
pairs.sort(reverse=True)
for score, a, b in pairs[:20]:
    print(f"  {a:25} ↔  {b:25}  score: {score:.3f}")
