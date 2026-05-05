import streamlit as st
import joblib
import pandas as pd
import numpy as np
import json
import shap
from weather_utils import get_district_coords, fetch_weather, fetch_soil

@st.cache_data
def load_state_districts():
    with open("state_districts.json") as f:
        return json.load(f)

@st.cache_data
def load_compatibility():
    with open("crop_compatibility.json") as f:
        return json.load(f)

@st.cache_resource
def load_bundle():
    return joblib.load("crop_recommendation_model.pkl")

@st.cache_resource
def load_explainer(_model):
    return shap.TreeExplainer(_model)

state_districts_map = load_state_districts()
compat_map          = load_compatibility()
bundle              = load_bundle()
le_season           = bundle["le_season"]
le_state            = bundle["le_state"]
le_district         = bundle["le_district"]
le_crop             = bundle["le_crop"]
model               = bundle["model"]
features            = bundle["features"]
accuracy            = bundle["accuracy"]
top_crops           = bundle["top_crops"]
explainer           = load_explainer(model)

FEATURE_LABELS = {
    "Rainfall_mm":   "Annual Rainfall",
    "Temperature_C": "Temperature",
    "Season_enc":    "Season",
    "State_enc":     "State",
    "District_enc":  "District",
    "Year":          "Year",
}

def rain_ctx(v):
    if v < 400:  return "very low (arid)"
    if v < 700:  return "low (semi-arid)"
    if v < 1100: return "moderate"
    if v < 1800: return "high"
    return "very high (tropical)"

def temp_ctx(v):
    if v < 15: return "cool"
    if v < 22: return "mild"
    if v < 30: return "warm"
    return "hot"

def get_reasons(sv, crop_name, rainfall, temperature, season, state, district,
                existing_crop=None, compat_score=None):
    shap_map = dict(zip(features, sv))
    ranked   = sorted(shap_map.items(), key=lambda x: abs(x[1]), reverse=True)
    reasons  = []
    for feat, val in ranked:
        if abs(val) < 0.05:
            continue
        if feat == "District_enc":
            if val > 0:
                reasons.append(f"{district.title()} has a strong historical record of growing {crop_name}.")
            else:
                reasons.append(f"{crop_name} is less common in {district.title()}, but other factors support it.")
        elif feat == "State_enc":
            if val > 0:
                reasons.append(f"{state} is a well-known producer of {crop_name}.")
            else:
                reasons.append(f"{crop_name} is not dominant in {state}, but conditions are suitable.")
        elif feat == "Season_enc":
            if val > 0:
                reasons.append(f"The {season} season is well-suited for {crop_name}.")
            else:
                reasons.append(f"{crop_name} is not a typical {season} crop, but regional patterns support it.")
        elif feat == "Rainfall_mm":
            ctx = rain_ctx(rainfall)
            if val > 0:
                reasons.append(f"Rainfall of {rainfall} mm ({ctx}) is favorable for {crop_name}.")
            else:
                reasons.append(f"Rainfall of {rainfall} mm ({ctx}) is not ideal for {crop_name}, but other factors compensate.")
        elif feat == "Temperature_C":
            ctx = temp_ctx(temperature)
            if val > 0:
                reasons.append(f"The {ctx} temperature of {temperature}°C suits {crop_name}.")
            else:
                reasons.append(f"Temperature of {temperature}°C is slightly outside the optimal range for {crop_name}.")
        elif feat == "Year":
            if val > 0:
                reasons.append(f"Recent cultivation trends in this region favor {crop_name}.")
    if existing_crop and compat_score and compat_score > 0:
        if compat_score >= 0.6:
            reasons.append(
                f"{crop_name} and {existing_crop} are highly compatible ({compat_score:.0%}) — "
                f"frequently co-cultivated across similar districts and seasons."
            )
        elif compat_score >= 0.3:
            reasons.append(
                f"{crop_name} has moderate compatibility with {existing_crop} ({compat_score:.0%}), "
                f"based on historical co-occurrence in similar regions."
            )
        else:
            reasons.append(
                f"{crop_name} has limited co-occurrence data with {existing_crop}, "
                f"but agronomic principles suggest they can coexist."
            )
    return reasons[:4]

def get_importance(sv):
    abs_vals = np.abs(sv)
    total    = abs_vals.sum()
    if total == 0:
        return {}
    norm = {FEATURE_LABELS.get(f, f): round(float(v / total), 4)
            for f, v in zip(features, abs_vals)}
    return dict(sorted(norm.items(), key=lambda x: x[1], reverse=True))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CropAdvisor — AI Crop Recommendation",
    page_icon="🌾",
    layout="wide"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');
    * { font-family: 'Inter', sans-serif; }
    .stApp { background-color: #f7faf7; }
    .topbar {
        background: #1a4731; padding: 1rem 2.5rem;
        display: flex; align-items: center; justify-content: space-between;
        margin-bottom: 2rem; border-radius: 0 0 12px 12px;
    }
    .topbar-brand { color: white; font-size: 1.3rem; font-weight: 700; }
    .topbar-brand span { color: #a5d6a7; }
    .topbar-badge {
        background: rgba(255,255,255,0.15); color: white; padding: 4px 14px;
        border-radius: 20px; font-size: 0.82rem; border: 1px solid rgba(255,255,255,0.25);
    }
    .section-header {
        font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 2px; color: #2e7d32; margin-bottom: 1rem;
        padding-bottom: 0.4rem; border-bottom: 2px solid #e8f5e9;
    }
    .panel {
        background: white; border-radius: 12px; padding: 1.6rem 1.8rem;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06); margin-bottom: 1.2rem;
        border: 1px solid #e8f0e8;
    }
    .metric-grid {
        display: grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
        gap: 0.8rem; margin-top: 0.5rem;
    }
    .metric-item {
        background: #f1f8f1; border-radius: 8px; padding: 0.8rem 1rem;
        border-left: 3px solid #2e7d32;
    }
    .soil-metric-item {
        background: #fffde7; border-radius: 8px; padding: 0.8rem 1rem;
        border-left: 3px solid #f9a825;
    }
    .metric-label {
        font-size: 0.7rem; color: #555; font-weight: 500;
        text-transform: uppercase; letter-spacing: 0.8px; margin-bottom: 4px;
    }
    .metric-value { font-size: 1.05rem; font-weight: 700; color: #1a1a1a; }
    .intercrop-panel {
        background: #f3e5f5; border-radius: 8px; padding: 0.8rem 1.2rem;
        border-left: 3px solid #7b1fa2; margin-top: 0.8rem;
        color: #1a1a1a; font-size: 0.88rem;
    }
    .result-card {
        background: white; border-radius: 10px; padding: 1.2rem 1.5rem;
        margin-bottom: 0.5rem; box-shadow: 0 1px 4px rgba(0,0,0,0.06);
        border: 1px solid #e0e0e0; border-left: 5px solid #2e7d32;
    }
    .result-card.rank-2 { border-left-color: #558b2f; }
    .result-card.rank-3 { border-left-color: #8bc34a; }
    .result-rank {
        font-size: 0.65rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1.5px; color: #888; margin-bottom: 4px;
    }
    .result-crop { font-size: 1.2rem; font-weight: 700; color: #1a4731; margin-bottom: 3px; }
    .result-conf { font-size: 0.85rem; color: #555; font-weight: 500; }
    .compat-tag {
        display: inline-block; background: #7b1fa2; color: white;
        padding: 2px 9px; border-radius: 20px; font-size: 0.7rem;
        font-weight: 600; margin-left: 8px; vertical-align: middle;
    }
    .explain-box {
        background: #f7faf7; border: 1px solid #c8e6c9;
        border-radius: 8px; padding: 1rem 1.2rem; margin-top: 0.4rem;
    }
    .explain-title {
        font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1.5px; color: #2e7d32; margin-bottom: 0.6rem;
    }
    .explain-reason {
        font-size: 0.82rem; color: #2a2a2a; padding: 3px 0 3px 10px;
        border-left: 2px solid #a5d6a7; margin-bottom: 5px; line-height: 1.5;
    }
    .bar-row { display: flex; align-items: center; margin-bottom: 5px; gap: 8px; }
    .bar-label { font-size: 0.72rem; color: #444; width: 115px; flex-shrink: 0; font-weight: 500; }
    .bar-track { flex: 1; background: #e8f5e9; border-radius: 4px; height: 7px; overflow: hidden; }
    .bar-fill  { height: 100%; background: #2e7d32; border-radius: 4px; }
    .bar-pct   { font-size: 0.7rem; color: #555; width: 30px; text-align: right; flex-shrink: 0; }
    .live-dot {
        display: inline-block; width: 8px; height: 8px; background: #43a047;
        border-radius: 50%; margin-right: 6px; vertical-align: middle;
    }
    .live-label {
        font-size: 0.72rem; font-weight: 600; color: #43a047;
        text-transform: uppercase; letter-spacing: 1px; vertical-align: middle;
    }
    div[data-testid="stSelectbox"] label, div[data-testid="stSlider"] label {
        color: #1a1a1a !important; font-weight: 600 !important; font-size: 0.88rem !important;
    }
    .stButton > button {
        background: #1a4731 !important; color: white !important; border: none !important;
        border-radius: 8px !important; font-weight: 600 !important;
        font-size: 0.95rem !important; padding: 0.65rem 2rem !important; width: 100%;
    }
    .stButton > button:hover { background: #2e7d32 !important; }
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
    header     { visibility: hidden; }
    section[data-testid="stSidebar"] { background: #1a4731 !important; }
    section[data-testid="stSidebar"] * { color: #e8f5e9 !important; }
    section[data-testid="stSidebar"] .stMetric label { color: #a5d6a7 !important; font-size: 0.75rem !important; }
    section[data-testid="stSidebar"] .stMetric [data-testid="stMetricValue"] { color: white !important; }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15) !important; }
    .sidebar-section {
        font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
        letter-spacing: 2px; color: #a5d6a7 !important; margin: 1.2rem 0 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Nav bar ───────────────────────────────────────────────────────────────────
st.markdown(
    f'<div class="topbar">'
    f'<div class="topbar-brand">Crop<span>Advisor</span></div>'
    f'<div class="topbar-badge">XGBoost · {accuracy:.2%} Accuracy · 1997–2020</div>'
    f'</div>',
    unsafe_allow_html=True
)

# ── Input columns ─────────────────────────────────────────────────────────────
col_left, col_right = st.columns([1.1, 1], gap="large")

with col_left:
    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Location & Season</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        state = st.selectbox(
            "State", options=sorted(le_state.classes_),
            index=list(sorted(le_state.classes_)).index("Maharashtra")
                  if "Maharashtra" in le_state.classes_ else 0,
        )
    with c2:
        season = st.selectbox("Season", options=sorted(le_season.classes_))
    available_districts = [d for d in sorted(state_districts_map.get(state, []))
                           if d in le_district.classes_]
    district = st.selectbox("District", options=available_districts)
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Multi-Cultivation (Optional)</div>', unsafe_allow_html=True)
    existing_crops = st.multiselect(
        "Existing crops on this land",
        options=sorted(top_crops),
        help="Select one or more crops already growing. Recommendations will prioritize crops compatible with all selected crops."
    )
    if existing_crops:
        # Aggregate compatibility: average score across all selected crops
        all_companions = {}
        for ec in existing_crops:
            for crop, score in compat_map.get(ec, {}).items():
                all_companions[crop] = all_companions.get(crop, 0) + score
        # Average across number of selected crops
        all_companions = {k: round(v / len(existing_crops), 4)
                         for k, v in all_companions.items()
                         if k not in existing_crops}
        if all_companions:
            top_compat = sorted(all_companions.items(), key=lambda x: x[1], reverse=True)[:5]
            names = " · ".join([f"{c} ({s:.0%})" for c, s in top_compat])
            label = " + ".join(existing_crops)
            st.markdown(
                f'<div class="intercrop-panel">'
                f'<strong>Best companions for {label}:</strong><br>'
                f'<span style="color:#4a148c;">{names}</span>'
                f'</div>', unsafe_allow_html=True
            )
    st.markdown("</div>", unsafe_allow_html=True)

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    st.markdown('<div class="section-header">Climate Conditions</div>', unsafe_allow_html=True)

    coords       = get_district_coords(district, state)
    weather_data = None
    soil_data    = None
    if coords:
        with st.spinner("Fetching live weather..."):
            weather_data = fetch_weather(coords["lat"], coords["lon"])
            soil_data    = fetch_soil(coords["lat"], coords["lon"])

    default_rain = max(100, min(3500, int(weather_data["est_annual_rain_mm"])
                                if weather_data and weather_data.get("est_annual_rain_mm") else 1100))
    default_temp = max(10,  min(45,  int(weather_data["avg_temp_30d"])
                                if weather_data and weather_data.get("avg_temp_30d") else 27))
    c3, c4 = st.columns(2)
    with c3:
        rainfall = st.slider("Annual Rainfall (mm)", 100, 3500, default_rain, 50)
    with c4:
        temperature = st.slider("Average Temperature (°C)", 10, 45, default_temp, 1)
    if weather_data and weather_data.get("est_annual_rain_mm"):
        st.caption("Auto-filled from Open-Meteo live API. Adjust if needed.")
    else:
        st.caption("Live weather unavailable. Set values manually.")
    st.markdown("</div>", unsafe_allow_html=True)

    predict_clicked = st.button("Get Crop Recommendations", use_container_width=True)

with col_right:
    if weather_data and "error" not in weather_data:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-header">'
            '<span class="live-dot"></span><span class="live-label">Live Weather</span>'
            '</div>', unsafe_allow_html=True
        )
        st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
        for label, value in [
            ("Current Temp",     f'{weather_data["current_temp_c"]} °C'),
            ("Humidity",         f'{weather_data["current_humidity_pct"]} %'),
            ("Rain (30 days)",   f'{weather_data["total_rain_30d_mm"]} mm'),
            ("Est. Annual Rain", f'{weather_data["est_annual_rain_mm"]} mm'),
            ("Wind Speed",       f'{weather_data["wind_speed_kmh"]} km/h'),
            ("Avg Temp (30d)",   f'{weather_data["avg_temp_30d"]} °C'),
        ]:
            st.markdown(
                f'<div class="metric-item">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f'</div>', unsafe_allow_html=True
            )
        st.markdown('</div></div>', unsafe_allow_html=True)

    if soil_data and "error" not in soil_data:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-header">'
            '<span class="live-dot" style="background:#f9a825;"></span>'
            '<span class="live-label" style="color:#f9a825;">Live Soil Data</span>'
            '</div>', unsafe_allow_html=True
        )
        st.markdown('<div class="metric-grid">', unsafe_allow_html=True)
        for label, value in [
            ("Soil Temp (surface)", f'{soil_data["soil_temp_surface_c"]} °C'),
            ("Soil Temp (6 cm)",    f'{soil_data["soil_temp_6cm_c"]} °C'),
            ("Moisture (0-1 cm)",   str(soil_data["soil_moisture_0_1cm"])),
            ("Moisture (1-3 cm)",   str(soil_data["soil_moisture_1_3cm"])),
            ("Moisture (3-9 cm)",   str(soil_data["soil_moisture_3_9cm"])),
        ]:
            st.markdown(
                f'<div class="soil-metric-item">'
                f'<div class="metric-label">{label}</div>'
                f'<div class="metric-value">{value}</div>'
                f'</div>', unsafe_allow_html=True
            )
        st.markdown('</div></div>', unsafe_allow_html=True)

# ── Results — full width below button ─────────────────────────────────────────
if predict_clicked:
    errors = []
    if state    not in le_state.classes_:    errors.append(f"State '{state}' not in model.")
    if district not in le_district.classes_: errors.append(f"District '{district}' not in model.")
    if season   not in le_season.classes_:   errors.append(f"Season '{season}' not in model.")

    if errors:
        for e in errors:
            st.error(e)
    else:
        X_input = pd.DataFrame([[
            rainfall, temperature,
            le_season.transform([season])[0],
            le_state.transform([state])[0],
            le_district.transform([district])[0],
            2020
        ]], columns=features)

        probs = model.predict_proba(X_input)[0]

        if existing_crops:
            # Average compatibility score across all selected existing crops
            adjusted = []
            for idx, prob in enumerate(probs):
                crop_name = le_crop.classes_[idx]
                if crop_name in existing_crops:
                    adjusted.append((idx, 0.0, 0.0))
                    continue
                # Average compat score across all existing crops
                compat_scores = [compat_map.get(ec, {}).get(crop_name, 0.0)
                                 for ec in existing_crops]
                avg_compat = sum(compat_scores) / len(compat_scores)
                combined   = 0.7 * prob + 0.3 * avg_compat
                adjusted.append((idx, combined, avg_compat))
            adjusted.sort(key=lambda x: x[1], reverse=True)
            top3 = adjusted[:3]
        else:
            top3_idx = np.argsort(probs)[::-1][:3]
            top3     = [(int(i), float(probs[i]), None) for i in top3_idx]

        st.markdown("---")
        st.markdown('<div class="section-header">Recommendations</div>', unsafe_allow_html=True)

        if existing_crops:
            label = " + ".join(existing_crops)
            st.markdown(
                f'<div class="intercrop-panel" style="margin-bottom:1rem;">'
                f'Intercropping mode — optimized for compatibility with <strong>{label}</strong>'
                f'</div>', unsafe_allow_html=True
            )

        # Compute SHAP once for all classes
        sv_array     = np.array(explainer.shap_values(X_input))  # (1, n_features, n_classes)
        rank_labels  = ["1st Choice", "2nd Choice", "3rd Choice"]
        rank_classes = ["", "rank-2", "rank-3"]

        # Always show top 3 regardless of confidence
        res_cols = st.columns(3)

        for i, (idx, score, compat_score) in enumerate(top3):
            crop = le_crop.classes_[idx]
            prob = float(probs[idx])

            compat_html = ""
            if existing_crops and compat_score and compat_score > 0:
                compat_html = f'<span class="compat-tag">{compat_score:.0%} compatible</span>'

            conf_text = f"Confidence: {prob:.1%}"
            if existing_crops:
                conf_text += f" &nbsp;·&nbsp; Score: {score:.1%}"

            sv         = sv_array[0, :, idx]
            importance = get_importance(sv)

            bars_html = "".join(
                f'<div class="bar-row">'
                f'<div class="bar-label">{fl}</div>'
                f'<div class="bar-track"><div class="bar-fill" style="width:{int(pct*100)}%"></div></div>'
                f'<div class="bar-pct">{int(pct*100)}%</div>'
                f'</div>'
                for fl, pct in importance.items()
            )

            with res_cols[i]:
                st.markdown(
                    f'<div class="result-card {rank_classes[i]}">'
                    f'<div class="result-rank">{rank_labels[i]}</div>'
                    f'<div class="result-crop">{crop}{compat_html}</div>'
                    f'<div class="result-conf">{conf_text}</div>'
                    f'</div>',
                    unsafe_allow_html=True
                )
                st.progress(prob)

                # SHAP explanation only for 1st choice
                if i == 0:
                    ec_for_shap = existing_crops[0] if existing_crops else None
                    reasons = get_reasons(sv, crop, rainfall, temperature, season,
                                         state, district, ec_for_shap, compat_score)
                    reasons_html = "".join(
                        f'<div class="explain-reason">{r}</div>' for r in reasons
                    )
                    st.markdown(
                        f'<div class="explain-box">'
                        f'<div class="explain-title">Why {crop}?</div>'
                        f'{reasons_html}'
                        f'<div style="margin-top:0.6rem;">{bars_html}</div>'
                        f'</div>',
                        unsafe_allow_html=True
                    )

        source = "Open-Meteo live API" if (weather_data and "error" not in weather_data) else "manual input"
        st.caption(
            f"Climate data: {source} · Model: XGBoost · "
            f"Accuracy: {accuracy:.2%} · Training data: 1997–2020"
        )

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<p class="sidebar-section">How to Use</p>', unsafe_allow_html=True)
    st.markdown("""
1. Select State, District, Season
2. Weather loads automatically
3. Optionally select an existing crop
4. Adjust sliders if needed
5. Click Get Recommendations
    """)
    st.markdown("---")
    st.markdown('<p class="sidebar-section">Model</p>', unsafe_allow_html=True)
    st.metric("Accuracy",  f"{accuracy:.2%}")
    st.metric("Crops",     len(le_crop.classes_))
    st.metric("States",    len(le_state.classes_))
    st.metric("Districts", len(le_district.classes_))
    if coords:
        st.markdown("---")
        st.markdown('<p class="sidebar-section">Location</p>', unsafe_allow_html=True)
        st.caption(f"Lat {coords['lat']:.3f}  ·  Lon {coords['lon']:.3f}")
        if weather_data and "error" not in weather_data:
            st.success("Live weather active")
        else:
            st.warning("Weather unavailable")
    st.markdown("---")
    st.markdown('<p class="sidebar-section">Supported Crops</p>', unsafe_allow_html=True)
    for c in sorted(le_crop.classes_):
        st.markdown(f"- {c}")
