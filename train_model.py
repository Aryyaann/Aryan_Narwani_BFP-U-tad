import pandas as pd
import numpy as np
import math
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from sklearn.dummy import DummyRegressor
from sklearn.tree import DecisionTreeRegressor, export_graphviz


# =========================================================
# 1. LOAD DATASET
# =========================================================

df = pd.read_csv("opensky_flights_LEMD_last30days_with_service.csv")

print("Shape:", df.shape)
print(df.head())


# =========================================================
# 2. BASIC CLEANING
# =========================================================

data = df.copy()

required_cols = [
    "flight_time_min",
    "airline_code",
    "dep_hour_utc",
    "dep_dow"
]

data = data.dropna(subset=required_cols).copy()

data["flight_time_min"] = pd.to_numeric(data["flight_time_min"], errors="coerce")
data["dep_hour_utc"]    = pd.to_numeric(data["dep_hour_utc"],    errors="coerce")
data["dep_dow"]         = pd.to_numeric(data["dep_dow"],         errors="coerce")

data = data.dropna(subset=["flight_time_min", "dep_hour_utc", "dep_dow"]).copy()

np.random.seed(42)
data["estimated_passengers"] = np.random.randint(120, 191, size=len(data))


# =========================================================
# 3. LOOKUP TABLES
# =========================================================

AIRLINE_INFO = {
    "RYR": {"airline_type": "ulcc",         "catering_model": "bob"},
    "EZY": {"airline_type": "lcc",          "catering_model": "bob"},
    "VLG": {"airline_type": "lcc",          "catering_model": "bob"},
    "IBE": {"airline_type": "full_service", "catering_model": "mixed"},
    "AEA": {"airline_type": "hybrid",       "catering_model": "mixed"},
    "DLH": {"airline_type": "full_service", "catering_model": "mixed"},
    "AFR": {"airline_type": "full_service", "catering_model": "included"},
    "KLM": {"airline_type": "full_service", "catering_model": "included"},
    "BAW": {"airline_type": "full_service", "catering_model": "mixed"},
    "UAE": {"airline_type": "full_service", "catering_model": "included"},
    "QTR": {"airline_type": "full_service", "catering_model": "included"},
    "THY": {"airline_type": "full_service", "catering_model": "included"},
}

CONSUMPTION_FACTOR = {
    "<1h": 0.10, "1-2h": 0.30, "2-4h": 0.55,
    "4-6h": 0.75, "6-10h": 0.90, ">10h": 1.05
}

SERVICE_FACTOR = {
    "drink_only": 0.15, "snack": 0.40, "light_meal": 0.65,
    "full_meal": 0.90, "two_services": 1.15, "three_services": 1.35
}

TIME_ADJUSTMENT = {
    "early_morning": 0.85, "morning": 0.90, "midday": 1.00,
    "afternoon": 0.90, "evening": 1.05, "overnight": 0.70
}

ROUTE_ADJUSTMENT = {
    "domestic": 0.85, "regional_international": 1.00, "intercontinental": 1.10
}

AIRLINE_ADJUSTMENT = {
    "ulcc": 0.20, "lcc": 0.35, "hybrid": 0.75, "full_service": 1.00
}


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def get_distance_band(minutes):
    if minutes < 60:    return "<1h"
    elif minutes < 120: return "1-2h"
    elif minutes < 240: return "2-4h"
    elif minutes < 360: return "4-6h"
    elif minutes < 600: return "6-10h"
    else:               return ">10h"

def get_route_type(minutes):
    """
    Inferred from flight duration — no airport codes needed.
    This makes the model generalisable beyond LEMD.
      < 60 min  : domestic
      60-180 min: regional_international
      > 180 min : intercontinental
    """
    if minutes < 60:    return "domestic"
    elif minutes < 180: return "regional_international"
    else:               return "intercontinental"

def get_time_band(dep_hour):
    if 5  <= dep_hour < 8:  return "early_morning"
    elif 8  <= dep_hour < 11: return "morning"
    elif 11 <= dep_hour < 14: return "midday"
    elif 14 <= dep_hour < 17: return "afternoon"
    elif 17 <= dep_hour < 21: return "evening"
    else:                     return "overnight"

def get_arrival_hour(dep_hour, duration_min):
    return int((dep_hour + duration_min / 60.0) % 24)

def get_meal_overlaps(dep_hour, arr_hour):
    breakfast_overlap = 1 if (dep_hour < 9  and arr_hour >= 7)  else 0
    lunch_overlap     = 1 if (dep_hour < 14 and arr_hour >= 12) else 0
    dinner_overlap    = 1 if (dep_hour < 21 and arr_hour >= 19) else 0
    return breakfast_overlap, lunch_overlap, dinner_overlap

def get_overnight_flag(dep_hour, arr_hour):
    if dep_hour >= 21 or dep_hour < 5: return 1
    if arr_hour <= 6:                  return 1
    return 0

def get_airline_info(airline_code):
    return AIRLINE_INFO.get(airline_code, {"airline_type": "hybrid", "catering_model": "mixed"})

def get_expected_service_level(airline_type, distance_band, lunch_overlap, dinner_overlap):
    if airline_type in ["ulcc", "lcc"]:
        return "drink_only" if distance_band == "<1h" else "snack"
    if distance_band == "<1h":  return "drink_only"
    if distance_band == "1-2h": return "snack"
    if distance_band == "2-4h":
        return "full_meal" if (lunch_overlap == 1 or dinner_overlap == 1) else "light_meal"
    if distance_band == "4-6h":  return "full_meal"
    if distance_band == "6-10h": return "two_services"
    return "three_services"

def get_buffer_pct(airline_type, distance_band):
    if airline_type in ["ulcc", "lcc"]: return 0.02
    if airline_type == "hybrid":        return 0.04
    if airline_type == "full_service":
        return 0.07 if distance_band in ["6-10h", ">10h"] else 0.05
    return 0.04

def calculate_recommended_meal_units(row):
    cf = CONSUMPTION_FACTOR[row["distance_band"]]
    sf = SERVICE_FACTOR[row["expected_service_level"]]
    ta = TIME_ADJUSTMENT[row["time_band"]]
    ra = ROUTE_ADJUSTMENT[row["route_type"]]
    aa = AIRLINE_ADJUSTMENT[row["airline_type"]]

    base_units = row["estimated_passengers"] * cf * sf * ta * ra * aa

    buffer_pct       = get_buffer_pct(row["airline_type"], row["distance_band"])
    final_buffer_pct = buffer_pct * np.random.uniform(0.85, 1.15)

    noise_std = 0.03
    if row["distance_band"] in ["6-10h", ">10h"]: noise_std += 0.04
    if row["airline_type"] == "full_service":      noise_std += 0.02
    if row["time_band"] == "overnight":            noise_std += 0.03

    demand_noise   = np.clip(np.random.normal(1.0, noise_std), 0.75, 1.25)
    adjusted_units = base_units * demand_noise
    final_units    = math.ceil(adjusted_units + adjusted_units * final_buffer_pct)
    return max(1, final_units)


# =========================================================
# 5. FEATURE ENGINEERING
# =========================================================

data["distance_band"]    = data["flight_time_min"].apply(get_distance_band)
data["route_type"]       = data["flight_time_min"].apply(get_route_type)
data["time_band"]        = data["dep_hour_utc"].astype(int).apply(get_time_band)
data["arrival_hour_utc"] = data.apply(
    lambda r: get_arrival_hour(int(r["dep_hour_utc"]), r["flight_time_min"]), axis=1
)

meal_overlaps = data.apply(
    lambda r: get_meal_overlaps(int(r["dep_hour_utc"]), int(r["arrival_hour_utc"])),
    axis=1, result_type="expand"
)
meal_overlaps.columns = ["breakfast_overlap", "lunch_overlap", "dinner_overlap"]
data = pd.concat([data, meal_overlaps], axis=1)

data["overnight_flag"] = data.apply(
    lambda r: get_overnight_flag(int(r["dep_hour_utc"]), int(r["arrival_hour_utc"])), axis=1
)

airline_info_df = data["airline_code"].apply(get_airline_info).apply(pd.Series)
data = pd.concat([data, airline_info_df], axis=1)

data["expected_service_level"] = data.apply(
    lambda r: get_expected_service_level(
        r["airline_type"], r["distance_band"], r["lunch_overlap"], r["dinner_overlap"]
    ), axis=1
)
data["recommended_meal_units"] = data.apply(calculate_recommended_meal_units, axis=1)

print("\nSample with engineered features:")
print(data[["airline_code", "flight_time_min", "distance_band", "route_type",
            "time_band", "airline_type", "expected_service_level",
            "recommended_meal_units"]].head())


# =========================================================
# 6. FEATURES & TARGET
#    No airport codes — model is generalisable beyond LEMD
# =========================================================

FEATURE_COLS = [
    "airline_code",
    "flight_time_min", "dep_hour_utc", "dep_dow", "estimated_passengers",
    "distance_band", "time_band", "breakfast_overlap", "lunch_overlap",
    "dinner_overlap", "overnight_flag", "airline_type", "catering_model",
    "route_type", "expected_service_level"
]

CAT_COLS = [
    "airline_code",
    "distance_band", "time_band", "airline_type", "catering_model",
    "route_type", "expected_service_level"
]

NUM_COLS = [
    "flight_time_min", "dep_hour_utc", "dep_dow", "estimated_passengers",
    "breakfast_overlap", "lunch_overlap", "dinner_overlap", "overnight_flag"
]

X = data[FEATURE_COLS].copy()
y = data["recommended_meal_units"].copy()


# =========================================================
# 7. TRAIN / TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# =========================================================
# 8. PREPROCESSING
# =========================================================

preprocessor = ColumnTransformer(transformers=[
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ]), NUM_COLS),
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), CAT_COLS)
])


# =========================================================
# 9. EVALUATION  (RMSE only, per supervisor feedback)
# =========================================================

def evaluate_model(name, pipeline):
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    print(f"  {name:30s}  RMSE: {rmse:.3f}")
    return {"Model": name, "RMSE": round(rmse, 3), "pipeline": pipeline}


# =========================================================
# 10. TRAIN THREE MODELS
# =========================================================

print("\n" + "="*50)
print("MODEL TRAINING")
print("="*50)

dummy_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DummyRegressor(strategy="mean"))
])

tree_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", DecisionTreeRegressor(max_depth=2, random_state=42))
])

rf_pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    ))
])

r_dummy = evaluate_model("DummyRegressor",      dummy_pipeline)
r_tree  = evaluate_model("DecisionTree_depth2", tree_pipeline)
r_rf    = evaluate_model("RandomForest",        rf_pipeline)


# =========================================================
# 11. COMPARISON TABLE  (RMSE only)
# =========================================================

results_df = pd.DataFrame([
    {"Model": r["Model"], "RMSE": r["RMSE"]}
    for r in [r_dummy, r_tree, r_rf]
])

print("\n" + "="*50)
print("MODEL COMPARISON — RMSE (lower is better)")
print("="*50)
print(results_df.to_string(index=False))

results_df.to_csv("model_comparison.csv", index=False)
print("\nSaved: model_comparison.csv")


# =========================================================
# 12. SAVE BEST MODEL
# =========================================================

joblib.dump(r_rf["pipeline"], "meal_units_model.pkl")
print("Saved: meal_units_model.pkl  [RandomForest, no airport features]")


# =========================================================
# 13. EXPORT DECISION TREE FOR INTERPRETABILITY
# =========================================================

ohe = tree_pipeline.named_steps["preprocessor"] \
                   .named_transformers_["cat"] \
                   .named_steps["onehot"]
all_feature_names = NUM_COLS + list(ohe.get_feature_names_out(CAT_COLS))

export_graphviz(
    tree_pipeline.named_steps["model"],
    out_file="decision_tree_depth2.dot",
    feature_names=all_feature_names,
    filled=True, rounded=True, special_characters=True
)
os.system("dot -Tpng decision_tree_depth2.dot -o decision_tree_depth2.png")
if os.path.exists("decision_tree_depth2.png"):
    print("Saved: decision_tree_depth2.png")
else:
    print("Graphviz not found. Run manually:")
    print("  dot -Tpng decision_tree_depth2.dot -o decision_tree_depth2.png")


# =========================================================
# 14. FEATURE IMPORTANCE PLOT  (Random Forest)
# =========================================================

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

ohe_rf = rf_pipeline.named_steps["preprocessor"] \
                    .named_transformers_["cat"] \
                    .named_steps["onehot"]
rf_feature_names = NUM_COLS + list(ohe_rf.get_feature_names_out(CAT_COLS))

importances = rf_pipeline.named_steps["model"].feature_importances_
importance_df = (
    pd.DataFrame({"feature": rf_feature_names, "importance": importances})
    .sort_values("importance", ascending=False)
    .head(15)
    .sort_values("importance")  # ascending for horizontal bar
    .reset_index(drop=True)
)

# --- clean up feature names for display ---
def clean_name(name):
    replacements = {
        "expected_service_level_": "service: ",
        "airline_type_": "airline: ",
        "catering_model_": "catering: ",
        "distance_band_": "distance: ",
        "time_band_": "time: ",
        "route_type_": "route: ",
        "airline_code_": "code: ",
    }
    for k, v in replacements.items():
        if name.startswith(k):
            return v + name[len(k):]
    return name.replace("_", " ")

importance_df["label"] = importance_df["feature"].apply(clean_name)

# --- color gradient: low importance = light blue, high = deep navy ---
cmap = LinearSegmentedColormap.from_list(
    "importance", ["#a8d8ea", "#0077b6", "#03045e"]
)
norm_vals = importance_df["importance"] / importance_df["importance"].max()
colors = [cmap(v) for v in norm_vals]

fig, ax = plt.subplots(figsize=(12, 8))
fig.patch.set_facecolor("#f8f9fa")
ax.set_facecolor("#f8f9fa")

bars = ax.barh(
    importance_df["label"],
    importance_df["importance"],
    color=colors,
    edgecolor="white",
    linewidth=0.6,
    height=0.65
)

# value labels at end of each bar
for bar, val in zip(bars, importance_df["importance"]):
    ax.text(
        bar.get_width() + importance_df["importance"].max() * 0.01,
        bar.get_y() + bar.get_height() / 2,
        f"{val:.4f}",
        va="center", ha="left",
        fontsize=8.5, color="#333333", fontweight="bold"
    )

# subtle vertical grid
ax.xaxis.grid(True, linestyle="--", alpha=0.4, color="#cccccc")
ax.set_axisbelow(True)

# remove spines
for spine in ["top", "right", "left"]:
    ax.spines[spine].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")

ax.set_xlabel("Feature Importance (mean decrease in impurity)",
              fontsize=11, color="#444444", labelpad=10)
ax.set_title(
    "Top 15 Feature Importances — Random Forest Catering Model",
    fontsize=14, fontweight="bold", color="#03045e", pad=18
)
ax.tick_params(axis="y", labelsize=10, colors="#333333")
ax.tick_params(axis="x", labelsize=9,  colors="#888888")

# subtitle
fig.text(
    0.13, 0.93,
    "Airport codes excluded · Model generalises beyond LEMD",
    fontsize=9, color="#888888", style="italic"
)

plt.tight_layout(rect=[0, 0, 1, 0.95])

os.makedirs("outputs/ml", exist_ok=True)
plt.savefig("outputs/ml/feature_importance_top15.png", dpi=180, bbox_inches="tight")
plt.close()
print("Saved: outputs/ml/feature_importance_top15.png")


# =========================================================
# 15. SAVE FINAL DATASET
# =========================================================

data.to_csv("flights_with_recommended_meal_units.csv", index=False)
print("Saved: flights_with_recommended_meal_units.csv")