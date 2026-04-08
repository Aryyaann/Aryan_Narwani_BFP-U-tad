import pandas as pd
import numpy as np
from pathlib import Path

# -------------------------
# Paths
# -------------------------
INPUT_CSV = Path("opensky_flights_LEMD_last30days_with_service.csv")

OUT_DIR = Path("outputs") / "kpis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

OUT_KPI_ROUTES   = OUT_DIR / "kpi_routes_top20.csv"
OUT_KPI_AIRLINES = OUT_DIR / "kpi_airlines_top20.csv"
OUT_KPI_HOURS    = OUT_DIR / "kpi_hours.csv"
OUT_WHERE_ROUTES   = OUT_DIR / "where_to_cut_routes_top20.csv"
OUT_WHERE_AIRLINES = OUT_DIR / "where_to_cut_airlines_top15.csv"

# -------------------------
# Load
# -------------------------
df = pd.read_csv(INPUT_CSV)

# Route column for operational KPI grouping only
# (not used as a feature in the ML model)
if "route" not in df.columns:
    df["route"] = df["estDepartureAirport"] + "->" + df["estArrivalAirport"]

df["baseline_units"] = df["service_units"].astype(float)

# -------------------------
# Helpers
# -------------------------
def kpi_with_mix(group_cols, top_n=20, sort_by="total_units"):
    g = df.groupby(group_cols, dropna=False)

    base = (
        g.agg(
            flights=("baseline_units", "size"),
            avg_time=("flight_time_min", "mean"),
            p90_time=("flight_time_min", lambda x: np.percentile(x, 90)),
            total_units=("baseline_units", "sum"),
            avg_units=("baseline_units", "mean"),
        )
        .reset_index()
    )

    mix = (
        df.pivot_table(
            index=group_cols,
            columns="service_level",
            values="baseline_units",
            aggfunc="size",
            fill_value=0
        )
    )

    mix_pct = mix.div(mix.sum(axis=1), axis=0).add_prefix("pct_").reset_index()
    out = base.merge(mix_pct, on=group_cols, how="left")
    out = out.sort_values(sort_by, ascending=False).head(top_n)
    return out

def add_opportunity_score(kpi_df):
    k = kpi_df.copy()
    for col in ["pct_2_meals", "pct_1_meal", "pct_snack", "pct_buy_on_board"]:
        if col not in k.columns:
            k[col] = 0.0

    k["opportunity_score"] = (
        k["total_units"] *
        (1 + 1.5 * k["pct_2_meals"] + 0.5 * k["pct_1_meal"]) *
        (1 - 0.7 * k["pct_buy_on_board"])
    )
    return k

# -------------------------
# Validate required columns
# -------------------------
required_cols = {"service_level", "service_units", "flight_time_min"}
missing = required_cols - set(df.columns)
if missing:
    raise ValueError(f"Missing required columns in CSV: {missing}")

# -------------------------
# KPI tables
# -------------------------

# Routes — grouped for operational insight, not ML input
if "direction" in df.columns:
    kpi_routes = kpi_with_mix(["direction", "route"], top_n=20, sort_by="total_units")
else:
    kpi_routes = kpi_with_mix(["route"], top_n=20, sort_by="total_units")

# Airlines
kpi_airlines = (
    kpi_with_mix(["airline_code"], top_n=20, sort_by="total_units")
    if "airline_code" in df.columns else pd.DataFrame()
)

# Hours
kpi_hours = (
    kpi_with_mix(["dep_hour_utc"], top_n=24, sort_by="dep_hour_utc")
    if "dep_hour_utc" in df.columns else pd.DataFrame()
)

# -------------------------
# Save KPIs
# -------------------------
kpi_routes.to_csv(OUT_KPI_ROUTES, index=False)
print("Saved:", OUT_KPI_ROUTES)

if not kpi_airlines.empty:
    kpi_airlines.to_csv(OUT_KPI_AIRLINES, index=False)
    print("Saved:", OUT_KPI_AIRLINES)
else:
    print("Skipped airlines KPI (no airline_code column).")

if not kpi_hours.empty:
    kpi_hours.to_csv(OUT_KPI_HOURS, index=False)
    print("Saved:", OUT_KPI_HOURS)
else:
    print("Skipped hours KPI (no dep_hour_utc column).")

# -------------------------
# Where to cut
# -------------------------
where_routes = (
    add_opportunity_score(kpi_routes)
    .sort_values("opportunity_score", ascending=False)
    .head(20)
)
where_routes.to_csv(OUT_WHERE_ROUTES, index=False)
print("Saved:", OUT_WHERE_ROUTES)

if not kpi_airlines.empty:
    where_airlines = (
        add_opportunity_score(kpi_airlines)
        .sort_values("opportunity_score", ascending=False)
        .head(15)
    )
    where_airlines.to_csv(OUT_WHERE_AIRLINES, index=False)
    print("Saved:", OUT_WHERE_AIRLINES)
else:
    print("Skipped where-to-cut airlines (no airline_code KPI).")

print("\nDone.")