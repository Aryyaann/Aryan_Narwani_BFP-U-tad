import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("opensky_flights_clean_LEMD_last30days.csv")

# Remove rows without departure/arrival airport
df = df.dropna(subset=["estDepartureAirport", "estArrivalAirport"])

# Remove same-airport cases (e.g. LEMD->LEMD)
df = df[df["estDepartureAirport"] != df["estArrivalAirport"]]

# Remove duration outliers
df = df[(df["flight_time_min"] >= 10) & (df["flight_time_min"] <= 600)]

print("After cleaning:", df.shape)

LCC_SET = {
    "RYR",  # Ryanair
    "EZY",  # easyJet
    "VLG",  # Vueling
    "WZZ",  # Wizz Air
    "NAX",  # Norwegian
    "TVF",  # Transavia France
}

def base_service(minutes: float) -> str:
    if minutes < 120:  return "snack"
    elif minutes < 300: return "1_meal"
    else:               return "2_meals"

df["service_level"] = df["flight_time_min"].apply(base_service)

if "airline_code" in df.columns:
    mask_lcc = df["airline_code"].isin(LCC_SET) & (df["flight_time_min"] < 300)
    df.loc[mask_lcc, "service_level"] = "buy_on_board"

unit_map = {"buy_on_board": 0.5, "snack": 1.0, "1_meal": 2.0, "2_meals": 3.0}
df["service_units"] = df["service_level"].map(unit_map)

# Route column for operational analysis only
df["route"] = df["estDepartureAirport"] + "->" + df["estArrivalAirport"]


print("\nService level distribution:")
print(df["service_level"].value_counts(dropna=False))

print("\nTop routes (flight count):")
print(df["route"].value_counts().head(15))

print("\nTop routes by total service_units (operational catering load):")
top_routes_load = (
    df.groupby(["direction", "route"], dropna=False)
      .agg(flights=("route", "size"),
           avg_time=("flight_time_min", "mean"),
           total_units=("service_units", "sum"),
           avg_units=("service_units", "mean"))
      .sort_values("total_units", ascending=False)
      .head(15)
)
print(top_routes_load)

if "airline_code" in df.columns:
    print("\nTop airlines by total service_units:")
    top_airlines_load = (
        df.groupby("airline_code", dropna=False)
          .agg(flights=("airline_code", "size"),
               avg_time=("flight_time_min", "mean"),
               total_units=("service_units", "sum"),
               avg_units=("service_units", "mean"))
          .sort_values("total_units", ascending=False)
          .head(15)
    )
    print(top_airlines_load)

if "dep_hour_utc" in df.columns:
    print("\nBy departure hour (UTC):")
    by_hour = (
        df.groupby("dep_hour_utc", dropna=False)
          .agg(flights=("dep_hour_utc", "size"),
               total_units=("service_units", "sum"),
               avg_units=("service_units", "mean"))
          .sort_index()
    )
    print(by_hour.head(24))

# Outputs
df.to_csv("opensky_flights_LEMD_last30days_cleaned.csv", index=False)
print("\nSaved: opensky_flights_LEMD_last30days_cleaned.csv")

df.to_csv("opensky_flights_LEMD_last30days_with_service.csv", index=False)
print("Saved: opensky_flights_LEMD_last30days_with_service.csv")

# --- Plots ---

top_routes_plot = (
    df.groupby("route")
      .agg(total_units=("service_units", "sum"))
      .sort_values("total_units", ascending=False)
      .head(10)
)

plt.figure(figsize=(10, 6))
top_routes_plot["total_units"].sort_values().plot(kind="barh")
plt.title("Top Routes by Catering Load (Service Units) — Operational View")
plt.xlabel("Total Service Units")
plt.ylabel("Route")
plt.tight_layout()
plt.savefig("fig_routes_catering_load.png")
# plt.show()

if "airline_code" in df.columns:
    top_airlines_plot = (
        df.groupby("airline_code")
          .agg(total_units=("service_units", "sum"))
          .sort_values("total_units", ascending=False)
          .head(10)
    )

    plt.figure(figsize=(10, 6))
    top_airlines_plot["total_units"].sort_values().plot(kind="barh")
    plt.title("Top Airlines by Catering Load (Service Units)")
    plt.xlabel("Total Service Units")
    plt.ylabel("Airline")
    plt.tight_layout()
    plt.savefig("fig_airlines_catering_load.png")
    # plt.show()

if "dep_hour_utc" in df.columns:
    by_hour_plot = (
        df.groupby("dep_hour_utc")
          .agg(total_units=("service_units", "sum"))
    )

    plt.figure(figsize=(10, 6))
    by_hour_plot.plot(kind="bar")
    plt.title("Catering Load by Departure Hour (UTC)")
    plt.xlabel("Departure Hour")
    plt.ylabel("Total Service Units")
    plt.tight_layout()
    plt.savefig("fig_catering_by_hour.png")
    # plt.show()