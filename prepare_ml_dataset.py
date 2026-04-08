import pandas as pd

INPUT = "opensky_flights_LEMD_last30days_with_service.csv"
OUTPUT = "outputs/ml/ml_dataset.csv"

df = pd.read_csv(INPUT)

# features for ML
cols = [
    "flight_time_min",
    "airline_code",
    "route",
    "dep_hour_utc",
    "dep_dow",
    "service_units"
]

df_ml = df[cols].dropna()

print("ML dataset shape:", df_ml.shape)

df_ml.to_csv(OUTPUT, index=False)

print("Saved:", OUTPUT)