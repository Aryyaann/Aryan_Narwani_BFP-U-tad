import pandas as pd
import requests
from datetime import datetime, timezone, timedelta

from auth_opensky import get_oauth_token

BASE = "https://opensky-network.org/api"
AIRPORT = "LEMD"
DAYS_BACK = 30 

def utc_day_window(day: datetime.date):
    begin_dt = datetime(day.year, day.month, day.day, 0, 0, 0, tzinfo=timezone.utc)
    end_dt   = datetime(day.year, day.month, day.day, 23, 59, 59, tzinfo=timezone.utc)
    return int(begin_dt.timestamp()), int(end_dt.timestamp())

def fetch(endpoint: str, params: dict, token: str):
    url = f"{BASE}{endpoint}"
    headers = {"Authorization": f"Bearer {token}", "User-Agent": "TFG-OpenSky-Client/1.0"}
    r = requests.get(url, params=params, headers=headers, timeout=60)
    if r.status_code == 404:
        return []
    r.raise_for_status()
    return r.json()

def clean_flights_df(df: pd.DataFrame, flight_date: str, direction: str):
    if df.empty:
        return df

    if "callsign" in df.columns:
        df["callsign"] = df["callsign"].fillna("").astype(str).str.strip()

    for col in ["firstSeen", "lastSeen"]:
        if col in df.columns:
            df[col + "_utc"] = pd.to_datetime(df[col], unit="s", utc=True, errors="coerce")

    if "firstSeen" in df.columns and "lastSeen" in df.columns:
        df["flight_time_min"] = ((df["lastSeen"] - df["firstSeen"]) / 60).round(1)

    df["flight_date"] = flight_date
    df["direction"] = direction
    return df

if __name__ == "__main__":
    token = get_oauth_token()
    print("Token OK. Length:", len(token))

    rows = []
    today_utc = datetime.now(timezone.utc).date()

    for i in range(1, DAYS_BACK + 1):
        day = today_utc - timedelta(days=i)  # días PASADOS
        day_str = str(day)
        begin, end = utc_day_window(day)

        dep = fetch("/flights/departure", {"airport": AIRPORT, "begin": begin, "end": end}, token)
        arr = fetch("/flights/arrival", {"airport": AIRPORT, "begin": begin, "end": end}, token)

        dep_df = clean_flights_df(pd.DataFrame(dep), day_str, "departure")
        arr_df = clean_flights_df(pd.DataFrame(arr), day_str, "arrival")

        if not dep_df.empty:
            rows.append(dep_df)
        if not arr_df.empty:
            rows.append(arr_df)

        print(f"{day_str}: departures={len(dep_df)} arrivals={len(arr_df)}")

    if not rows:
        raise SystemExit("No data collected. Try fewer days or another airport.")

    all_df = pd.concat(rows, ignore_index=True)

    useful_cols = [
        "flight_date","direction","icao24","callsign",
        "estDepartureAirport","estArrivalAirport",
        "firstSeen","firstSeen_utc","lastSeen","lastSeen_utc",
        "flight_time_min"
    ]
    useful_cols = [c for c in useful_cols if c in all_df.columns]
    all_df = all_df[useful_cols].copy()

    all_df["airline_code"] = all_df["callsign"].fillna("").astype(str).str.strip().str[:3]
    all_df["dep_time_utc"] = pd.to_datetime(all_df["firstSeen"], unit="s", utc=True, errors="coerce")
    all_df["dep_hour_utc"] = all_df["dep_time_utc"].dt.hour
    all_df["dep_dow"] = all_df["dep_time_utc"].dt.dayofweek  # 0=Mon ... 6=Sun

    all_df.drop_duplicates(subset=["icao24","callsign","firstSeen","lastSeen","direction"], inplace=True)

    out = f"opensky_flights_clean_{AIRPORT}_last{DAYS_BACK}days.csv"
    all_df.to_csv(out, index=False)
    print("\nSaved:", out)
    print(all_df.head(10).to_string(index=False))