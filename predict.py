import pandas as pd
import joblib

model = joblib.load("meal_units_model.pkl")

print("\n--- CATERING PREDICTION ---")
print("(Model generalises beyond LEMD — no airport codes required)\n")

airline_code         = input("Airline code (e.g. IBE, RYR, VLG): ").strip().upper()
flight_time_min      = float(input("Flight duration in minutes: ").strip())
dep_hour_utc         = float(input("Departure hour UTC (0-23): ").strip())
dep_dow              = float(input("Day of week (0=Monday ... 6=Sunday): ").strip())
estimated_passengers = int(input("Estimated passengers: ").strip())


def get_distance_band(minutes):
    if minutes < 60:    return "<1h"
    elif minutes < 120: return "1-2h"
    elif minutes < 240: return "2-4h"
    elif minutes < 360: return "4-6h"
    elif minutes < 600: return "6-10h"
    else:               return ">10h"

def get_route_type(minutes):
    """Inferred from duration — no airport codes needed."""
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

def get_airline_info(code):
    airline_map = {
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
    return airline_map.get(code, {"airline_type": "hybrid", "catering_model": "mixed"})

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


distance_band    = get_distance_band(flight_time_min)
route_type       = get_route_type(flight_time_min)
time_band        = get_time_band(int(dep_hour_utc))
arrival_hour_utc = get_arrival_hour(int(dep_hour_utc), flight_time_min)

breakfast_overlap, lunch_overlap, dinner_overlap = get_meal_overlaps(
    int(dep_hour_utc), int(arrival_hour_utc)
)
overnight_flag = get_overnight_flag(int(dep_hour_utc), int(arrival_hour_utc))

airline_info   = get_airline_info(airline_code)
airline_type   = airline_info["airline_type"]
catering_model = airline_info["catering_model"]

expected_service_level = get_expected_service_level(
    airline_type, distance_band, lunch_overlap, dinner_overlap
)


input_df = pd.DataFrame([{
    "airline_code":          airline_code,
    "flight_time_min":       flight_time_min,
    "dep_hour_utc":          dep_hour_utc,
    "dep_dow":               dep_dow,
    "estimated_passengers":  estimated_passengers,
    "distance_band":         distance_band,
    "time_band":             time_band,
    "breakfast_overlap":     breakfast_overlap,
    "lunch_overlap":         lunch_overlap,
    "dinner_overlap":        dinner_overlap,
    "overnight_flag":        overnight_flag,
    "airline_type":          airline_type,
    "catering_model":        catering_model,
    "route_type":            route_type,
    "expected_service_level": expected_service_level,
}])

prediction = model.predict(input_df)[0]

print("\n--- PREDICTION RESULT ---")
print(f"  Airline type          : {airline_type}")
print(f"  Catering model        : {catering_model}")
print(f"  Distance band         : {distance_band}")
print(f"  Route type            : {route_type}")
print(f"  Time band             : {time_band}")
print(f"  Expected service      : {expected_service_level}")
print(f"\n  Recommended meal units: {round(prediction)}")