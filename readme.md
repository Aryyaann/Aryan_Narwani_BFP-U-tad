# ✈️ Predicting Onboard Catering Demand in Commercial Aviation
### A Machine Learning Approach to Waste Reduction and Resource Optimisation

**Bachelor Final Project (TFG) — Software Engineering**  
**Student:** Aryan Haresh Narwani Daswani  
**Tutor:** Carl Mcbride Ellis  
**University:** Universidad Francisco de Vitoria  

---

## 📋 What is this project?

Airlines have to decide how much food and drink to load on each flight **before** the plane takes off — without knowing exactly how many passengers will eat. If they load too much, food gets wasted. If they load too little, passengers are unhappy.

This project builds a **machine learning model** that predicts how many catering units a flight will need, using only operational flight data (duration, departure time, airline type, etc.).

The data comes from **OpenSky Network** (real flight records from Madrid-Barajas Airport, LEMD) combined with a **synthetic catering demand layer** built from documented airline service logic, since real catering consumption data is not publicly available.

---

## 🗂️ Project structure

```
TFG/
│
├── batch_flights.py      # Step 1 — Pull flight data from OpenSky API
├── analysis.py           # Step 2 — Clean data and assign service levels
├── kpi_baseline.py       # Step 3 — Generate KPI tables
├── train_model.py        # Step 4 — Feature engineering + train ML models
├── predict.py            # Step 5 — Run a single flight prediction
├── prepare_ml_dataset.py # Helper — Prepare dataset for modelling
├── auth_opensky.py # Helper — OpenSky Authorization
├── .env                  # API credentials (not tracked in git)
└── README.md
```

---

## ⚙️ How it works — pipeline

```
OpenSky Network API
        │
        ▼
  batch_flights.py  →  opensky_flights_clean_LEMD_last30days.csv
        │
        ▼
    analysis.py     →  opensky_flights_LEMD_last30days_with_service.csv
        │
        ▼
  train_model.py    →  flights_with_recommended_meal_units.csv
        │              + meal_units_model.pkl
        │              + decision_tree_depth2.png
        │              + feature_importance_top15.png
        ▼
    predict.py      →  Single flight prediction (interactive CLI)
```

**Total dataset:** ~26,348 flights · 20+ features · 30 days of real data from LEMD

---

## 🤖 Models trained

| Model | RMSE | Notes |
|---|---|---|
| DummyRegressor | 40.501 | Baseline — predicts the mean for everything |
| DecisionTree (depth 2) | 16.800 | Simple and interpretable |
| **RandomForest** | **4.502** | **Selected model — best performance** |

The Random Forest achieves an **89% reduction in error** compared to the baseline.

---

## 🔑 Most important features

The top drivers of catering demand prediction (from feature importance analysis):

1. `flight_time_min` — 0.6477 (by far the most important)
2. `service: full_meal` — 0.1491
3. `service: light_meal` — 0.0658
4. `estimated_passengers` — 0.0291
5. `airline: full_service` — 0.0278

> Airport codes are **excluded** from the model on purpose — this makes the model generalisable to any airport, not just LEMD.

---

## 📦 Requirements

Python 3.9+

```
pandas
numpy
scikit-learn
joblib
matplotlib
python-dotenv
requests
```

Install everything with:

```bash
pip install -r requirements.txt
```

> If you are using the virtual environment from the project:
> ```bash
> source tfgvenv/bin/activate   # Mac/Linux
> tfgvenv\Scripts\activate      # Windows
> ```

---

## 🔐 API credentials

You need an OpenSky Network account to pull flight data.

1. Create a free account at https://opensky-network.org
2. Create a `.env` file in the project root:

```
OPENSKY_USERNAME=your_username
OPENSKY_PASSWORD=your_password
```

The `.env` file is listed in `.gitignore` and will not be uploaded to GitHub.

---

## 🚀 How to run

### Step 1 — Pull flight data from OpenSky

```bash
python batch_flights.py
```

Pulls ~30 days of departure data from LEMD. Takes a few minutes depending on the API.

### Step 2 — Clean and assign service levels

```bash
python analysis.py
```

Cleans the data, assigns service levels (`buy_on_board`, `snack`, `1_meal`, `2_meals`), and generates KPI tables.

### Step 3 — Generate KPI baselines (optional)

```bash
python kpi_baseline.py
```

Exports route and airline KPI tables to `outputs/kpis/`.

### Step 4 — Train the models

```bash
python train_model.py
```

Does feature engineering, adds the synthetic demand layer, trains 3 models, exports:
- `meal_units_model.pkl` — the trained Random Forest
- `decision_tree_depth2.png` — visual of the simple tree
- `outputs/ml/feature_importance_top15.png` — feature importance chart
- `model_comparison.csv` — RMSE results

### Step 5 — Run a single prediction

```bash
python predict.py
```

Interactive. You enter:
- Airline code (e.g. `IBE`, `RYR`, `VLG`)
- Flight duration in minutes
- Departure hour UTC (0–23)
- Day of week (0 = Monday, 6 = Sunday)
- Estimated passengers

Example output:
```
--- PREDICTION RESULT ---
  Airline type          : full_service
  Catering model        : mixed
  Distance band         : 2-4h
  Route type            : intercontinental
  Time band             : overnight
  Expected service      : light_meal

  Recommended meal units: 43
```

---

## 📊 What is a "meal unit"?

A **meal unit** is one onboard service unit. Depending on the `expected_service_level`, it can represent a drink, a snack, or a full meal. The model predicts how many units to load per flight so that service needs are covered without excessive overloading.

Service levels used:

| Level | Typical context |
|---|---|
| `drink_only` | Very short flights (<1h), all airline types |
| `snack` | Short flights, low-cost carriers |
| `light_meal` | Medium flights, non-meal-window departure |
| `full_meal` | Medium/long flights overlapping lunch or dinner |
| `two_services` | Long-haul (6–10h) |
| `three_services` | Ultra long-haul (>10h) |

---

## 🏗️ Synthetic data disclaimer

Because **real airline catering consumption data is not publicly available**, the target variable (`recommended_meal_units`) was constructed synthetically using:

- Documented airline service logic
- Multiplicative adjustment factors (consumption, service intensity, time of day, route type, airline type)
- A controlled noise component to simulate real operational variability

This is consistent with prior academic work in the field (Aghazadeh, 2025; Hast, 2019). The project is an **academic proof of concept**, not a production forecasting tool.

---

## 📚 Key references

- van der Walt & Bean (2022). *Inventory management for the in-flight catering industry.* Computers & Industrial Engineering. doi: 10.1016/j.cie.2021.107914
- Hast (2019). *Evaluation of ML algorithms for in-flight meal demand prediction.* KTH thesis.
- Aghazadeh (2025). *Machine learning-based inflight food waste prediction.* JASS. doi: 10.52995/jass.1536614
- Schäfer et al. (2014). *Bringing up OpenSky.* IPSN. doi: 10.1109/IPSN.2014.6846743
- Rajaratnam & Sunmola (2021). *Supply chain management in airline catering.* IEOM Rome.

---

## 📝 License

This project was developed as a Bachelor Final Project (TFG) for academic purposes only.  
Not licensed for commercial use.

---