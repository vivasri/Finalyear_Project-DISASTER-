# CLIMATO.AI — AI-Driven Climate Risk Forecasting, Flood Prediction & Landslide Risk Assessment

**Tagline:** *Predict Today. Protect Tomorrow.*

CLIMATO.AI is a full-stack web platform combining meteorological intelligence, geospatial mapping, SQLite telemetry persistence, and leak-free Scikit-learn Random Forest classification pipelines to assess **Flood Risk**, **Landslide Risk**, and **Heavy Rainfall Hazards** across Indian cities and terrain zones.

---

## 1. Complete Project Structure

```text
DISASTER/
├── backend/
│   ├── __init__.py
│   ├── config.py              # Environment, paths & Flask configuration
│   ├── db.py                  # SQLite schema (8 relational tables) & helpers
│   ├── auth.py                # Password hashing, registration, login & RBAC guards
│   ├── ml_engine.py           # Dynamic schema inspector, RF training & prediction engine
│   ├── sample_datasets.py     # Verified Indian city coordinates & demo CSV generator
│   ├── weather_service.py     # OpenWeatherMap integration & transparent demo mode
│   └── routes.py              # Flask application factory, views & REST APIs
│
├── templates/
│   ├── base.html              # Shared dark navy/cyan glassmorphic shell & navbar
│   ├── landing.html           # Commercial landing page with animated weather hero
│   ├── login.html             # User sign-in page
│   ├── register.html          # Account registration page
│   ├── admin_login.html       # Restricted Admin ML Studio login
│   ├── admin_dashboard.html   # Dataset upload, preview, stats & ML training center
│   ├── dashboard.html         # User dashboard & interactive Leaflet GIS risk map
│   ├── flood_prediction.html  # Flood predictor with Chart.js probability gauge
│   ├── landslide_prediction.html # Landslide predictor with slope & soil inputs
│   ├── weather.html           # Weather intelligence & 5-day forecast center
│   ├── analytics.html         # Chart.js model performance & prediction analytics
│   ├── charts.html            # Historical IMD annual & monthly rainfall charts
│   ├── alerts.html            # Green/Yellow/Orange/Red alert & notification center
│   └── profile.html           # User profile settings & activity audit log
│
├── static/
│   ├── css/style.css          # Dark navy/charcoal glassmorphism & animations
│   └── images/climato_logo.svg # Original CLIMATO.AI vector emblem
│
├── database/                  # SQLite database (climato_ai.db created by init_db.py)
├── uploads/                   # Admin-uploaded CSV/Excel training datasets
├── trained_models/            # Serialized Random Forest pipelines (.joblib)
├── data/
│   ├── raw/                   # Historical IMD & regional climate datasets
│   └── climato_samples/       # Generated sample demo flood & landslide CSVs
├── tests/
│   └── test_climato.py        # End-to-end integration & branding verification tests
│
├── init_db.py                 # Database bootstrap & secure admin setup script
├── run.py                     # Flask application entrypoint
├── .env.example               # Template for secrets & OpenWeatherMap API key
├── requirements.txt           # Python dependencies
└── README.md                  # Setup, ML workflow & operations documentation
```

*(Existing Tamil Nadu Streamlit prototype modules in `src/` and `app/streamlit_app.py` remain preserved alongside CLIMATO.AI.)*

---

## 2. Installation Instructions

1. **Create and activate a Python 3.11+ virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **Install required dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```
3. **Configure environment variables:**
   Copy `.env.example` to `.env` and set a strong `FLASK_SECRET_KEY` (and optional `OPENWEATHER_API_KEY`):
   ```powershell
   Copy-Item .env.example .env
   ```

---

## 3. Commands to Run the Application

1. **Initialize SQLite database and create the default Admin account:**
   ```powershell
   python init_db.py
   ```
   *(If `CLIMATO_ADMIN_PASSWORD` is not set in `.env`, `init_db.py` prints a secure one-time generated admin password once to the console. Or pass `--admin-password "<your-password>"`.)*

2. **Start the CLIMATO.AI Flask web server:**
   ```powershell
   python run.py
   ```

3. **Open in browser:**
   ```text
   http://localhost:5000
   ```

---

## 4. Admin Login Setup Instructions

No production password is ever hardcoded in source code. To configure or reset your Admin credentials cleanly:

```powershell
# Option A: Set via environment / .env before running init_db.py
$env:CLIMATO_ADMIN_PASSWORD = "YourStrongAdminPassword!1"
python init_db.py

# Option B: Reset an existing admin password safely via CLI
python init_db.py --reset-admin --admin-password "YourNewStrongPassword!1"
```

Sign in at **`http://localhost:5000/admin/login`**.

---

## 5. Instructions for Uploading Datasets

1. Sign in to **Admin ML Studio** (`/admin`).
2. Select either **Option 1: Flood Dataset** or **Option 2: Landslide Dataset**.
3. Upload a `.csv`, `.xlsx`, or `.xls` file (e.g., `data/raw/Sub_Division_IMD_2017.xlsx` or custom hydrological/geotechnical records), **or** click **Load Sample Demo CSV** to inspect the included demonstration dataset.
4. Review the automatic **Dataset Preview** table, detected column badges, per-column missing-value counts, and summary statistics (`mean`, `min`, `max`, `std`).

---

## 6. Instructions for Training ML Models

1. After uploading/loading a dataset in Admin Studio, click **Train Flood ML Model** or **Train Landslide ML Model**.
2. The backend (`backend/ml_engine.py`) dynamically selects predictive features, splits data 80/20 into training and testing folds without data leakage, imputes missing values strictly from training statistics, and fits a `RandomForestClassifier`.
3. Verify the real evaluation card: **Status (`Completed`)**, **Dataset Records**, **Accuracy**, **Precision**, **Recall**, **F1 Score**, and **2×2 Confusion Matrix**.
4. Trained models are saved to `trained_models/<domain>_rf_model.joblib` and immediately used across the **Dashboard**, **Flood Prediction**, and **Landslide Prediction** pages.

---

## 7. Instructions for Configuring the Weather API

1. Sign up for a free API key at [OpenWeatherMap](https://openweathermap.org/).
2. Add your key to `.env` (never commit `.env` to Git):
   ```env
   OPENWEATHER_API_KEY=your_openweathermap_api_key_here
   ```
3. Restart `python run.py`. Weather requests are executed **strictly server-side** in `backend/weather_service.py` so the API key is never exposed in frontend code.
4. When no API key is configured, CLIMATO.AI clearly runs in **Simulated Demo Mode** and labels all weather metrics and forecasts accordingly.

---

## 8. Running Automated Tests

```powershell
python -m unittest tests/test_climato.py -v
```
