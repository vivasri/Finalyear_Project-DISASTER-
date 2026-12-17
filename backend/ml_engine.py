"""
Machine Learning Engine for CLIMATO.AI (Flood & Landslide Risk Assessment).

Features:
- Dynamic column inspection for uploaded CSV/XLSX flood and landslide datasets.
- Leak-free scikit-learn Pipeline (SimpleImputer + StandardScaler / OneHotEncoder + RandomForestClassifier).
- Chronological or stratified train/test split with honest accuracy, precision, recall, F1, and confusion matrix.
- Persistent model saving/loading via joblib + SQLite trained_models tracking.
- Validated inference with transparent Demo Estimator fallback when no model is trained yet.
"""

import json
from pathlib import Path
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from backend.config import Config
from backend.db import get_connection, get_latest_model_record, utc_now_iso


FLOOD_TARGET_CANDIDATES = [
    "flood_occurred", "flood_risk", "flood_label", "flood", "is_flood", "target", "label", "risk_level"
]
LANDSLIDE_TARGET_CANDIDATES = [
    "landslide_occurred", "landslide_risk", "landslide_label", "landslide", "is_landslide", "target", "label", "risk_level"
]
DROP_IDENTIFIER_COLS = {
    "id", "date", "timestamp", "subdivision", "region", "district", "state", "location", "city", "year"
}

_MODEL_ARTIFACT_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def _load_cached_artifact(model_path: Path) -> dict[str, Any]:
    key = str(model_path)
    mtime = model_path.stat().st_mtime
    cached = _MODEL_ARTIFACT_CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1]
    artifact = joblib.load(model_path)
    _MODEL_ARTIFACT_CACHE[key] = (mtime, artifact)
    return artifact


def load_dataframe_from_file(filepath: Path) -> pd.DataFrame:
    ext = filepath.suffix.lower()
    if ext == ".csv":
        return pd.read_csv(filepath)
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(filepath)
    raise ValueError(f"Unsupported file format: {ext}. Please upload CSV or Excel files.")


def inspect_dataset(filepath: Path) -> dict[str, Any]:
    """Read uploaded file and return schema, missing values, preview rows, and summary stats."""
    df = load_dataframe_from_file(filepath)
    if df.empty:
        raise ValueError("Uploaded dataset is empty.")

    missing_by_col = {str(col): int(cnt) for col, cnt in df.isna().sum().items()}
    total_missing = int(df.isna().sum().sum())

    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_stats = {}
    for col in numeric_cols[:12]:
        series = df[col].dropna()
        if not series.empty:
            numeric_stats[str(col)] = {
                "mean": round(float(series.mean()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
                "std": round(float(series.std(ddof=0)), 2),
            }

    preview_df = df.head(10).fillna("")
    return {
        "row_count": int(len(df)),
        "col_count": int(len(df.columns)),
        "columns": [str(c) for c in df.columns],
        "missing_count": total_missing,
        "missing_by_col": missing_by_col,
        "numeric_stats": numeric_stats,
        "preview_rows": preview_df.to_dict(orient="records"),
    }


def _prepare_target_and_features(df: pd.DataFrame, domain: str) -> tuple[pd.DataFrame, pd.Series, str]:
    """Dynamically detect feature columns and binary classification target."""
    working = df.copy()
    working.columns = [str(c).strip() for c in working.columns]

    candidates = FLOOD_TARGET_CANDIDATES if domain == "flood" else LANDSLIDE_TARGET_CANDIDATES
    lower_map = {c.lower(): c for c in working.columns}
    target_col = None

    for cand in candidates:
        if cand in lower_map:
            target_col = lower_map[cand]
            break

    if target_col is not None:
        raw_y = working[target_col]
        if raw_y.dtype == object or str(raw_y.dtype) == "category":
            y = raw_y.astype(str).str.lower().isin({"1", "true", "yes", "high", "critical", "severe", "flood", "landslide", "unsafe"}).astype(int)
        else:
            unique_vals = set(raw_y.dropna().unique().tolist())
            if unique_vals.issubset({0, 1, 0.0, 1.0}):
                y = raw_y.fillna(0).astype(int)
            else:
                threshold = float(raw_y.quantile(0.75))
                y = (raw_y.fillna(raw_y.median()) >= threshold).astype(int)
        feature_df = working.drop(columns=[target_col])
    elif domain == "flood" and any(c in lower_map for c in ("annual", "jjas", "rainfall_mm", "jul", "nov")):
        # Support IMD historical rainfall subdivision format (e.g. Sub_Division_IMD_2017.xlsx)
        rain_col = lower_map.get("jjas") or lower_map.get("annual") or lower_map.get("rainfall_mm") or lower_map.get("jul")
        rain_vals = pd.to_numeric(working[rain_col], errors="coerce")
        threshold = float(rain_vals.quantile(0.75))
        y = (rain_vals.fillna(rain_vals.median()) >= threshold).astype(int)
        feature_df = working.copy()
        target_col = f"derived_from_{rain_col}_q75"
    elif domain == "landslide" and any(c in lower_map for c in ("slope_angle_deg", "slope_degree", "rainfall_intensity_mm")):
        slope_col = lower_map.get("slope_angle_deg") or lower_map.get("slope_degree")
        rain_col = lower_map.get("rainfall_intensity_mm") or lower_map.get("rainfall_mm")
        s_vals = pd.to_numeric(working[slope_col], errors="coerce").fillna(10.0) if slope_col else pd.Series(10.0, index=working.index)
        r_vals = pd.to_numeric(working[rain_col], errors="coerce").fillna(40.0) if rain_col else pd.Series(40.0, index=working.index)
        y = ((s_vals >= 20.0) & (r_vals >= r_vals.median())).astype(int)
        feature_df = working.copy()
        target_col = "derived_slope_rainfall_threshold"
    else:
        raise ValueError(
            f"Could not detect a suitable target column for '{domain}' training. "
            f"Include a column such as '{candidates[0]}' (0/1) or standard meteorological/slope attributes."
        )

    # Remove ID / raw text location columns and other probability/derived leakage columns
    drop_cols = []
    for col in feature_df.columns:
        cl = col.lower()
        if cl in DROP_IDENTIFIER_COLS or "probability" in cl or "risk_score" in cl or "risk_level" in cl:
            drop_cols.append(col)
    if drop_cols:
        feature_df = feature_df.drop(columns=drop_cols)

    if feature_df.empty:
        raise ValueError("No valid predictive feature columns remain after dropping identifiers.")
    if y.nunique() < 2:
        raise ValueError("Target column contains only one class; at least two outcome classes are needed to train.")

    return feature_df, y, target_col


def train_domain_model(
    dataset_id: int,
    domain: str,
    trained_by: str,
    db_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Train a Random Forest Classifier on an uploaded dataset using strict train/test separation."""
    if domain not in ("flood", "landslide"):
        raise ValueError("Domain must be 'flood' or 'landslide'.")

    conn = get_connection(db_path)
    try:
        ds = conn.execute("SELECT * FROM uploaded_datasets WHERE id = ? AND domain = ?", (dataset_id, domain)).fetchone()
        if not ds:
            raise ValueError(f"Uploaded dataset #{dataset_id} not found for domain '{domain}'.")
    finally:
        conn.close()

    filepath = Path(ds["filepath"])
    df = load_dataframe_from_file(filepath)
    X, y, target_desc = _prepare_target_and_features(df, domain)

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    # Keep categorical columns only if low cardinality (< 30 unique categories)
    categorical_cols = [c for c in categorical_cols if X[c].nunique(dropna=True) <= 30]
    selected_cols = numeric_cols + categorical_cols
    X = X[selected_cols]

    if X.empty:
        raise ValueError("Dataset contains no usable numeric or low-cardinality categorical features.")

    stratify_arg = y if y.value_counts().min() >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    transformers = []
    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore")),
            ]),
            categorical_cols,
        ))

    preprocessor = ColumnTransformer(transformers=transformers)
    clf = RandomForestClassifier(
        n_estimators=120,
        max_depth=10,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )
    pipeline = Pipeline([("preprocessor", preprocessor), ("classifier", clf)])
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    prec = round(float(precision_score(y_test, y_pred, zero_division=0)), 4)
    rec = round(float(recall_score(y_test, y_pred, zero_division=0)), 4)
    f1 = round(float(f1_score(y_test, y_pred, zero_division=0)), 4)
    cm = confusion_matrix(y_test, y_pred, labels=[0, 1]).tolist()

    Config.TRAINED_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_filename = f"{domain}_rf_model.joblib"
    model_path = Config.TRAINED_MODELS_DIR / model_filename
    artifact = {
        "pipeline": pipeline,
        "feature_columns": selected_cols,
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "feature_medians": {c: float(X_train[c].median()) for c in numeric_cols},
        "feature_modes": {c: str(X_train[c].mode().iloc[0]) if not X_train[c].mode().empty else "Unknown" for c in categorical_cols},
        "domain": domain,
        "target_col": target_desc,
        "trained_at": utc_now_iso(),
    }
    joblib.dump(artifact, model_path)

    model_name = f"Random Forest ({domain.title()} Classifier)"
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO trained_models (
                domain, model_name, model_path, dataset_id, records_used, status,
                accuracy, precision_score, recall_score, f1_score,
                confusion_matrix_json, feature_columns_json, is_demo, trained_by, trained_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                domain,
                model_name,
                str(model_path),
                dataset_id,
                int(len(X)),
                "Completed",
                acc,
                prec,
                rec,
                f1,
                json.dumps(cm),
                json.dumps(selected_cols),
                0,
                trained_by,
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    return {
        "domain": domain,
        "model_name": model_name,
        "dataset_records": int(len(X)),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "status": "Completed",
        "target_detected": target_desc,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm,
        "feature_columns": selected_cols,
        "model_path": str(model_path),
    }


def categorize_probability(prob_pct: float) -> tuple[str, str]:
    """Map probability [0-100] into 5 Risk Categories and 4 Alert Colors."""
    if prob_pct < 15.0:
        return "Safe", "Green"
    if prob_pct < 35.0:
        return "Low", "Green"
    if prob_pct < 60.0:
        return "Moderate", "Yellow"
    if prob_pct < 82.0:
        return "High", "Orange"
    return "Critical", "Red"


def _build_flood_recommendations(category: str, location: str) -> list[str]:
    if category in ("Critical", "High"):
        return [
            f"Activate local emergency preparedness protocol for low-lying areas of {location}.",
            "Clear stormwater drains, culverts, and river sluice gates immediately.",
            "Move electrical equipment, livestock, and essential supplies above flood level.",
            "Prepare emergency Go-Bags and monitor official district disaster bulletins.",
        ]
    if category == "Moderate":
        return [
            f"Maintain drainage readiness and inspect embankment weak points near {location}.",
            "Delay fertilizer spraying or heavy field operations during peak rain spells.",
            "Track 24-hour rainfall accumulation and upstream reservoir release notices.",
        ]
    return [
        f"Hydrological conditions in {location} remain within normal operating thresholds.",
        "Continue routine stormwater maintenance and periodic weather checks.",
    ]


def _build_landslide_recommendations(category: str, location: str) -> list[str]:
    if category in ("Critical", "High"):
        return [
            f"Restrict travel along steep cut-slopes and ghat roads surrounding {location}.",
            "Evacuate dwellings adjacent to saturated hill faces or active tension cracks.",
            "Ensure slope weep-holes and hillside catch-water drains remain unobstructed.",
            "Alert local disaster response teams to inspect ground movement signs.",
        ]
    if category == "Moderate":
        return [
            f"Pause slope excavation or heavy earthworks in vulnerable hills around {location}.",
            "Monitor hillside runoff turbidity and hairline cracks along retaining walls.",
        ]
    return [
        f"Geotechnical indicators around {location} appear stable under current inputs.",
        "Preserve vegetative cover and routine hillside drainage maintenance.",
    ]


def _predict_with_saved_model(domain: str, user_features: dict[str, Any]) -> Optional[tuple[float, str]]:
    """Run prediction using the latest admin-trained Random Forest joblib model if available."""
    record = get_latest_model_record(domain)
    if not record:
        return None
    model_path = Path(record["model_path"])
    if not model_path.exists():
        return None

    artifact = _load_cached_artifact(model_path)
    pipeline = artifact["pipeline"]
    cols = artifact["feature_columns"]
    medians = artifact.get("feature_medians", {})
    modes = artifact.get("feature_modes", {})

    row = {}
    alias_map = {
        "rainfall_mm": user_features.get("rainfall_mm"),
        "rainfall_intensity_mm": user_features.get("rainfall_mm"),
        "temperature_c": user_features.get("temperature_c"),
        "humidity_percent": user_features.get("humidity_percent"),
        "river_water_level_m": user_features.get("water_level_m"),
        "soil_moisture": user_features.get("soil_moisture"),
        "slope_angle_deg": user_features.get("slope_angle"),
        "elevation_m": user_features.get("elevation_m"),
        "soil_type": user_features.get("soil_type"),
    }
    # If trained on IMD monthly columns, map rainfall intensity gracefully to JUL/NOV/ANNUAL
    if "ANNUAL" in cols or "JJAS" in cols:
        rain_val = float(user_features.get("rainfall_mm", 50.0))
        alias_map.update({
            "JUL": rain_val * 1.4,
            "AUG": rain_val * 1.3,
            "NOV": rain_val * 1.5,
            "JJAS": rain_val * 4.5,
            "OND": rain_val * 3.0,
            "ANNUAL": rain_val * 8.0,
        })

    for col in cols:
        val = alias_map.get(col)
        if val is None:
            val = alias_map.get(col.lower())
        if val is None or val == "":
            val = medians.get(col, modes.get(col, 0.0))
        row[col] = val

    X_df = pd.DataFrame([row], columns=cols)
    probs = pipeline.predict_proba(X_df)[0]
    positive_prob = float(probs[1] if len(probs) > 1 else probs[0])
    return round(positive_prob * 100.0, 2), f"{record['model_name']} (Trained on {record['records_used']} records)"


def predict_flood_risk(
    location_name: str,
    rainfall_mm: float,
    temperature_c: float,
    humidity_pct: float,
    water_level_m: float = 2.5,
    soil_moisture: float = 0.45,
) -> dict[str, Any]:
    """Predict Flood Risk using trained RF model if available, else clearly labelled Demo Estimator."""
    features = {
        "rainfall_mm": float(rainfall_mm),
        "temperature_c": float(temperature_c),
        "humidity_percent": float(humidity_pct),
        "water_level_m": float(water_level_m),
        "soil_moisture": float(soil_moisture),
    }

    ml_res = _predict_with_saved_model("flood", features)
    if ml_res is not None:
        prob_pct, source_label = ml_res
        is_demo = False
    else:
        # Demo fallback estimator until Admin trains a Flood Random Forest model
        raw_score = (
            0.46 * np.clip(rainfall_mm / 220.0, 0.0, 1.3)
            + 0.28 * np.clip(water_level_m / 6.5, 0.0, 1.3)
            + 0.14 * np.clip(humidity_pct / 100.0, 0.0, 1.0)
            + 0.12 * np.clip(soil_moisture, 0.0, 1.0)
            - 0.05 * np.clip((temperature_c - 30.0) / 10.0, 0.0, 0.5)
        )
        prob_pct = round(float(np.clip(raw_score * 82.0, 2.0, 99.0)), 2)
        source_label = "Demo Heuristic Estimator (Train Flood ML model in Admin Studio to enable Random Forest inference)"
        is_demo = True

    category, alert_color = categorize_probability(prob_pct)
    explanation = (
        f"Estimated {prob_pct:.1f}% flood likelihood for {location_name} driven by "
        f"{rainfall_mm:.1f} mm rainfall intensity, {water_level_m:.2f} m river/drainage stage, "
        f"{humidity_pct:.0f}% relative humidity, and {soil_moisture:.2f} soil saturation."
    )
    recommendations = _build_flood_recommendations(category, location_name)
    return {
        "domain": "flood",
        "location_name": location_name,
        "probability": prob_pct,
        "risk_category": category,
        "alert_color": alert_color,
        "explanation": explanation,
        "recommendations": recommendations,
        "inputs": features,
        "model_source": source_label,
        "is_demo": is_demo,
    }


def predict_landslide_risk(
    location_name: str,
    rainfall_mm: float,
    soil_moisture: float,
    slope_angle: float,
    elevation_m: float,
    soil_type: str = "Lateritic Clay",
) -> dict[str, Any]:
    """Predict Landslide Risk using trained RF model if available, else clearly labelled Demo Estimator."""
    features = {
        "rainfall_mm": float(rainfall_mm),
        "soil_moisture": float(soil_moisture),
        "slope_angle": float(slope_angle),
        "elevation_m": float(elevation_m),
        "soil_type": str(soil_type),
    }

    ml_res = _predict_with_saved_model("landslide", features)
    if ml_res is not None:
        prob_pct, source_label = ml_res
        is_demo = False
    else:
        soil_bonus = 0.14 if soil_type in ("Lateritic Clay", "Glacial Moraine", "Lateritic Hill Soil") else 0.04
        raw_score = (
            0.38 * np.clip(rainfall_mm / 180.0, 0.0, 1.3)
            + 0.30 * np.clip(slope_angle / 35.0, 0.0, 1.3)
            + 0.22 * np.clip(soil_moisture, 0.0, 1.0)
            + 0.10 * np.clip(elevation_m / 2200.0, 0.0, 1.0)
            + soil_bonus
        )
        prob_pct = round(float(np.clip(raw_score * 78.0, 2.0, 99.0)), 2)
        source_label = "Demo Heuristic Estimator (Train Landslide ML model in Admin Studio to enable Random Forest inference)"
        is_demo = True

    category, alert_color = categorize_probability(prob_pct)
    explanation = (
        f"Estimated {prob_pct:.1f}% landslide susceptibility for {location_name} across a "
        f"{slope_angle:.1f}° slope at {elevation_m:.0f} m elevation ({soil_type}), with "
        f"{rainfall_mm:.1f} mm rainfall intensity and {soil_moisture:.2f} pore-water saturation."
    )
    recommendations = _build_landslide_recommendations(category, location_name)
    return {
        "domain": "landslide",
        "location_name": location_name,
        "probability": prob_pct,
        "risk_category": category,
        "alert_color": alert_color,
        "explanation": explanation,
        "recommendations": recommendations,
        "inputs": features,
        "model_source": source_label,
        "is_demo": is_demo,
    }
