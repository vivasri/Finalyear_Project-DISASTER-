"""
Flask Application Factory & Routes for CLIMATO.AI.
Connects landing, auth, Admin ML Studio, Leaflet GIS map, Flood/Landslide predictors,
Weather Intelligence, Chart.js Analytics, Alerts Center, and Profile pages.
"""

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, session, url_for
from werkzeug.utils import secure_filename

from backend.auth import (
    admin_required,
    authenticate_account,
    login_required,
    register_user,
    validate_registration,
)
from backend.config import Config
from backend.db import get_connection, get_latest_model_record, init_schema, log_activity, utc_now_iso
from backend.ml_engine import inspect_dataset, predict_flood_risk, predict_landslide_risk, train_domain_model
from backend.sample_datasets import INDIA_LOCATIONS, ensure_sample_datasets_and_seed_alerts, find_location
from backend.weather_service import fetch_weather_for_location
from src.chatbot import get_agriculture_response


def _allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in Config.ALLOWED_EXTENSIONS


def _compute_location_risks(loc: dict, weather: dict) -> dict[str, Any]:
    """Compute flood & landslide risk summaries for a location without writing duplicate prediction logs."""
    water_est = round(1.8 + (weather["rainfall_mm"] / 25.0), 2)
    soil_m_est = round(min(0.95, 0.28 + weather["rainfall_mm"] / 110.0), 2)

    flood = predict_flood_risk(
        location_name=loc["name"],
        rainfall_mm=weather["rainfall_mm"] * 2.5,
        temperature_c=weather["temperature_c"],
        humidity_pct=weather["humidity_pct"],
        water_level_m=water_est,
        soil_moisture=soil_m_est,
    )
    landslide = predict_landslide_risk(
        location_name=loc["name"],
        rainfall_mm=weather["rainfall_mm"] * 2.5,
        soil_moisture=soil_m_est,
        slope_angle=loc["slope_deg"],
        elevation_m=loc["elevation_m"],
        soil_type=loc["soil_type"],
    )

    color_rank = {"Green": 1, "Yellow": 2, "Orange": 3, "Red": 4}
    if color_rank[flood["alert_color"]] >= color_rank[landslide["alert_color"]]:
        overall_cat = flood["risk_category"]
        overall_color = flood["alert_color"]
        dominant_type = "Flood"
    else:
        overall_cat = landslide["risk_category"]
        overall_color = landslide["alert_color"]
        dominant_type = "Landslide"

    return {
        "flood": flood,
        "landslide": landslide,
        "overall_cat": overall_cat,
        "overall_color": overall_color,
        "dominant_type": dominant_type,
    }


def _persist_prediction_and_alert(pred: dict, loc: dict, user: dict) -> None:
    """Save prediction to SQLite predictions table and raise an alert if risk >= Moderate."""
    conn = get_connection()
    try:
        uid = user["id"] if user.get("role") == "user" else None
        conn.execute(
            """
            INSERT INTO predictions (
                user_id, username, domain, location_name, latitude, longitude,
                inputs_json, probability, risk_category, explanation,
                recommendations_json, model_source, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                uid,
                user["username"],
                pred["domain"],
                pred["location_name"],
                loc["lat"],
                loc["lon"],
                json.dumps(pred["inputs"]),
                pred["probability"],
                pred["risk_category"],
                pred["explanation"],
                json.dumps(pred["recommendations"]),
                pred["model_source"],
                utc_now_iso(),
            ),
        )

        # Log into alerts table for Moderate / High / Critical (or Safe verification)
        risk_for_alert = "Safe" if pred["risk_category"] in ("Safe", "Low") else pred["risk_category"]
        prefix = "[Demo] " if pred["is_demo"] else ""
        conn.execute(
            """
            INSERT INTO alerts (
                location_name, disaster_type, risk_level, alert_color,
                recommended_action, is_demo, acknowledged, created_by, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                pred["location_name"],
                pred["domain"].title(),
                risk_for_alert,
                pred["alert_color"],
                f"{prefix}{pred['recommendations'][0]}",
                1 if pred["is_demo"] else 0,
                0,
                user["username"],
                utc_now_iso(),
            ),
        )
        conn.commit()
    finally:
        conn.close()

    log_activity(
        user["username"],
        user.get("role", "user"),
        f"predict_{pred['domain']}",
        f"{pred['location_name']}: {pred['probability']}% ({pred['risk_category']})",
    )


def create_app() -> Flask:
    Config.ensure_directories()
    init_schema()
    ensure_sample_datasets_and_seed_alerts()

    app = Flask(
        __name__,
        template_folder=str(Config.DATABASE_DIR.parent / "templates"),
        static_folder=str(Config.DATABASE_DIR.parent / "static"),
    )
    app.secret_key = Config.SECRET_KEY
    app.config["MAX_CONTENT_LENGTH"] = Config.MAX_CONTENT_LENGTH

    @app.route("/api/chat", methods=["POST"])
    def chatbot_api():
        data = request.get_json(silent=True) or {}
        message = str(data.get("message", "")).strip()
        if not message:
            return jsonify({"error": "Please enter a message."}), 400
        if len(message) > 1000:
            return jsonify({"error": "Message must be 1000 characters or fewer."}), 400

        district = str(data.get("district", "")).strip()
        user = session.get("user")
        if not district and user:
            location = str(user.get("location_pref", "")).strip()
            district = location.split(",")[0] if location else "Chennai"
        district = district or "Chennai"

        history = session.get("chat_history", [])
        response = get_agriculture_response(
            message,
            selected_district=district,
            api_key=Config.GEMINI_API_KEY,
        )

        history.append({"role": "user", "content": message})
        history.append({"role": "assistant", "content": response})
        session["chat_history"] = history[-20:]

        if user:
            log_activity(
                user["username"],
                user.get("role", "user"),
                "chatbot_message",
                f"Asked: {message[:120]}",
            )

        return jsonify({"reply": response})

    # ── Phase 2: Landing & Authentication ──────────────────────────────────
    @app.route("/")
    def landing():
        flood_m = get_latest_model_record("flood")
        landslide_m = get_latest_model_record("landslide")
        conn = get_connection()
        try:
            alerts_count = conn.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0").fetchone()[0]
        finally:
            conn.close()

        stats = {
            "flood_accuracy": f"{flood_m['accuracy'] * 100:.1f}%" if flood_m else "Demo Mode",
            "flood_note": f"Trained RF ({flood_m['records_used']} rows)" if flood_m else "Sample baseline until model trained",
            "landslide_accuracy": f"{landslide_m['accuracy'] * 100:.1f}%" if landslide_m else "Demo Mode",
            "landslide_note": f"Trained RF ({landslide_m['records_used']} rows)" if landslide_m else "Sample baseline until model trained",
            "locations_count": len(INDIA_LOCATIONS),
            "alerts_count": alerts_count,
        }
        return render_template("landing.html", stats=stats, active_page="landing")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            username = request.form.get("username", "").strip()
            email = request.form.get("email", "").strip()
            full_name = request.form.get("full_name", "").strip()
            location_pref = request.form.get("location_pref", "Chennai, Tamil Nadu").strip()
            password = request.form.get("password", "")
            confirm_pw = request.form.get("confirm_password", "")

            err = validate_registration(username, email, password, confirm_pw)
            if err:
                flash(err, "danger")
                return render_template("register.html", locations=INDIA_LOCATIONS)

            ok, msg = register_user(username, email, password, full_name, location_pref)
            flash(msg, "success" if ok else "danger")
            if ok:
                return redirect(url_for("login"))

        return render_template("register.html", locations=INDIA_LOCATIONS)

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            ident = request.form.get("identifier", "").strip()
            pw = request.form.get("password", "")
            ok, account, msg = authenticate_account(ident, pw, role_hint="auto", ip_address=request.remote_addr or "")
            if ok and account:
                session["user"] = account
                flash(msg, "success")
                if account["role"] == "admin":
                    return redirect(url_for("admin_dashboard"))
                return redirect(url_for("dashboard"))
            flash(msg, "danger")
        return render_template("login.html")

    @app.route("/admin/login", methods=["GET", "POST"])
    def admin_login():
        if request.method == "POST":
            ident = request.form.get("identifier", "").strip()
            pw = request.form.get("password", "")
            ok, account, msg = authenticate_account(ident, pw, role_hint="admin", ip_address=request.remote_addr or "")
            if ok and account:
                session["user"] = account
                flash(msg, "success")
                return redirect(url_for("admin_dashboard"))
            flash(msg, "danger")
        return render_template("admin_login.html")

    @app.route("/logout")
    def logout():
        user = session.pop("user", None)
        if user:
            log_activity(user["username"], user.get("role", "user"), "logout", "Signed out cleanly")
        flash("You have been signed out of CLIMATO.AI.", "info")
        return redirect(url_for("landing"))

    # ── Phases 3 & 4: Admin Studio, Upload, Preview & ML Training ──────────
    @app.route("/admin")
    @admin_required
    def admin_dashboard():
        domain = request.args.get("domain", "flood").lower()
        if domain not in ("flood", "landslide"):
            domain = "flood"

        conn = get_connection()
        try:
            active_ds_row = conn.execute(
                "SELECT * FROM uploaded_datasets WHERE domain = ? ORDER BY id DESC LIMIT 1",
                (domain,),
            ).fetchone()
            all_datasets = [dict(r) for r in conn.execute("SELECT * FROM uploaded_datasets ORDER BY id DESC LIMIT 20").fetchall()]
            all_models = [dict(r) for r in conn.execute("SELECT * FROM trained_models ORDER BY id DESC LIMIT 20").fetchall()]
        finally:
            conn.close()

        active_dataset = dict(active_ds_row) if active_ds_row else None
        preview_info = None
        if active_dataset and Path(active_dataset["filepath"]).exists():
            try:
                preview_info = inspect_dataset(Path(active_dataset["filepath"]))
            except Exception as exc:
                flash(f"Could not inspect dataset preview: {exc}", "warning")

        latest_model = get_latest_model_record(domain)
        return render_template(
            "admin_dashboard.html",
            active_page="admin",
            selected_domain=domain,
            active_dataset=active_dataset,
            preview_info=preview_info,
            latest_model=latest_model,
            all_datasets=all_datasets,
            all_models=all_models,
        )

    @app.route("/admin/upload", methods=["POST"])
    @admin_required
    def admin_upload_dataset():
        domain = request.form.get("domain", "flood").lower()
        if domain not in ("flood", "landslide"):
            flash("Invalid dataset domain selected.", "danger")
            return redirect(url_for("admin_dashboard"))

        file = request.files.get("dataset_file")
        if not file or not file.filename:
            flash("Please choose a CSV or Excel dataset file to upload.", "warning")
            return redirect(url_for("admin_dashboard", domain=domain))

        if not _allowed_file(file.filename):
            flash("Unsupported format. Please upload .csv, .xlsx, or .xls files.", "danger")
            return redirect(url_for("admin_dashboard", domain=domain))

        Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = f"{domain}_{stamp}_{secure_filename(file.filename)}"
        dest_path = Config.UPLOAD_DIR / safe_name
        file.save(str(dest_path))

        try:
            info = inspect_dataset(dest_path)
        except Exception as exc:
            dest_path.unlink(missing_ok=True)
            flash(f"Dataset validation failed: {exc}", "danger")
            return redirect(url_for("admin_dashboard", domain=domain))

        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO uploaded_datasets (
                    domain, filename, filepath, row_count, col_count,
                    columns_json, missing_count, stats_json, uploaded_by, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    domain,
                    file.filename,
                    str(dest_path),
                    info["row_count"],
                    info["col_count"],
                    json.dumps(info["columns"]),
                    info["missing_count"],
                    json.dumps(info["numeric_stats"]),
                    session["user"]["username"],
                    utc_now_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        log_activity(session["user"]["username"], "admin", "upload_dataset", f"{domain}: {file.filename} ({info['row_count']} rows)")
        flash(f"Uploaded '{file.filename}' ({info['row_count']} rows, {info['col_count']} columns). Ready to train.", "success")
        return redirect(url_for("admin_dashboard", domain=domain))

    @app.route("/admin/load-demo", methods=["POST"])
    @admin_required
    def admin_load_demo_dataset():
        domain = request.form.get("domain", "flood").lower()
        if domain not in ("flood", "landslide"):
            domain = "flood"

        ensure_sample_datasets_and_seed_alerts()
        src_name = "demo_flood_india.csv" if domain == "flood" else "demo_landslide_india.csv"
        src_path = Config.SAMPLE_DATA_DIR / src_name
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dest_path = Config.UPLOAD_DIR / f"{domain}_{stamp}_{src_name}"
        Config.UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dest_path)

        info = inspect_dataset(dest_path)
        conn = get_connection()
        try:
            conn.execute(
                """
                INSERT INTO uploaded_datasets (
                    domain, filename, filepath, row_count, col_count,
                    columns_json, missing_count, stats_json, uploaded_by, uploaded_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    domain,
                    f"{src_name} (Sample Demo)",
                    str(dest_path),
                    info["row_count"],
                    info["col_count"],
                    json.dumps(info["columns"]),
                    info["missing_count"],
                    json.dumps(info["numeric_stats"]),
                    session["user"]["username"],
                    utc_now_iso(),
                ),
            )
            conn.commit()
        finally:
            conn.close()

        flash(f"Loaded sample {domain} demo dataset ({info['row_count']} rows). Inspect preview below and click Train.", "info")
        return redirect(url_for("admin_dashboard", domain=domain))

    @app.route("/admin/train", methods=["POST"])
    @admin_required
    def admin_train_model():
        domain = request.form.get("domain", "flood").lower()
        dataset_id = request.form.get("dataset_id", type=int)
        if not dataset_id:
            flash("No dataset selected for training.", "warning")
            return redirect(url_for("admin_dashboard", domain=domain))

        try:
            res = train_domain_model(dataset_id=dataset_id, domain=domain, trained_by=session["user"]["username"])
            log_activity(
                session["user"]["username"],
                "admin",
                f"train_{domain}_model",
                f"Accuracy={res['accuracy']*100:.2f}%, F1={res['f1_score']*100:.2f}% on {res['dataset_records']} records",
            )
            flash(
                f"Model '{res['model_name']}' trained successfully! Test Accuracy: {res['accuracy']*100:.2f}% | F1 Score: {res['f1_score']*100:.2f}%",
                "success",
            )
        except Exception as exc:
            flash(f"Model training failed: {exc}", "danger")
        return redirect(url_for("admin_dashboard", domain=domain))

    # ── Phase 5: User Dashboard & Interactive Leaflet Risk Map ─────────────
    @app.route("/dashboard")
    @login_required
    def dashboard():
        pref_loc_name = session["user"].get("location_pref", "Chennai, Tamil Nadu")
        default_loc = find_location(pref_loc_name)
        default_weather = fetch_weather_for_location(default_loc["name"], persist=False)
        default_risks = _compute_location_risks(default_loc, default_weather)

        map_points = []
        for loc in INDIA_LOCATIONS:
            w = fetch_weather_for_location(loc["name"], persist=False)
            r = _compute_location_risks(loc, w)
            map_points.append({
                "name": loc["name"],
                "city": loc["city"],
                "state": loc["state"],
                "zone": loc["zone"],
                "lat": loc["lat"],
                "lon": loc["lon"],
                "elevation_m": loc["elevation_m"],
                "slope_deg": loc["slope_deg"],
                "flood_prob": r["flood"]["probability"],
                "flood_cat": r["flood"]["risk_category"],
                "landslide_prob": r["landslide"]["probability"],
                "landslide_cat": r["landslide"]["risk_category"],
                "overall_cat": r["overall_cat"],
                "overall_color": r["overall_color"],
                "dominant_type": r["dominant_type"],
            })

        conn = get_connection()
        try:
            active_alerts_count = conn.execute("SELECT COUNT(*) FROM alerts WHERE acknowledged = 0").fetchone()[0]
        finally:
            conn.close()

        return render_template(
            "dashboard.html",
            active_page="dashboard",
            locations=INDIA_LOCATIONS,
            default_loc=default_loc,
            default_weather=default_weather,
            default_flood=default_risks["flood"],
            default_landslide=default_risks["landslide"],
            overall_status=default_risks["overall_cat"],
            active_alerts_count=active_alerts_count,
            map_points_json=json.dumps(map_points),
        )

    @app.route("/api/location-intel")
    @login_required
    def api_location_intel():
        q = request.args.get("q", "Chennai")
        loc = find_location(q)
        weather = fetch_weather_for_location(loc["name"], persist=True)
        risks = _compute_location_risks(loc, weather)
        return jsonify({
            "location": loc,
            "weather": weather,
            "flood": risks["flood"],
            "landslide": risks["landslide"],
            "overall_status": risks["overall_cat"],
            "overall_color": risks["overall_color"],
        })

    # ── Phase 6: Flood Prediction & Landslide Prediction ───────────────────
    @app.route("/flood-prediction", methods=["GET", "POST"])
    @login_required
    def flood_prediction_page():
        loc_param = request.values.get("location") or session["user"].get("location_pref", "Chennai, Tamil Nadu")
        loc = find_location(loc_param)
        sample_w = fetch_weather_for_location(loc["name"], persist=False)

        form_vals = {
            "location": loc["name"],
            "rainfall_mm": request.form.get("rainfall_mm", round(sample_w["rainfall_mm"] * 2.5, 1)),
            "temperature_c": request.form.get("temperature_c", sample_w["temperature_c"]),
            "humidity_pct": request.form.get("humidity_pct", sample_w["humidity_pct"]),
            "water_level_m": request.form.get("water_level_m", 3.4),
            "soil_moisture": request.form.get("soil_moisture", 0.58),
        }
        result = None

        if request.method == "POST":
            try:
                rainfall = float(form_vals["rainfall_mm"])
                temp = float(form_vals["temperature_c"])
                humidity = float(form_vals["humidity_pct"])
                water_lvl = float(form_vals["water_level_m"])
                soil_m = float(form_vals["soil_moisture"])
                if not (0 <= rainfall <= 1000 and -10 <= temp <= 55 and 0 <= humidity <= 100 and 0 <= water_lvl <= 25 and 0 <= soil_m <= 1):
                    raise ValueError("One or more meteorological inputs are outside valid physical ranges.")

                result = predict_flood_risk(loc["name"], rainfall, temp, humidity, water_lvl, soil_m)
                _persist_prediction_and_alert(result, loc, session["user"])
            except ValueError as exc:
                flash(f"Invalid input: {exc}", "danger")

        return render_template(
            "flood_prediction.html",
            active_page="flood",
            locations=INDIA_LOCATIONS,
            form_vals=form_vals,
            result=result,
        )

    @app.route("/api/predict/flood", methods=["POST"])
    @login_required
    def api_predict_flood():
        payload = request.get_json(silent=True) or {}
        loc = find_location(payload.get("location", "Chennai, Tamil Nadu"))
        try:
            res = predict_flood_risk(
                location_name=loc["name"],
                rainfall_mm=float(payload.get("rainfall_mm", 65.0)),
                temperature_c=float(payload.get("temperature_c", 28.0)),
                humidity_pct=float(payload.get("humidity_pct", 78.0)),
                water_level_m=float(payload.get("water_level_m", 3.2)),
                soil_moisture=float(payload.get("soil_moisture", 0.55)),
            )
            _persist_prediction_and_alert(res, loc, session["user"])
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/landslide-prediction", methods=["GET", "POST"])
    @login_required
    def landslide_prediction_page():
        loc_param = request.values.get("location") or "Wayanad, Kerala"
        loc = find_location(loc_param)

        form_vals = {
            "location": loc["name"],
            "rainfall_mm": request.form.get("rainfall_mm", 95.0),
            "soil_moisture": request.form.get("soil_moisture", 0.68),
            "slope_angle": request.form.get("slope_angle", loc["slope_deg"]),
            "elevation_m": request.form.get("elevation_m", loc["elevation_m"]),
            "soil_type": request.form.get("soil_type", loc["soil_type"]),
        }
        result = None

        if request.method == "POST":
            try:
                rainfall = float(form_vals["rainfall_mm"])
                soil_m = float(form_vals["soil_moisture"])
                slope = float(form_vals["slope_angle"])
                elev = float(form_vals["elevation_m"])
                soil_type = str(form_vals["soil_type"])
                if not (0 <= rainfall <= 1000 and 0 <= soil_m <= 1 and 0 <= slope <= 85 and 0 <= elev <= 6000):
                    raise ValueError("One or more geotechnical inputs are outside valid physical ranges.")

                result = predict_landslide_risk(loc["name"], rainfall, soil_m, slope, elev, soil_type)
                _persist_prediction_and_alert(result, loc, session["user"])
            except ValueError as exc:
                flash(f"Invalid input: {exc}", "danger")

        return render_template(
            "landslide_prediction.html",
            active_page="landslide",
            locations=INDIA_LOCATIONS,
            form_vals=form_vals,
            result=result,
        )

    @app.route("/api/predict/landslide", methods=["POST"])
    @login_required
    def api_predict_landslide():
        payload = request.get_json(silent=True) or {}
        loc = find_location(payload.get("location", "Wayanad, Kerala"))
        try:
            res = predict_landslide_risk(
                location_name=loc["name"],
                rainfall_mm=float(payload.get("rainfall_mm", 95.0)),
                soil_moisture=float(payload.get("soil_moisture", 0.65)),
                slope_angle=float(payload.get("slope_angle", loc["slope_deg"])),
                elevation_m=float(payload.get("elevation_m", loc["elevation_m"])),
                soil_type=str(payload.get("soil_type", loc["soil_type"])),
            )
            _persist_prediction_and_alert(res, loc, session["user"])
            return jsonify(res)
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    # ── Phase 7: Weather Intelligence ──────────────────────────────────────
    @app.route("/weather")
    @login_required
    def weather_page():
        loc_q = request.args.get("location") or session["user"].get("location_pref", "Chennai, Tamil Nadu")
        weather = fetch_weather_for_location(loc_q, persist=True)
        conn = get_connection()
        try:
            history = [dict(r) for r in conn.execute("SELECT * FROM weather_records ORDER BY id DESC LIMIT 12").fetchall()]
        finally:
            conn.close()
        return render_template(
            "weather.html",
            active_page="weather",
            locations=INDIA_LOCATIONS,
            weather=weather,
            history=history,
        )

    # ── Phase 8: Performance Analytics, Charts & Alerts ────────────────────
    @app.route("/analytics")
    @login_required
    def analytics_page():
        conn = get_connection()
        try:
            models = [dict(r) for r in conn.execute("SELECT * FROM trained_models ORDER BY id DESC LIMIT 8").fetchall()]
            preds = [dict(r) for r in conn.execute("SELECT * FROM predictions ORDER BY id DESC LIMIT 50").fetchall()]
        finally:
            conn.close()

        if models:
            model_labels = [f"{m['domain'].title()} #{m['id']}" for m in reversed(models)]
            model_acc = [round(m["accuracy"] * 100, 2) for m in reversed(models)]
            model_prec = [round(m["precision_score"] * 100, 2) for m in reversed(models)]
            model_rec = [round(m["recall_score"] * 100, 2) for m in reversed(models)]
            model_f1 = [round(m["f1_score"] * 100, 2) for m in reversed(models)]
        else:
            model_labels = ["No Trained Model Yet"]
            model_acc = [0]
            model_prec = [0]
            model_rec = [0]
            model_f1 = [0]

        risk_buckets = {"safe": 0, "mod": 0, "high": 0, "crit": 0}
        flood_bins = [0, 0, 0, 0]
        landslide_bins = [0, 0, 0, 0]

        for p in preds:
            rc = p["risk_category"]
            if rc in ("Safe", "Low"):
                risk_buckets["safe"] += 1
            elif rc == "Moderate":
                risk_buckets["mod"] += 1
            elif rc == "High":
                risk_buckets["high"] += 1
            else:
                risk_buckets["crit"] += 1

            prob = float(p["probability"])
            idx = 0 if prob < 25 else (1 if prob < 50 else (2 if prob < 75 else 3))
            if p["domain"] == "flood":
                flood_bins[idx] += 1
            else:
                landslide_bins[idx] += 1

        analytics_payload = {
            "model_labels": model_labels,
            "model_acc": model_acc,
            "model_prec": model_prec,
            "model_rec": model_rec,
            "model_f1": model_f1,
            "risk_counts": [risk_buckets["safe"], risk_buckets["mod"], risk_buckets["high"], risk_buckets["crit"]],
            "flood_bins": flood_bins,
            "landslide_bins": landslide_bins,
        }
        return render_template(
            "analytics.html",
            active_page="analytics",
            predictions=preds[:15],
            analytics_json=json.dumps(analytics_payload),
        )

    @app.route("/charts")
    @login_required
    def charts_page():
        imd_path = Config.RAW_DATA_DIR / "Sub_Division_IMD_2017.xlsx"
        months = ["JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV", "DEC"]
        selected_sub = request.args.get("subdivision", "TAMIL NADU")
        subdivisions = ["TAMIL NADU"]
        years = []
        annual_mm = []
        jjas_mm = []
        monthly_means = [0.0] * 12
        chart_subtitle = "Historical rainfall climatology"

        if imd_path.exists():
            df = pd.read_excel(imd_path).dropna(subset=["SUBDIVISION", "YEAR", "ANNUAL"])
            subdivisions = sorted(df["SUBDIVISION"].astype(str).unique().tolist())
            if selected_sub not in subdivisions:
                selected_sub = "TAMIL NADU" if "TAMIL NADU" in subdivisions else subdivisions[0]
            sub_df = df[df["SUBDIVISION"].astype(str) == selected_sub].sort_values("YEAR").tail(35)
            years = [int(y) for y in sub_df["YEAR"].tolist()]
            annual_mm = [round(float(v), 1) for v in sub_df["ANNUAL"].fillna(0).tolist()]
            jjas_mm = [round(float(v), 1) for v in sub_df["JJAS"].fillna(0).tolist()]
            monthly_means = [round(float(sub_df[m].dropna().mean()), 1) if m in sub_df.columns else 0.0 for m in months]
            chart_subtitle = f"Historical IMD Sub-Division Rainfall Records ({years[0]}–{years[-1]})"
        else:
            years = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
            annual_mm = [920, 1015, 1140, 1280, 1060, 995, 1110]
            jjas_mm = [340, 385, 410, 445, 360, 330, 390]
            monthly_means = [24, 13, 19, 44, 70, 52, 71, 96, 112, 182, 175, 81]
            chart_subtitle = "Simulated Baseline Rainfall Climatology (No IMD file detected)"

        return render_template(
            "charts.html",
            active_page="charts",
            subdivisions=subdivisions,
            selected_sub=selected_sub,
            chart_subtitle=chart_subtitle,
            chart_data_json=json.dumps({
                "years": years,
                "annual_mm": annual_mm,
                "jjas_mm": jjas_mm,
                "monthly_means": monthly_means,
            }),
        )

    @app.route("/alerts")
    @login_required
    def alerts_page():
        selected_level = request.args.get("risk_level", "")
        selected_type = request.args.get("disaster_type", "")

        conn = get_connection()
        try:
            all_rows = [dict(r) for r in conn.execute("SELECT * FROM alerts ORDER BY id DESC LIMIT 100").fetchall()]
        finally:
            conn.close()

        counts = {"Green": 0, "Yellow": 0, "Orange": 0, "Red": 0}
        filtered = []
        for row in all_rows:
            if row["alert_color"] in counts:
                counts[row["alert_color"]] += 1
            if selected_level and row["risk_level"] != selected_level:
                continue
            if selected_type and row["disaster_type"] != selected_type:
                continue
            filtered.append(row)

        return render_template(
            "alerts.html",
            active_page="alerts",
            alerts=filtered,
            counts=counts,
            selected_level=selected_level,
            selected_type=selected_type,
        )

    @app.route("/alerts/ack/<int:alert_id>", methods=["POST"])
    @login_required
    def acknowledge_alert(alert_id: int):
        conn = get_connection()
        try:
            conn.execute("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))
            conn.commit()
        finally:
            conn.close()
        log_activity(session["user"]["username"], session["user"].get("role", "user"), "ack_alert", f"Acknowledged alert #{alert_id}")
        flash(f"Alert #{alert_id} marked as acknowledged.", "success")
        return redirect(url_for("alerts_page"))

    @app.route("/profile", methods=["GET", "POST"])
    @login_required
    def profile_page():
        user = session["user"]
        if user.get("role") == "admin":
            flash("Admin profile uses Admin Studio.", "info")
            return redirect(url_for("admin_dashboard"))

        conn = get_connection()
        try:
            if request.method == "POST":
                full_name = request.form.get("full_name", "").strip()
                loc_pref = request.form.get("location_pref", "Chennai, Tamil Nadu").strip()
                conn.execute(
                    "UPDATE users SET full_name = ?, location_pref = ? WHERE id = ?",
                    (full_name, loc_pref, user["id"]),
                )
                conn.commit()
                session["user"]["full_name"] = full_name or user["username"]
                session["user"]["location_pref"] = loc_pref
                session.modified = True
                log_activity(user["username"], "user", "update_profile", f"Updated location preference to {loc_pref}")
                flash("Profile updated successfully.", "success")

            user_row = dict(conn.execute("SELECT id, username, email, full_name, location_pref, created_at FROM users WHERE id = ?", (user["id"],)).fetchone())
            activities = [
                dict(r)
                for r in conn.execute(
                    "SELECT * FROM user_activity WHERE actor_username = ? ORDER BY id DESC LIMIT 15",
                    (user["username"],),
                ).fetchall()
            ]
        finally:
            conn.close()

        return render_template(
            "profile.html",
            active_page="profile",
            user_row=user_row,
            locations=INDIA_LOCATIONS,
            activities=activities,
        )

    return app
