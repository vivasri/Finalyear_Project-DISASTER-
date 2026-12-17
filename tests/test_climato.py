"""Comprehensive automated test suite for the CLIMATO.AI web platform."""

import io
import os
import re
import sqlite3
import tempfile
import unittest
from pathlib import Path

from backend.config import Config
from backend.db import init_schema
from backend.routes import create_app
from init_db import bootstrap_admin


class ClimatoIntegrationTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.orig_db = Config.DATABASE_PATH
        self.orig_upload = Config.UPLOAD_DIR
        self.orig_models = Config.TRAINED_MODELS_DIR

        Config.DATABASE_PATH = Path(self.tmp_dir.name) / "test_climato.db"
        Config.UPLOAD_DIR = Path(self.tmp_dir.name) / "uploads"
        Config.TRAINED_MODELS_DIR = Path(self.tmp_dir.name) / "models"
        Config.OPENWEATHER_API_KEY = ""

        init_schema(Config.DATABASE_PATH)
        bootstrap_admin("admin", "admin@climato.ai", "TestAdmin@2026", db_path=Config.DATABASE_PATH)

        self.app = create_app()
        self.app.config["TESTING"] = True
        self.client = self.app.test_client()

    def tearDown(self):
        Config.DATABASE_PATH = self.orig_db
        Config.UPLOAD_DIR = self.orig_upload
        Config.TRAINED_MODELS_DIR = self.orig_models
        self.tmp_dir.cleanup()

    def test_01_branding_cleanliness(self):
        root = Path(__file__).resolve().parent.parent
        terms = [
            "jp" + "infotech",
            "jpi" + r"\s*" + "infotech",
            r"\b" + "jp" + "i" + r"\b",
            "terra" + "-guard",
        ]
        forbidden = re.compile("(" + "|".join(terms) + ")", re.IGNORECASE)
        scan_dirs = [root / "backend", root / "templates", root / "static"]
        scan_files = [root / "run.py", root / "init_db.py", root / ".env.example", root / "README.md"]

        for d in scan_dirs:
            for p in d.rglob("*"):
                if p.is_file() and p.suffix in {".py", ".html", ".css", ".js", ".svg"}:
                    text = p.read_text(encoding="utf-8", errors="ignore")
                    self.assertIsNone(forbidden.search(text), f"Forbidden branding text found in {p}")
        for f in scan_files:
            if f.exists():
                text = f.read_text(encoding="utf-8", errors="ignore")
                self.assertIsNone(forbidden.search(text), f"Forbidden branding text found in {f}")

    def test_02_sqlite_schema_tables(self):
        conn = sqlite3.connect(str(Config.DATABASE_PATH))
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        conn.close()
        expected = {
            "users",
            "admin",
            "uploaded_datasets",
            "trained_models",
            "predictions",
            "weather_records",
            "alerts",
            "user_activity",
        }
        self.assertTrue(expected.issubset(tables))

    def test_03_landing_and_auth_and_rbac(self):
        res = self.client.get("/")
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"CLIMATO.AI", res.data)

        # Register user
        reg = self.client.post(
            "/register",
            data={
                "username": "test_user",
                "full_name": "Test Analyst",
                "email": "analyst@climato.ai",
                "location_pref": "Chennai, Tamil Nadu",
                "password": "StrongPass123",
                "confirm_password": "StrongPass123",
            },
            follow_redirects=True,
        )
        self.assertEqual(reg.status_code, 200)
        self.assertIn(b"Account created successfully", reg.data)

        # Login as standard user
        login = self.client.post(
            "/login",
            data={"identifier": "test_user", "password": "StrongPass123"},
            follow_redirects=True,
        )
        self.assertEqual(login.status_code, 200)
        self.assertIn(b"All-India Geospatial Risk Map", login.data)

        # Standard user blocked from /admin
        blocked = self.client.get("/admin", follow_redirects=True)
        self.assertIn(b"Administrator privileges required", blocked.data)

    def test_04_admin_upload_train_and_predict_flow(self):
        # Admin login
        res = self.client.post(
            "/admin/login",
            data={"identifier": "admin", "password": "TestAdmin@2026"},
            follow_redirects=True,
        )
        self.assertEqual(res.status_code, 200)
        self.assertIn(b"Dataset Management &amp; Model Training Center", res.data)

        # Upload Flood CSV
        flood_csv = (
            "rainfall_mm,temperature_c,humidity_percent,river_water_level_m,soil_moisture,flood_occurred\n"
            + "\n".join(
                [f"{20 + i*5},{30 - i*0.1},{55 + i*0.8},{1.5 + i*0.15},{0.25 + i*0.015},{1 if i >= 18 else 0}" for i in range(36)]
            )
        ).encode("utf-8")

        up_flood = self.client.post(
            "/admin/upload",
            data={"domain": "flood", "dataset_file": (io.BytesIO(flood_csv), "sample_flood.csv")},
            content_type="multipart/form-data",
            follow_redirects=True,
        )
        self.assertEqual(up_flood.status_code, 200)
        self.assertIn(b"sample_flood.csv", up_flood.data)

        conn = sqlite3.connect(str(Config.DATABASE_PATH))
        ds_id = conn.execute("SELECT id FROM uploaded_datasets WHERE domain='flood' ORDER BY id DESC LIMIT 1").fetchone()[0]
        conn.close()

        train_flood = self.client.post(
            "/admin/train",
            data={"domain": "flood", "dataset_id": str(ds_id)},
            follow_redirects=True,
        )
        self.assertEqual(train_flood.status_code, 200)
        self.assertIn(b"Random Forest (Flood Classifier)", train_flood.data)

        # Load Landslide Demo CSV & train
        demo_ls = self.client.post("/admin/load-demo", data={"domain": "landslide"}, follow_redirects=True)
        self.assertEqual(demo_ls.status_code, 200)

        conn = sqlite3.connect(str(Config.DATABASE_PATH))
        ls_id = conn.execute("SELECT id FROM uploaded_datasets WHERE domain='landslide' ORDER BY id DESC LIMIT 1").fetchone()[0]
        conn.close()

        train_ls = self.client.post(
            "/admin/train",
            data={"domain": "landslide", "dataset_id": str(ls_id)},
            follow_redirects=True,
        )
        self.assertEqual(train_ls.status_code, 200)
        self.assertIn(b"Random Forest (Landslide Classifier)", train_ls.data)

        # Run Flood & Landslide Predictions + check all user pages
        flood_pred = self.client.post(
            "/flood-prediction",
            data={
                "location": "Chennai, Tamil Nadu",
                "rainfall_mm": "210",
                "temperature_c": "26.5",
                "humidity_pct": "91",
                "water_level_m": "6.8",
                "soil_moisture": "0.85",
            },
            follow_redirects=True,
        )
        self.assertEqual(flood_pred.status_code, 200)
        self.assertIn(b"Flood Assessment", flood_pred.data)

        ls_pred = self.client.post(
            "/landslide-prediction",
            data={
                "location": "Wayanad, Kerala",
                "rainfall_mm": "175",
                "soil_moisture": "0.82",
                "slope_angle": "31.5",
                "elevation_m": "1200",
                "soil_type": "Lateritic Clay",
            },
            follow_redirects=True,
        )
        self.assertEqual(ls_pred.status_code, 200)
        self.assertIn(b"Landslide Assessment", ls_pred.data)

        for route in ["/dashboard", "/weather", "/analytics", "/charts", "/alerts", "/api/location-intel?q=Wayanad"]:
            r = self.client.get(route)
            self.assertEqual(r.status_code, 200, f"Route {route} failed")

    def test_05_api_profile_alerts_and_logout(self):
        self.client.post(
            "/register",
            data={
                "username": "user2",
                "full_name": "Priya Nair",
                "email": "priya@climato.ai",
                "location_pref": "Wayanad, Kerala",
                "password": "Password123",
                "confirm_password": "Password123",
            },
        )
        self.client.post("/login", data={"identifier": "user2", "password": "Password123"})

        # REST prediction APIs
        api_f = self.client.post(
            "/api/predict/flood",
            json={"location": "Mumbai", "rainfall_mm": 180, "temperature_c": 27, "humidity_pct": 89, "water_level_m": 5.5, "soil_moisture": 0.78},
        )
        self.assertEqual(api_f.status_code, 200)
        self.assertIn("probability", api_f.get_json())

        api_l = self.client.post(
            "/api/predict/landslide",
            json={"location": "Ooty", "rainfall_mm": 140, "soil_moisture": 0.75, "slope_angle": 28.4, "elevation_m": 2240, "soil_type": "Lateritic Clay"},
        )
        self.assertEqual(api_l.status_code, 200)
        self.assertIn("probability", api_l.get_json())

        # Input validation check (rainfall > 1000 rejected cleanly)
        bad_flood = self.client.post(
            "/flood-prediction",
            data={"location": "Chennai, Tamil Nadu", "rainfall_mm": "5000", "temperature_c": "28", "humidity_pct": "80", "water_level_m": "3", "soil_moisture": "0.5"},
            follow_redirects=True,
        )
        self.assertIn(b"Invalid input", bad_flood.data)

        # Profile update
        prof = self.client.post(
            "/profile",
            data={"full_name": "Priya N.", "location_pref": "Chennai, Tamil Nadu"},
            follow_redirects=True,
        )
        self.assertEqual(prof.status_code, 200)
        self.assertIn(b"Profile updated successfully", prof.data)

        # Acknowledge alert #1
        ack = self.client.post("/alerts/ack/1", follow_redirects=True)
        self.assertEqual(ack.status_code, 200)
        self.assertIn(b"marked as acknowledged", ack.data)

        # Logout
        out = self.client.get("/logout", follow_redirects=True)
        self.assertEqual(out.status_code, 200)
        self.assertIn(b"signed out of CLIMATO.AI", out.data)


if __name__ == "__main__":
    unittest.main(verbosity=2)
