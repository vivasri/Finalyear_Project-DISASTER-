"""SQLite database management and schema definition for CLIMATO.AI."""

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from backend.config import Config


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    target = db_path or Config.DATABASE_PATH
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_schema(db_path: Optional[Path] = None) -> None:
    """Create all 8 relational SQLite tables required by CLIMATO.AI."""
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                full_name TEXT DEFAULT '',
                location_pref TEXT DEFAULT 'Chennai, Tamil Nadu',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS admin (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL UNIQUE,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS uploaded_datasets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL CHECK(domain IN ('flood', 'landslide')),
                filename TEXT NOT NULL,
                filepath TEXT NOT NULL,
                row_count INTEGER NOT NULL,
                col_count INTEGER NOT NULL,
                columns_json TEXT NOT NULL,
                missing_count INTEGER NOT NULL DEFAULT 0,
                stats_json TEXT NOT NULL DEFAULT '{}',
                uploaded_by TEXT NOT NULL,
                uploaded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS trained_models (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                domain TEXT NOT NULL CHECK(domain IN ('flood', 'landslide')),
                model_name TEXT NOT NULL,
                model_path TEXT NOT NULL,
                dataset_id INTEGER,
                records_used INTEGER NOT NULL,
                status TEXT NOT NULL,
                accuracy REAL NOT NULL,
                precision_score REAL NOT NULL,
                recall_score REAL NOT NULL,
                f1_score REAL NOT NULL,
                confusion_matrix_json TEXT NOT NULL,
                feature_columns_json TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 0,
                trained_by TEXT NOT NULL,
                trained_at TEXT NOT NULL,
                FOREIGN KEY (dataset_id) REFERENCES uploaded_datasets(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                username TEXT NOT NULL,
                domain TEXT NOT NULL CHECK(domain IN ('flood', 'landslide')),
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                inputs_json TEXT NOT NULL,
                probability REAL NOT NULL,
                risk_category TEXT NOT NULL,
                explanation TEXT NOT NULL,
                recommendations_json TEXT NOT NULL,
                model_source TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS weather_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_name TEXT NOT NULL,
                latitude REAL NOT NULL,
                longitude REAL NOT NULL,
                temperature_c REAL NOT NULL,
                condition TEXT NOT NULL,
                rainfall_mm REAL NOT NULL,
                humidity_pct REAL NOT NULL,
                wind_speed_kmh REAL NOT NULL,
                source_mode TEXT NOT NULL,
                forecast_json TEXT NOT NULL DEFAULT '[]',
                recorded_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                location_name TEXT NOT NULL,
                disaster_type TEXT NOT NULL,
                risk_level TEXT NOT NULL CHECK(risk_level IN ('Safe', 'Moderate', 'High', 'Critical')),
                alert_color TEXT NOT NULL CHECK(alert_color IN ('Green', 'Yellow', 'Orange', 'Red')),
                recommended_action TEXT NOT NULL,
                is_demo INTEGER NOT NULL DEFAULT 1,
                acknowledged INTEGER NOT NULL DEFAULT 0,
                created_by TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS user_activity (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_username TEXT NOT NULL,
                actor_role TEXT NOT NULL,
                action TEXT NOT NULL,
                details TEXT DEFAULT '',
                ip_address TEXT DEFAULT '',
                created_at TEXT NOT NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()


def log_activity(
    actor_username: str,
    actor_role: str,
    action: str,
    details: str = "",
    ip_address: str = "",
    db_path: Optional[Path] = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO user_activity (actor_username, actor_role, action, details, ip_address, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (actor_username, actor_role, action, details, ip_address, utc_now_iso()),
        )
        conn.commit()
    finally:
        conn.close()


def get_latest_model_record(domain: str, db_path: Optional[Path] = None) -> Optional[dict[str, Any]]:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            """
            SELECT * FROM trained_models
            WHERE domain = ? AND status = 'Completed'
            ORDER BY id DESC LIMIT 1
            """,
            (domain,),
        ).fetchone()
        if not row:
            return None
        record = dict(row)
        record["confusion_matrix"] = json.loads(record["confusion_matrix_json"])
        record["feature_columns"] = json.loads(record["feature_columns_json"])
        return record
    finally:
        conn.close()
