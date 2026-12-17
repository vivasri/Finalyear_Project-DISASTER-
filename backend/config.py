"""Configuration settings for CLIMATO.AI platform."""

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class Config:
    BRAND_NAME = "CLIMATO.AI"
    TAGLINE = "Predict Today. Protect Tomorrow."
    SECRET_KEY = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32).hex()

    DATABASE_DIR = BASE_DIR / "database"
    DATABASE_PATH = DATABASE_DIR / "climato_ai.db"

    UPLOAD_DIR = BASE_DIR / "uploads"
    TRAINED_MODELS_DIR = BASE_DIR / "trained_models"
    SAMPLE_DATA_DIR = BASE_DIR / "data" / "climato_samples"
    RAW_DATA_DIR = BASE_DIR / "data" / "raw"

    ALLOWED_EXTENSIONS = {"csv", "xlsx", "xls"}
    MAX_CONTENT_LENGTH = 32 * 1024 * 1024  # 32 MB upload limit

    OPENWEATHER_API_KEY = os.environ.get("OPENWEATHER_API_KEY", "").strip()
    GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()

    @classmethod
    def ensure_directories(cls) -> None:
        for path in [
            cls.DATABASE_DIR,
            cls.UPLOAD_DIR,
            cls.TRAINED_MODELS_DIR,
            cls.SAMPLE_DATA_DIR,
        ]:
            path.mkdir(parents=True, exist_ok=True)
