"""
Database Initialization & Secure Admin Bootstrap Script for CLIMATO.AI.

Usage:
    python init_db.py
    python init_db.py --admin-password "<strong-password>"
    or set CLIMATO_ADMIN_PASSWORD in .env / environment variables.
"""

import argparse
import os
import secrets
import sys
from pathlib import Path

from werkzeug.security import generate_password_hash

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.config import Config
from backend.db import get_connection, init_schema, log_activity, utc_now_iso
from backend.sample_datasets import ensure_sample_datasets_and_seed_alerts


def bootstrap_admin(
    username: str,
    email: str,
    password: str,
    db_path: Path | None = None,
    force_reset: bool = False,
) -> tuple[bool, str]:
    conn = get_connection(db_path)
    try:
        existing = conn.execute("SELECT id, username FROM admin WHERE username = ?", (username,)).fetchone()
        if existing and not force_reset:
            return False, f"Admin account '{username}' already exists."

        pw_hash = generate_password_hash(password)
        if existing and force_reset:
            conn.execute(
                "UPDATE admin SET email = ?, password_hash = ? WHERE id = ?",
                (email, pw_hash, existing["id"]),
            )
            action = "admin_password_reset"
            msg = f"Updated password for existing admin '{username}'."
        else:
            conn.execute(
                "INSERT INTO admin (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, pw_hash, utc_now_iso()),
            )
            action = "admin_created"
            msg = f"Created default admin account '{username}'."

        conn.commit()
        log_activity(username, "admin", action, "Secure admin setup via init_db.py", db_path=db_path)
        return True, msg
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Initialize CLIMATO.AI SQLite database & admin user.")
    parser.add_argument("--admin-user", default=os.environ.get("CLIMATO_ADMIN_USER", "admin"))
    parser.add_argument("--admin-email", default=os.environ.get("CLIMATO_ADMIN_EMAIL", "admin@climato.ai"))
    parser.add_argument("--admin-password", default=os.environ.get("CLIMATO_ADMIN_PASSWORD", ""))
    parser.add_argument("--reset-admin", action="store_true", help="Reset password if admin already exists")
    args = parser.parse_args()

    Config.ensure_directories()
    init_schema()

    conn = get_connection()
    admin_exists = conn.execute("SELECT COUNT(*) FROM admin").fetchone()[0] > 0
    conn.close()

    generated = False
    password = args.admin_password.strip()
    if (not admin_exists or args.reset_admin) and not password:
        password = secrets.token_urlsafe(12)
        generated = True

    if password:
        changed, message = bootstrap_admin(
            username=args.admin_user,
            email=args.admin_email,
            password=password,
            force_reset=args.reset_admin,
        )
        print(f"[CLIMATO.AI DB] {message}")
        if changed and generated:
            print("[CLIMATO.AI DB] One-time generated Admin credentials (save or change via CLIMATO_ADMIN_PASSWORD):")
            print(f"    Username : {args.admin_user}")
            print(f"    Password : {password}")
    else:
        print(f"[CLIMATO.AI DB] Admin account already initialized for '{args.admin_user}'.")

    ensure_sample_datasets_and_seed_alerts()
    print(f"[CLIMATO.AI DB] SQLite initialized at: {Config.DATABASE_PATH}")


if __name__ == "__main__":
    main()
