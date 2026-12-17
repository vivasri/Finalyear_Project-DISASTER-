"""Authentication, password hashing, session guards, and user management for CLIMATO.AI."""

import re
from functools import wraps
from pathlib import Path
from typing import Optional

from flask import flash, redirect, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

from backend.db import get_connection, log_activity, utc_now_iso

EMAIL_REGEX = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
USERNAME_REGEX = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")


def validate_registration(username: str, email: str, password: str, confirm_password: str) -> Optional[str]:
    if not USERNAME_REGEX.match(username):
        return "Username must be 3-32 characters (letters, numbers, underscore, dot, hyphen)."
    if not EMAIL_REGEX.match(email):
        return "Please enter a valid email address."
    if len(password) < 8:
        return "Password must be at least 8 characters long."
    if password != confirm_password:
        return "Passwords do not match."
    return None


def register_user(
    username: str,
    email: str,
    password: str,
    full_name: str = "",
    location_pref: str = "Chennai, Tamil Nadu",
    db_path: Optional[Path] = None,
) -> tuple[bool, str]:
    username = username.strip()
    email = email.strip().lower()
    conn = get_connection(db_path)
    try:
        existing = conn.execute(
            "SELECT id FROM users WHERE username = ? OR email = ?",
            (username, email),
        ).fetchone()
        if existing:
            return False, "An account with that username or email already exists."

        admin_conflict = conn.execute(
            "SELECT id FROM admin WHERE username = ? OR email = ?",
            (username, email),
        ).fetchone()
        if admin_conflict:
            return False, "This username or email is reserved."

        pw_hash = generate_password_hash(password)
        conn.execute(
            """
            INSERT INTO users (username, email, password_hash, full_name, location_pref, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (username, email, pw_hash, full_name.strip(), location_pref.strip(), utc_now_iso()),
        )
        conn.commit()
        log_activity(username, "user", "register", "New CLIMATO.AI user registered", db_path=db_path)
        return True, "Account created successfully! Please sign in."
    finally:
        conn.close()


def authenticate_account(
    identifier: str,
    password: str,
    role_hint: str = "auto",
    ip_address: str = "",
    db_path: Optional[Path] = None,
) -> tuple[bool, Optional[dict], str]:
    """Verify credentials against admin or users SQLite tables."""
    ident = identifier.strip()
    if not ident or not password:
        return False, None, "Username/Email and password are required."

    conn = get_connection(db_path)
    try:
        if role_hint in ("admin", "auto"):
            adm = conn.execute(
                "SELECT * FROM admin WHERE username = ? OR lower(email) = lower(?)",
                (ident, ident),
            ).fetchone()
            if adm and check_password_hash(adm["password_hash"], password):
                log_activity(adm["username"], "admin", "login", "Admin studio login", ip_address, db_path=db_path)
                return True, {
                    "id": adm["id"],
                    "username": adm["username"],
                    "email": adm["email"],
                    "role": "admin",
                    "full_name": "Platform Administrator",
                    "location_pref": "All-India Command Center",
                }, "Welcome back, Administrator! Signed in successfully."

        if role_hint in ("user", "auto"):
            usr = conn.execute(
                "SELECT * FROM users WHERE username = ? OR lower(email) = lower(?)",
                (ident, ident),
            ).fetchone()
            if usr and check_password_hash(usr["password_hash"], password):
                log_activity(usr["username"], "user", "login", "User dashboard login", ip_address, db_path=db_path)
                return True, {
                    "id": usr["id"],
                    "username": usr["username"],
                    "email": usr["email"],
                    "role": "user",
                    "full_name": usr["full_name"] or usr["username"],
                    "location_pref": usr["location_pref"] or "Chennai, Tamil Nadu",
                }, f"Welcome back, {usr['username']}! Signed in successfully."

        log_activity(ident, role_hint, "failed_login", "Invalid login attempt", ip_address, db_path=db_path)
        return False, None, "Invalid username/email or password."
    finally:
        conn.close()


def login_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        if "user" not in session:
            flash("Please sign in to access the CLIMATO.AI dashboard.", "warning")
            return redirect(url_for("login", next=request.path))
        return view_func(*args, **kwargs)

    return wrapped


def admin_required(view_func):
    @wraps(view_func)
    def wrapped(*args, **kwargs):
        user = session.get("user")
        if not user:
            flash("Administrator sign in required.", "warning")
            return redirect(url_for("admin_login"))
        if user.get("role") != "admin":
            flash("Access denied: Administrator privileges required.", "danger")
            return redirect(url_for("dashboard"))
        return view_func(*args, **kwargs)

    return wrapped
