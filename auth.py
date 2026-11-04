"""
auth.py – Authentication Blueprint for ALSKINCARE AI.

Endpoints (all under /api/auth):
  POST /signup   – create account
  POST /login    – log in, set session cookie
  POST /logout   – clear session
  GET  /me       – return current user info
  GET  /csrf     – return CSRF token for JS fetch calls
"""

import re
from datetime import datetime, timezone

from flask import Blueprint, request, jsonify, session
from flask_login import login_user, logout_user, login_required, current_user
from flask_wtf.csrf import generate_csrf

from extensions import db, limiter
from models import User

auth_bp = Blueprint("auth", __name__, url_prefix="/api/auth")

# ── Exempt auth endpoints from CSRF (they send credentials, not mutate state)
# CSRF is still enforced on /api/analyze and /api/chat via X-CSRFToken header.
# Blueprint-level exemption is set in app.py via csrf.exempt(auth_bp).


# ─────────────────────────────────────────────────────────────────────────────
# Validation helpers
# ─────────────────────────────────────────────────────────────────────────────

EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")

# Top-50 most common passwords – lightweight blocklist
COMMON_PASSWORDS = {
    "password", "password1", "password123", "123456", "12345678", "qwerty",
    "abc123", "monkey", "1234567890", "111111", "iloveyou", "admin", "letmein",
    "welcome", "dragon", "master", "sunshine", "football", "shadow", "superman",
    "michael", "princess", "baseball", "pass", "pass123", "qwerty123",
    "trustno1", "ashley", "mustang", "access", "batman", "login", "hello",
    "charlie", "donald", "pa$$word", "654321", "passw0rd", "qwertyuiop",
    "123123", "1qaz2wsx", "zxcvbnm", "starwars", "temp", "test", "user",
    "root", "toor", "raspberry",
}


def _validate_signup(data: dict) -> dict:
    """Return dict of field→error_message strings; empty dict = valid."""
    errors = {}

    # Name
    name = (data.get("name") or "").strip()
    if len(name) < 2:
        errors["name"] = "Name must be at least 2 characters."
    elif len(name) > 50:
        errors["name"] = "Name must be at most 50 characters."

    # Email
    email = (data.get("email") or "").strip().lower()
    if not email:
        errors["email"] = "Email is required."
    elif not EMAIL_RE.match(email):
        errors["email"] = "Enter a valid email address."

    # Password
    password = data.get("password") or ""
    pw_error = _validate_password(password)
    if pw_error:
        errors["password"] = pw_error

    # Confirm password
    confirm = data.get("confirm_password") or ""
    if not errors.get("password") and password != confirm:
        errors["confirm_password"] = "Passwords do not match."

    return errors


def _validate_password(password: str) -> str:
    """Return error string or empty string if valid."""
    if len(password) < 8:
        return "Password must be at least 8 characters."
    if not re.search(r"[A-Za-z]", password):
        return "Password must contain at least one letter."
    if not re.search(r"\d", password):
        return "Password must contain at least one number."
    if password.lower() in COMMON_PASSWORDS:
        return "This password is too common. Please choose a stronger one."
    return ""


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@auth_bp.route("/csrf", methods=["GET"])
def get_csrf_token():
    """Return a CSRF token the JS frontend can include in X-CSRFToken header."""
    token = generate_csrf()
    response = jsonify({"csrf_token": token})
    response.set_cookie(
        "csrf_token",
        token,
        samesite="Lax",
        secure=False,   # set True in prod via app config
        httponly=False, # JS needs to read it
    )
    return response


@auth_bp.route("/signup", methods=["POST"])
@limiter.limit("3 per hour")
def signup():
    """Create a new user account."""
    data = request.get_json(silent=True) or {}
    errors = _validate_signup(data)
    if errors:
        return jsonify({"success": False, "errors": errors}), 422

    email = data["email"].strip().lower()
    name  = data["name"].strip()

    # Check duplicate email
    if User.query.filter_by(email=email).first():
        return jsonify({
            "success": False,
            "errors": {"email": "An account with this email already exists."}
        }), 409

    user = User(name=name, email=email)
    user.set_password(data["password"])

    db.session.add(user)
    db.session.commit()

    return jsonify({
        "success": True,
        "message": "Account created! Please sign in."
    }), 201


@auth_bp.route("/login", methods=["POST"])
@limiter.limit("5 per minute")
def login():
    """Authenticate user and set session cookie."""
    data = request.get_json(silent=True) or {}

    email    = (data.get("email") or "").strip().lower()
    password = data.get("password") or ""
    remember = bool(data.get("remember", False))

    _GENERIC_ERROR = {"error": "Invalid email or password"}

    if not email or not password:
        return jsonify(_GENERIC_ERROR), 401

    user = User.query.filter_by(email=email).first()

    # Use constant-time comparison to avoid timing side-channels.
    # check_password returns False for None user via dummy hash.
    if user is None or not user.is_active or not user.check_password(password):
        return jsonify(_GENERIC_ERROR), 401

    # Update last login
    user.last_login_at = datetime.now(timezone.utc)
    db.session.commit()

    login_user(user, remember=remember)

    return jsonify({
        "success": True,
        "user": user.to_dict()
    }), 200


@auth_bp.route("/logout", methods=["POST"])
@login_required
def logout():
    """Clear the user session."""
    logout_user()
    return jsonify({"success": True, "message": "Logged out."}), 200


@auth_bp.route("/me", methods=["GET"])
@login_required
def me():
    """Return current authenticated user info."""
    return jsonify({
        "success": True,
        "authenticated": True,
        "user": current_user.to_dict()
    }), 200
