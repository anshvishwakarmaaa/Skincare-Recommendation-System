"""
extensions.py – Initialize Flask extensions without creating circular imports.
Each extension is instantiated here and wired into the app via init_app() in app.py.
"""

from flask_sqlalchemy import SQLAlchemy
from flask_migrate import Migrate
from flask_login import LoginManager
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from flask_talisman import Talisman
from flask_wtf.csrf import CSRFProtect

# ── SQLAlchemy ──────────────────────────────────────────────────────────────
db = SQLAlchemy()

# ── Flask-Migrate ────────────────────────────────────────────────────────────
migrate = Migrate()

# ── Flask-Login ──────────────────────────────────────────────────────────────
login_manager = LoginManager()
login_manager.login_view = None  # We handle redirects in JS; API returns 401
login_manager.session_protection = "strong"

@login_manager.unauthorized_handler
def unauthorized():
    from flask import jsonify
    return jsonify({"error": "Authentication required", "authenticated": False}), 401

# ── Flask-Limiter ────────────────────────────────────────────────────────────
limiter = Limiter(
    key_func=get_remote_address,
    default_limits=[],          # No global limit; apply per-route
    storage_uri="memory://",    # Use Redis by setting RATELIMIT_STORAGE_URI env var
)

# ── Flask-Talisman (Security headers) ───────────────────────────────────────
# CSP allows Chart.js CDN and Google Fonts already used by the app.
# Disabled by default (talisman_enabled=False for dev); app.py enables it in prod.
talisman = Talisman()

# ── CSRF Protection ──────────────────────────────────────────────────────────
csrf = CSRFProtect()
