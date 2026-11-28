"""
models.py – SQLAlchemy ORM models for ALSKINCARE AI.

Tables:
  user     – registered accounts
  analysis – one row per successful /api/analyze call (for future dashboard)
"""

import uuid
import json
from datetime import datetime, timezone
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
from extensions import db


def _utcnow():
    return datetime.now(timezone.utc)


def _new_uuid():
    return str(uuid.uuid4())


# ── User ──────────────────────────────────────────────────────────────────────
class User(UserMixin, db.Model):
    __tablename__ = "user"

    id            = db.Column(db.String(36),  primary_key=True, default=_new_uuid)
    name          = db.Column(db.String(50),  nullable=False)
    email         = db.Column(db.String(255), nullable=False, unique=True, index=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False)
    last_login_at = db.Column(db.DateTime(timezone=True), nullable=True)
    is_active     = db.Column(db.Boolean, default=True, nullable=False)

    # Relationship
    analyses = db.relationship("Analysis", back_populates="user",
                               lazy="dynamic", cascade="all, delete-orphan")

    # ── Password helpers ──────────────────────────────────────────────────────
    def set_password(self, raw_password: str):
        """Hash and store password using werkzeug scrypt."""
        self.password_hash = generate_password_hash(raw_password, method="scrypt")

    def check_password(self, raw_password: str) -> bool:
        return check_password_hash(self.password_hash, raw_password)

    # ── Flask-Login interface ─────────────────────────────────────────────────
    def get_id(self):
        return self.id

    # ── Serialization ─────────────────────────────────────────────────────────
    def to_dict(self):
        return {
            "id":         self.id,
            "name":       self.name,
            "email":      self.email,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

    def __repr__(self):
        return f"<User {self.email}>"


# ── Analysis ──────────────────────────────────────────────────────────────────
class Analysis(db.Model):
    __tablename__ = "analysis"

    id              = db.Column(db.String(36), primary_key=True, default=_new_uuid)
    user_id         = db.Column(db.String(36), db.ForeignKey("user.id", ondelete="CASCADE"),
                                nullable=False, index=True)
    created_at      = db.Column(db.DateTime(timezone=True), default=_utcnow, nullable=False)
    skin_type       = db.Column(db.String(30),  nullable=True)
    health_score    = db.Column(db.Integer,      nullable=True)
    conditions_json = db.Column(db.Text,         nullable=True)   # JSON blob

    # Relationship
    user = db.relationship("User", back_populates="analyses")

    routine_note = db.relationship("RoutineNote", back_populates="analysis",
                                   uselist=False, cascade="all, delete-orphan")

    # ── Helpers ───────────────────────────────────────────────────────────────
    @property
    def conditions(self):
        """Return the conditions dict parsed from JSON."""
        if self.conditions_json:
            try:
                return json.loads(self.conditions_json)
            except (ValueError, TypeError):
                pass
        return {}

    @conditions.setter
    def conditions(self, value: dict):
        self.conditions_json = json.dumps(value)

    def to_dict(self):
        created_at = self.created_at
        if created_at is not None and created_at.tzinfo is None:
            created_at = created_at.replace(tzinfo=timezone.utc)
        return {
            "id":           self.id,
            "created_at":   created_at.isoformat() if created_at else None,
            "skin_type":    self.skin_type,
            "health_score": self.health_score,
            "conditions":   self.conditions,
        }

    def __repr__(self):
        return f"<Analysis {self.id} user={self.user_id}>"



class RoutineNote(db.Model):
    __tablename__ = "routine_note"

    analysis_id = db.Column(db.String(36), db.ForeignKey("analysis.id", ondelete="CASCADE"),
                            primary_key=True)
    text = db.Column(db.String(500), nullable=False)
    analysis = db.relationship("Analysis", back_populates="routine_note")
