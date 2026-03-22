"""
SQLAlchemy models for SecurePay – User, WebAuthn Credential, and Transaction.
"""

from datetime import datetime, timezone
from flask_sqlalchemy import SQLAlchemy

db = SQLAlchemy()


class User(db.Model):
    """Registered user (identified by email)."""

    __tablename__ = "users"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    display_name = db.Column(db.String(255), nullable=True)
    password_hash = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    # Relationships
    credentials = db.relationship(
        "WebAuthnCredential", back_populates="user", cascade="all, delete-orphan"
    )
    transactions = db.relationship(
        "Transaction", back_populates="user", cascade="all, delete-orphan"
    )
    saved_cards = db.relationship(
        "SavedCard", back_populates="user", cascade="all, delete-orphan"
    )

    def __repr__(self):
        return f"<User {self.email}>"


class WebAuthnCredential(db.Model):
    """A passkey / WebAuthn credential bound to a user."""

    __tablename__ = "webauthn_credentials"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    # WebAuthn credential IDs are typically ≤ 1024 bytes;
    # VARBINARY(1024) lets MySQL use it in a UNIQUE index.
    credential_id = db.Column(db.VARBINARY(1024), nullable=False, unique=True)
    public_key = db.Column(db.LargeBinary, nullable=False)
    sign_count = db.Column(db.Integer, default=0)
    label = db.Column(db.String(100), nullable=True)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", back_populates="credentials")

    def __repr__(self):
        return f"<WebAuthnCredential user_id={self.user_id}>"


class Transaction(db.Model):
    """A credit-card transaction record."""

    __tablename__ = "transactions"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    txn_id = db.Column(db.String(50), unique=True, nullable=False, index=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    card_masked = db.Column(db.String(20), nullable=False)
    card_holder = db.Column(db.String(255), nullable=False)
    amount = db.Column(db.Float, nullable=False)
    status = db.Column(db.String(20), nullable=False)  # SUCCESS | BLOCKED
    merchant_category = db.Column(db.String(50), nullable=True)  # retail, electronics, etc.
    # Store fraud-check result as JSON text
    fraud_check_json = db.Column(db.Text, nullable=True)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", back_populates="transactions")

    # ── Convenience helpers ──────────────────────────────────────

    def to_dict(self) -> dict:
        """Return a dict matching the legacy in-memory format used by templates."""
        import json as _json

        fraud_check = {}
        if self.fraud_check_json:
            try:
                fraud_check = _json.loads(self.fraud_check_json)
            except _json.JSONDecodeError:
                pass

        return {
            "id": self.txn_id,
            "card": self.card_masked,
            "holder": self.card_holder,
            "amount": str(self.amount),
            "email": self.user.email if self.user else "",
            "status": self.status,
            "fraud_check": fraud_check,
            "timestamp": self.timestamp.strftime("%Y-%m-%d %H:%M:%S") if self.timestamp else "",
        }

    def __repr__(self):
        return f"<Transaction {self.txn_id} {self.status}>"


class SavedCard(db.Model):
    """A saved credit card (masked) for returning users."""

    __tablename__ = "saved_cards"

    id = db.Column(db.Integer, primary_key=True, autoincrement=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    card_masked = db.Column(db.String(20), nullable=False)   # XXXX-XXXX-XXXX-1234
    card_holder = db.Column(db.String(255), nullable=False)
    expiry = db.Column(db.String(10), nullable=False)        # MM/YYYY
    card_label = db.Column(db.String(100), nullable=True)    # e.g. "Visa ending 1234"
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(timezone.utc))

    user = db.relationship("User", back_populates="saved_cards")

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "card_masked": self.card_masked,
            "card_holder": self.card_holder,
            "expiry": self.expiry,
            "card_label": self.card_label or self.card_masked,
        }

    def __repr__(self):
        return f"<SavedCard {self.card_masked}>"
