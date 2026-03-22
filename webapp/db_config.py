"""
Database configuration for SecurePay.

All DB-related settings are centralised here and read from environment
variables so that different environments (dev / test / prod) can be
configured without touching code.
"""

import os


# ── Core connection ─────────────────────────────────────────────
DATABASE_URL: str = os.environ.get(
    "DATABASE_URL",
    "mysql+pymysql://root@localhost:33011/securepay",
)

# ── SQLAlchemy settings ────────────────────────────────────────
SQLALCHEMY_DATABASE_URI: str = DATABASE_URL
SQLALCHEMY_TRACK_MODIFICATIONS: bool = False

# ── Connection-pool / engine options ───────────────────────────
# Pool-size options only apply to connection-pooled backends (MySQL,
# PostgreSQL, etc.) and must be omitted for SQLite.
_base_engine_options: dict = {
    # Recycle connections after 1 hour to avoid MySQL's
    # wait_timeout dropping idle connections.
    "pool_recycle": 3600,
    # Issue a lightweight "SELECT 1" before handing out a
    # connection so stale / broken ones are discarded.
    "pool_pre_ping": True,
}

if not DATABASE_URL.startswith("sqlite"):
    _base_engine_options.update({
        # Maximum number of connections kept in the pool.
        "pool_size": 10,
        # Extra connections allowed when the pool is exhausted.
        "max_overflow": 20,
    })

SQLALCHEMY_ENGINE_OPTIONS: dict = _base_engine_options

# ── App secret key ─────────────────────────────────────────────
SECRET_KEY: str = os.environ.get(
    "SECRET_KEY",
    "creditcard_fraud_prevention_secret_key",
)
