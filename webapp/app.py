from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from functools import wraps
import random
import string
import json
import base64
import os
from datetime import datetime, timezone, timedelta
from werkzeug.security import generate_password_hash, check_password_hash

import numpy as np
import joblib
from webauthn.registration.generate_registration_options import generate_registration_options
from webauthn.registration.verify_registration_response import verify_registration_response
from webauthn.authentication.generate_authentication_options import generate_authentication_options
from webauthn.authentication.verify_authentication_response import verify_authentication_response
from webauthn.helpers import options_to_json, bytes_to_base64url, base64url_to_bytes
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    ResidentKeyRequirement,
    UserVerificationRequirement,
    AttestationConveyancePreference,
    PublicKeyCredentialDescriptor,
    AuthenticatorTransport,
)

from models import db, User, WebAuthnCredential, Transaction, SavedCard
import db_config

app = Flask(__name__)
app.secret_key = db_config.SECRET_KEY

# ── MySQL Database Configuration (see db_config.py) ────────────
app.config["SQLALCHEMY_DATABASE_URI"] = db_config.SQLALCHEMY_DATABASE_URI
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = db_config.SQLALCHEMY_TRACK_MODIFICATIONS
app.config["SQLALCHEMY_ENGINE_OPTIONS"] = db_config.SQLALCHEMY_ENGINE_OPTIONS

db.init_app(app)

# ── Load ML Fraud Detection Model ──────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
fraud_model = joblib.load(os.path.join(MODEL_DIR, "fraud_model.pkl"))
amount_scaler = joblib.load(os.path.join(MODEL_DIR, "amount_scaler.pkl"))
feature_cols = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))


# ── Risk scoring tables derived from fraud pattern analysis ────
# Maps user-collected metadata to V-feature adjustments.
# V1-V28 are PCA components; these mappings approximate the effect
# of real-world fraud signals on those components based on feature
# importance and correlation analysis from training.

TXN_TYPE_RISK = {
    "online_purchase":  {"V14": -0.8, "V12": -0.5, "V10": -0.3, "V4": 0.3, "V11": 0.2},
    "in_store":         {"V14": 0.8,  "V12": 0.5,  "V10": 0.3,  "V4": -0.3, "V11": -0.2},
    "contactless":      {"V14": 0.4,  "V12": 0.3,  "V10": 0.2,  "V4": -0.1, "V11": -0.1},
    "atm_withdrawal":   {"V14": -2.5, "V12": -2.0, "V10": -1.5, "V4": 1.2, "V11": 0.8},
    "phone_order":      {"V14": -1.8, "V12": -1.2, "V10": -0.8, "V4": 0.6, "V11": 0.5},
    "recurring":        {"V14": 1.0,  "V12": 0.6,  "V10": 0.4,  "V4": -0.4, "V11": -0.3},
}

MERCHANT_RISK = {
    "retail":        {"V17": 0.3,  "V3": 0.2,  "V7": 0.1},
    "food_dining":   {"V17": 0.5,  "V3": 0.4,  "V7": 0.2},
    "electronics":   {"V17": -2.5, "V3": -2.0, "V7": -1.5},
    "travel":        {"V17": -2.0, "V3": -1.5, "V7": -1.0},
    "gas_station":   {"V17": -0.8, "V3": -0.5, "V7": -0.3},
    "entertainment": {"V17": -0.6, "V3": -0.3, "V7": -0.2},
    "healthcare":    {"V17": 0.6,  "V3": 0.5,  "V7": 0.3},
    "utilities":     {"V17": 0.7,  "V3": 0.5,  "V7": 0.3},
    "gift_cards":    {"V17": -3.0, "V3": -2.5, "V7": -2.0},
    "other":         {"V17": 0.0,  "V3": 0.0,  "V7": 0.0},
}

DEVICE_RISK = {
    "desktop":      {"V16": 0.3,  "V2": 0.2},
    "mobile":       {"V16": 0.1,  "V2": 0.1},
    "tablet":       {"V16": 0.0,  "V2": 0.0},
    "pos_terminal": {"V16": 0.5,  "V2": 0.3},
    "other":        {"V16": -1.0, "V2": -1.0},
}


def predict_fraud(amount: float, txn_context: dict) -> dict:
    """
    Run ML fraud detection using real transaction metadata collected
    from the user. Maps transaction type, merchant category, device,
    country, frequency, and first-merchant flag into the model's
    V1-V28 PCA feature space using risk-scoring tables, then predicts.
    """
    import pandas as pd

    # Start with neutral (zero) V-features
    feature_values = {col: 0.0 for col in feature_cols}

    # ── Scale Amount ──
    amount_df = pd.DataFrame({"Amount": [amount]})
    feature_values["Amount_scaled"] = float(amount_scaler.transform(amount_df)[0][0])

    # ── Time: encode current hour as cyclical feature ──
    hour = datetime.now().hour
    # Late-night / early-morning transactions (0-5 AM) are higher risk
    time_risk = -1.5 if hour < 5 else (-0.5 if hour < 8 else 0.3)
    feature_values["Time_scaled"] = time_risk

    # ── Transaction type adjustments ──
    txn_type = txn_context.get("txn_type", "online_purchase")
    for feat, val in TXN_TYPE_RISK.get(txn_type, {}).items():
        feature_values[feat] += val

    # ── Merchant category adjustments ──
    merchant = txn_context.get("merchant_category", "other")
    for feat, val in MERCHANT_RISK.get(merchant, {}).items():
        feature_values[feat] += val

    # ── Device type adjustments ──
    device = txn_context.get("device_type", "desktop")
    for feat, val in DEVICE_RISK.get(device, {}).items():
        feature_values[feat] += val

    # ── International transaction (higher risk) ──
    if txn_context.get("country") == "international":
        feature_values["V14"] -= 0.8
        feature_values["V10"] -= 0.6
        feature_values["V17"] -= 0.5
        feature_values["V4"] += 0.3

    # ── Transaction frequency (velocity) ──
    freq = int(txn_context.get("txn_frequency", 0))
    if freq > 10:
        feature_values["V17"] -= 1.2
        feature_values["V14"] -= 0.8
        feature_values["V12"] -= 0.5
    elif freq > 5:
        feature_values["V17"] -= 0.6
        feature_values["V14"] -= 0.4
        feature_values["V12"] -= 0.3
    elif freq > 2:
        feature_values["V17"] -= 0.2

    # ── First-time merchant (higher risk) ──
    if txn_context.get("is_first_merchant") == "yes":
        feature_values["V11"] += 0.4
        feature_values["V4"] += 0.3
        feature_values["V3"] -= 0.3

    # ── High-amount risk scaling ──
    if amount > 1000:
        scale = min((amount - 1000) / 5000, 1.0)  # ramp up to $6000
        feature_values["V14"] -= 0.6 * scale
        feature_values["V17"] -= 0.4 * scale

    # Build DataFrame with correct column order
    features_df = pd.DataFrame({col: [feature_values[col]] for col in feature_cols})
    prediction = fraud_model.predict(features_df)[0]
    probability = fraud_model.predict_proba(features_df)[0]

    return {
        "is_fraud": bool(prediction == 1),
        "fraud_probability": float(probability[1]),
        "risk_score": round(float(probability[1]) * 100, 2),
        "risk_level": (
            "HIGH" if probability[1] > 0.7
            else "MEDIUM" if probability[1] > 0.3
            else "LOW"
        ),
        "factors": _build_risk_factors(txn_context, amount),
    }


def _build_risk_factors(ctx: dict, amount: float) -> list[str]:
    """Build a human-readable list of risk factors from transaction context."""
    factors = []
    if ctx.get("country") == "international":
        factors.append("International transaction")
    if ctx.get("txn_type") in ("atm_withdrawal", "phone_order"):
        factors.append(f"High-risk transaction type: {ctx['txn_type'].replace('_', ' ')}")
    if ctx.get("merchant_category") in ("gift_cards", "electronics", "travel"):
        factors.append(f"High-risk merchant: {ctx['merchant_category'].replace('_', ' ')}")
    freq = int(ctx.get("txn_frequency", 0))
    if freq > 5:
        factors.append(f"High transaction velocity: {freq} in 24h")
    if ctx.get("is_first_merchant") == "yes":
        factors.append("First transaction with this merchant")
    if amount > 1000:
        factors.append(f"Large transaction amount: ${amount:,.2f}")
    hour = datetime.now().hour
    if hour < 5:
        factors.append(f"Unusual transaction time: {hour}:00")
    if ctx.get("device_type") == "other":
        factors.append("Unknown device type")
    if not factors:
        factors.append("No significant risk factors detected")
    return factors

# ── WebAuthn Configuration ──────────────────────────────────────
RP_ID = "localhost"
RP_NAME = "SecurePay"
ORIGIN = "http://localhost:8080"

# ── DB helper functions ─────────────────────────────────────────

def _get_or_create_user(email: str, display_name: str | None = None) -> User:
    """Return existing user or create a new one."""
    user = User.query.filter_by(email=email).first()
    if user is None:
        user = User(email=email, display_name=display_name)
        db.session.add(user)
        db.session.commit()
    return user


def _detect_device_type(user_agent: str) -> str:
    """Detect device type from User-Agent string."""
    ua = user_agent.lower()
    if any(kw in ua for kw in ["iphone", "android", "mobile", "phone"]):
        return "mobile"
    if any(kw in ua for kw in ["ipad", "tablet", "kindle"]):
        return "tablet"
    return "desktop"


def _get_txn_frequency(email: str) -> int:
    """Count transactions by this email in the last 24 hours."""
    user = User.query.filter_by(email=email).first()
    if not user:
        return 0
    cutoff = datetime.now(timezone.utc) - timedelta(hours=24)
    return Transaction.query.filter(
        Transaction.user_id == user.id,
        Transaction.timestamp >= cutoff,
    ).count()


def _is_first_merchant(email: str, merchant: str) -> bool:
    """Check if this is the first transaction with this merchant category."""
    user = User.query.filter_by(email=email).first()
    if not user:
        return True
    prior = Transaction.query.filter_by(
        user_id=user.id, merchant_category=merchant
    ).first()
    return prior is None


@app.route("/api/detect-context", methods=["POST"])
def detect_context():
    """Auto-detect transaction context from browser/request metadata."""
    data = request.get_json() or {}
    # Always resolve email from the logged-in session (not from the form)
    email = session.get("user", {}).get("email", "").strip().lower()
    merchant_category = data.get("merchant_category", "other")
    user_agent = request.headers.get("User-Agent", "")
    timezone_offset = data.get("timezone_offset", 0)  # minutes from UTC

    # Detect device from User-Agent
    device_type = _detect_device_type(user_agent)

    # Determine country from timezone (rough heuristic)
    # Offsets outside common domestic ranges flagged as international
    domestic_offsets = data.get("domestic_offsets", [-480, -420, -360, -300, -240])  # US timezones
    country = "domestic" if timezone_offset in range(-600, 0) else "international"

    # Transaction frequency from history
    txn_frequency = _get_txn_frequency(email) if email else 0

    # First-time merchant check
    is_first = _is_first_merchant(email, merchant_category) if email else True

    # Transaction type: online (since it's through the web app)
    txn_type = "online_purchase"

    # Browser/platform details for display
    platform = "Unknown"
    if "mac" in user_agent.lower():
        platform = "macOS"
    elif "windows" in user_agent.lower():
        platform = "Windows"
    elif "linux" in user_agent.lower():
        platform = "Linux"
    elif "android" in user_agent.lower():
        platform = "Android"
    elif "iphone" in user_agent.lower() or "ipad" in user_agent.lower():
        platform = "iOS"

    browser = "Unknown"
    ua = user_agent.lower()
    if "chrome" in ua and "edg" not in ua:
        browser = "Chrome"
    elif "firefox" in ua:
        browser = "Firefox"
    elif "safari" in ua and "chrome" not in ua:
        browser = "Safari"
    elif "edg" in ua:
        browser = "Edge"

    return jsonify({
        "txn_type": txn_type,
        "merchant_category": merchant_category,
        "country": country,
        "device_type": device_type,
        "txn_frequency": str(txn_frequency),
        "is_first_merchant": "yes" if is_first else "no",
        "detected_info": {
            "platform": platform,
            "browser": browser,
            "device": device_type,
            "timezone_offset": timezone_offset,
        },
    })


def generate_transaction_id():
    """Generate a unique transaction ID."""
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    rand_str = "".join(random.choices(string.ascii_uppercase + string.digits, k=6))
    return f"TXN-{timestamp}-{rand_str}"


def luhn_check(card_number: str) -> bool:
    """Validate credit card number using Luhn algorithm."""
    digits = [int(d) for d in card_number if d.isdigit()]
    if len(digits) < 13 or len(digits) > 19:
        return False
    checksum = 0
    reverse_digits = digits[::-1]
    for i, d in enumerate(reverse_digits):
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


# ── Pages ───────────────────────────────────────────────────────

def login_required(f):
    """Redirect to login if no user is in session."""
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user" not in session:
            flash("Please log in to access this page.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


@app.route("/")
def index():
    """Home page."""
    return render_template("index.html")


# ── Auth Pages ──────────────────────────────────────────────────

@app.route("/signup", methods=["GET", "POST"])
def signup():
    """User registration page."""
    if "user" in session:
        return redirect(url_for("profile"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        errors = []
        if not name:
            errors.append("Full name is required.")
        if not email or "@" not in email:
            errors.append("A valid email address is required.")
        elif User.query.filter_by(email=email).first():
            errors.append("An account with this email already exists.")
        if len(password) < 8:
            errors.append("Password must be at least 8 characters.")
        if password != confirm:
            errors.append("Passwords do not match.")

        if errors:
            for e in errors:
                flash(e, "danger")
            return render_template("signup.html", name=name, email=email)

        user = User(
            email=email,
            display_name=name,
            password_hash=generate_password_hash(password),
        )
        db.session.add(user)
        db.session.commit()

        session["user"] = {"id": user.id, "email": email, "name": name}
        flash(f"Welcome, {name}! Your account has been created.", "success")
        return redirect(url_for("profile"))

    return render_template("signup.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    """User login page."""
    if "user" in session:
        return redirect(url_for("profile"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        user = User.query.filter_by(email=email).first()
        if not user or not user.password_hash or not check_password_hash(user.password_hash, password):
            flash("Invalid email or password.", "danger")
            return render_template("login.html", email=email)

        session["user"] = {"id": user.id, "email": user.email, "name": user.display_name or user.email}
        flash(f"Welcome back, {user.display_name or user.email}!", "success")
        return redirect(url_for("profile"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    """Log out the current user."""
    session.pop("user", None)
    flash("You have been logged out.", "success")
    return redirect(url_for("index"))


@app.route("/profile")
@login_required
def profile():
    """User profile page with passkey management."""
    email = session["user"]["email"]
    user = User.query.filter_by(email=email).first()
    passkeys = []
    if user:
        for i, cred in enumerate(user.credentials):
            passkeys.append({
                "db_id": cred.id,
                "label": cred.label or f"Passkey #{i + 1}",
                "registered_at": cred.created_at.strftime("%Y-%m-%d %H:%M") if cred.created_at else "Unknown",
                "cred_id_b64": bytes_to_base64url(cred.credential_id),
            })
    return render_template("profile.html", user=session["user"], passkeys=passkeys)


# ── Profile Passkey APIs ─────────────────────────────────────────

@app.route("/api/profile/passkey/begin", methods=["POST"])
def profile_passkey_begin():
    """Generate WebAuthn registration options for the profile page."""
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    email = session["user"]["email"]
    user_id = email.encode("utf-8")

    exclude_credentials = []
    user = User.query.filter_by(email=email).first()
    if user:
        for cred in user.credentials:
            exclude_credentials.append(PublicKeyCredentialDescriptor(id=cred.credential_id))

    options = generate_registration_options(
        rp_id=RP_ID,
        rp_name=RP_NAME,
        user_id=user_id,
        user_name=email,
        user_display_name=session["user"].get("name", email),
        attestation=AttestationConveyancePreference.NONE,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
        exclude_credentials=exclude_credentials,
    )

    session["profile_webauthn_challenge"] = bytes_to_base64url(options.challenge)
    return jsonify(json.loads(options_to_json(options)))


@app.route("/api/profile/passkey/complete", methods=["POST"])
def profile_passkey_complete():
    """Verify and store a passkey registered from the profile page."""
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    challenge_b64 = session.pop("profile_webauthn_challenge", None)
    if not challenge_b64:
        return jsonify({"error": "No challenge found"}), 400

    body = request.get_json()
    label = body.pop("label", None) if isinstance(body, dict) else None

    try:
        verification = verify_registration_response(
            credential=body,
            expected_challenge=base64url_to_bytes(challenge_b64),
            expected_rp_id=RP_ID,
            expected_origin=ORIGIN,
        )
    except Exception as e:
        return jsonify({"error": f"Registration failed: {str(e)}"}), 400

    email = session["user"]["email"]
    user = _get_or_create_user(email, display_name=session["user"].get("name"))

    existing_count = len(user.credentials)
    new_cred = WebAuthnCredential(
        user_id=user.id,
        credential_id=verification.credential_id,
        public_key=verification.credential_public_key,
        sign_count=verification.sign_count,
        label=label or f"Passkey #{existing_count + 1}",
    )
    db.session.add(new_cred)
    db.session.commit()

    return jsonify({
        "status": "ok",
        "credential": {
            "db_id": new_cred.id,
            "label": new_cred.label,
            "registered_at": new_cred.created_at.strftime("%Y-%m-%d %H:%M") if new_cred.created_at else "",
            "cred_id_b64": bytes_to_base64url(new_cred.credential_id),
        },
    })


@app.route("/api/profile/passkey/remove", methods=["POST"])
def profile_passkey_remove():
    """Remove a passkey by its DB id."""
    if "user" not in session:
        return jsonify({"error": "Not logged in"}), 401

    data = request.get_json() or {}
    cred_db_id = data.get("db_id")
    if not cred_db_id:
        return jsonify({"error": "db_id is required"}), 400

    email = session["user"]["email"]
    user = User.query.filter_by(email=email).first()
    if not user:
        return jsonify({"error": "User not found"}), 404

    cred = WebAuthnCredential.query.filter_by(id=cred_db_id, user_id=user.id).first()
    if not cred:
        return jsonify({"error": "Passkey not found"}), 404

    db.session.delete(cred)
    db.session.commit()
    return jsonify({"status": "ok"})


@app.route("/api/saved-card/remove", methods=["POST"])
@login_required
def remove_saved_card():
    """Remove a saved card by its DB id."""
    data = request.get_json() or {}
    card_id = data.get("card_id")
    if not card_id:
        return jsonify({"error": "card_id is required"}), 400

    email = session["user"]["email"]
    user = User.query.filter_by(email=email).first()
    if not user:
        return jsonify({"error": "User not found"}), 404

    card = SavedCard.query.filter_by(id=card_id, user_id=user.id).first()
    if not card:
        return jsonify({"error": "Saved card not found"}), 404

    db.session.delete(card)
    db.session.commit()
    return jsonify({"status": "ok"})


@app.route("/payment", methods=["GET", "POST"])
@login_required
def payment():
    """Credit card details entry page."""
    # Email comes from the logged-in session — no form field needed
    email = session["user"]["email"]
    user = User.query.filter_by(email=email).first()

    if request.method == "POST":
        # Check if using a saved card
        saved_card_id = request.form.get("saved_card_id", "").strip()

        if saved_card_id:
            # ── Using a saved card ──
            saved = SavedCard.query.filter_by(id=int(saved_card_id), user_id=user.id).first() if user else None
            if not saved:
                flash("Saved card not found.", "danger")
                return redirect(url_for("payment"))
            card_number = None  # not re-entered
            card_holder = saved.card_holder
            masked_card = saved.card_masked
            expiry_parts = saved.expiry.split("/")
            expiry_month = expiry_parts[0]
            expiry_year = expiry_parts[1] if len(expiry_parts) > 1 else ""
            cvv = request.form.get("cvv", "")
            amount = request.form.get("amount", "")

            errors = []
            if not cvv or not cvv.isdigit() or len(cvv) not in [3, 4]:
                errors.append("CVV is required for saved cards.")
            try:
                amt = float(amount)
                if amt <= 0:
                    errors.append("Amount must be greater than zero.")
            except (ValueError, TypeError):
                errors.append("Invalid amount.")
        else:
            # ── Entering new card details ──
            card_number = request.form.get("card_number", "").replace(" ", "")
            card_holder = request.form.get("card_holder", "").strip()
            expiry_month = request.form.get("expiry_month", "")
            expiry_year = request.form.get("expiry_year", "")
            cvv = request.form.get("cvv", "")
            amount = request.form.get("amount", "")

            errors = []
            if not card_number or not card_number.isdigit() or len(card_number) < 13:
                errors.append("Invalid card number.")
            elif not luhn_check(card_number):
                errors.append("Card number failed validation (Luhn check).")

            if not card_holder:
                errors.append("Cardholder name is required.")

            if not expiry_month or not expiry_year:
                errors.append("Expiry date is required.")
            else:
                try:
                    exp_month = int(expiry_month)
                    exp_year = int(expiry_year)
                    if exp_month < 1 or exp_month > 12:
                        errors.append("Invalid expiry month.")
                    exp_date = datetime(exp_year, exp_month, 1)
                    if exp_date < datetime.now():
                        errors.append("Card has expired.")
                except ValueError:
                    errors.append("Invalid expiry date.")

            if not cvv or not cvv.isdigit() or len(cvv) not in [3, 4]:
                errors.append("Invalid CVV.")

            try:
                amt = float(amount)
                if amt <= 0:
                    errors.append("Amount must be greater than zero.")
            except (ValueError, TypeError):
                errors.append("Invalid amount.")

            masked_card = "XXXX-XXXX-XXXX-" + card_number[-4:] if card_number and len(card_number) >= 4 else ""

        # Collect fraud-detection metadata
        context_mode = request.form.get("context_mode", "manual")

        if context_mode == "auto":
            # Auto-detected values passed via hidden fields
            txn_type = request.form.get("txn_type", "online_purchase")
            merchant_category = request.form.get("merchant_category", "")
            country = request.form.get("country", "domestic")
            device_type = request.form.get("device_type", "desktop")
            txn_frequency = request.form.get("txn_frequency", "0")
            is_first_merchant = request.form.get("is_first_merchant", "yes")
        else:
            # Manual user input
            txn_type = request.form.get("txn_type", "")
            merchant_category = request.form.get("merchant_category", "")
            country = request.form.get("country", "domestic")
            device_type = request.form.get("device_type", "desktop")
            txn_frequency = request.form.get("txn_frequency", "0")
            is_first_merchant = request.form.get("is_first_merchant", "no")

        if not merchant_category:
            merchant_category = "retail"  # default

        if errors:
            for error in errors:
                flash(error, "danger")
            saved_cards = [c.to_dict() for c in user.saved_cards] if user else []
            return render_template("payment.html", saved_cards=saved_cards)

        # ── Save card for future use (first time only) ──
        if card_number and user:
            already_saved = SavedCard.query.filter_by(
                user_id=user.id, card_masked=masked_card
            ).first()
            if not already_saved:
                last4 = card_number[-4:] if card_number else masked_card[-4:]
                new_saved = SavedCard(
                    user_id=user.id,
                    card_masked=masked_card,
                    card_holder=card_holder,
                    expiry=f"{expiry_month}/{expiry_year}",
                    card_label=f"Card ending {last4}",
                )
                db.session.add(new_saved)
                db.session.commit()

        # Store card details + fraud context in session
        session["payment_data"] = {
            "card_number": masked_card,
            "card_holder": card_holder,
            "expiry": f"{expiry_month}/{expiry_year}",
            "amount": amount,
            "email": email,
            "txn_context": {
                "txn_type": txn_type,
                "merchant_category": merchant_category,
                "country": country,
                "device_type": device_type,
                "txn_frequency": txn_frequency,
                "is_first_merchant": is_first_merchant,
            },
        }

        # Check if user has registered a passkey
        if user and len(user.credentials) > 0:
            return redirect(url_for("verify_passkey"))
        else:
            return redirect(url_for("register_passkey"))

    # GET: load saved cards for the current user
    saved_cards = [c.to_dict() for c in user.saved_cards] if user else []
    return render_template("payment.html", saved_cards=saved_cards)


# ── WebAuthn Registration ──────────────────────────────────────

@app.route("/register-passkey")
def register_passkey():
    """Show passkey registration page."""
    payment_data = session.get("payment_data")
    if not payment_data:
        flash("No payment in progress.", "warning")
        return redirect(url_for("payment"))
    return render_template("register_passkey.html", payment_data=payment_data)


@app.route("/api/register/begin", methods=["POST"])
def register_begin():
    """Generate WebAuthn registration options."""
    payment_data = session.get("payment_data")
    if not payment_data:
        return jsonify({"error": "No payment in progress"}), 400

    email = payment_data["email"]
    user_id = email.encode("utf-8")

    # Exclude already-registered credentials
    exclude_credentials = []
    user = User.query.filter_by(email=email).first()
    if user:
        for cred in user.credentials:
            exclude_credentials.append(
                PublicKeyCredentialDescriptor(id=cred.credential_id)
            )

    options = generate_registration_options(
        rp_id=RP_ID,
        rp_name=RP_NAME,
        user_id=user_id,
        user_name=email,
        user_display_name=payment_data.get("card_holder", email),
        attestation=AttestationConveyancePreference.NONE,
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
        exclude_credentials=exclude_credentials,
    )

    # Store challenge in session
    session["webauthn_challenge"] = bytes_to_base64url(options.challenge)

    return jsonify(json.loads(options_to_json(options)))


@app.route("/api/register/complete", methods=["POST"])
def register_complete():
    """Verify and store WebAuthn registration."""
    payment_data = session.get("payment_data")
    if not payment_data:
        return jsonify({"error": "No payment in progress"}), 400

    challenge_b64 = session.pop("webauthn_challenge", None)
    if not challenge_b64:
        return jsonify({"error": "No challenge found"}), 400

    body = request.get_json()

    try:
        verification = verify_registration_response(
            credential=body,
            expected_challenge=base64url_to_bytes(challenge_b64),
            expected_rp_id=RP_ID,
            expected_origin=ORIGIN,
        )
    except Exception as e:
        return jsonify({"error": f"Registration failed: {str(e)}"}), 400

    email = payment_data["email"]

    # Get or create user, then store the credential in DB
    user = _get_or_create_user(email, display_name=payment_data.get("card_holder"))
    new_cred = WebAuthnCredential(
        user_id=user.id,
        credential_id=verification.credential_id,
        public_key=verification.credential_public_key,
        sign_count=verification.sign_count,
    )
    db.session.add(new_cred)
    db.session.commit()

    return jsonify({"status": "ok"})


# ── WebAuthn Authentication ────────────────────────────────────

@app.route("/verify")
def verify_passkey():
    """Show passkey authentication page."""
    payment_data = session.get("payment_data")
    if not payment_data:
        flash("No payment in progress. Please enter card details first.", "warning")
        return redirect(url_for("payment"))
    return render_template("verify.html", payment_data=payment_data)


@app.route("/api/auth/begin", methods=["POST"])
def auth_begin():
    """Generate WebAuthn authentication options."""
    payment_data = session.get("payment_data")
    if not payment_data:
        return jsonify({"error": "No payment in progress"}), 400

    email = payment_data["email"]
    user = User.query.filter_by(email=email).first()
    creds = user.credentials if user else []

    if not creds:
        return jsonify({"error": "No passkey registered for this email."}), 400

    allow_credentials = [
        PublicKeyCredentialDescriptor(id=c.credential_id)
        for c in creds
    ]

    options = generate_authentication_options(
        rp_id=RP_ID,
        allow_credentials=allow_credentials,
        user_verification=UserVerificationRequirement.PREFERRED,
    )

    session["webauthn_challenge"] = bytes_to_base64url(options.challenge)

    return jsonify(json.loads(options_to_json(options)))


@app.route("/api/auth/complete", methods=["POST"])
def auth_complete():
    """Verify WebAuthn authentication and complete transaction."""
    payment_data = session.get("payment_data")
    if not payment_data:
        return jsonify({"error": "No payment in progress"}), 400

    challenge_b64 = session.pop("webauthn_challenge", None)
    if not challenge_b64:
        return jsonify({"error": "No challenge found"}), 400

    body = request.get_json()
    email = payment_data["email"]
    user = User.query.filter_by(email=email).first()
    creds = user.credentials if user else []

    # Find the credential used
    raw_id = base64url_to_bytes(body["rawId"])
    matched_cred = None
    for c in creds:
        if c.credential_id == raw_id:
            matched_cred = c
            break

    if not matched_cred:
        return jsonify({"error": "Credential not recognized. Possible fraud!"}), 400

    try:
        verification = verify_authentication_response(
            credential=body,
            expected_challenge=base64url_to_bytes(challenge_b64),
            expected_rp_id=RP_ID,
            expected_origin=ORIGIN,
            credential_public_key=matched_cred.public_key,
            credential_current_sign_count=matched_cred.sign_count,
        )
    except Exception as e:
        return jsonify({"error": f"Authentication failed: {str(e)}"}), 400

    # Update sign count in DB
    matched_cred.sign_count = verification.new_sign_count
    db.session.commit()

    # ── ML Fraud Detection (runs AFTER successful passkey auth) ──
    amount = float(payment_data["amount"])
    txn_context = payment_data.get("txn_context", {})
    fraud_result = predict_fraud(amount, txn_context)

    # Persist transaction to DB
    txn_id = generate_transaction_id()
    txn_record = Transaction(
        txn_id=txn_id,
        user_id=user.id,
        card_masked=payment_data["card_number"],
        card_holder=payment_data["card_holder"],
        amount=amount,
        status="BLOCKED" if fraud_result["is_fraud"] else "SUCCESS",
        merchant_category=txn_context.get("merchant_category", ""),
        fraud_check_json=json.dumps(fraud_result),
        timestamp=datetime.now(timezone.utc),
    )
    db.session.add(txn_record)
    db.session.commit()

    session.pop("payment_data", None)

    return jsonify({
        "status": "ok",
        "txn_id": txn_id,
        "fraud_check": fraud_result,
    })


# ── Other Pages ─────────────────────────────────────────────────

@app.route("/confirmation/<txn_id>")
def confirmation(txn_id):
    """Transaction confirmation page."""
    txn_record = Transaction.query.filter_by(txn_id=txn_id).first()
    if not txn_record:
        flash("Transaction not found.", "warning")
        return redirect(url_for("index"))
    return render_template("confirmation.html", transaction=txn_record.to_dict())


@app.route("/transactions")
def transaction_history():
    """View all transactions."""
    all_txns = Transaction.query.order_by(Transaction.timestamp.desc()).all()
    return render_template("transactions.html", transactions=[t.to_dict() for t in all_txns])


if __name__ == "__main__":
    # ─────────────────────────────────────────────────────────────
    #  START / RESTART / STOP the application
    # ─────────────────────────────────────────────────────────────
    #
    #  Prerequisites:
    #    1. Activate the virtual-env:
    #         source .venv/bin/activate
    #    2. Install dependencies (first time only):
    #         pip install -r webapp/requirements.txt
    #    3. Ensure MySQL is running and the database exists:
    #         mysql -u root -p -e "CREATE DATABASE IF NOT EXISTS securepay
    #                              CHARACTER SET utf8mb4
    #                              COLLATE utf8mb4_unicode_ci;"
    #    4. (Optional) Override the connection string:
    #         export DATABASE_URL="mysql+pymysql://user:pass@host:3306/securepay"
    #
    #  START:
    #    cd webapp
    #    python app.py
    #    # → App runs at http://localhost:8080
    #
    #  RESTART:
    #    # Press Ctrl+C in the terminal running the app, then:
    #    python app.py
    #    # In debug mode Flask auto-reloads on file changes,
    #    # so a manual restart is only needed for config changes.
    #
    #  STOP:
    #    # Press Ctrl+C in the terminal running the app.
    #    # Or from another terminal:
    #    lsof -ti:8080 | xargs kill -9
    # ─────────────────────────────────────────────────────────────

    # Create all tables on startup (safe if they already exist)
    with app.app_context():
        db.create_all()
        print("[DB] Tables created / verified.")

    print("=" * 55)
    print("  SecurePay — Credit Card Payment + WebAuthn Passkey")
    print("  Open: http://localhost:8080")
    print("=" * 55)
    app.run(debug=True, host="localhost", port=8080)
