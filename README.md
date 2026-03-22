# SecurePay - Credit Card Payment with WebAuthn Passkey Authentication

A Python (Flask) web application for credit card payment processing with **WebAuthn / FIDO2 passkey authentication** (fingerprint, Face ID, security key) to prevent fraud.

---

## Features

- **Credit Card Form** — Enter card number, holder name, expiry, CVV, and amount
- **Luhn Validation** — Card number validation using the Luhn algorithm
- **WebAuthn Passkey Registration** — Register a FIDO2 passkey (biometric / security key) per user
- **WebAuthn Passkey Authentication** — Authenticate transactions with biometrics or hardware key
- **Transaction History** — View all completed transactions
- **Responsive UI** — Modern dark-themed interface

---

## Project Structure

```
creditCard/
├── README.md                     # This file
├── main.ipynb                    # Jupyter notebook (ML fraud detection)
├── dataset/
│   └── creditcard.csv            # Dataset for ML model
├── Doc/
│   ├── seqenceDiagram            # Sequence diagram
│   └── Image/                    # Documentation images
└── webapp/
    ├── app.py                    # Flask app with WebAuthn endpoints
    └── templates/
        ├── base.html             # Base layout template
        ├── index.html            # Home page
        ├── payment.html          # Credit card details form
        ├── register_passkey.html # WebAuthn passkey registration page
        ├── verify.html           # WebAuthn passkey authentication page
        ├── confirmation.html     # Transaction success page
        └── transactions.html     # Transaction history page
```

---

## Prerequisites

- **Python 3.8+** installed on your system
- **pip** (Python package manager)
- A browser that supports WebAuthn (Chrome, Firefox, Safari, Edge)

---

## Setup & Run

### 1. Navigate to the project directory

```bash
cd /path/to/creditCard
```

### 2. Create a virtual environment (recommended)

```bash
python3 -m venv .venv
source .venv/bin/activate        # macOS/Linux
# .venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install flask py_webauthn
```

### 4. Run the application

```bash
python webapp/app.py
```

### 5. Open in browser

Go to: **http://localhost:5000**

> **Important:** WebAuthn requires the origin to be `localhost` (not `127.0.0.1`).  
> Always open `http://localhost:5000` in your browser.

---

## How to Use

| Step | Action |
|------|--------|
| 1 | Open the app and click **"Make a Payment"** |
| 2 | Fill in card details (use test card: `4111 1111 1111 1111`) |
| 3 | Enter any email, amount, expiry (future date), and CVV (3 digits) |
| 4 | Click **"Proceed to Verify"** |
| 5 | **First time:** Register a passkey (browser prompts for biometrics / PIN) |
| 6 | **Returning:** Authenticate with your registered passkey |
| 7 | Transaction is approved upon successful WebAuthn verification |

---

## Demo Credentials

| Field | Value |
|-------|-------|
| Test Card Number | `4111 1111 1111 1111` |
| Expiry | Any future date |
| CVV | Any 3 digits (e.g., `123`) |
| Passkey | Your device biometrics (fingerprint / Face ID / PIN) |

---

## How WebAuthn Passkey Works

```
┌──────────┐       ┌──────────┐       ┌──────────────┐
│  Browser │──────▶│  Server  │──────▶│  Authenticator│
│  (JS)    │       │  (Flask) │       │  (Biometric)  │
└──────────┘       └──────────┘       └──────────────┘

Registration:
  1. Server generates a challenge
  2. Browser calls navigator.credentials.create()
  3. User verifies with fingerprint / Face ID / PIN
  4. Public key is sent to server and stored

Authentication:
  1. Server generates a challenge
  2. Browser calls navigator.credentials.get()
  3. User verifies with biometrics
  4. Signed challenge is verified server-side
  5. Transaction is approved
```

---

## Tech Stack

- **Backend:** Python, Flask, py_webauthn
- **Frontend:** HTML, CSS, JavaScript (Web Authentication API)
- **Validation:** Luhn algorithm for card numbers
- **Authentication:** WebAuthn / FIDO2 passkeys (biometric, security key)

---

## License

This project is for educational/demo purposes only.
