# Credit Card Fraud Detection — ML Model Guide (End-to-End)

This document explains, step by step, how the machine learning model in this project is built using the `creditcard.csv` dataset — from raw data to a deployed model serving predictions inside the Flask web app.

---

## Table of Contents
1. [Dataset Overview](#1-dataset-overview)
2. [Importing Libraries](#2-importing-libraries)
3. [Loading & Exploring the Data](#3-loading--exploring-the-data)
4. [Exploratory Data Analysis (EDA)](#4-exploratory-data-analysis-eda)
5. [Data Preprocessing](#5-data-preprocessing)
6. [Handling Class Imbalance with SMOTE](#6-handling-class-imbalance-with-smote)
7. [Training Multiple Models](#7-training-multiple-models)
8. [Model Evaluation](#8-model-evaluation)
9. [Feature Importance](#9-feature-importance)
10. [Saving the Model for Production](#10-saving-the-model-for-production)
11. [How the Web App Uses the Model](#11-how-the-web-app-uses-the-model)
12. [End-to-End Flow Diagram](#12-end-to-end-flow-diagram)

---

## 1. Dataset Overview

| Property | Value |
|----------|-------|
| **File** | `dataset/creditcard.csv` |
| **Rows** | 284,807 transactions |
| **Columns** | 31 |
| **Features** | `Time`, `V1`–`V28` (PCA-transformed), `Amount` |
| **Target** | `Class` — `0` = Legitimate, `1` = Fraud |
| **Fraud ratio** | ~0.173 % (492 fraudulent out of 284,807) |

> **Why PCA features?** The original features (e.g. merchant, card type, location) have been pre-processed with Principal Component Analysis for privacy. `V1`–`V28` are the resulting principal components. Only `Time` and `Amount` retain their original meaning.

### Sample rows

| Time | V1 | V2 | … | V28 | Amount | Class |
|------|------|------|---|------|--------|-------|
| 0 | -1.36 | -0.07 | … | -0.02 | 149.62 | 0 |
| 0 | 1.19 | 0.27 | … | 0.01 | 2.69 | 0 |

---

### Detailed Column Explanation

Below is a detailed explanation of all 31 columns in the dataset — **why each is collected** and **how it helps detect fraud**.

---

#### 1. `Time` (Numerical — seconds)

| Property | Detail |
|----------|--------|
| **What it is** | Number of seconds elapsed between this transaction and the **first transaction** in the dataset. |
| **Why collected** | Captures the **temporal pattern** of transactions. Fraud often happens in bursts (e.g. a stolen card used rapidly at 3 AM). |
| **How it helps fraud detection** | The model can learn that transactions at unusual hours or rapid-fire transactions within a short time window are suspicious. |

**Example:**

| Time | Interpretation |
|------|---------------|
| `0` | First transaction in the dataset (reference point). |
| `406` | Occurred ~6.8 minutes after the first transaction. |
| `86400` | Occurred ~24 hours after the first transaction. |

> A fraudster steals a card at midnight and makes 5 purchases within 200 seconds — the `Time` values for those 5 rows will be very close together, forming a detectable cluster.

---

#### 2. `V1` – `V28` (28 PCA-Transformed Features)

| Property | Detail |
|----------|--------|
| **What they are** | 28 principal components obtained by applying **PCA (Principal Component Analysis)** to the original confidential features. |
| **Original features (before PCA)** | Cardholder name, card number, merchant ID, merchant category, transaction location (city/country), IP address, device fingerprint, time of day, etc. |
| **Why PCA was applied** | To **protect user privacy** — the raw data cannot be reverse-engineered from these components. |
| **Why collected** | Each component captures a **weighted combination** of original features that explains the most variance in the data. |
| **How they help fraud detection** | The PCA transformation preserves the statistical patterns that distinguish fraud from legitimate transactions while removing personally identifiable information. |

Each V-feature captures different fraud signals. Here's what the most important ones broadly represent:

| Feature | Likely Original Signal | Correlation with Fraud | Example Pattern |
|---------|----------------------|----------------------|-----------------|
| **V1** | Mix of transaction time + amount patterns | Moderate negative | Legitimate: `-1.36`; Fraud often shows extreme positive values |
| **V2** | Spending behavior / merchant category | Moderate | Fraudulent transactions may show unusual merchant category patterns |
| **V3** | Cardholder's purchase frequency | Strong negative | Fraud: `−5.0` (far from normal `2.5`), indicating abnormal purchase rate |
| **V4** | Geographic / location signal | Strong positive | High values indicate a location mismatch (e.g., card used in two countries within an hour) |
| **V7** | Transaction velocity | Strong negative | Fraud: `−8.2` (many transactions in rapid succession) |
| **V10** | Account age / trust score | Strong negative | Fraud: `−10.5` (brand-new account or compromised old account) |
| **V11** | Online vs. in-person indicator | Moderate | Fraud frequently occurs in card-not-present (online) transactions |
| **V12** | High-risk merchant category | Strong negative | Fraud: `−8.0` (transactions at electronics/gift-card merchants) |
| **V14** | Card verification failure signal | Strong negative | Fraud: `−12.3` (multiple failed CVV/PIN attempts before success) |
| **V16** | International transaction flag | Strong negative | Fraud: `−7.5` (sudden international use of a domestic-only card) |
| **V17** | Deviation from spending norm | Strong negative | Fraud: `−15.0` (amount 10× above cardholder's average) |

> **Note:** The exact original features behind each V-component are confidential (published by the [ULB Machine Learning Group](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)). The descriptions above are educated interpretations based on typical fraud detection systems.

**Example — Legitimate vs. Fraud transaction:**

```
Legitimate transaction (Class = 0):
  V1 = -1.36,  V2 = -0.07,  V3 =  2.54,  V14 =  -0.31,  V17 = -0.47

Fraud transaction (Class = 1):
  V1 = -2.31,  V2 =  1.76,  V3 = -1.38,  V14 = -10.65,  V17 = -11.43
```

Notice how the fraud row has **extreme negative values** for V14 and V17 — the model learns these outlier patterns.

---

#### 3. `Amount` (Numerical — USD)

| Property | Detail |
|----------|--------|
| **What it is** | The monetary value of the transaction in **US Dollars**. |
| **Why collected** | Transaction amount is one of the most direct indicators of fraud. Fraudsters may test with tiny amounts first, then make large purchases. |
| **How it helps fraud detection** | Unusual amounts (too small for "testing" or too large for the cardholder's normal pattern) are red flags. |

**Example:**

| Amount | Scenario | Fraud Signal |
|--------|----------|-------------|
| `$0.50` | Micro-transaction to test if the card is active | 🔴 High (card testing) |
| `$25.00` | Regular coffee shop purchase | 🟢 Low (normal behavior) |
| `$149.62` | Online electronics purchase | 🟡 Medium (depends on history) |
| `$3,500.00` | Sudden large purchase at a jewellery store | 🔴 High (unusual for most cardholders) |
| `$9,999.99` | Just below the $10K reporting threshold | 🔴 Very High (structuring) |

> Fraudulent transactions in this dataset tend to cluster at **lower amounts** (many below $500), since fraudsters try to avoid triggering large-transaction alerts.

---

#### 4. `Class` (Binary Target — 0 or 1)

| Property | Detail |
|----------|--------|
| **What it is** | The **label/target** column. `0` = Legitimate transaction, `1` = Fraudulent transaction. |
| **Why collected** | This is the **ground truth** determined by the bank's investigation team after confirming whether a flagged transaction was truly fraud. |
| **How it helps** | This is what the ML model **learns to predict**. The model trains on past labeled data so it can classify future unseen transactions. |

**Example:**

| Transaction | Amount | V14 | V17 | Class | Meaning |
|-------------|--------|------|------|-------|---------|
| Txn #1 | $149.62 | -0.31 | -0.47 | **0** | ✅ Legitimate — normal purchase |
| Txn #2 | $1.00 | -10.65 | -11.43 | **1** | ❌ Fraud — card testing + extreme feature values |

**Class distribution:**

| Class | Count | Percentage | Meaning |
|-------|-------|-----------|---------|
| 0 (Legitimate) | 284,315 | 99.827% | Normal transactions |
| 1 (Fraud) | 492 | 0.173% | Confirmed fraud |

> The extreme imbalance (99.83% vs. 0.17%) is why we use **SMOTE** to balance the training data — without it, the model would just predict "legitimate" for everything and still get 99.83% accuracy while catching zero fraud.

---

### Summary — How All Columns Work Together for Fraud Detection

```
┌─────────────────────────────────────────────────────────────────┐
│                    INPUT FEATURES (30)                           │
│                                                                 │
│  Time ──────────► When did it happen? (unusual hour?)           │
│                                                                 │
│  V1–V28 ────────► PCA-encoded behavioral signals:               │
│                   • Spending pattern deviation                  │
│                   • Geographic anomaly                          │
│                   • Transaction velocity                        │
│                   • Merchant risk category                      │
│                   • Card verification failures                  │
│                                                                 │
│  Amount ────────► How much? (micro-test or large theft?)        │
│                                                                 │
├─────────────────────────────────────────────────────────────────┤
│                    TARGET (1)                                    │
│                                                                 │
│  Class ─────────► 0 = Legitimate  |  1 = Fraud                 │
│                   (what the model learns to predict)            │
└─────────────────────────────────────────────────────────────────┘
```

**Real-world fraud detection example:**

A cardholder normally spends $20–$80 at grocery stores in New York. One night at 2 AM, their card is used for a $1.00 purchase at an online electronics store in Romania, followed by a $4,999 purchase 30 seconds later. The model sees:

- `Time`: Unusual gap from normal transaction pattern
- `V4` (location): Extreme value → geographic anomaly
- `V7` (velocity): Extreme value → two transactions in 30 seconds
- `V14` (CVV check): Extreme value → failed verification attempts
- `V17` (spending norm): Extreme value → $4,999 vs. normal $20–$80
- `Amount`: $4,999 → far above typical spend

→ **Model prediction: Class = 1 (Fraud)** with high confidence.

---

## 2. Importing Libraries

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, precision_recall_curve, f1_score
)
from imblearn.over_sampling import SMOTE
import joblib
```

| Library | Purpose |
|---------|---------|
| **pandas / numpy** | Data manipulation |
| **matplotlib / seaborn** | Visualization |
| **scikit-learn** | ML models, metrics, preprocessing |
| **imbalanced-learn (SMOTE)** | Synthetic oversampling for class imbalance |
| **joblib** | Model serialization (save/load `.pkl` files) |

---

## 3. Loading & Exploring the Data

```python
df = pd.read_csv('dataset/creditcard.csv')
print(f"Dataset shape: {df.shape}")          # (284807, 31)
print(f"Missing values: {df.isnull().sum().sum()}")  # 0
print(f"Fraud ratio: {df['Class'].mean() * 100:.3f}%")  # 0.173%

# Class distribution
print(df['Class'].value_counts())
# 0    284315   (Legitimate)
# 1       492   (Fraud)
```

**Key observations:**

- **No missing values** — the dataset is clean.
- **Extreme class imbalance** — only 0.173 % of transactions are fraud. This means a naive classifier that always predicts "legitimate" would be 99.83 % accurate but catch zero fraud.

---

## 4. Exploratory Data Analysis (EDA)

The notebook generates four plots:

### 4.1 Class Distribution Bar Chart

Shows the massive imbalance: ~284 K legitimate vs. 492 fraud.

### 4.2 Transaction Amount Distribution

```python
axes[0, 1].hist(df[df['Class'] == 0]['Amount'], bins=50, alpha=0.7, label='Legitimate')
axes[0, 1].hist(df[df['Class'] == 1]['Amount'], bins=50, alpha=0.7, label='Fraud')
```

Fraudulent transactions tend to cluster at **lower amounts** — many below $500.

### 4.3 Time vs Amount Scatter Plot

Fraud transactions are spread across all times but stand out by amount pattern.

### 4.4 Top Correlated Features Heatmap

```python
fraud_corr = df.corrwith(df['Class']).abs().sort_values(ascending=False)
top_features = fraud_corr.head(10).index.tolist()
```

Features most correlated with fraud include **V17, V14, V12, V10, V16, V3, V7, V11, V4, V2**.

---

## 5. Data Preprocessing

### 5.1 Feature Scaling

`V1`–`V28` are already PCA-scaled, but `Amount` and `Time` are not. We apply `StandardScaler`:

```python
scaler = StandardScaler()
df['Amount_scaled'] = scaler.fit_transform(df[['Amount']])
df['Time_scaled']   = scaler.fit_transform(df[['Time']])
```

### 5.2 Feature Selection

```python
feature_cols = [f'V{i}' for i in range(1, 29)] + ['Amount_scaled', 'Time_scaled']
X = df[feature_cols]   # 30 features
y = df['Class']         # Binary target
```

> The final feature vector has **30 dimensions**: V1–V28 + Amount_scaled + Time_scaled.

### 5.3 Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
```

| Set | Samples | Fraud Ratio |
|-----|---------|-------------|
| Training | ~227,845 | 0.173 % |
| Test | ~56,962 | 0.173 % |

`stratify=y` ensures the fraud ratio is preserved in both sets.

---

## 6. Handling Class Imbalance with SMOTE

Since only 0.173 % of data is fraud, training directly would bias the model toward predicting "legitimate". **SMOTE** (Synthetic Minority Over-sampling Technique) generates synthetic fraud samples by interpolating between existing fraud neighbors.

```python
from imblearn.over_sampling import SMOTE

smote = SMOTE(random_state=42)
X_train_sm, y_train_sm = smote.fit_resample(X_train, y_train)
```

| State | Legitimate | Fraud |
|-------|-----------|-------|
| Before SMOTE | ~227,451 | ~394 |
| After SMOTE  | ~227,451 | ~227,451 |

Now both classes are **equally represented** in the training set, allowing the model to learn fraud patterns effectively.

> **Important:** SMOTE is applied **only on the training set**, never on the test set, to avoid data leakage.

---

## 7. Training Multiple Models

Three classifiers are trained and compared:

```python
models = {
    'Logistic Regression':  LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest':        RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting':    GradientBoostingClassifier(n_estimators=100, random_state=42),
}

for name, model in models.items():
    model.fit(X_train_sm, y_train_sm)
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    auc = roc_auc_score(y_test, y_prob)
    f1  = f1_score(y_test, y_pred)
```

### Why these three?

| Model | Strengths | Trade-offs |
|-------|-----------|------------|
| **Logistic Regression** | Fast, interpretable, good baseline | Linear decision boundary |
| **Random Forest** | Handles non-linear patterns, robust to noise | Slower to train |
| **Gradient Boosting** | Highest accuracy on tabular data, captures complex interactions | Slowest, can overfit |

### Expected Results

| Model | AUC-ROC | F1-Score |
|-------|---------|----------|
| Logistic Regression | ~0.97 | ~0.10–0.15 |
| Random Forest | ~0.95–0.97 | ~0.80–0.85 |
| Gradient Boosting | ~0.97–0.98 | ~0.75–0.85 |

> The best model is selected based on the **highest F1-score** (since AUC alone can be misleading with class imbalance).

---

## 8. Model Evaluation

### 8.1 Confusion Matrices

```
                Predicted
              Legit   Fraud
Actual Legit  [ TN     FP ]
       Fraud  [ FN     TP ]
```

- **TN (True Negatives):** Legitimate transactions correctly identified
- **TP (True Positives):** Fraud correctly caught
- **FP (False Positives):** Legitimate transactions flagged as fraud (false alarm)
- **FN (False Negatives):** Fraud that slipped through (missed fraud — most costly)

### 8.2 ROC Curve

Plots **True Positive Rate** vs. **False Positive Rate** at various thresholds. A model with AUC close to 1.0 separates fraud from legitimate almost perfectly.

### 8.3 Precision-Recall Curve

More informative than ROC for imbalanced data:

- **Precision:** Of all predicted fraud, how many are actual fraud?
- **Recall:** Of all actual fraud, how many did we catch?

### 8.4 Classification Report (Best Model)

```python
best_name = max(results, key=lambda k: results[k]['auc'])
print(classification_report(y_test, best['y_pred'], target_names=['Legitimate', 'Fraud']))
```

```
              precision    recall  f1-score   support
  Legitimate       1.00      0.97      0.99     56863
       Fraud       0.06      0.93      0.11        99
```

> High **recall** for fraud is critical — we'd rather flag a few extra legitimate transactions (lower precision) than miss real fraud (low recall).

---

## 9. Feature Importance

The Random Forest model reveals which features contribute most to fraud detection:

```python
rf_model = results['Random Forest']['model']
importances = pd.Series(rf_model.feature_importances_, index=feature_cols)
top_15 = importances.nlargest(15)
```

### Top Features (typically)

| Rank | Feature | Interpretation |
|------|---------|----------------|
| 1 | **V14** | Strongest fraud signal (more negative = higher fraud risk) |
| 2 | **V17** | Second strongest fraud indicator |
| 3 | **V12** | Correlated with unusual transaction patterns |
| 4 | **V10** | Captures geographic/temporal anomalies |
| 5 | **Amount_scaled** | Transaction amount (high or unusual amounts) |
| 6 | **V16** | Device/channel related patterns |
| 7 | **V3** | Merchant category influence |
| 8 | **V7** | Transaction velocity patterns |
| 9 | **V11** | First-time merchant interactions |
| 10 | **V4** | Card usage pattern deviations |

---

## 10. Saving the Model for Production

The best model (by F1-score) and supporting artifacts are serialized with `joblib`:

```python
import os

best_name  = max(results, key=lambda k: results[k]['f1'])
best_model = results[best_name]['model']

# Scaler for the Amount feature (needed at inference time)
amount_scaler = StandardScaler()
amount_scaler.fit(df[['Amount']])

# Save three artifacts
model_dir = 'webapp/model'
os.makedirs(model_dir, exist_ok=True)

joblib.dump(best_model,     os.path.join(model_dir, 'fraud_model.pkl'))
joblib.dump(amount_scaler,  os.path.join(model_dir, 'amount_scaler.pkl'))
joblib.dump(feature_cols,   os.path.join(model_dir, 'feature_cols.pkl'))
```

### Saved Artifacts

| File | Contents |
|------|----------|
| `webapp/model/fraud_model.pkl` | Trained classifier (e.g. Random Forest) |
| `webapp/model/amount_scaler.pkl` | `StandardScaler` fitted on the `Amount` column |
| `webapp/model/feature_cols.pkl` | Ordered list of 30 feature column names |

---

## 11. How the Web App Uses the Model

The Flask web app (`webapp/app.py`) loads the saved model at startup and uses it for real-time fraud scoring during payment processing.

### 11.1 Model Loading

```python
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
fraud_model   = joblib.load(os.path.join(MODEL_DIR, "fraud_model.pkl"))
amount_scaler = joblib.load(os.path.join(MODEL_DIR, "amount_scaler.pkl"))
feature_cols  = joblib.load(os.path.join(MODEL_DIR, "feature_cols.pkl"))
```

### 11.2 Feature Engineering at Inference Time

Since the web app doesn't have `V1`–`V28` directly (those are PCA-transformed historical features), it uses **risk-scoring lookup tables** to map real-world transaction metadata into the V-feature space:

```python
# Start with neutral (zero) features
feature_values = {col: 0.0 for col in feature_cols}

# Scale the transaction amount
feature_values["Amount_scaled"] = amount_scaler.transform([[amount]])[0][0]

# Encode current time as risk signal (late-night = higher risk)
hour = datetime.now().hour
feature_values["Time_scaled"] = -1.5 if hour < 5 else (-0.5 if hour < 8 else 0.3)

# Adjust V-features based on transaction type
TXN_TYPE_RISK = {
    "online_purchase":  {"V14": -1.5, "V12": -0.8, "V10": -0.6, "V4": 0.5, "V11": 0.4},
    "atm_withdrawal":   {"V14": -1.8, "V12": -1.0, "V10": -0.9, "V4": 0.7, "V11": 0.6},
    ...
}
for feat, val in TXN_TYPE_RISK[txn_type].items():
    feature_values[feat] += val

# Similar adjustments for: merchant category, device type,
# international flag, transaction frequency, first-time merchant
```

### 11.3 Prediction & Risk Score

```python
features_df = pd.DataFrame({col: [feature_values[col]] for col in feature_cols})
prediction  = fraud_model.predict(features_df)[0]
probability = fraud_model.predict_proba(features_df)[0]

result = {
    "is_fraud":          bool(prediction == 1),
    "fraud_probability": float(probability[1]),
    "risk_score":        round(float(probability[1]) * 100, 2),
    "risk_level":        "HIGH" if probability[1] > 0.7
                         else "MEDIUM" if probability[1] > 0.3
                         else "LOW",
}
```

| Risk Level | Probability | Action |
|------------|-------------|--------|
| **LOW** | < 30 % | Transaction proceeds to WebAuthn verification |
| **MEDIUM** | 30–70 % | Warning shown, additional verification required |
| **HIGH** | > 70 % | Transaction blocked |

---

## 12. End-to-End Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    END-TO-END ML PIPELINE OVERVIEW                         │
└─────────────────────────────────────────────────────────────────────────────┘

 ┌──────────────┐    ┌──────────────────┐    ┌──────────────────────────────┐
 │   Raw Data   │───▶│  Preprocessing   │───▶│      Model Training          │
 │              │    │                  │    │                              │
 │ creditcard   │    │ • Scale Amount   │    │ • Logistic Regression        │
 │ .csv         │    │ • Scale Time     │    │ • Random Forest              │
 │ (284,807     │    │ • Select 30      │    │ • Gradient Boosting          │
 │  rows)       │    │   features       │    │                              │
 │              │    │ • 80/20 split    │    │ • SMOTE on training set      │
 └──────────────┘    │   (stratified)   │    │ • Compare AUC & F1          │
                     └──────────────────┘    └──────────┬───────────────────┘
                                                        │
                                                        ▼
              ┌──────────────────┐    ┌──────────────────────────────────────┐
              │  Model Artifacts │◀───│       Evaluation & Selection         │
              │                  │    │                                      │
              │ fraud_model.pkl  │    │ • Confusion matrix                   │
              │ amount_scaler.pkl│    │ • ROC curve (AUC)                    │
              │ feature_cols.pkl │    │ • Precision-Recall curve             │
              └───────┬──────────┘    │ • Classification report              │
                      │               │ • Feature importance                 │
                      │               │ • Best model by F1-score → saved     │
                      ▼               └──────────────────────────────────────┘
              ┌──────────────────┐
              │ Flask Web App    │
              │                  │
              │ 1. User submits  │
              │    payment form  │
              │ 2. Build feature │
              │    vector from   │
              │    txn metadata  │
              │ 3. Model.predict │
              │    → risk score  │
              │ 4. LOW  → WebAuthn│
              │    MED  → warn   │
              │    HIGH → block  │
              └──────────────────┘
```

### Walkthrough Example

1. **User** opens the web app and fills in card `4111 1111 1111 1111`, amount `$250`, selects "online purchase" at an "electronics" merchant.
2. **Flask** receives the form data and calls `predict_fraud(250, context)`.
3. **Feature building:**
   - `Amount_scaled` = StandardScaler transforms $250 → normalized value
   - `Time_scaled` = Based on current hour (e.g. 2 AM → `−1.5`)
   - V-features adjusted: online purchase → `V14 −1.5`, electronics merchant → `V17 −1.5`, etc.
4. **Model predicts:** Random Forest outputs probability `[0.35, 0.65]` → 65 % fraud probability.
5. **Risk level:** `MEDIUM` → user sees a warning and must verify with WebAuthn passkey.
6. **WebAuthn:** User authenticates with fingerprint/Face ID.
7. **Result:** Transaction approved or blocked based on combined ML + biometric verification.

---

## Quick Start — Run the Notebook

```bash
# 1. Install dependencies
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib

# 2. Run the notebook
#    Open main.ipynb in VS Code / Jupyter and execute all cells

# 3. Model artifacts will be saved to webapp/model/

# 4. Start the web app
cd webapp
pip install flask py_webauthn
python app.py
# Open http://localhost:5000
```

---

## Summary

| Stage | What Happens | Key Technique |
|-------|-------------|---------------|
| **Data Loading** | Read 284,807 transactions | pandas |
| **EDA** | Visualize imbalance & correlations | matplotlib, seaborn |
| **Preprocessing** | Scale Amount & Time, split 80/20 | StandardScaler, train_test_split |
| **Balancing** | Synthesize fraud samples | SMOTE |
| **Training** | Train 3 classifiers on balanced data | LogisticRegression, RandomForest, GradientBoosting |
| **Evaluation** | Compare AUC-ROC, F1, confusion matrices | scikit-learn metrics |
| **Selection** | Pick model with best F1-score | `max(results, key=F1)` |
| **Deployment** | Serialize model + scaler with joblib | joblib.dump → `.pkl` files |
| **Inference** | Map transaction metadata → V-features → predict | Risk-scoring tables + model.predict |

---

*This guide corresponds to the code in `main.ipynb` (model training) and `webapp/app.py` (model serving).*
