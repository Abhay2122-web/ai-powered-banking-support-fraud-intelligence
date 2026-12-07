"""Fraud model trained without target-proxy / post-outcome columns.

Primary model deliberately excludes is_international, velocity_flag,
geo_anomaly_flag, high_amount_flag and fraud_reason. Dataset diagnostics
are written separately so the suspicious label relationships remain visible.
"""
import json
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, accuracy_score, average_precision_score)
from src.config import DATA_DIR, MODEL_DIR

MODEL_PATH = MODEL_DIR / "fraud_classifier.joblib"
REPORT_PATH = MODEL_DIR / "fraud_evaluation.json"
DIAGNOSTICS_PATH = MODEL_DIR / "fraud_leakage_diagnostics.csv"
NUM = ["amount_inr", "hour_of_day"]
CAT = ["day_of_week"]
EXCLUDED_SUSPICIOUS = ["is_international", "velocity_flag", "geo_anomaly_flag", "high_amount_flag", "merchant_category", "transaction_type", "city"]


def _build_pipeline():
    prep = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), NUM),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT),
    ])
    return Pipeline([
        ("prep", prep),
        ("rf", RandomForestClassifier(
            n_estimators=400, max_depth=8, min_samples_leaf=5,
            min_samples_split=10, class_weight="balanced_subsample",
            random_state=42, n_jobs=-1,
        )),
    ])


def train_fraud_model():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATA_DIR / "02_transactions.csv")
    required = set(NUM + CAT + EXCLUDED_SUSPICIOUS + ["fraud_label"])
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing transaction columns: {missing}")
    df["fraud_label"] = pd.to_numeric(df.fraud_label, errors="coerce")
    df = df.dropna(subset=["fraud_label"]).copy()
    df["fraud_label"] = df.fraud_label.astype(int)
    if set(df.fraud_label.unique()) != {0, 1}:
        raise ValueError("fraud_label must contain both 0 and 1.")

    # Audit each suspicious indicator against the label before excluding it.
    diag_rows = []
    for col in EXCLUDED_SUSPICIOUS:
        temp = df[[col, "fraud_label"]].copy()
        temp[col] = temp[col].fillna("<MISSING>").astype(str)
        for value, part in temp.groupby(col):
            diag_rows.append({
                "feature": col,
                "value": value,
                "rows": int(len(part)),
                "fraud_count": int(part.fraud_label.sum()),
                "fraud_rate": float(part.fraud_label.mean()),
            })
    pd.DataFrame(diag_rows).to_csv(DIAGNOSTICS_PATH, index=False)

    X, y = df[NUM + CAT], df.fraud_label
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    model = _build_pipeline()
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]

    # 5-fold CV on training partition only; test partition remains untouched.
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_result = cross_validate(
        _build_pipeline(), X_train, y_train, cv=cv,
        scoring={"accuracy": "accuracy", "precision": "precision",
                 "recall": "recall", "f1": "f1", "roc_auc": "roc_auc"},
        n_jobs=1,
    )
    labels = [0, 1]
    report = {
        "evaluation": "stratified 80/20 holdout; five-fold CV on training partition",
        "total_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "fraud_rate": float(y.mean()),
        "features_used": NUM + CAT,
        "features_excluded_to_avoid_target_proxies_or_post-outcome_data": EXCLUDED_SUSPICIOUS + ["fraud_reason", "transaction_id", "account_id", "timestamp", "merchant_name"],
        "accuracy": float(accuracy_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "average_precision": float(average_precision_score(y_test, prob)),
        "classification_report": classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred, labels=labels).tolist(),
        "cross_validation_mean": {k.replace("test_", ""): float(cv_result[k].mean()) for k in cv_result if k.startswith("test_")},
        "cross_validation_std": {k.replace("test_", ""): float(cv_result[k].std()) for k in cv_result if k.startswith("test_")},
        "leakage_diagnostics_file": str(DIAGNOSTICS_PATH),
    }
    joblib.dump(model, MODEL_PATH)
    REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {
        "accuracy": report["accuracy"],
        "roc_auc": report["roc_auc"],
        "average_precision": report["average_precision"],
        "classification_report": classification_report(y_test, pred, zero_division=0),
        "confusion_matrix": report["confusion_matrix"],
        "cross_validation_mean": report["cross_validation_mean"],
        "features_used": NUM + CAT,
        "excluded_suspicious_features": EXCLUDED_SUSPICIOUS,
        "report_file": str(REPORT_PATH),
        "leakage_diagnostics_file": str(DIAGNOSTICS_PATH),
    }


def load_fraud_model():
    if not MODEL_PATH.exists():
        train_fraud_model()
    return joblib.load(MODEL_PATH)


def predict_transaction_risk(model, amount, hour, merchant_category="Other",
                              transaction_type="UPI", city="Unknown",
                              day="Monday", international="No", velocity="No",
                              geo="No", high_amount=None):
    """Compatibility with the current Streamlit UI; ignored flags are not model inputs."""
    row = pd.DataFrame([{
        "amount_inr": amount,
        "hour_of_day": hour,
        "merchant_category": merchant_category,
        "transaction_type": transaction_type,
        "city": city,
        "day_of_week": day,
    }])
    probability = float(model.predict_proba(row)[0, 1])
    level = "High" if probability >= 0.65 else ("Medium" if probability >= 0.30 else "Low")
    return probability, level
