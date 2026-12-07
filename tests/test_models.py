"""Smoke tests for the trained capstone models and leakage-safe feature set."""
from src.intent_model import load_intent_model
from src.fraud_model import load_fraud_model, predict_transaction_risk


def test_intent_model_predicts_expected_categories():
    model = load_intent_model()
    examples = {
        "I see a transaction I did not make": "Fraud/Unauthorized",
        "My KYC verification is pending": "KYC",
        "What is my home loan status?": "Loan",
        "I cannot log into my account": "Account Access",
        "What are your bank branch opening hours?": "General",
    }
    for query, expected in examples.items():
        assert model.predict([query])[0] == expected


def test_fraud_model_uses_only_audited_features():
    model = load_fraud_model()
    used = set(model.named_steps["prep"].feature_names_in_)
    assert used == {"amount_inr", "hour_of_day", "day_of_week"}
    forbidden = {
        "is_international", "velocity_flag", "geo_anomaly_flag",
        "high_amount_flag", "fraud_reason", "merchant_category",
        "transaction_type", "city",
    }
    assert used.isdisjoint(forbidden)


def test_fraud_prediction_returns_valid_probability_and_band():
    model = load_fraud_model()
    probability, risk = predict_transaction_risk(
        model, amount=10000, hour=12, day="Monday"
    )
    assert 0.0 <= probability <= 1.0
    assert risk in {"Low", "Medium", "High"}
