"""Train leakage-aware NLP and transaction fraud models and save reports."""
import json
from src.intent_model import train_intent_model
from src.fraud_model import train_fraud_model

if __name__ == "__main__":
    print("\n=== NLP INTENT CLASSIFIER: GROUPED EVALUATION ===")
    intent_results = train_intent_model()
    print(json.dumps(intent_results, indent=2))

    print("\n=== FRAUD CLASSIFIER: LEAKAGE-AWARE EVALUATION ===")
    fraud_results = train_fraud_model()
    print(json.dumps(fraud_results, indent=2))

    print("\nTraining complete. Evaluation reports and deployable models are in models/.")
    print("Review fraud_leakage_diagnostics.csv before interpreting the results.")
