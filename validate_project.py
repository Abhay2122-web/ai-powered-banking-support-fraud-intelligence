"""Run quick local checks on saved models and key project files."""
from pathlib import Path
import json
from src.intent_model import load_intent_model
from src.fraud_model import load_fraud_model, predict_transaction_risk

root = Path(__file__).resolve().parent
required = [
    root / "app.py", root / "train_models.py", root / "build_knowledge_base.py",
    root / "data/raw/01_support_tickets.csv", root / "data/raw/02_transactions.csv",
    root / "data/raw/04_qa_pairs.json", root / "models/intent_classifier.joblib",
    root / "models/fraud_classifier.joblib", root / "models/intent_evaluation.json",
    root / "models/fraud_evaluation.json",
]
missing = [str(p.relative_to(root)) for p in required if not p.exists()]
if missing:
    raise SystemExit("Missing required files:\n" + "\n".join(missing))

intent = load_intent_model()
fraud = load_fraud_model()
assert intent.predict(["I did not make this transaction"])[0] == "Fraud/Unauthorized"
p, band = predict_transaction_risk(fraud, 75000, 2, day="Sunday")
assert 0 <= p <= 1 and band in {"Low", "Medium", "High"}
for name in ("intent_evaluation.json", "fraud_evaluation.json"):
    json.loads((root / "models" / name).read_text(encoding="utf-8"))
print("Project files: PASS")
print("Saved model loading: PASS")
print("NLP prediction smoke test: PASS")
print(f"Fraud prediction smoke test: PASS ({p:.1%}, {band})")
print("Evaluation JSON parsing: PASS")
print("Note: Streamlit UI and FAISS RAG build require installing requirements and downloading the embedding model.")

# Validate database schema and indexes.
from src.database import get_connection
with get_connection() as con:
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    indexes = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
assert {"intent_categories", "interactions"}.issubset(tables)
assert {"idx_interactions_created_at", "idx_interactions_intent", "idx_interactions_risk"}.issubset(indexes)
print("Database schema and indexes: OK")
