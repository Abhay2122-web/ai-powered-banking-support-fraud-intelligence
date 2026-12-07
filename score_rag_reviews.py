"""Summarize human-reviewed RAG answer quality from the review template.
Fill the three boolean columns with Yes/No in data/evaluation/rag_answer_review_template.csv.
"""
import json
from pathlib import Path
import pandas as pd
from src.config import DATA_DIR, MODEL_DIR

REVIEW_PATH = DATA_DIR.parent / "evaluation" / "rag_answer_review_template.csv"


def score_reviews(path=REVIEW_PATH):
    frame = pd.read_csv(path)
    required = {"all_factual_claims_supported", "answers_question", "contains_unsupported_claims"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Missing review columns: {sorted(missing)}")
    def parse_bool(value):
        value = str(value).strip().lower()
        if value in {"yes", "y", "true", "1"}: return True
        if value in {"no", "n", "false", "0"}: return False
        return None
    total = len(frame)
    reviewed = frame[list(required)].notna().all(axis=1)
    result = {"evaluation": "human-reviewed answer quality; reviewer-filled template", "total_cases": total,
              "reviewed_cases": int(reviewed.sum()), "unreviewed_cases": int((~reviewed).sum()),
              "grounded_answer_rate": None, "question_answering_rate": None,
              "unsupported_claim_rate": None,
              "note": "Rates are computed only after reviewers fill all three boolean fields. This is not an automated LLM correctness score."}
    if reviewed.any():
        values = {col: frame.loc[reviewed, col].map(parse_bool) for col in required}
        if any(v.isna().any() for v in values.values()):
            raise ValueError("Use Yes or No in all reviewed boolean cells.")
        result["grounded_answer_rate"] = float(values["all_factual_claims_supported"].mean())
        result["question_answering_rate"] = float(values["answers_question"].mean())
        result["unsupported_claim_rate"] = float(values["contains_unsupported_claims"].mean())
    MODEL_DIR.mkdir(exist_ok=True)
    (MODEL_DIR / "rag_answer_review_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result

if __name__ == "__main__":
    print(json.dumps(score_reviews(), indent=2))
