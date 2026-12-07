
"""Leakage-aware NLP intent classifier.

Near-duplicate customer queries are grouped by normalized templates
before splitting to reduce data leakage between training and testing.
"""

import re
import json
import joblib
import pandas as pd

from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

from src.config import DATA_DIR, MODEL_DIR


MODEL_PATH = MODEL_DIR / "intent_classifier.joblib"
REPORT_PATH = MODEL_DIR / "intent_evaluation.json"


def normalize_template(text: str) -> str:
    """Normalize amounts, dates, and numeric reference IDs."""

    text = str(text).lower().strip()

    text = re.sub(
        r"₹?\s*\d[\d,]*(?:\.\d+)?",
        " <NUM> ",
        text,
    )

    text = re.sub(
        r"\b\d{1,2}[-/]\w+[-/]\d{2,4}\b",
        " <DATE> ",
        text,
    )

    text = re.sub(
        r"\b(?:ref|reference|ticket|account|txn)[ #:-]*[a-z0-9-]+",
        " <REF> ",
        text,
    )

    return re.sub(r"\s+", " ", text).strip()


def train_intent_model():
    """Train, evaluate, and save the intent classification model."""

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    # Load original support tickets.
    path = DATA_DIR / "01_support_tickets.csv"
    tickets = pd.read_csv(path)

    # Load supplementary synthetic examples.
    supplemental_files = [
        "05_general_queries.csv",
        "07_account_access_queries.csv",
        "09_nlp_improvement_queries.csv",
    ]

    for filename in supplemental_files:

        supplemental_path = DATA_DIR / filename

        if supplemental_path.exists():

            supplemental = pd.read_csv(supplemental_path)

            tickets = pd.concat(
                [
                    tickets,
                    supplemental[["query_text", "category"]],
                ],
                ignore_index=True,
            )

    # Validate required columns.
    required = {"query_text", "category"}

    if not required.issubset(tickets.columns):

        raise ValueError(
            f"Missing required columns: "
            f"{required - set(tickets.columns)}"
        )

    # Remove missing and empty records.
    tickets = tickets.dropna(
        subset=["query_text", "category"]
    ).copy()

    tickets["query_text"] = (
        tickets["query_text"].astype(str).str.strip()
    )

    tickets = tickets[tickets["query_text"] != ""].copy()

    # Normalize queries to identify duplicate templates.
    tickets["template_group"] = (
        tickets["query_text"].map(normalize_template)
    )

    # Keep one representative per normalized template.
    unique = tickets.drop_duplicates(
        subset=["template_group"]
    ).copy()

    group_counts = unique.groupby("category").size()

    if len(group_counts) < 2 or group_counts.min() < 2:

        raise ValueError(
            "Not enough distinct query templates per category "
            "for a grouped holdout."
        )

    # Split data while preserving category proportions.
    train_df, test_df = train_test_split(
        unique,
        test_size=0.25,
        random_state=42,
        stratify=unique["category"],
    )

    # Word TF-IDF features.
    word_vectorizer = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        max_features=15000,
        sublinear_tf=True,
        strip_accents="unicode",
    )

    # Character TF-IDF features.
    char_vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 5),
        min_df=1,
        max_features=20000,
        sublinear_tf=True,
        strip_accents="unicode",
    )

    # Combine word and character features.
    combined_features = FeatureUnion([
        ("word", word_vectorizer),
        ("char", char_vectorizer),
    ])

    # Build the classification pipeline.
    model = Pipeline([
        ("features", combined_features),
        (
            "clf",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                C=2.0,
                random_state=42,
            ),
        ),
    ])

    # Train the model.
    model.fit(
        train_df["query_text"],
        train_df["category"],
    )

    # Evaluate predictions.
    predictions = model.predict(
        test_df["query_text"]
    )

    labels = sorted(unique["category"].unique())

    original_tickets = pd.read_csv(path)

    # Prepare evaluation report.
    report = {
        "evaluation": (
            "grouped holdout on unique normalized query templates"
        ),

        "model": (
            "Word + Character TF-IDF + Logistic Regression"
        ),

        "original_rows": int(len(tickets)),

        "synthetic_general_examples_added": int(
            (tickets.category == "General").sum()
        ),

        "synthetic_account_access_examples_added": (
            int((tickets.category == "Account Access").sum())
            - int(
                (original_tickets.category == "Account Access").sum()
            )
        ),

        "note": (
            "The dataset includes supplementary synthetic examples. "
            "Results should not be interpreted as real-world banking "
            "performance without independent real-world validation."
        ),

        "exact_unique_queries": int(
            tickets.query_text.nunique()
        ),

        "unique_normalized_templates": int(len(unique)),

        "duplicate_rows_excluded_from_training_weight": int(
            len(tickets) - len(unique)
        ),

        "train_templates": int(len(train_df)),

        "test_templates": int(len(test_df)),

        "accuracy": float(
            accuracy_score(
                test_df.category,
                predictions,
            )
        ),

        "classification_report": classification_report(
            test_df.category,
            predictions,
            labels=labels,
            output_dict=True,
            zero_division=0,
        ),

        "confusion_matrix": confusion_matrix(
            test_df.category,
            predictions,
            labels=labels,
        ).tolist(),

        "labels": labels,

        "group_counts_by_category": {
            str(key): int(value)
            for key, value in group_counts.items()
        },

        "test_template_examples": [
            {
                "category": str(category),
                "query": str(query),
            }
            for query, category in zip(
                test_df.query_text.tolist(),
                test_df.category.tolist(),
            )
        ],
    }

    # Save trained model.
    joblib.dump(
        model,
        MODEL_PATH,
    )

    # Save evaluation report.
    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    return {
        "accuracy": report["accuracy"],
        "train_templates": report["train_templates"],
        "test_templates": report["test_templates"],
        "exact_unique_queries": report["exact_unique_queries"],
        "unique_normalized_templates": (
            report["unique_normalized_templates"]
        ),
        "classification_report": classification_report(
            test_df.category,
            predictions,
            zero_division=0,
        ),
        "confusion_matrix": report["confusion_matrix"],
        "labels": labels,
        "report_file": str(REPORT_PATH),
    }


def load_intent_model():
    """Load the saved model or train it if it does not exist."""

    if not MODEL_PATH.exists():
        train_intent_model()

    return joblib.load(MODEL_PATH)


def predict_intent(model, query: str) -> str:
    """Apply banking phrase rules before ML classification."""

    text = re.sub(
        r"\s+",
        " ",
        str(query).lower(),
    ).strip()

    rules = [
        (
            "Fraud/Unauthorized",
            [
                r"\bunauthori[sz]ed (?:transaction|payment|debit|charge)\b",
                r"\b(?:did not|didn't|never) make (?:this|the|that) transaction\b",
                r"\b(?:card|account) (?:was )?stolen\b",
                r"\b(?:otp|one[- ]time password) (?:i )?did not request\b",
                r"\bunknown transaction\b",
            ],
        ),

        (
            "Loan",
            [
                r"\b(?:personal|home|car|business|education) loan\b",
                r"\bloan (?:application|emi|disbursement|repayment|foreclosure)\b",
                r"\bloan.{0,45}\b(?:approved|rejected|credited|disbursed|pending)\b",
                r"\b(?:approved|sanctioned).{0,45}\bloan\b",
            ],
        ),

        (
            "KYC",
            [
                r"\bkyc\b",
                r"\bidentity (?:proof|verification|documents?)\b",
                r"\bvideo verification\b",
            ],
        ),

        (
            "Account Access",
            [
                r"\b(?:cannot|can't|unable to) log ?in\b",
                r"\b(?:net banking|mobile banking) (?:password|login|access)\b",
                r"\baccount (?:locked|access|login)\b",
                r"\bpassword reset\b",
            ],
        ),
    ]

    # Check specific banking phrases first.
    for label, patterns in rules:

        if any(
            re.search(pattern, text)
            for pattern in patterns
        ):
            return label

    # Use the trained ML model for other queries.
    return str(
        model.predict([query])[0]
    )
