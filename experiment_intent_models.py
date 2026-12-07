
"""Compare word and character TF-IDF intent classifiers.

Uses grouped normalized templates to prevent near-duplicate leakage.
Reports both holdout performance and 5-fold cross-validation.
Does not overwrite the production intent model.
"""

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
)

from src.config import DATA_DIR
from src.intent_model import normalize_template


def load_data():
    """Load and prepare support query data."""
    path = DATA_DIR / "01_support_tickets.csv"
    tickets = pd.read_csv(path)

    for filename in [
        "05_general_queries.csv",
        "07_account_access_queries.csv",
        "09_nlp_improvement_queries.csv",
    ]:
        extra_path = DATA_DIR / filename

        if extra_path.exists():
            extra = pd.read_csv(extra_path)
            tickets = pd.concat(
                [tickets, extra[["query_text", "category"]]],
                ignore_index=True,
            )

    tickets = tickets.dropna(
        subset=["query_text", "category"]
    ).copy()

    tickets["query_text"] = (
        tickets["query_text"].astype(str).str.strip()
    )

    tickets = tickets[tickets["query_text"] != ""].copy()
    tickets["template_group"] = (
        tickets["query_text"].map(normalize_template)
    )

    return tickets.drop_duplicates("template_group").copy()


def build_models():
    """Create three comparable TF-IDF pipelines."""

    word_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            max_features=15000,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            C=2.0,
            random_state=42,
        )),
    ])

    word_char_model = Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=15000,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("char", TfidfVectorizer(
                analyzer="char_wb",
                ngram_range=(3, 5),
                max_features=15000,
                sublinear_tf=True,
            )),
        ])),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=2.0,
            random_state=42,
        )),
    ])

    char_model = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=1,
            max_features=15000,
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            C=2.0,
            random_state=42,
        )),
    ])

    return {
        "Word TF-IDF": word_model,
        "Word + Character TF-IDF": word_char_model,
        "Character TF-IDF": char_model,
    }


def main():
    data = load_data()

    train_df, test_df = train_test_split(
        data,
        test_size=0.25,
        random_state=42,
        stratify=data["category"],
    )

    print("Unique normalized templates:", len(data))
    print("Training templates:", len(train_df))
    print("Testing templates:", len(test_df))

    # Keep the original holdout comparison.
    holdout_results = []

    for name, model in build_models().items():
        print("\n" + "=" * 60)
        print("HOLDOUT:", name)
        print("=" * 60)

        model.fit(
            train_df["query_text"],
            train_df["category"],
        )

        predictions = model.predict(test_df["query_text"])

        accuracy = accuracy_score(
            test_df["category"], predictions
        )

        macro_f1 = f1_score(
            test_df["category"],
            predictions,
            average="macro",
            zero_division=0,
        )

        holdout_results.append({
            "Model": name,
            "Accuracy": accuracy,
            "Macro F1": macro_f1,
        })

        print(f"Accuracy: {accuracy:.4f}")
        print(f"Macro F1: {macro_f1:.4f}")
        print(classification_report(
            test_df["category"],
            predictions,
            zero_division=0,
        ))

    print("\nHOLDOUT MODEL COMPARISON")
    print(
        pd.DataFrame(holdout_results)
        .sort_values("Accuracy", ascending=False)
        .to_string(index=False)
    )

    # Cross-validation on all unique normalized templates.
    print("\n" + "=" * 60)
    print("5-FOLD STRATIFIED CROSS-VALIDATION")
    print("=" * 60)

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42,
    )

    cv_results = []

    for name, model in build_models().items():
        scores = cross_validate(
            model,
            data["query_text"],
            data["category"],
            cv=cv,
            scoring={
                "accuracy": "accuracy",
                "macro_f1": "f1_macro",
            },
            n_jobs=-1,
        )

        result = {
            "Model": name,
            "Mean Accuracy": scores["test_accuracy"].mean(),
            "Accuracy Std": scores["test_accuracy"].std(),
            "Mean Macro F1": scores["test_macro_f1"].mean(),
            "Macro F1 Std": scores["test_macro_f1"].std(),
        }

        cv_results.append(result)

        print(f"\n{name}")
        print(
            f"Mean accuracy: {result['Mean Accuracy']:.4f} "
            f"+/- {result['Accuracy Std']:.4f}"
        )
        print(
            f"Mean macro F1: {result['Mean Macro F1']:.4f} "
            f"+/- {result['Macro F1 Std']:.4f}"
        )

    print("\nFINAL CROSS-VALIDATION COMPARISON")
    print(
        pd.DataFrame(cv_results)
        .sort_values("Mean Accuracy", ascending=False)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
