
## 6. Model Evaluation Results

### NLP Intent Classification

The NLP intent classification model uses combined Word + Character
TF-IDF feature extraction with Logistic Regression.

The classifier identifies five customer query categories:

- Fraud/Unauthorized
- Loan
- KYC
- Account Access
- General

#### Evaluation Results

| Metric | Result |
|---|---:|
| Grouped holdout accuracy | 97.87% |
| Holdout macro F1-score | 98.15% |
| 5-fold cross-validation accuracy | 93.07% |
| 5-fold cross-validation macro F1-score | 93.42% |
| Unique normalized query templates | 187 |
| Training templates | 140 |
| Testing templates | 47 |

#### Dataset Improvement

The original support ticket dataset was supplemented with 100
additional synthetic customer queries.

The supplementary dataset contains:

| Category | Additional examples |
|---|---:|
| Fraud/Unauthorized | 20 |
| Loan | 20 |
| KYC | 20 |
| Account Access | 20 |
| General | 20 |
| **Total** | **100** |

The training process combines the original support tickets with
the supplementary datasets and removes duplicate normalized
query templates before splitting the data.

#### Evaluation Methodology

- Queries are normalized to identify similar templates.
- Duplicate normalized templates are excluded from the unique
  template dataset.
- Training and testing data are separated using a stratified
  grouped holdout split.
- The holdout uses 75% training templates and 25% testing templates.
- Five-fold stratified cross-validation is also used to compare
  different TF-IDF configurations.
- Word + Character TF-IDF was selected based on its cross-validation
  performance.

The runtime also includes narrow, high-confidence banking phrase
rules before statistical model prediction. These rules do not
contribute to the reported standalone statistical-model accuracy.

**Evaluation limitation:** These results are based on synthetic
banking queries. They do not establish real-world banking accuracy.
Independent evaluation using representative real-world data is
required before production deployment.

### Fraud Detection

The fraud detection component uses a Random Forest classification
model to estimate the risk of a transaction.

| Metric | Result |
|---|---:|
| Holdout accuracy | 91.2% |
| ROC-AUC | 0.958 |

The model uses audited transaction features and produces a risk
probability and risk category.

The dataset is synthetic. Predictions are intended for demonstration
and decision support, not as confirmed fraud findings.

### RAG Retrieval Evaluation

The Retrieval-Augmented Generation component retrieves relevant
information from the project's synthetic banking knowledge base.

| Metric | Result |
|---|---:|
| Recall@4 | 100% |
| MRR@4 | 1.000 |
| Evaluation cases | 21 |

Recall@4 measures whether the relevant reference information appears
among the four retrieved results.

Mean Reciprocal Rank (MRR@4) measures the ranking position of the
relevant result.

These are retrieval metrics. They do not independently measure
the factual accuracy of generated answers.

### Overall Evaluation Notes

- The NLP model, fraud model, and RAG component are evaluated
  separately.
- Synthetic datasets are used for demonstration and testing.
- High evaluation scores should not be interpreted as guaranteed
  real-world performance.
- Human review is required for sensitive banking decisions.
- The project does not connect to live banking accounts or
  execute actual financial transactions.
