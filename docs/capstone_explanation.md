# HCL Capstone explanation outline

## Domain introduction (3 lines)
Banking and financial services handle customer requests about transactions, loans, KYC and account access. These requests require timely, consistent and secure responses. Fraud-related complaints need careful prioritization and human investigation.

## Project introduction (2 lines)
This project combines NLP and Retrieval-Augmented Generation to help analyze banking queries and retrieve relevant policy information. It also estimates transaction fraud risk and presents suggested next steps in a Streamlit dashboard.

## Objective (2 lines)
Automate first-level query understanding and policy-grounded support suggestions. Provide fraud-risk signals and assist, rather than replace, authorized banking support staff.

## Data and preprocessing
- 200 synthetic support tickets: clean query text and use category labels for intent classification.
- 2,000 synthetic transactions: numeric/categorical preprocessing, imputation and one-hot encoding inside a scikit-learn pipeline.
- Policy text, QA pairs and ticket resolutions: split into short chunks for retrieval.

## EDA
Show ticket category distribution, sentiment/risk distribution, transaction fraud rate, amount distribution and fraud-label counts. Quote actual counts from the dashboard/output only.

## Feature engineering
Text is transformed to TF-IDF uni/bi-grams for intent classification. Transaction features include amount, hour, merchant category, transaction type, city, international flag, velocity flag, geo-anomaly flag and high-amount flag.

## Statistical/model techniques
- Logistic Regression with TF-IDF: interpretable and suitable as a text classification baseline for the small labeled ticket dataset.
- Random Forest: captures nonlinear interactions between transaction amount, timing and risk flags; class weighting helps address imbalance.
- Sentence Transformers + FAISS: semantic embeddings and nearest-neighbor retrieval find relevant policy/ticket chunks.
- Sentiment and query risk are rule-based in this starter version; describe them accurately, not as trained ML models.

## Evaluation
Report held-out intent accuracy and class-wise precision/recall/F1. For fraud report precision, recall, F1, confusion matrix and ROC-AUC; emphasize fraud recall while also monitoring false positives. For RAG, evaluate retrieval relevance and whether generated answers are supported by cited chunks. Fill in measured values after running the code.

## Conclusion and business suggestion
The prototype demonstrates a unified workflow for query triage, policy retrieval and fraud-risk assistance. A bank could use a validated version to prioritize urgent cases and help agents locate consistent policy guidance, with human approval for sensitive actions.


## PDF-aligned additions in v1.1
The final build includes a fifth General intent using explicitly synthetic examples, formal RAG source-retrieval evaluation (Recall@K and MRR), normalized SQLite intent lookup with indexes, and interactive analytics filters. See PROJECT_REQUIREMENTS_TRACEABILITY.md.
