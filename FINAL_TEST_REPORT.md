# Final Test Report — AI-Powered Banking Support & Fraud Intelligence

**Project Version:** v1.2  
**Environment:** Windows, Python 3.14.4  
**Testing Framework:** Pytest 9.2.0  
**NLP Model:** Word + Character TF-IDF with Logistic Regression  
**Fraud Model:** Random Forest Classifier  
**RAG Framework:** FAISS + Sentence Transformers  
**Local LLM:** Ollama Qwen 2.5 3B

---

## 1. Automated Test Results

**Command:**

```powershell
python -m pytest -v
```

**Result: 20 PASSED, 0 FAILED**

All 20 automated tests passed successfully in 29.84 seconds.

Test coverage includes:

- NLP intent classification and routing
- Sentiment and urgency checks
- Fraud risk prediction
- Database schema and indexes
- Database interaction history
- RAG retrieval and normalization
- Synthetic-data disclosure
- Safe fallback responses
- Loan timeline safety
- Local Ollama response integration

### Automated Test Summary

| Test Category | Result |
|---|---|
| Basic functionality | PASS |
| Database tests | PASS |
| General intent data | PASS |
| Model tests | PASS |
| RAG quality tests | PASS |
| RAG v1.2 tests | PASS |
| **Total** | **20 PASSED** |

---

## 2. Python Compilation and Project Validation

### Python Compilation

Command:

```powershell
python -m py_compile src\intent_model.py
```

Result: PASS

The updated NLP model file compiled successfully without syntax or indentation errors.

### Project Validation

Command:

```powershell
python validate_project.py
```

| Validation | Result |
|---|---|
| Project files | PASS |
| Saved NLP model loading | PASS |
| NLP prediction smoke test | PASS |
| Fraud prediction smoke test | PASS |
| Evaluation JSON parsing | PASS |
| Database schema and indexes | PASS |

**Fraud prediction smoke test:** 93.8% probability, High risk.

The validation script notes that a separate Streamlit UI and FAISS knowledge-base build check requires the relevant dependencies and embedding model to be available.

### Database Validation

The database schema and indexes were verified successfully.

---

## 3. Manual Dashboard Testing

All four Streamlit dashboard sections were manually inspected.

### 3.1 Customer Support Assistant

| Scenario | Predicted Intent | Result |
|---|---|---|
| Unauthorized transaction | Fraud/Unauthorized | PASS |
| Approved loan not disbursed | Loan | PASS |
| KYC document query | KYC | PASS |
| Locked mobile banking account | Account Access | PASS |

Safety checks included:

- Safe responses for sensitive banking queries
- Synthetic-data disclosures
- Human-verification guidance
- Avoidance of unsupported banking instructions
- Avoidance of invented loan disbursement timelines

### 3.2 Transaction Risk Check

| Scenario | Fraud Probability | Risk | Result |
|---|---:|---|---|
| ₹500, 14:00, Monday | 3.9% | Low | PASS |
| ₹100,000, 02:00, Sunday | 93.8% | High | PASS |

The system produces a transaction risk probability and risk category.

It recommends monitoring or manual review rather than automatically declining transactions or freezing accounts.

### 3.3 Analytics Dashboard

| Metric | Result |
|---|---:|
| Support tickets | 200 |
| Transactions | 2,000 |
| Fraud rate | 12.2% |
| NLP grouped holdout accuracy | 97.87% |
| NLP 5-fold CV accuracy | 93.07% |
| Fraud holdout accuracy | 91.2% |
| Fraud ROC-AUC | 0.958 |
| RAG Recall@4 | 100% |
| RAG MRR@4 | 1.000 |

### 3.4 Project Information

The following information was verified:

- Project objectives
- System architecture
- Intent categories
- Synthetic datasets
- Model evaluation
- Project limitations
- Safety and human-verification requirements

---

## 4. RAG and Local LLM Validation

The application uses category-aware FAISS retrieval and synthetic banking knowledge sources.

### RAG Components

- Sentence Transformers: `all-MiniLM-L6-v2`
- Vector database: FAISS
- Knowledge sources: synthetic banking policies, question-answer pairs and support tickets
- Retrieval: category-aware knowledge retrieval

### Local LLM

The configured local Ollama model is:

`Qwen 2.5 3B`

The application uses deterministic safe responses for sensitive banking intents where appropriate, rather than relying on unsupported generated policy details.

### Safety Checks

The following behaviors were checked:

- Avoiding unsupported KYC document requirements.
- Avoiding invented loan disbursement timelines.
- Preventing historical ticket resolutions from being presented as verified banking instructions.
- Displaying synthetic-data disclaimers.
- Using deterministic responses when suitable verified policy evidence is unavailable.

The Ollama unit test uses a mocked HTTP response to verify the integration path.

---

## 5. Model Evaluation and Limitations

### 5.1 NLP Intent Classification

The updated NLP classifier uses combined Word + Character TF-IDF feature extraction with Logistic Regression.

It classifies customer queries into five categories:

1. Fraud/Unauthorized
2. Loan
3. KYC
4. Account Access
5. General

#### Dataset Improvement

The original support ticket dataset was supplemented with 100 additional synthetic customer queries.

| Category | Additional Examples |
|---|---:|
| Fraud/Unauthorized | 20 |
| Loan | 20 |
| KYC | 20 |
| Account Access | 20 |
| General | 20 |
| **Total** | **100** |

After normalization and duplicate-template removal, the expanded dataset contains 187 unique normalized query templates.

#### NLP Evaluation Results

| Metric | Result |
|---|---:|
| Grouped holdout accuracy | 97.87% |
| Holdout macro F1-score | 98.15% |
| 5-fold cross-validation accuracy | 93.07% |
| 5-fold cross-validation macro F1-score | 93.42% |
| Training templates | 140 |
| Testing templates | 47 |
| Unique normalized templates | 187 |

#### Evaluation Methodology

- Queries are normalized to identify similar templates.
- Duplicate normalized templates are excluded from the unique-template dataset.
- A stratified 75:25 grouped holdout split is used.
- Five-fold stratified cross-validation is used to compare TF-IDF configurations.
- Word + Character TF-IDF was selected based on its cross-validation performance.

The runtime also includes narrow, high-confidence banking phrase rules. These rules are separate from the statistical model's reported evaluation results.

### 5.2 Fraud Detection

The fraud detection component uses a Random Forest classification model.

| Metric | Result |
|---|---:|
| Holdout accuracy | 91.2% |
| ROC-AUC | 0.958 |
| Holdout fraud recall | 0.82 |
| Holdout fraud precision | 0.61 |
| Holdout fraud F1-score | 0.70 |

The model uses audited transaction features and produces a risk probability and risk category.

Its predictions are decision-support signals, not confirmed fraud findings.

### 5.3 RAG Retrieval Evaluation

| Metric | Result |
|---|---:|
| Recall@4 | 100% |
| MRR@4 | 1.000 |
| Evaluation cases | 21 |

Recall@4 measures whether relevant reference information appears among the four retrieved results.

Mean Reciprocal Rank (MRR@4) measures the ranking position of the relevant result.

These metrics evaluate retrieval performance. They do not independently establish the factual accuracy of generated answers.

### 5.4 Overall Evaluation Limitations

- All evaluation datasets contain synthetic banking data.
- NLP holdout and cross-validation results do not establish real-world banking accuracy.
- Independent validation using representative real-world data is required.
- Sentiment analysis is keyword-based, not a separately trained sentiment classification model.
- RAG retrieval metrics do not independently establish answer factual accuracy.
- The application does not connect to live banking systems.
- Human verification is required for sensitive banking decisions.

---

## 6. Testing Evidence

Screenshots and testing evidence are maintained in:

`submission/evidence/`

Evidence includes:

1. Automated test results
2. Customer Support Assistant scenarios
3. Low-risk transaction prediction
4. High-risk transaction prediction
5. Analytics overview
6. Analytics charts
7. Model evaluation metrics
8. Project Information section

These screenshots support the manual dashboard inspection and automated testing results.

---

## 7. Safety and Project Scope

This project is an educational prototype using synthetic banking data.

It does not:

- Connect to live banking systems.
- Authenticate actual banking customers.
- Access real account or loan application status.
- Block debit or credit cards.
- Freeze actual customer accounts.
- Reverse payments or issue refunds.
- Execute real financial transactions.

Fraud probabilities are decision-support signals and are not proof of fraud.

Human verification and approval are required before any real-world banking action.

---

## 8. Final Conclusion

The AI-Powered Banking Support & Fraud Intelligence System successfully passed all 20 automated tests in the target Windows environment.

The updated NLP model achieved 97.87% grouped holdout accuracy and 93.07% mean cross-validation accuracy on the expanded synthetic query dataset.

The fraud detection component, RAG retrieval functionality, database validation and four Streamlit dashboard sections were also tested.

The project demonstrates the integration of:

- Natural Language Processing
- Machine Learning
- Retrieval-Augmented Generation
- Local Large Language Models
- Vector Search
- Database Management
- Streamlit Dashboard Development

**Final Status:** All 20 automated tests passed. Project validation passed. The system is suitable for an educational capstone demonstration, subject to the synthetic-data and deployment limitations described in this report.
