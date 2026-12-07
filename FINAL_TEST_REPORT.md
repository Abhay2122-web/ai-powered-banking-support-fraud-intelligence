# Final Test Report — AI-Powered Banking Support & Fraud Intelligence

**Project Version:** v1.2
**Environment:** Windows, Python 3.14.4
**Testing Framework:** Pytest 9.2.0

## 1. Automated Test Results

Command:
`python -m pytest -v`

**Result: 20 PASSED, 0 FAILED**

Test coverage:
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

## 2. Python Compilation and Validation

| Validation | Result |
|---|---|
| Python syntax compilation of rag_engine.py | PASS |
| Database validation | PASS |
| Project validation | PASS |
| Complete automated test suite | 20 PASSED |

## 3. Manual Dashboard Testing

All four Streamlit dashboard sections were manually inspected.

### Customer Support Assistant

| Scenario | Predicted Intent | Result |
|---|---|---|
| Unauthorized transaction | Fraud/Unauthorized | PASS |
| Approved loan not disbursed | Loan | PASS |
| KYC document query | KYC | PASS |
| Locked mobile banking account | Account Access | PASS |

Safe responses, synthetic-data disclosures and human-verification guidance were checked.

### Transaction Risk Check

| Scenario | Fraud Probability | Risk | Result |
|---|---:|---|---|
| ₹500, 14:00, Monday | 3.9% | Low | PASS |
| ₹100,000, 02:00, Sunday | 93.8% | High | PASS |

The system recommends monitoring or manual review rather than automatically declining or freezing transactions.

### Analytics Dashboard

| Metric | Result |
|---|---:|
| Support tickets | 200 |
| Transactions | 2,000 |
| Fraud rate | 12.2% |
| NLP grouped accuracy | 77.3% |
| Fraud holdout accuracy | 91.2% |
| Fraud ROC-AUC | 0.958 |
| RAG Recall@4 | 100% |
| RAG MRR@4 | 1.000 |

### Project Information

Project objectives, architecture, intent categories, synthetic datasets, model validation and limitations were verified.

## 4. RAG and Local LLM Validation

The application uses category-aware FAISS retrieval and synthetic knowledge sources.

The configured local Ollama model is Qwen 2.5 3B.

Safety checks include:
- Avoiding unsupported KYC document requirements.
- Avoiding invented loan disbursement timelines.
- Preventing historical ticket resolutions from being presented as verified banking instructions.
- Displaying synthetic-data disclaimers.
- Using deterministic responses when suitable verified policy evidence is unavailable.

The Ollama unit test uses a mocked HTTP response to verify the integration path.

## 5. Model Evaluation and Limitations

### NLP
Grouped holdout accuracy: 77.3%.

### Fraud Detection
- Holdout accuracy: 91.2%.
- ROC-AUC: 0.958.

### RAG
- Recall@4: 100%.
- MRR@4: 1.000.

All metrics are based on small synthetic datasets. RAG retrieval metrics do not establish generated-answer factual accuracy. Sentiment analysis is keyword-based, not a separately trained sentiment classifier.

## 6. Testing Evidence

Screenshots are maintained in:

`submission/evidence/`

Evidence covers automated tests, customer support scenarios, transaction risk predictions, analytics and project information.

## 7. Safety and Scope

This is an educational prototype using synthetic data.

It does not connect to live banking systems, authenticate actual customers, access real account or loan status, block cards, freeze accounts, reverse payments or issue refunds.

Fraud probabilities are decision-support signals, not proof of fraud. Human verification and approval are required.

## 8. Final Conclusion

The project passed all 20 automated tests in the target Windows environment. All four Streamlit dashboard sections were manually inspected, and the selected customer-support and transaction-risk scenarios produced the expected outputs.

The project is suitable for an educational capstone demonstration, subject to the limitations described in this report.
