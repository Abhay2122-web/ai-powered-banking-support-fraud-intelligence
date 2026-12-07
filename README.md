
# AI-Powered Banking Support & Fraud Intelligence
### NLP • Retrieval-Augmented Generation • Fraud Detection • Streamlit

An educational banking support and fraud intelligence system developed as a GUVI/HCL Tech capstone project. The application combines Natural Language Processing (NLP), Retrieval-Augmented Generation (RAG), FAISS vector search, a local Large Language Model (LLM), and Machine Learning-based transaction risk prediction.

The system helps analyze customer banking queries, retrieve relevant reference information, generate safe support responses, and identify potentially suspicious transactions for human review.

---

## 1. Project Objectives

- Automate the initial analysis of banking customer queries.
- Classify customer queries into relevant intent categories.
- Identify urgency and customer sentiment.
- Retrieve relevant information from a synthetic banking knowledge base.
- Generate evidence-grounded responses using a local LLM when appropriate.
- Predict transaction fraud risk using a trained Machine Learning model.
- Assist human agents through suggested actions and risk indicators.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python |
| User interface | Streamlit |
| NLP | TF-IDF, Logistic Regression |
| Sentiment analysis | Keyword-based rules |
| Vector database | FAISS |
| Text embeddings | Sentence Transformers |
| Local LLM | Ollama – Qwen 2.5 3B |
| Fraud detection | Random Forest |
| Data processing | Pandas, NumPy |
| Database | SQLite |
| Testing | Pytest |
| Visualization | Streamlit charts |

## 3. System Architecture

Customer Query
       |
       v
NLP Intent Classification
       |
       v
Sentiment and Urgency Analysis
       |
       v
Category-aware FAISS Retrieval
       |
       v
Retrieved Knowledge and Evidence
       |
       v
Safe Response Generation
       |
       v
Transaction Risk Assessment
       |
       v
Suggested Action and Human Review

The transaction risk prediction module also operates independently through the Transaction Risk Check dashboard.

## 4. Main Features

### A. Customer Support Assistant

The assistant analyzes customer queries and classifies them into five categories:

1. Fraud/Unauthorized
2. Loan
3. KYC
4. Account Access
5. General

It also:
- Identifies urgent or potentially frustrated queries using keyword-based sentiment rules.
- Retrieves relevant synthetic knowledge using FAISS.
- Uses a local Ollama model when suitable policy evidence is available.
- Provides a safe deterministic fallback when suitable evidence is unavailable.
- Displays retrieved evidence and suggested next actions.

### B. Transaction Risk Check

The fraud prediction module uses a leakage-aware Random Forest model.

Selected model features:
- Transaction amount
- Hour of day
- Day of week

Suspicious flags and fields that directly reveal synthetic labels are excluded from model training.

The dashboard displays:
- Predicted fraud probability
- Risk category
- Suggested action

Risk categories support additional verification and human review. Predictions must not automatically decline transactions or freeze accounts.

### C. Analytics Dashboard

The dashboard provides:
- Dataset overview
- Customer ticket category distribution
- Transaction fraud label distribution
- Recent analyzed customer queries
- Filters by intent and risk
- NLP and fraud model evaluation metrics
- RAG retrieval evaluation metrics

### D. Project Information

Provides an overview of the project objective, architecture, intent categories, datasets, validation methodology and limitations.

## 5. Dataset Overview

The project uses synthetic educational datasets.

| Dataset | Records |
|---|---:|
| Support tickets | 200 |
| Transactions | 2,000 |
| Fraud rate | 12.2% |

Additional knowledge sources include:
- Synthetic banking policy documents
- Customer support question-answer pairs
- General support FAQs
- Historical synthetic support tickets

These datasets are not connected to real banking systems.

## 6. Model Evaluation Results

### NLP Intent Classification

| Metric | Result |
|---|---:|
| Grouped holdout accuracy | 77.3% |

The evaluation uses grouped normalized query templates to reduce duplicate-template leakage between training and testing data.

The runtime also includes narrow, high-confidence banking phrase rules. These rules do not change the reported statistical-model accuracy.

### Fraud Detection

| Metric | Result |
|---|---:|
| Holdout accuracy | 91.2% |
| ROC-AUC | 0.958 |

### RAG Retrieval Evaluation

| Metric | Result |
|---|---:|
| Recall@4 | 100% |
| MRR@4 | 1.000 |

Recall@4 and MRR@4 measure retrieval performance. They do not establish the factual accuracy of generated responses.

All reported results are based on small synthetic datasets and should not be interpreted as production banking performance.

## 7. Project Structure

```text
BANKING_AI_CAPSTONE_FINAL_v1.2/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── docs/
│
├── models/
│   ├── intent_evaluation.json
│   └── fraud_evaluation.json
│
├── src/
│   ├── config.py
│   ├── database.py
│   ├── fraud_model.py
│   ├── intent_model.py
│   ├── preprocessing.py
│   ├── rag_engine.py
│   ├── risk_rules.py
│   └── sentiment.py
│
├── tests/
│
├── vector_store/
│
├── submission/
│   └── evidence/
│
├── app.py
├── build_knowledge_base.py
├── evaluate_rag.py
├── train_models.py
├── validate_database.py
├── validate_project.py
├── FINAL_TEST_REPORT.md
├── README.md
├── requirements.txt
└── .env.example
```

## 8. Installation and Setup

### Requirements

- Python
- pip
- VS Code (recommended)
- Internet connection for downloading dependencies and the embedding model
- Ollama for local LLM response generation

### Step 1: Open the project folder

Open the project directory in VS Code.

### Step 2: Create a virtual environment

```powershell
python -m venv .venv
```

### Step 3: Activate the environment

```powershell
.\.venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 5: Build the knowledge base

```powershell
python build_knowledge_base.py
```

The first build downloads the configured sentence-transformer embedding model.

### Step 6: Validate the database

```powershell
python validate_database.py
```

### Step 7: Run RAG evaluation

```powershell
python evaluate_rag.py
```

### Step 8: Run automated tests

```powershell
python -m pytest -v
```

### Step 9: Validate the project

```powershell
python validate_project.py
```

### Step 10: Launch Streamlit

```powershell
python -m streamlit run app.py
```

Open the local URL displayed in the terminal, normally:

http://localhost:8501

## 9. Local LLM Configuration

The application supports local response generation using Ollama.

Current configured model:

`qwen2.5:3b`

Install Ollama and download the model:

```powershell
ollama pull qwen2.5:3b
```

Configure the model in the environment:

```powershell
$env:OLLAMA_MODEL="qwen2.5:3b"
```

Then start or restart Streamlit.

The application can use a safe deterministic response when appropriate evidence is unavailable or LLM generation fails.

No paid API is required for the local Ollama configuration.

## 10. Testing and Validation

The automated test suite currently reports:

**20 tests passed, 0 failed.**

Test coverage includes:
- Intent classification
- Sentiment and urgency checks
- Fraud risk prediction
- Database schema and indexes
- Database interaction history
- RAG retrieval and normalization
- Synthetic-data disclosure
- Safe fallback responses
- Unsupported loan timeline prevention
- Local Ollama response integration

Manual dashboard scenarios were also checked for:
- Fraud/Unauthorized
- Loan
- KYC
- Account Access
- Low-risk transaction
- High-risk transaction
- Analytics
- Project Information

Refer to `submission/evidence/` for demonstration screenshots.

## 11. Limitations and Responsible Use

- All supplied datasets and policy documents are synthetic.
- The project does not access live customer accounts or banking systems.
- Sentiment analysis uses keyword-based rules rather than a trained sentiment classifier.
- NLP and fraud metrics are based on limited synthetic datasets.
- FAISS retrieval similarity does not guarantee answer correctness.
- A retrieved synthetic policy must not be treated as authoritative banking guidance.
- Fraud predictions are decision-support signals, not proof of fraud.
- No transaction, account, card or loan action is executed.
- Human verification and approval are required.

## 12. Future Enhancements

- Expand and diversify the labeled banking query dataset.
- Improve intent classification using additional validated training examples.
- Evaluate generated answers for factual accuracy and groundedness.
- Improve retrieval quality using a larger, reviewed knowledge base.
- Add role-based access control for human support agents.
- Add secure integration with approved banking APIs in a controlled environment.
- Improve monitoring, audit logging and model evaluation.

## 13. Conclusion

The project demonstrates how NLP, Retrieval-Augmented Generation, FAISS, local LLMs and Machine Learning can be combined to build an educational banking support and fraud intelligence prototype.

It provides customer query classification, evidence retrieval, safe response generation, transaction risk prediction and analytics through a unified Streamlit dashboard.

The system is designed to assist human agents rather than replace banking verification and decision-making.
```
