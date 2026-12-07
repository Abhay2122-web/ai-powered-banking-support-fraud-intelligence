# GUVI/HCL PDF requirement traceability

| PDF requirement | Project implementation | Verification |
|---|---|---|
| Customer support ticket fields: query, category, resolution | `data/raw/01_support_tickets.csv` | `tests/` and training script |
| Banking policy documents (KYC, refund, fraud) | `data/raw/*_policy.txt` | `build_knowledge_base.py` |
| Structured transaction dataset with amount/time/location/fraud label | `data/raw/02_transactions.csv` | `src/fraud_model.py` |
| Synthetic fraud scenarios and customer queries | Supplied transactions/tickets plus `05_general_queries.csv` | Training/evaluation reports |
| Intent classification | `src/intent_model.py` (five-class TF-IDF model plus narrow phrase rules for high-confidence cases) | `models/intent_evaluation.json` |
| Sentiment analysis | `src/sentiment.py` | `tests/test_basic.py` |
| Embeddings and vector store (FAISS) | `src/rag_engine.py`, `build_knowledge_base.py` | Run build script; index stored in `vector_store/` |
| Retrieve policies, past tickets and case histories | RAG ingestion from policy text, QA JSON and ticket CSV | `evaluate_rag.py` |
| Context-aware response from retrieved data | `BankingRAG.answer`; optional local Ollama LLM (no API key), optional OpenAI API; safe evidence-based Python fallback | Manual answer-grounding review; source citations when LLM path used |
| Risk classification | `src/fraud_model.py`, `src/risk_rules.py` | `models/fraud_evaluation.json` |
| Suggested actions / human review | `src/risk_rules.py`, app output and safety notice | Manual scenario tests |
| Streamlit query input, response and risk indicator | `app.py` | Launch `streamlit run app.py` |
| Response accuracy and retrieval relevance metrics | RAG retrieval Recall@K and MRR; manual answer review protocol | `python evaluate_rag.py` and `docs/RAG_EVALUATION_PROTOCOL.md` |
| Coding standards, modularization, error handling and documentation | Modular `src/`, docstrings/comments, guarded RAG fallback, README | `pytest -q`, `python validate_project.py` |
| SQL normalization and indexes | `intent_categories` lookup + indexed `interactions` table | `python validate_database.py` |
| Interactive Streamlit filters | Analytics intent and risk filters | Browser check |
| Testing, backup and README | Tests, release checksums, README setup/demo steps | Commands in README |

## Source-alignment note
The PDF's NLP examples list Fraud / Loan / KYC / General. The supplied ticket dataset additionally contains Account Access and lacks General. This project retains Account Access and adds a separate, explicitly synthetic General query set rather than silently relabelling supplied data.

## Not implemented as live banking capabilities
No real-time banking integration, card blocking, transaction reversal, account status lookup, customer authentication, loan status lookup or actual customer record modification is implemented. Suggested actions are human-reviewed recommendations only.


## v1.2 quality and safety additions
- General FAQ corpus: `data/raw/08_general_support_faq.json` (GEN001-GEN008).
- Category-aware FAISS chunks and retrieval: `src/rag_engine.py`; category is passed from predicted intent.
- Ranking and duplicate handling: lexical reranking, sorted rank score, repeated ticket-template suppression.
- Grounding and safety: deterministic source-cited fallback; optional LLM system prompt treats corpus as synthetic and prohibits live-action claims.
- Policy integrity: synthetic-data disclaimers added to all supplied policy text; verify current official policy before operational use.
- RAG evaluation includes a General contact-support case: `data/raw/06_rag_eval_cases.json`; run `python evaluate_rag.py`.
- Automated regression coverage: `tests/test_rag_v12.py`.


## Final alignment notes (2026-12-06)
- The PDF's LLM response-generation requirement is supported through optional local Ollama integration. Install Ollama, pull a local model, and set `OLLAMA_MODEL` in `.env`; no paid API key is required. Without that setup, the project uses a clearly identified deterministic Python fallback.
- The grouped-holdout TF-IDF classifier currently reports 72.7% on 22 test templates, below the PDF's aspirational 85–95% expected outcome. Narrow runtime phrase rules improve obvious cases but are not represented as ML accuracy. More reviewed training examples and independent evaluation are needed before claiming that target.
- Sentiment analysis is keyword-based heuristic analysis, not a trained sentiment model.
- No live banking operations are performed; all actions remain recommendations for a human agent.
