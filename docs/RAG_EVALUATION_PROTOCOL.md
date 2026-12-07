# RAG evaluation protocol

1. Build the vector index: `python build_knowledge_base.py`.
2. Run curated source matching: `python evaluate_rag.py`.
3. Review `models/rag_evaluation.json`: Recall@4 is the fraction of curated QA queries for which the expected QA source ID appears in the top four; MRR@4 rewards higher ranking of that source.
4. These metrics evaluate retrieval source matching only. They do not prove that generated answers are correct or fully grounded.
5. Human answer review: for each test query, compare every factual sentence in the response against the retrieved policy/QA source. Mark supported, unsupported, or missing. Do not use synthetic tickets as proof of an individual customer's account status.
6. Repeat with Fraud, KYC, Loan, Account Access and General test queries. If an answer lacks authoritative support, the assistant must state that it cannot confirm and route to a human agent.

## Answer quality review
Open `data/evaluation/rag_answer_review_template.csv` and fill the three review columns with Yes/No for each test case:
- `all_factual_claims_supported`: every factual statement is supported by retrieved evidence.
- `answers_question`: the response addresses the customer's actual question.
- `contains_unsupported_claims`: the response contains a claim not supported by evidence.

Then run `python score_rag_reviews.py`. The script writes `models/rag_answer_review_metrics.json`. Do not report rates until all intended cases have been reviewed; this is a human evaluation, not an automated correctness guarantee.
