# Final release notes — Banking AI Capstone v1.2

## Scope
This release preserves the v1.1 five-category intent classifier and leakage-aware fraud classifier artifacts byte-for-byte. It upgrades RAG retrieval, General FAQs, response grounding and safety messaging.

## v1.2 changes
- Added eight General customer-support FAQs with safe instructions to use verified official channels; no phone numbers or live bank contacts are invented.
- Added intent/category metadata to RAG chunks for QA pairs, tickets, FAQs and policy documents.
- Added category-aware retrieval, lexical reranking, consistent ranked-score display and duplicate historical-ticket suppression.
- Added a General-category retrieval evaluation case and category-aware Recall@K/MRR evaluation.
- Improved deterministic fallback to cite and show up to three ranked references.
- Strengthened optional LLM prompt: supplied content is synthetic, policy claims require current official verification, and no live action/account lookup may be claimed.
- Added prominent synthetic-data disclaimers to policy files and the dashboard.
- Reworded QA001 to remove an unsupported blanket liability/timeline guarantee and avoid claiming card blocking has occurred.
- Added regression tests for General FAQ coverage, category filtering, score ordering and safety disclosures.

## Preserved model artifacts
The following existing model files were copied unchanged from v1.1:
- `intent_classifier.joblib` SHA-256: `eab8c1643f7f1d5b9a3feccefcc134f067f51a21f953816c8ec8b78fedf97beb`
- `fraud_classifier.joblib` SHA-256: `0a5ee32404559a772b51d6ff3022dd5b518b657779818691ad42b071f7e53904`

No model retraining is required to install v1.2. Run `python build_knowledge_base.py` to rebuild the index because RAG metadata and General FAQs changed.

## Safety and limitations
All supplied data and policy files are synthetic educational material, not official bank policy. Retrieval scores and Recall@K/MRR measure source matching, not answer correctness or legal/regulatory accuracy. Human review and official-source verification remain mandatory. No live banking integration exists.
