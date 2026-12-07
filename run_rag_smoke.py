"""Manual local smoke test for five intents; requires built FAISS index."""
from src.rag_engine import BankingRAG

CASES=[
 ("I noticed an unauthorized transaction I did not make", "Fraud"),
 ("What documents do I need to complete KYC?", "KYC"),
 ("My personal loan application has no update", "Loan"),
 ("I cannot log in to net banking", "Account Access"),
 ("How can I contact customer support?", "General"),
]
rag=BankingRAG()
for query,intent in CASES:
    hits=rag.retrieve(query,k=4,intent=intent)
    print(f"\n[{intent}] {query}")
    for hit in hits:
        print(f"  {hit['source']} | {hit['category']} | {hit['rank_score']:.3f}")
    print(rag.answer(query,hits,intent=intent))
