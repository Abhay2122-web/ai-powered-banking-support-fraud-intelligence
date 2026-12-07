"""Build the duplicate-aware FAISS knowledge index."""
from src.rag_engine import BankingRAG

if __name__ == "__main__":
    rag = BankingRAG()
    count = rag.build()
    print(f"Built FAISS index with {count} unique knowledge chunks.")
    print("Index: vector_store/faiss.index")
    print("Metadata: vector_store/chunks.json")
