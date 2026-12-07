# Architecture

```text
Customer query ---------------------- Transaction details
      |                                      |
TF-IDF intent model                 Random Forest classifier
      |                                      |
Sentiment + query risk rules          Fraud probability/band
      |                                      |
SentenceTransformer embeddings                |
      |                                      |
FAISS retrieves policy / QA / ticket chunks   |
      |                                      |
Optional LLM grounded response                |
      |                                      |
Streamlit UI: response + evidence + risk + human action
      |
SQLite interaction history
```
