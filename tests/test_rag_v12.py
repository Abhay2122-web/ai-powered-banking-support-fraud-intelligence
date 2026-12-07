
import json
import sys
import types

import numpy as np

from src.rag_engine import BankingRAG, _intent_key
from src.config import DATA_DIR


def test_general_faqs_cover_customer_contact():
    rows = json.loads(
        (DATA_DIR / "08_general_support_faq.json").read_text(
            encoding="utf-8"
        )
    )

    assert any(
        item["id"] == "GEN001"
        and "official" in item["answer"].lower()
        for item in rows
    )


def test_intent_aliases_are_normalized():
    assert _intent_key("Fraud/Unauthorized") == "Fraud"
    assert _intent_key("General") == "General"


def test_retrieval_filters_and_sorts_category_results(monkeypatch):
    rag = BankingRAG()

    rag.chunks = [
        {
            "source": "QA013",
            "text": (
                "Question: KYC documents\n"
                "Answer: Submit identity documents"
            ),
            "category": "KYC",
            "kind": "qa",
        },
        {
            "source": "TKT-1",
            "text": "Customer issue: Loan application delayed",
            "category": "Loan",
            "kind": "ticket",
        },
        {
            "source": "GEN001",
            "text": (
                "Question: Contact support\n"
                "Answer: Use official website"
            ),
            "category": "General",
            "kind": "faq",
        },
    ]

    class FakeModel:
        def encode(self, *args, **kwargs):
            return np.array([[1.0, 0.0]], dtype="float32")

    class FakeIndex:
        def search(self, vectors, n):
            return (
                np.array([[0.8, 0.7, 0.6]], dtype="float32"),
                np.array([[0, 1, 2]], dtype="int64"),
            )

    rag.model = FakeModel()
    rag.index = FakeIndex()

    monkeypatch.setattr(rag, "_ensure_loaded", lambda: None)

    fake_faiss = types.SimpleNamespace(
        normalize_L2=lambda values: None
    )
    monkeypatch.setitem(sys.modules, "faiss", fake_faiss)

    hits = rag.retrieve(
        "What KYC documents do I need?",
        k=3,
        candidate_k=3,
        intent="KYC",
    )

    assert hits
    assert all(item["category"] == "KYC" for item in hits)
    assert hits[0]["rank_score"] >= hits[-1]["rank_score"]


def test_fallback_answer_discloses_synthetic_data():
    rag = BankingRAG()

    hits = [
        {
            "source": "GEN001",
            "text": (
                "Question: How contact support?\n"
                "Answer: Use official bank channels."
            ),
        }
    ]

    answer = rag.answer(
        "How contact support?",
        hits,
        intent="General",
    )

    assert "GEN001" in answer
    assert "synthetic" in answer.lower()
    assert "No account" in answer


def test_loan_disbursement_fallback_avoids_unsupported_timeline():
    rag = BankingRAG()

    hits = [
        {
            "source": "TKT-10056",
            "category": "Loan",
            "kind": "ticket",
            "text": (
                "Customer issue: My personal loan was approved "
                "but not received.\n"
                "Resolution: Loan disbursement scheduled. "
                "Delay due to NACH mandate registration. "
                "Amount to be credited within 48 hours."
            ),
        }
    ]

    answer = rag.answer(
        "My personal loan has been approved, "
        "but the amount has not been credited.",
        hits,
        intent="Loan",
    )

    answer_lower = answer.lower()

    assert "do not verify your current loan" in answer_lower
    assert "within 48 hours" not in answer_lower
    assert "nach mandate" not in answer_lower
    assert "[TKT-10056]" in answer
    assert "no matching policy evidence" in rag.response_mode.lower()


def test_local_ollama_response_path(monkeypatch):
    import src.rag_engine as rag_module

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "message": {
                        "content": (
                            "Please contact an authorized agent "
                            "[GEN001]."
                        )
                    }
                }
            ).encode("utf-8")

    monkeypatch.setenv("OLLAMA_MODEL", "llama3.2")

    # Patch the urlopen function imported by rag_engine.py.
    monkeypatch.setattr(
        rag_module,
        "urlopen",
        lambda *args, **kwargs: FakeResponse(),
    )

    rag = BankingRAG()

    answer = rag.answer(
        "How do I contact support?",
        [
            {
                "source": "GEN001",
                "category": "General",
                "kind": "faq",
                "text": (
                    "Question: Contact support\n"
                    "Answer: Use official channels."
                ),
            }
        ],
        intent="General",
    )

    assert "authorized agent" in answer
    assert "GEN001" in answer
    assert rag.response_mode == "local Ollama LLM (llama3.2)"
