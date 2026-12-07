
"""Banking RAG engine with FAISS and local Ollama LLM.

All tickets, FAQs and policy files in this educational project are synthetic.
They are not authoritative banking policies and do not represent live accounts.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from urllib.request import Request, urlopen

from src.config import DATA_DIR, VECTOR_DIR


CHUNKS_PATH = VECTOR_DIR / "chunks.json"
INDEX_PATH = VECTOR_DIR / "faiss.index"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


STOP = {
    "the", "a", "an", "is", "are", "my", "i", "to", "for", "of",
    "and", "in", "on", "what", "how", "can", "do", "please", "me",
    "your", "this", "that", "with", "it", "be", "need", "help",
    "you", "we", "have", "has", "about", "from", "am", "was",
    "were", "will",
}


INTENT_ALIASES = {
    "fraud/unauthorized": "Fraud",
    "fraud": "Fraud",
    "unauthorized": "Fraud",
    "kyc": "KYC",
    "loan": "Loan",
    "account access": "Account Access",
    "general": "General",
}


POLICY_CATEGORIES = {
    "fraud_handling_policy.txt": "Fraud",
    "kyc_policy.txt": "KYC",
    "loan_processing_policy.txt": "Loan",
    "refund_dispute_policy.txt": "Fraud",
}


SAFETY_NOTE = (
    "Safety note: This educational prototype uses synthetic reference data, "
    "not live bank records or authoritative current bank policy. No account, "
    "card, payment, refund or loan action has been performed. Verify all "
    "procedures through your bank's official channels."
)


SAFE_NO_POLICY = {
    "KYC": (
        "The retrieved examples do not establish your current KYC status "
        "or confirm your bank's current KYC requirements. Please check the "
        "applicable requirements through your bank's official app, website, "
        "verified helpline or branch. An authorized bank representative "
        "must confirm the required documents and process. Never share your "
        "OTP, PIN, CVV or password."
    ),
    "Loan": (
        "The retrieved examples do not verify your current loan application "
        "or disbursement status. Please check the status through your bank's "
        "official app, website, verified helpline or branch. An authorized "
        "bank representative must confirm the applicable process and timeline."
    ),
    "Fraud": (
        "The retrieved examples cannot verify a live transaction or confirm "
        "that a card has been blocked. If you suspect an unauthorized "
        "transaction, contact your bank immediately through its official "
        "app, website or verified helpline and use its approved reporting "
        "process. Never share your OTP, PIN, CVV or password."
    ),
    "Account Access": (
        "The retrieved examples do not verify your account or establish the "
        "current account-recovery procedure. Use your bank's official app, "
        "website, verified helpline or branch for account recovery. Never "
        "share your OTP, PIN, CVV or password."
    ),
}


def _norm(text: str) -> str:
    """Normalize text for matching and duplicate detection."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9₹]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _tokens(text: str) -> set[str]:
    """Extract useful words from text."""
    return {
        token
        for token in _norm(text).split()
        if len(token) > 2 and token not in STOP
    }


def _intent_key(intent):
    """Convert intent labels to their retrieval categories."""
    if not intent:
        return None

    label = str(intent).strip()
    return INTENT_ALIASES.get(label.lower(), label)


class BankingRAG:
    """FAISS retrieval and evidence-grounded banking response engine."""

    def __init__(self):
        self.chunks = []
        self.model = None
        self.index = None
        self.response_mode = "evidence-based Python fallback"

    def _load_documents(self):
        """Load synthetic policies, FAQs, QA pairs and support tickets."""
        docs = []

        # Load policy text files.
        for path in sorted(DATA_DIR.glob("*_policy.txt")):
            docs.append({
                "source": path.name,
                "text": path.read_text(
                    encoding="utf-8",
                    errors="ignore",
                ),
                "category": POLICY_CATEGORIES.get(
                    path.name,
                    "General",
                ),
                "kind": "policy",
            })

        # Load question-and-answer examples.
        qa_path = DATA_DIR / "04_qa_pairs.json"

        if qa_path.exists():
            qa_data = json.loads(
                qa_path.read_text(encoding="utf-8")
            )

            for item in qa_data:
                text = (
                    f"Question: {item.get('question', '')}\n"
                    f"Answer: {item.get('answer', '')}\n"
                    f"Risk: {item.get('risk_level', '')}\n"
                    f"Suggested action: "
                    f"{item.get('suggested_action', '')}\n"
                    f"Policy reference: {item.get('policy_ref', '')}"
                )

                category = item.get("category", "General")

                if str(category).lower() == "fraud/unauthorized":
                    category = "Fraud"

                docs.append({
                    "source": str(item.get("id", "QA")),
                    "text": text,
                    "category": category,
                    "kind": "qa",
                })

        # Load general support FAQs.
        general_path = DATA_DIR / "08_general_support_faq.json"

        if general_path.exists():
            general_data = json.loads(
                general_path.read_text(encoding="utf-8")
            )

            for item in general_data:
                text = (
                    f"Question: {item.get('question', '')}\n"
                    f"Answer: {item.get('answer', '')}\n"
                    f"Suggested action: "
                    f"{item.get('suggested_action', '')}"
                )

                docs.append({
                    "source": str(item.get("id", "FAQ")),
                    "text": text,
                    "category": "General",
                    "kind": "faq",
                })

        # Load synthetic support tickets.
        tickets_path = DATA_DIR / "01_support_tickets.csv"

        if tickets_path.exists():
            import pandas as pd

            frame = pd.read_csv(tickets_path).fillna("")

            for _, row in frame.iterrows():
                text = (
                    f"Customer issue: "
                    f"{row.get('query_text', '')}\n"
                    f"Resolution: "
                    f"{row.get('resolution_text', '')}"
                )

                category = str(
                    row.get("category", "General")
                )

                if category.lower() in {
                    "fraud",
                    "fraud/unauthorized",
                    "unauthorized",
                }:
                    category = "Fraud"

                docs.append({
                    "source": str(row.get("ticket_id", "ticket")),
                    "text": text,
                    "category": category,
                    "kind": "ticket",
                })

        return docs

    def build(self):
        """Create embeddings and build the FAISS vector index."""
        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "RAG dependencies missing. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.chunks = []
        seen = set()
        documents = self._load_documents()

        for doc in documents:
            if doc["kind"] == "policy":
                parts = [
                    part.strip()
                    for part in re.split(
                        r"\n\s*\n",
                        doc["text"],
                    )
                    if part.strip()
                ]
            else:
                parts = [doc["text"].strip()]

            for part_no, part in enumerate(parts, 1):
                key = hashlib.sha256(
                    (
                        _norm(part)
                        + "|"
                        + str(doc["category"])
                    ).encode()
                ).hexdigest()

                if not part or key in seen:
                    continue

                seen.add(key)

                self.chunks.append({
                    "source": doc["source"],
                    "text": part,
                    "category": doc["category"],
                    "kind": doc["kind"],
                    "content_hash": key,
                    "part": part_no,
                })

        if not self.chunks:
            raise RuntimeError(
                "No knowledge documents found in data/raw."
            )

        self.model = SentenceTransformer(MODEL_NAME)

        vectors = self.model.encode(
            [chunk["text"] for chunk in self.chunks],
            convert_to_numpy=True,
            show_progress_bar=True,
        ).astype("float32")

        faiss.normalize_L2(vectors)

        self.index = faiss.IndexFlatIP(
            vectors.shape[1]
        )

        self.index.add(vectors)

        VECTOR_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

        faiss.write_index(
            self.index,
            str(INDEX_PATH),
        )

        CHUNKS_PATH.write_text(
            json.dumps(
                self.chunks,
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return len(self.chunks)

    def _ensure_loaded(self):
        """Load the saved vector index and embedding model."""
        if self.index is not None and self.model is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer
            import faiss
        except ImportError as exc:
            raise RuntimeError(
                "RAG dependencies missing. "
                "Run: pip install -r requirements.txt"
            ) from exc

        if not INDEX_PATH.exists() or not CHUNKS_PATH.exists():
            self.build()
            return

        self.model = SentenceTransformer(MODEL_NAME)

        self.index = faiss.read_index(
            str(INDEX_PATH)
        )

        self.chunks = json.loads(
            CHUNKS_PATH.read_text(encoding="utf-8")
        )

        invalid_metadata = any(
            "category" not in chunk or "kind" not in chunk
            for chunk in self.chunks
        )

        if (
            self.index.ntotal != len(self.chunks)
            or invalid_metadata
        ):
            self.build()

    def retrieve(
        self,
        query,
        k=4,
        candidate_k=40,
        intent=None,
    ):
        """Retrieve relevant documents using FAISS and intent matching."""
        self._ensure_loaded()

        import faiss

        vector = self.model.encode(
            [query],
            convert_to_numpy=True,
        ).astype("float32")

        faiss.normalize_L2(vector)

        n = min(
            max(k, candidate_k),
            len(self.chunks),
        )

        scores, ids = self.index.search(
            vector,
            n,
        )

        wanted = _intent_key(intent)
        query_tokens = _tokens(query)
        ranked = []

        for score, idx in zip(scores[0], ids[0]):
            if idx < 0:
                continue

            chunk = self.chunks[int(idx)]
            category = chunk.get("category", "General")

            category_match = (
                wanted is None or category == wanted
            )

            overlap = (
                len(query_tokens & _tokens(chunk["text"]))
                / max(1, len(query_tokens))
            )

            rank_score = (
                0.76 * float(score)
                + 0.19 * overlap
                + (
                    0.05
                    if category_match and wanted
                    else 0.0
                )
            )

            ranked.append({
                **chunk,
                "score": float(score),
                "lexical_overlap": float(overlap),
                "rank_score": float(rank_score),
                "category_match": bool(category_match),
            })

        if wanted and any(
            item["category_match"] for item in ranked
        ):
            ranked = [
                item
                for item in ranked
                if item["category_match"]
            ]

        ranked.sort(
            key=lambda item: (
                item["rank_score"],
                item["score"],
            ),
            reverse=True,
        )

        selected = []
        seen_content = set()
        seen_ticket_groups = set()

        for item in ranked:
            content_key = _norm(item["text"])

            if content_key in seen_content:
                continue

            if item.get("kind") == "ticket":
                issue = re.sub(
                    r"\bTKT[- ]?\d+\b",
                    "",
                    content_key,
                )

                if issue in seen_ticket_groups:
                    continue

                seen_ticket_groups.add(issue)

            selected.append(item)
            seen_content.add(content_key)

            if len(selected) >= k:
                break

        return selected

    @staticmethod
    def _extract_reference(text):
        """Format QA and FAQ references."""
        lines = [
            line.strip()
            for line in text.splitlines()
            if line.strip()
        ]

        question = next(
            (
                line
                for line in lines
                if line.startswith("Question:")
            ),
            None,
        )

        answer = next(
            (
                line
                for line in lines
                if line.startswith("Answer:")
            ),
            None,
        )

        action = next(
            (
                line
                for line in lines
                if line.startswith("Suggested action:")
            ),
            None,
        )

        if question and answer:
            result = f"{question}\n{answer}"

            if action:
                result += f"\n{action}"

            return result

        return text.strip()

    @staticmethod
    def _build_context(retrieved):
        """Label provenance and limitations of each retrieved item."""
        context_blocks = []

        for item in retrieved:
            source = item.get("source", "Unknown")
            category = item.get("category", "General")
            kind = item.get("kind", "unknown")
            text = item.get("text", "")

            if kind == "ticket":
                evidence_type = (
                    "SYNTHETIC HISTORICAL CASE; not a current "
                    "customer record and not proof of an "
                    "official procedure."
                )
            elif kind == "policy":
                evidence_type = (
                    "SYNTHETIC POLICY EXCERPT; educational "
                    "example, not authoritative current "
                    "bank policy."
                )
            else:
                evidence_type = (
                    "SYNTHETIC EDUCATIONAL FAQ/QA EXAMPLE; "
                    "not official policy."
                )

            context_blocks.append(
                f"[SOURCE: {source}]\n"
                f"[CATEGORY: {category}]\n"
                f"[TYPE: {evidence_type}]\n"
                f"[CONTENT:]\n{text}"
            )

        return "\n\n".join(context_blocks)

    def _generate_with_ollama(
        self,
        query,
        context,
        intent=None,
    ):
        """Generate a cautious answer using the local Ollama model."""
        ollama_model = os.getenv(
            "OLLAMA_MODEL",
            "",
        ).strip()

        if not ollama_model:
            return None

        base_url = os.getenv(
            "OLLAMA_BASE_URL",
            "http://localhost:11434",
        ).rstrip("/")

        system_prompt = (
            "You are a cautious banking-support assistant for an "
            "educational prototype. Use only the supplied retrieved "
            "evidence. Do not use outside knowledge. Do not invent "
            "procedures, documents, authorities, contact details, "
            "processing times, deadlines, charges or regulatory "
            "requirements. Every retrieved item is synthetic. "
            "A ticket is only a fictional historical example, not "
            "a live customer record. QA and FAQ entries are synthetic "
            "examples. A file labelled policy is also synthetic and "
            "is not current official bank policy. Do not turn a "
            "synthetic example into an instruction to this customer. "
            "Do not state that the customer's KYC is pending at UIDAI, "
            "that Aadhaar linkage or Form 60/61 is required, that a "
            "field officer will visit, or that processing takes "
            "48 hours unless the user explicitly asks what a synthetic "
            "record says; even then label it an unverified example. "
            "If evidence does not establish current status or a "
            "verified procedure, say it cannot be confirmed from "
            "this prototype and direct the customer to the bank's "
            "official app, website, verified helpline or branch. "
            "Do not introduce US-specific agencies or unrelated "
            "foreign procedures. Do not invent Indian requirements. "
            "Never claim an account was checked, a card was blocked, "
            "a refund was issued, a payment was reversed or a loan "
            "was updated. Never request an OTP, PIN, CVV, password "
            "or remote access. Cite sources only when referring to "
            "their synthetic contents, using [SOURCE_ID]. "
            "Keep the response concise."
        )

        user_prompt = (
            f"Predicted intent: {intent or 'Unspecified'}\n\n"
            f"Customer question:\n{query}\n\n"
            f"Retrieved synthetic evidence:\n{context}\n\n"
            "Respond safely. Do not infer a current customer status."
        )

        payload = json.dumps({
            "model": ollama_model,
            "stream": False,
            "options": {
                "temperature": 0,
            },
            "messages": [
                {
                    "role": "system",
                    "content": system_prompt,
                },
                {
                    "role": "user",
                    "content": user_prompt,
                },
            ],
        }).encode("utf-8")

        request = Request(
            base_url + "/api/chat",
            data=payload,
            headers={
                "Content-Type": "application/json",
            },
            method="POST",
        )

        with urlopen(request, timeout=90) as response:
            data = json.loads(
                response.read().decode("utf-8")
            )

        generated = (
            data.get("message", {})
            .get("content", "")
            .strip()
        )

        return generated or None

    @staticmethod
    def _has_relevant_policy(retrieved, intent):
        """Check for a category-matched policy excerpt."""
        wanted = _intent_key(intent)

        return any(
            item.get("kind") == "policy"
            and (
                wanted is None
                or item.get("category") == wanted
            )
            for item in retrieved
        )

    @staticmethod
    def _safe_response_for_intent(intent, retrieved):
        """Return a deterministic safe response for sensitive intents."""
        wanted = _intent_key(intent)

        answer = SAFE_NO_POLICY.get(
            wanted,
            "The retrieved synthetic examples do not establish "
            "a verified answer. Please confirm the current "
            "procedure through your bank's official channels "
            "or an authorized agent.",
        )

        source_ids = []

        for item in retrieved[:3]:
            source = item.get("source")

            if source and source not in source_ids:
                source_ids.append(source)

        if source_ids:
            answer += (
                "\n\nRetrieved synthetic examples "
                "(not official policy): "
                + ", ".join(
                    f"[{source}]"
                    for source in source_ids
                )
            )

        return answer + "\n\n" + SAFETY_NOTE

    @staticmethod
    def _validate_generated_response(generated, retrieved):
        """Reject known unsupported entities and ungrounded time promises.

        This lightweight rule-based check is not a complete factuality
        verifier. It is an additional safety layer, not a guarantee.
        """
        text = generated.lower()

        evidence = " ".join(
            str(item.get("text", ""))
            for item in retrieved
        ).lower()

        risky_phrases = (
            "uidai",
            "form 60",
            "form 61",
            "field officer",
            "within 48 hours",
            "after 48 hours",
            "48-hour",
            "within 24 hours",
            "after 24 hours",
        )

        for phrase in risky_phrases:
            if phrase in text and phrase not in evidence:
                return False

        time_claims = re.findall(
            r"\b(?:within|after|in)\s+\d+\s*"
            r"(?:hours?|days?|weeks?)\b",
            text,
        )

        for claim in time_claims:
            if claim not in evidence:
                return False

        return True

    def _fallback_answer(
        self,
        query,
        retrieved,
        intent=None,
    ):
        """Generate a cautious response without an available LLM."""
        wanted = _intent_key(intent)

        # Fraud: never display historical ticket resolutions as advice.
        if wanted == "Fraud":
            safe_evidence = [
                item
                for item in retrieved
                if item.get("kind") == "qa"
            ]

            return self._safe_response_for_intent(
                "Fraud",
                safe_evidence[:1],
            )

        # Sensitive categories without matching policy evidence.
        if (
            wanted in SAFE_NO_POLICY
            and not self._has_relevant_policy(
                retrieved,
                wanted,
            )
        ):
            return self._safe_response_for_intent(
                wanted,
                retrieved,
            )

        blocks = []

        for item in retrieved[:3]:
            source = item.get("source", "Unknown")
            kind = item.get("kind", "unknown")

            text = self._extract_reference(
                item.get("text", "")
            )

            if kind == "ticket":
                label = "Synthetic historical ticket example"
            elif kind == "policy":
                label = "Synthetic policy excerpt"
            else:
                label = "Synthetic educational FAQ/QA example"

            blocks.append(
                f"{label} [{source}]:\n{text}"
            )

        if not blocks:
            return (
                "The retrieved examples do not answer this "
                "question reliably. Please ask an authorized "
                "support agent to verify the current procedure."
                "\n\n" + SAFETY_NOTE
            )

        return (
            "The following are examples from the project's "
            "synthetic knowledge base. They do not confirm "
            "your current account status or establish official "
            "bank policy:\n\n"
            + "\n\n".join(blocks)
            + "\n\n"
            + SAFETY_NOTE
        )

    def answer(self, query, retrieved, intent=None):
        """Generate a safe, evidence-grounded response.

        Sensitive banking intents always use deterministic safe responses.
        The knowledge base in this educational project is synthetic,
        including files labelled as policies. It must not be treated
        as verified banking guidance by the language model.
        """
        self.response_mode = "evidence-based Python fallback"

        if not retrieved:
            return (
                "I could not find relevant supporting information "
                "in the available knowledge base. Please route this "
                "query to an authorized support agent.\n\n"
                + SAFETY_NOTE
            )

        wanted = _intent_key(intent)

        # IMPORTANT SAFETY FIX:
        # Never use Ollama to generate customer-facing instructions
        # for KYC, Fraud, Loan or Account Access.
        # All project policy documents and examples are synthetic.
        if wanted in SAFE_NO_POLICY:
            self.response_mode = (
                "safe deterministic response "
                "(no matching policy evidence)"
            )

            return self._safe_response_for_intent(
                wanted,
                retrieved,
            )

        # General queries may use Ollama.
        context = self._build_context(retrieved)

        try:
            generated = self._generate_with_ollama(
                query=query,
                context=context,
                intent=wanted,
            )

            if generated and self._validate_generated_response(
                generated,
                retrieved,
            ):
                model_name = os.getenv(
                    "OLLAMA_MODEL",
                    "unknown",
                ).strip()

                self.response_mode = (
                    f"local Ollama LLM ({model_name})"
                )

                return generated + "\n\n" + SAFETY_NOTE

            if generated:
                print(
                    "Ollama response rejected by evidence "
                    "safety guard; using deterministic fallback."
                )

        except Exception as exc:
            print(
                "Ollama response generation failed:",
                str(exc),
            )

        self.response_mode = "evidence-based Python fallback"

        return self._fallback_answer(
            query=query,
            retrieved=retrieved,
            intent=wanted,
        )
