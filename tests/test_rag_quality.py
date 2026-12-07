from src.rag_engine import _norm, _tokens

def test_normalization_collapses_duplicate_ticket_text():
    assert _norm("Customer issue: LOGIN!!!") == _norm("Customer issue: login")

def test_tokens_remove_common_words_and_keep_topic_terms():
    tokens = _tokens("What documents do I need for KYC verification?")
    assert "documents" in tokens
    assert "kyc" in tokens
    assert "verification" in tokens
    assert "what" not in tokens
