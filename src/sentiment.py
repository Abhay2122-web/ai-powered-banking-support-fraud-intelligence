"""Lightweight rule-based urgency and sentiment signal for the prototype."""
import re

URGENT = {"fraud", "stolen", "unauthorized", "urgent", "immediately", "blocked", "scam", "otp", "hacked", "not mine"}
NEGATIVE = {"angry", "frustrated", "terrible", "worst", "upset", "disappointed", "complaint", "unacceptable", "poor service"}


def analyze_sentiment(text):
    """Return Urgent, Negative or Neutral using transparent keyword rules.

    This is a heuristic indicator, not a trained sentiment classifier.
    """
    t = re.sub(r"\s+", " ", str(text).lower()).strip()
    urgent = any(term in t for term in URGENT)
    negative = any(term in t for term in NEGATIVE)
    if urgent:
        return "Urgent"
    if negative:
        return "Negative"
    return "Neutral"
