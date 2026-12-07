from src.sentiment import analyze_sentiment
from src.risk_rules import assess_query_risk

def test_urgent_sentiment(): assert analyze_sentiment('My card was stolen urgently') == 'Urgent'
def test_fraud_high_risk(): assert assess_query_risk("I didn't make this transaction",'Fraud')[0] == 'High'
def test_general_low_risk(): assert assess_query_risk('What is the loan process?','Loan')[0] == 'Low'


def test_intent_rules_route_approved_loan_disbursement():
    from src.intent_model import predict_intent

    class FallbackModel:
        def predict(self, rows):
            return ["Account Access"]

    query = "My personal loan has been approved, but the amount has not been credited to my bank account."
    assert predict_intent(FallbackModel(), query) == "Loan"


def test_intent_rules_route_unauthorized_transaction():
    from src.intent_model import predict_intent

    class FallbackModel:
        def predict(self, rows):
            return ["General"]

    assert predict_intent(FallbackModel(), "I did not make this transaction") == "Fraud/Unauthorized"
