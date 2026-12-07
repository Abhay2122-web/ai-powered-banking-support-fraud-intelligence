def assess_query_risk(text, intent):
    t=str(text).lower()
    fraud_terms=['unauthorized','did not make',"didn't make",'stolen','fraud','scam','otp','unknown transaction','not mine']
    if intent.lower().startswith('fraud') or any(x in t for x in fraud_terms): return 'High', 'Immediately flag for fraud-team review; advise customer to use the bank’s official channel to secure the account.'
    if intent.lower() in {'kyc','account access'}: return 'Medium', 'Route to the relevant support team and verify identity through approved procedures.'
    return 'Low', 'Provide policy-based guidance; escalate if the customer reports suspicious activity.'
