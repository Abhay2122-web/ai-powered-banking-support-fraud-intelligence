import re
import pandas as pd

def clean_text(text):
    text = str(text).lower().strip()
    text = re.sub(r'[^a-z0-9₹.,!? ]+', ' ', text)
    return re.sub(r'\s+', ' ', text)

def load_datasets(data_dir):
    tickets = pd.read_csv(data_dir / '01_support_tickets.csv')
    transactions = pd.read_csv(data_dir / '02_transactions.csv')
    tickets['query_text'] = tickets['query_text'].fillna('').map(clean_text)
    tickets['category'] = tickets['category'].fillna('General')
    transactions['fraud_label'] = pd.to_numeric(transactions['fraud_label'], errors='coerce').fillna(0).astype(int)
    return tickets, transactions
