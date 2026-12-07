import pandas as pd
from src.config import DATA_DIR

def test_general_examples_are_present_and_nonempty():
    frame=pd.read_csv(DATA_DIR/'05_general_queries.csv')
    assert len(frame) >= 15
    assert set(frame.category)=={'General'}
    assert frame.query_text.notna().all()
