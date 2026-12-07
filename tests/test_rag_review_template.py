from pathlib import Path
import pandas as pd
from src.config import DATA_DIR

def test_rag_answer_review_template_has_required_fields():
    path = DATA_DIR.parent / 'evaluation' / 'rag_answer_review_template.csv'
    frame = pd.read_csv(path)
    assert {'query_id','query','expected_source_ids','all_factual_claims_supported','answers_question','contains_unsupported_claims'} <= set(frame.columns)
    assert len(frame) >= 4
