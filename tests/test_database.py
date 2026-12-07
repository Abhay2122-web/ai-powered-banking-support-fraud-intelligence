from src.database import get_connection, save_interaction, recent_interactions

def test_database_has_lookup_and_indexes():
    with get_connection() as con:
        tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        indexes={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    assert {'intent_categories','interactions'} <= tables
    assert {'idx_interactions_created_at','idx_interactions_intent','idx_interactions_risk'} <= indexes

def test_interaction_save_and_filter():
    save_interaction('test query for database','General','Neutral','Low','reference answer')
    rows=recent_interactions(limit=5,intent='General',risk='Low')
    assert any(row[1]=='test query for database' for row in rows)
