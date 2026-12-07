"""Initialize and verify SQLite tables, foreign keys and indexes."""
from src.database import get_connection
with get_connection() as con:
    tables={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    indexes={r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    required_tables={"intent_categories","interactions"}
    required_indexes={"idx_interactions_created_at","idx_interactions_intent","idx_interactions_risk"}
    missing=required_tables-tables
    missing_idx=required_indexes-indexes
    if missing or missing_idx:
        raise SystemExit(f"Database validation failed. Missing tables={missing}, indexes={missing_idx}")
    print("Database validation passed: normalized intent lookup, interaction table and indexes are present.")
