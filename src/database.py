"""SQLite persistence with a normalized intent lookup and query indexes."""
import sqlite3
from src.config import DB_PATH

INTENTS = ["Account Access", "Fraud/Unauthorized", "KYC", "Loan", "General"]

def get_connection():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    con.execute("""CREATE TABLE IF NOT EXISTS intent_categories (
        category_id INTEGER PRIMARY KEY AUTOINCREMENT,
        category_name TEXT NOT NULL UNIQUE
    )""")
    for name in INTENTS:
        con.execute("INSERT OR IGNORE INTO intent_categories(category_name) VALUES (?)", (name,))
    con.execute("""CREATE TABLE IF NOT EXISTS interactions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
        query TEXT NOT NULL,
        intent TEXT,
        sentiment TEXT,
        risk_level TEXT,
        response TEXT,
        category_id INTEGER,
        FOREIGN KEY(category_id) REFERENCES intent_categories(category_id)
    )""")
    # Safe migration for databases created by v1.0.
    columns = {row[1] for row in con.execute("PRAGMA table_info(interactions)")}
    if "category_id" not in columns:
        con.execute("ALTER TABLE interactions ADD COLUMN category_id INTEGER REFERENCES intent_categories(category_id)")
    con.execute("""UPDATE interactions SET category_id = (
        SELECT category_id FROM intent_categories WHERE category_name = interactions.intent
    ) WHERE category_id IS NULL""")
    con.execute("CREATE INDEX IF NOT EXISTS idx_interactions_created_at ON interactions(created_at)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_interactions_intent ON interactions(intent)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_interactions_risk ON interactions(risk_level)")
    con.commit()
    return con

def save_interaction(query, intent, sentiment, risk, response):
    with get_connection() as con:
        con.execute(
            "INSERT INTO interactions(query,intent,sentiment,risk_level,response,category_id) "
            "SELECT ?,?,?,?,?,category_id FROM intent_categories WHERE category_name = ?",
            (query, intent, sentiment, risk, response, intent),
        )

def recent_interactions(limit=100, intent=None, risk=None):
    sql = "SELECT created_at,query,intent,sentiment,risk_level,response FROM interactions WHERE 1=1"
    params = []
    if intent and intent != "All":
        sql += " AND intent = ?"; params.append(intent)
    if risk and risk != "All":
        sql += " AND risk_level = ?"; params.append(risk)
    sql += " ORDER BY id DESC LIMIT ?"; params.append(int(limit))
    with get_connection() as con:
        return con.execute(sql, params).fetchall()
