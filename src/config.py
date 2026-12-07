from pathlib import Path
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "raw"
MODEL_DIR = BASE_DIR / "models"
VECTOR_DIR = BASE_DIR / "vector_store"
DB_PATH = BASE_DIR / "banking_support.db"
MODEL_DIR.mkdir(exist_ok=True)
VECTOR_DIR.mkdir(exist_ok=True)
