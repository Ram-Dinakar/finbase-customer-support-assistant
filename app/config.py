import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parents[1]  # C:\Users\91824\finbase-customer-support-assistant\backend
ENV_PATH = BASE_DIR / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=True)

GEMINI_API_KEY = (os.getenv("GEMINI_API_KEY") or "").strip().strip('"').strip("'")
VECTOR_DB_PATH = str(BASE_DIR / os.getenv("VECTOR_DB_PATH", "vector_store"))
COLLECTION_NAME = "finbase_support_docs"

if not GEMINI_API_KEY:
    raise ValueError(f"GEMINI_API_KEY is missing in {ENV_PATH}")
