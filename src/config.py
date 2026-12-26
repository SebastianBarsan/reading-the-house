"""Paths and settings shared by every script. Data lives outside the repo."""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "C:/data/reading-the-house"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = Path(os.getenv("MODELS_DIR", DATA_DIR / "models"))

REPO_DIR = Path(__file__).resolve().parents[1]
REPORTS_DIR = REPO_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Party labels, as they appear in the data
CON, LIB, NDP, BLOC = "Conservative lineage", "Liberal", "NDP", "Bloc"


def db_url() -> str:
    return (
        f"postgresql+psycopg://{os.getenv('PGUSER', 'rth')}:"
        f"{os.getenv('PGPASSWORD', '')}@{os.getenv('PGHOST', 'localhost')}:"
        f"{os.getenv('PGPORT', '5432')}/{os.getenv('PGDATABASE', 'openparliament')}"
    )
