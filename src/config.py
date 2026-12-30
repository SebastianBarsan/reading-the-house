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


def db_url():
    """SQLAlchemy URL of the local database; the password may hold any characters."""
    from sqlalchemy import URL  # here, so that only src.extract needs SQLAlchemy

    return URL.create(
        "postgresql+psycopg",
        username=os.getenv("PGUSER", "rth"),
        password=os.getenv("PGPASSWORD", ""),
        host=os.getenv("PGHOST", "localhost"),
        port=int(os.getenv("PGPORT", "5432")),
        database=os.getenv("PGDATABASE", "openparliament"),
    )
