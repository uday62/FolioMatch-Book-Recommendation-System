"""
data.py — Dataset loading, validation, cleaning, and reading history storage
for the FolioMatch Book Recommendation System.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
BOOKS_CSV_PATH = BASE_DIR / "books.csv"
HISTORY_JSON_PATH = BASE_DIR / "reading_history.json"

REQUIRED_COLUMNS = [
    "Book ID",
    "Book Title",
    "Author",
    "Genre",
    "Description",
    "Average Rating",
    "Language",
    "Publication Year",
    "Cover Image URL",
]


def load_books(csv_path: Path | str = BOOKS_CSV_PATH) -> pd.DataFrame:
    """
    Load the book catalog from CSV, handle missing values, drop duplicates,
    and validate required columns and numeric types.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Make sure books.csv is in the project folder."
        )

    df = pd.read_csv(path, encoding="utf-8")

    # Verify required columns exist
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"books.csv is missing required columns: {missing_cols}")

    # Handle missing text values cleanly
    text_defaults = {
        "Book Title": "Untitled Book",
        "Author": "Unknown Author",
        "Genre": "General Fiction",
        "Description": "No description available.",
        "Language": "English",
        "Cover Image URL": "",
    }
    for col, fallback in text_defaults.items():
        df[col] = df[col].fillna(fallback).astype(str).str.strip()

    # Handle numeric columns safely
    df["Book ID"] = pd.to_numeric(df["Book ID"], errors="coerce")
    df = df.dropna(subset=["Book ID"]).copy()
    df["Book ID"] = df["Book ID"].astype(int)

    df["Average Rating"] = (
        pd.to_numeric(df["Average Rating"], errors="coerce")
        .fillna(4.0)
        .clip(lower=1.0, upper=5.0)
        .round(2)
    )
    df["Publication Year"] = (
        pd.to_numeric(df["Publication Year"], errors="coerce")
        .fillna(2000)
        .astype(int)
    )

    # Remove duplicate books (by Book ID, then case-insensitive Title + Author)
    df = df.drop_duplicates(subset=["Book ID"], keep="first")
    df["_dedup_key"] = (
        df["Book Title"].str.lower().str.strip()
        + "||"
        + df["Author"].str.lower().str.strip()
    )
    df = df.drop_duplicates(subset=["_dedup_key"], keep="first")
    df = df.drop(columns=["_dedup_key"]).reset_index(drop=True)

    return df


def get_unique_genres(df: pd.DataFrame) -> List[str]:
    """Return a sorted list of all available genres."""
    return sorted(df["Genre"].dropna().unique().tolist())


def get_unique_languages(df: pd.DataFrame) -> List[str]:
    """Return a sorted list of all available languages."""
    return sorted(df["Language"].dropna().unique().tolist())


def get_unique_authors(df: pd.DataFrame) -> List[str]:
    """Return a sorted list of all available authors."""
    return sorted(df["Author"].dropna().unique().tolist())


def load_reading_history(json_path: Path | str = HISTORY_JSON_PATH) -> Dict[str, Dict[str, Any]]:
    """
    Load user reading history from a local JSON file.
    Format: { "<book_id>": { "status": "read" | "reading" | "want", "user_rating": float } }
    """
    path = Path(json_path)
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_reading_history(
    history: Dict[str, Dict[str, Any]],
    json_path: Path | str = HISTORY_JSON_PATH,
) -> None:
    """Persist user reading history cleanly to disk."""
    path = Path(json_path)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(history, handle, indent=2, ensure_ascii=False)
