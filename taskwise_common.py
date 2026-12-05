"""Shared helpers for TaskWise: data loading, splitting and model construction."""
import warnings
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

DATA_PATH = Path("data/tasks.csv")
CATEGORIES = ["Academic", "Organization", "Personal"]
RANDOM_STATE = 42
TEST_SIZE = 0.20
ALPHA = 1.0  # Laplace smoothing


def load_dataset(path=DATA_PATH):
    """Load the CSV (columns: text, category) and remove blank/duplicate rows."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"{path} not found. Create it with two columns: text,category "
            "(see data/tasks_example.csv)."
        )
    df = pd.read_csv(path)
    if not {"text", "category"}.issubset(df.columns):
        raise ValueError("The CSV must have the columns 'text' and 'category'.")
    df = df[["text", "category"]].dropna()
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df = df[df["text"] != ""]

    key = df["text"].str.lower()
    conflicts = df.groupby(key)["category"].nunique()
    if (conflicts > 1).any():
        warnings.warn("Some identical task texts have different labels; "
                      "only the first label is kept. Please review them.")
    df = df[~key.duplicated()].reset_index(drop=True)

    unknown = set(df["category"]) - set(CATEGORIES)
    if unknown:
        raise ValueError(f"Unknown categories {sorted(unknown)}; expected {CATEGORIES}.")
    return df


def split_dataset(df):
    """Stratified 80/20 split with a fixed seed (the same split is reused everywhere)."""
    return train_test_split(
        df["text"], df["category"],
        test_size=TEST_SIZE, stratify=df["category"], random_state=RANDOM_STATE,
    )


def build_pipeline(alpha=ALPHA):
    """CountVectorizer (preprocessing) followed by MultinomialNB (the classifier)."""
    return Pipeline([
        ("vectorizer", CountVectorizer()),
        ("classifier", MultinomialNB(alpha=alpha)),
    ])
