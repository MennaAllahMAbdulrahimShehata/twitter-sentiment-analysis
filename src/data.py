"""Download and clean the labelled tweets (label 1 = racist or sexist)."""
import re
from pathlib import Path

import pandas as pd

URL = "https://raw.githubusercontent.com/dD2405/Twitter_Sentiment_Analysis/master/train.csv"
CACHE = Path(__file__).resolve().parents[1] / "data" / "tweets.csv"


def clean_text(text: str) -> str:
    """Lowercase, drop mentions and links, keep the words of hashtags."""
    text = text.lower()
    text = re.sub(r"@\w+|https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z' ]+", " ", text)
    return " ".join(text.split())


def load_raw() -> pd.DataFrame:
    if not CACHE.exists():
        CACHE.parent.mkdir(exist_ok=True)
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE)


def load_clean() -> pd.DataFrame:
    """Cleaned tweets without duplicates, so a tweet cannot be in both train and test."""
    df = load_raw()
    df["text"] = df["tweet"].map(clean_text)
    df = df[df["text"] != ""].drop_duplicates(subset="text")
    return df[["text", "label"]].reset_index(drop=True)
