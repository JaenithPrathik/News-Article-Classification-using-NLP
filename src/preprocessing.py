"""
Text preprocessing functions.
"""

import re
import string
import pandas as pd
import nltk

from bs4 import BeautifulSoup
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords")
nltk.download("wordnet")

STOP_WORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

def combine_text(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["headline"] = df["headline"].fillna("")
    df["short_description"] = df[
        "short_description"
    ].fillna("")
    df["article"] = (
        df["headline"]
        + " "
        + df["short_description"]
    )
    return df

def remove_html(text: str) -> str:
    return BeautifulSoup(
        text,
        "html.parser"
    ).get_text()

def to_lowercase(text: str) -> str:
    return text.lower()

def remove_urls(text: str) -> str:
    return re.sub(
        r"http\S+|www\S+",
        "",
        text,
    )

def remove_numbers(text: str) -> str:
    return re.sub(
        r"\d+",
        "",
        text,
    )

def remove_punctuation(text: str) -> str:
    return text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation,
        )
    )

def remove_special_characters(
    text: str,
) -> str:
    return re.sub(
        r"[^a-zA-Z\s]",
        "",
        text,
    )

def remove_extra_spaces(
    text: str,
) -> str:
    return " ".join(text.split())

def remove_stopwords(
    text: str,
) -> str:
    words = text.split()
    words = [
        word
        for word in words
        if word not in STOP_WORDS
    ]
    return " ".join(words)

def lemmatize_text(
    text: str,
) -> str:
    words = text.split()
    words = [
        LEMMATIZER.lemmatize(word)
        for word in words
    ]
    return " ".join(words)

def clean_text(
    text: str,
) -> str:
    text = remove_html(text)
    text = to_lowercase(text)
    text = remove_urls(text)
    text = remove_numbers(text)
    text = remove_punctuation(text)
    text = remove_special_characters(text)
    text = remove_extra_spaces(text)
    text = remove_stopwords(text)
    text = lemmatize_text(text)

    return text










