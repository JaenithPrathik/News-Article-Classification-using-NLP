"""
Feature engineering functions.
"""

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from src.config import (
    MAX_FEATURES,
    VECTORIZERS_DIR,
    TFIDF_VECTORIZER,
)

def create_tfidf_vectorizer() -> TfidfVectorizer:
    
    return TfidfVectorizer(max_features=MAX_FEATURES)

def fit_transform_data(text_data):
    vectorizer = create_tfidf_vectorizer()
    features = vectorizer.fit_transform(text_data)

    return vectorizer, features

def transform_data(
    vectorizer: TfidfVectorizer,
    text_data,
):

    return vectorizer.transform(text_data)

def save_vectorizer(
    vectorizer: TfidfVectorizer,
):
    VECTORIZERS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    joblib.dump(
        vectorizer,
        VECTORIZERS_DIR / TFIDF_VECTORIZER,
    )
    print("Vectorizer saved successfully.")

def load_vectorizer():
    vectorizer = joblib.load(VECTORIZERS_DIR / TFIDF_VECTORIZER)
    return vectorizer
























