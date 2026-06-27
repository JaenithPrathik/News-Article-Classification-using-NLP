"""
Prediction pipeline.
"""

import joblib
import pandas as pd

from src.config import (
    CLASSIFIERS_DIR,
    BEST_MODEL_FILE,
    PREDICTIONS_DIR,
)
from src.preprocessing import clean_text
from src.feature_engineering import (
    load_vectorizer,
    transform_data,
)

def load_best_model():
    model = joblib.load(CLASSIFIERS_DIR / BEST_MODEL_FILE)

    return model

def predict_category(
    article: str,
):
    model = load_best_model()
    vectorizer = load_vectorizer()
    cleaned_article = clean_text(article)
    features = transform_data(
        vectorizer,
        [cleaned_article],
    )
    prediction = model.predict(features)

    return prediction[0]

def predict_batch(
    df: pd.DataFrame,
):
    model = load_best_model()
    vectorizer = load_vectorizer()

    df = df.copy()
    df["article"] = (df["headline"].fillna("")+ " "+ df["short_description"].fillna(""))
    df["article"] = df["article"].apply(clean_text)
    features = transform_data(
        vectorizer,
        df["article"],
    )
    df["prediction"] = model.predict(features)

    return df

def save_predictions(
    predictions_df,
):
    PREDICTIONS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    output_file = (PREDICTIONS_DIR /"predictions.csv")
    predictions_df.to_csv(
        output_file,
        index=False,
    )
    print(f"Predictions saved to {output_file}")

def main():
    print("=" * 60)
    print("News Article Classification")

    print("=" * 60)
    while True:
        article = input("\nEnter a news article:\n\n")
        prediction = predict_category(article)

        print(f"\nPredicted Category: {prediction}")
        choice = input("\nPredict another article? (y/n): ").lower()
        if choice != "y":
            break
    print("\nPrediction session ended.")

if __name__ == "__main__":
    main()












