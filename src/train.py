"""
Model training pipeline.
"""

import joblib
import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from src.config import (
    NEWS_DATASET,
    CLASSIFIERS_DIR,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_NAMES,
)
from src.preprocessing import (
    combine_text,
    clean_text,
)
from src.feature_engineering import (
    fit_transform_data,
    save_vectorizer,
)

def load_dataset() -> pd.DataFrame:
    try:
        df = pd.read_csv(NEWS_DATASET)
        print(f"Dataset loaded successfully: {df.shape}")

        return df

    except FileNotFoundError:
        raise FileNotFoundError(f"Dataset not found at {NEWS_DATASET}")

def preprocess_dataset(
    df: pd.DataFrame,
):
    df = df.copy()
    df = combine_text(df)
    df["article"] = df["article"].apply(clean_text)

    return df

def split_dataset(df):
    X = df["article"]
    y = df["category"]

    return train_test_split(X,y,test_size=TEST_SIZE,random_state=RANDOM_STATE,stratify=y,
    )

def create_models():

    return {
        
        "Naive Bayes":
            MultinomialNB(),
        "Logistic Regression":
            LogisticRegression(
                max_iter=1000,
                random_state=RANDOM_STATE,
            ),
        "Linear SVM":
            LinearSVC(
                random_state=RANDOM_STATE,
            ),
        "Random Forest":
            RandomForestClassifier(
                random_state=RANDOM_STATE,
            ),
        "Decision Tree":
            DecisionTreeClassifier(
                random_state=RANDOM_STATE,
            ),
    }

def train_models(
    X_train,
    y_train,
):
    vectorizer, X_train_features = (fit_transform_data(X_train)
    )
    save_vectorizer(vectorizer)
    models = create_models()
    trained_models = {}

    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(
            X_train_features,
            y_train,
        )
        trained_models[name] = model

    return (
        trained_models,
        vectorizer,
    )

def save_models(
    trained_models,
):
    CLASSIFIERS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    for name, model in trained_models.items():
        filename = MODEL_NAMES[name]
        joblib.dump(
            model,
            CLASSIFIERS_DIR / filename,
        )
        print(f"{name} saved successfully.")

"""
Execute complete training pipeline.
"""

def main():
    print("=" * 60)
    print("Starting News Article Classification Training")
    print("=" * 60)

    df = load_dataset()

    print("\nPreprocessing dataset...")
    df = preprocess_dataset(df)

    print("\nSplitting dataset...")

    (
        X_train,
        X_test,
        y_train,
        y_test,
    ) = split_dataset(df)

    print("\nTraining models...")

    trained_models, vectorizer = train_models(
        X_train,
        y_train,
    )
    print("\nSaving models...")
    save_models(trained_models)
    print("\nTraining completed successfully!")

    return (
        trained_models,
        vectorizer,
        X_test,
        y_test,
    )

if __name__ == "__main__":
    main()