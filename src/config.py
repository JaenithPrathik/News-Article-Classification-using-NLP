"""
Project Configuration
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

NEWS_DATASET = RAW_DATA_DIR / "news_data.csv"


MODELS_DIR = PROJECT_ROOT / "models"
CLASSIFIERS_DIR = MODELS_DIR / "classifiers"
VECTORIZERS_DIR = MODELS_DIR / "vectorizers"


OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
PREDICTIONS_DIR = OUTPUTS_DIR / "predictions"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_FEATURES = 5000
MODEL_NAMES = {
    "Naive Bayes": "naive_bayes.pkl",
    "Logistic Regression": "logistic_regression.pkl",
    "Linear SVM": "linear_svm.pkl",
    "Random Forest": "random_forest.pkl",
    "Decision Tree": "decision_tree.pkl",
}

TFIDF_VECTORIZER = "tfidf_vectorizer.pkl"
BEST_MODEL_FILE = "best_model.pkl"
METRICS_FILE = "model_metrics.csv"