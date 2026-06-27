"""
Model evaluation pipeline.
"""

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from src.config import (
    CLASSIFIERS_DIR,
    MODEL_NAMES,
    METRICS_DIR,
    BEST_MODEL_FILE,
    METRICS_FILE,
)
from src.feature_engineering import (
    load_vectorizer,
    transform_data,
)
from src.train import (
    load_dataset,
    preprocess_dataset,
    split_dataset,
)
from src.visualization import (
    plot_model_performance,
)
def load_models():
    loaded_models = {}
    for model_name, filename in MODEL_NAMES.items():
        model = joblib.load(CLASSIFIERS_DIR / filename)
        loaded_models[model_name] = model
        print(f"{model_name} loaded successfully.")

    return loaded_models

def transform_test_data(
    X_test,
):
    vectorizer = load_vectorizer()
    X_test_features = transform_data(
        vectorizer,
        X_test,
    )

    return X_test_features

def evaluate_model(
    model,
    X_test_features,
    y_test,
):
    predictions = model.predict(
        X_test_features
    )
    metrics = {
        "Accuracy": accuracy_score(
            y_test,
            predictions,
        ),
        "Precision": precision_score(
            y_test,
            predictions,
            average="weighted",
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            average="weighted",
        ),
        "F1 Score": f1_score(
            y_test,
            predictions,
            average="weighted",
        ),
        "Confusion Matrix": confusion_matrix(
            y_test,
            predictions,
        ),
        "Classification Report":
            classification_report(
                y_test,
                predictions,
                output_dict=True,
            ),
    }

    return metrics

def evaluate_all_models(
    loaded_models,
    X_test_features,
    y_test,
):
    results = {}
    for name, model in loaded_models.items():
        print(f"Evaluating {name}...")
        results[name] = evaluate_model(
            model,
            X_test_features,
            y_test,
        )

    return results

def save_best_model(
    loaded_models,
    results,
):
    best_model_name = max(
        results,
        key=lambda x:
        results[x]["Accuracy"],
    )
    best_model = loaded_models[best_model_name]
    joblib.dump(
        best_model,
        CLASSIFIERS_DIR / BEST_MODEL_FILE,
    )
    with open(
        CLASSIFIERS_DIR / "best_model.txt","w",
    ) as file:
        file.write(best_model_name)
    print(f"Best model: {best_model_name}")

    return best_model_name

def save_metrics(
    results,
):
    METRICS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    rows = []
    for name, metrics in results.items():
        rows.append({
            "Model": name,
            "Accuracy":
                metrics["Accuracy"],
            "Precision":
                metrics["Precision"],
            "Recall":
                metrics["Recall"],
            "F1 Score":
                metrics["F1 Score"],
        })

    df = pd.DataFrame(rows)
    df = df.sort_values(by="Accuracy",ascending=False,).reset_index(drop=True)
    df.insert(
        0,
        "Rank",
        range(
            1,
            len(df)+1,
        )
    )
    output_file = (METRICS_DIR /METRICS_FILE)
    df.to_csv(
        output_file,
        index=False,
    )
    print(f"Metrics saved to {output_file}")

    return df

def main():
    print("=" * 60)
    print("Starting Model Evaluation")
    print("=" * 60)
    print("\nLoading dataset...")
    
    df = load_dataset()   
    print("\nPreprocessing dataset...")
    
    df = preprocess_dataset(df)
    print("\nPreparing test dataset...")
    
    _, X_test, _, y_test = split_dataset(df)
    print("\nLoading models...")
    
    loaded_models = load_models()
    print("\nTransforming test data...")
    
    X_test_features = transform_test_data(X_test)
    print("\nEvaluating models...")
    
    results = evaluate_all_models(
        loaded_models,
        X_test_features,
        y_test,
    )

    print("\nSaving best model...")
    best_model_name = save_best_model(
        loaded_models,
        results,
    )

    print("\nSaving metrics...")
    metrics_df = save_metrics(results)

    print("\nGenerating visualizations...")

    plot_model_performance(
        metrics_df,
        results,
    )

    print(f"\nBest Model: {best_model_name}")
    print("\nEvaluation completed successfully!")

    return (
        results,
        metrics_df,
    )

if __name__ == "__main__":

    main()
