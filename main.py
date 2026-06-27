from src.train import main as train_pipeline
from src.evaluate import main as evaluate_pipeline
from src.visualization import (
    plot_model_performance,
)
from src.predict import main as prediction_pipeline


def main():
    print("\n" + "=" * 70)
    print("NEWS ARTICLE CLASSIFICATION")
    print("=" * 70)

    print("\nSTEP 1: Training Models")
    train_pipeline()

    print("\nSTEP 2: Evaluating Models")
    results, metrics_df = evaluate_pipeline()

    print("\nSTEP 3: Generating Visualizations")
    plot_model_performance(
        metrics_df,
        results,
    )

    print("\nSTEP 4: Interactive Prediction")
    prediction_pipeline()

    print("\n" + "=" * 70)
    print("PROJECT COMPLETED SUCCESSFULLY")
    print("=" * 70)


if __name__ == "__main__":
    main()
    





























