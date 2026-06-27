"""
Visualization functions.
"""

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    ConfusionMatrixDisplay,
)
from src.config import (
    FIGURES_DIR,
)

"""
model accuracy comparison.
"""

def plot_accuracy_comparison(
    metrics_df: pd.DataFrame,
):
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    plt.figure(figsize=(10, 6))
    plt.bar(metrics_df["Model"],metrics_df["Accuracy"],)
    plt.title("Model Accuracy Comparison")
    plt.xlabel("Models")
    plt.ylabel("Accuracy")
    plt.xticks(rotation=20)
    plt.grid(axis="y",linestyle="--",alpha=0.6,)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR /"accuracy_comparison.png")
    plt.close()

"""
confusion matrix.
"""

def plot_confusion_matrix(
    model_name,
    confusion_matrix,
):
    FIGURES_DIR.mkdir(parents=True,exist_ok=True,)
    disp = ConfusionMatrixDisplay(confusion_matrix=confusion_matrix,)
    disp.plot()
    plt.title(model_name)

    filename = (model_name.lower().replace(" ", "_")+ "_confusion_matrix.png")
    
    plt.savefig(FIGURES_DIR / filename)
    plt.close()

"""
Precision, Recall and F1 Score.
"""

def plot_precision_recall_f1(
    metrics_df: pd.DataFrame,
):
    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )
    plt.figure(figsize=(12, 6))

    x = range(len(metrics_df))
    width = 0.25

    plt.bar([i - width for i in x],metrics_df["Precision"],width,label="Precision",)
    plt.bar(x,metrics_df["Recall"],width,label="Recall",)
    plt.bar([i + width for i in x],metrics_df["F1 Score"],width,label="F1 Score",)
    plt.xticks(x,metrics_df["Model"],rotation=20,)
    plt.legend()
    plt.grid(axis="y",linestyle="--",alpha=0.6,)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR /"precision_recall_f1.png")
    plt.close()

"""
all evaluation plots.
"""

def plot_model_performance(
    metrics_df,
    results,
):
    plot_accuracy_comparison(metrics_df)
    plot_precision_recall_f1(metrics_df)
    for model_name in results:
        plot_confusion_matrix(model_name,results[model_name]["Confusion Matrix"],
        )

def main(
    metrics_df,
    results,
):
    print("\nGenerating visualizations...")
    plot_model_performance(
        metrics_df,
        results,
    )
    print("Visualizations generated successfully.")






















