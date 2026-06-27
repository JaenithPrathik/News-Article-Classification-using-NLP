# News Article Classification using Machine Learning

A production-ready **Natural Language Processing (NLP)** project that automatically classifies news articles into predefined categories using traditional Machine Learning algorithms. The project follows a modular architecture with separate pipelines for preprocessing, feature engineering, model training, evaluation, visualization, and prediction.

---

# Overview

This project demonstrates an end-to-end Natural Language Processing workflow for solving a **multi-class text classification** problem.

Given a news article consisting of a headline and short description, the system predicts its category such as:

- Business
- Sports
- Politics
- Entertainment
- Travel
- Wellness
- World News
- Food & Drink
- Parenting
- Style & Beauty
- and many more.

The project compares multiple Machine Learning algorithms and automatically selects the best-performing model.

---

# Features

- Modular Project Architecture
- News Text Preprocessing Pipeline
- Headline + Description Feature Engineering
- TF-IDF Vectorization
- Multiple Machine Learning Algorithms
- Automatic Model Comparison
- Automatic Best Model Selection
- Model Persistence using Joblib
- Performance Evaluation
- Confusion Matrix Generation
- Performance Visualization
- Interactive Prediction System
- Batch Prediction Support

---

# Project Structure

```text
News-Article-Classification/
│
├── assets/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── classifiers/
│   └── vectorizers/
│
├── outputs/
│   ├── figures/
│   ├── metrics/
│   └── predictions/
│
├── src/
│   ├── config.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualization.py
│   ├── predict.py
│   └── utils.py
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

# Dataset

The dataset contains news articles belonging to multiple categories.

Each record includes:

- Headline
- Short Description
- Category
- Link
- Keywords

During preprocessing, the **headline** and **short description** are combined into a single article before feature extraction.

---

# Workflow

```text
News Dataset
      │
      ▼
Text Preprocessing
      │
      ▼
Feature Engineering
(Headline + Description)
      │
      ▼
TF-IDF Vectorization
      │
      ▼
Model Training
      │
      ▼
Model Evaluation
      │
      ▼
Visualization
      │
      ▼
Prediction
```

---

# Text Preprocessing

The preprocessing pipeline includes:

- HTML Tag Removal
- URL Removal
- Lowercase Conversion
- Number Removal
- Punctuation Removal
- Special Character Removal
- Extra Whitespace Removal
- Stopword Removal
- Lemmatization

---

# Feature Engineering

The project converts textual information into numerical features using:

- TF-IDF Vectorization
- Combined Headline + Short Description
- Configurable Maximum Features

---

# Machine Learning Models

The following Machine Learning models are trained and compared:

- Logistic Regression
- Naive Bayes
- Linear Support Vector Machine (SVM)
- Random Forest
- Decision Tree

The best-performing model is automatically saved for future predictions.

---

# Model Performance

| Rank | Model | Accuracy | Precision | Recall | F1-Score |
|------|------------------------|:--------:|:---------:|:------:|:--------:|
| 1 | **Logistic Regression** | **79.42%** | **79.52%** | **79.42%** | **79.45%** |
| 2 | Linear SVM | 79.16% | 79.16% | 79.16% | 79.12% |
| 3 | Naive Bayes | 77.80% | 78.01% | 77.80% | 77.84% |
| 4 | Random Forest | 74.27% | 74.23% | 74.27% | 74.09% |
| 5 | Decision Tree | 65.02% | 64.89% | 65.02% | 64.89% |

---

# Best Model

**Logistic Regression**

- Accuracy: **79.42%**
- Precision: **79.52%**
- Recall: **79.42%**
- F1 Score: **79.45%**

The trained best model is automatically saved for future predictions.

---

# Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- Classification Report
- Confusion Matrix

Evaluation metrics are automatically exported to:

```text
outputs/
└── metrics/
    └── model_metrics.csv
```

---

# Visualizations

The project automatically generates:

## Accuracy Comparison

![Accuracy Comparison](assets/accuracy_comparison.png)

---

## Precision, Recall & F1 Score Comparison

![Precision Recall F1](assets/precision_recall_f1.png)

---

## Confusion Matrix

Example:

![Confusion Matrix](assets/logistic_regression_confusion_matrix.png)

Additional confusion matrices are generated for every trained model.

---

# Prediction Pipeline

The prediction module supports:

- Single News Article Prediction
- Batch Prediction
- Automatic Text Preprocessing
- TF-IDF Transformation
- Prediction using the Best Saved Model

Example:

Input:

```text
Apple announced its latest AI-powered iPhone with several new features and hardware improvements.
```

Prediction:

```text
Technology
```

---

Input:

```text
India defeated Australia by six wickets after Virat Kohli scored a brilliant century.
```

Prediction:

```text
Sports
```

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- BeautifulSoup4
- Matplotlib
- Joblib

---

# Installation

Clone the repository:

```bash
git clone https://github.com/JaenithPrathik/News-Article-Classification-using-NLP.git

cd news-article-classification
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

#  Run the Project

Train the models:

```bash
python -m src.train
```

Evaluate models:

```bash
python -m src.evaluate
```

Predict news category:

```bash
python -m src.predict
```

Run the complete project:

```bash
python main.py
```

---

# Generated Outputs

After execution, the project automatically creates:

```text
models/
├── classifiers/
└── vectorizers/

outputs/
├── figures/
├── metrics/
└── predictions/
```

---

# Learning Outcomes

This project demonstrates practical experience in:

- Natural Language Processing
- Multi-Class Text Classification
- Text Cleaning & Preprocessing
- Feature Engineering
- TF-IDF Vectorization
- Machine Learning
- Model Evaluation
- Data Visualization
- Model Persistence
- Modular Python Development

---

# Author

**Jaenith Prathik**

B.Tech – Artificial Intelligence & Data Science

---

# License

This project is intended for educational and learning purposes.
