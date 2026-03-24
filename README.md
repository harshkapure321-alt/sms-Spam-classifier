# 📧 Spam Detection

A machine learning pipeline for classifying SMS/email messages as **spam** or **ham** (not spam), using TF-IDF vectorization and Naive Bayes classification.

---

## 📋 Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Pipeline](#pipeline)
- [Installation](#installation)
- [Usage](#usage)
- [Results](#results)
- [Saved Artifacts](#saved-artifacts)

---

## Overview

This project builds a binary text classifier to detect spam messages. It covers the full ML workflow — data cleaning, EDA, feature engineering, class balancing with SMOTE, model comparison, hyperparameter tuning, and model export.

---

## Dataset

- **File:** `spam.csv` (encoded as `latin-1`)
- **Columns used:** `v1` (label) and `v2` (message text)
- **Labels:** `ham` → 0, `spam` → 1

---

## Project Structure

```
├── Spam_Detection.ipynb   # Main notebook
├── spam.csv               # Raw dataset
├── vectorizer.pkl         # Saved TF-IDF vectorizer
├── model.pkl              # Saved Naive Bayes model
└── README.md
```

---

## Pipeline

### 1. Data Loading & EDA
- Load CSV with `latin-1` encoding
- Inspect shape, types, nulls, and duplicate counts

### 2. Preprocessing
- Drop unused columns; rename to `target` and `text`
- Remove duplicate rows
- Clean text: lowercase, strip HTML tags, URLs, digits, and punctuation
- Engineer features: text length, word count, average word length

### 3. Outlier Removal
- IQR-based filtering on `text_length` to remove extreme-length messages

### 4. Visualization
- Histogram and boxplot of text length distribution
- Overlaid spam vs. ham length distribution (seaborn)

### 5. Encoding & Splitting
- Label-encode target (`ham=0`, `spam=1`)
- Stratified 80/20 train-test split

### 6. Vectorization
- TF-IDF with `max_features=5000`, unigrams + bigrams (`ngram_range=(1,2)`), English stop words removed

### 7. Class Balancing
- SMOTE applied to the training set to handle class imbalance

### 8. Model Comparison (5-Fold CV)
| Model | CV Accuracy |
|---|---|
| Naive Bayes | ✅ Best |
| Logistic Regression | — |
| Random Forest | — |

### 9. Hyperparameter Tuning
- `GridSearchCV` on `MultinomialNB` with `alpha ∈ {0.1, 0.5, 1.0}`

### 10. Evaluation
- Accuracy, confusion matrix, classification report on the held-out test set

### 11. Model Export
- Vectorizer and model saved via `pickle` for inference reuse

---

## Installation

```bash
pip install pandas scikit-learn imbalanced-learn matplotlib seaborn
```

---

## Usage

### Train the model
Open and run `Spam_Detection.ipynb` end-to-end.

### Predict on new messages

```python
import pickle

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

def predict(message):
    vec = tfidf.transform([message])
    label = model.predict(vec)[0]
    return "spam" if label == 1 else "ham"

print(predict("Congratulations! You've won a free prize. Click here now."))
# → spam
```

---

## Results

The best-performing model was **Multinomial Naive Bayes**, selected via cross-validation and tuned with GridSearchCV. Evaluation metrics (accuracy, precision, recall, F1) are printed at the end of the notebook.

---

## Saved Artifacts

| File | Description |
|---|---|
| `vectorizer.pkl` | Fitted TF-IDF vectorizer |
| `model.pkl` | Trained Multinomial Naive Bayes classifier |
