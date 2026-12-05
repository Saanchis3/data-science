
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_PATH = ROOT / "models" / "gradient_boosting_churn_model.pkl"
OUTPUT_PATH = ROOT / "models" / "evaluation" / "threshold_comparison.csv"

# Load and prepare the dataset
df = pd.read_csv(DATA_PATH)

df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)
df["TotalCharges"] = df["TotalCharges"].fillna(0)

df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = df["Churn"]

# Recreate the original test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# Load the existing trained model
model = joblib.load(MODEL_PATH)

# Find the probability column for Churn = Yes
classes = list(model.classes_)
positive_index = classes.index("Yes")

probabilities = model.predict_proba(X_test)[:, positive_index]

# Test thresholds from 0.20 to 0.70
thresholds = np.arange(0.20, 0.71, 0.05)

results = []

for threshold in thresholds:
    predictions = np.where(
        probabilities >= threshold, "Yes", "No"
    )

    tn, fp, fn, tp = confusion_matrix(
        y_test, predictions, labels=["No", "Yes"]
    ).ravel()

    results.append({
        "Threshold": round(float(threshold), 2),
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, pos_label="Yes", zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, pos_label="Yes", zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, pos_label="Yes", zero_division=0
        ),
        "False Positive Rate": fp / (fp + tn),
        "False Negative Rate": fn / (fn + tp),
        "True Positives": tp,
        "False Positives": fp,
        "True Negatives": tn,
        "False Negatives": fn,
    })

# Create results table
results_df = pd.DataFrame(results)

# Save results
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)

# Display results
print("\nTHRESHOLD COMPARISON")
print("=" * 100)

print(
    results_df.round(4).to_string(index=False)
)

best_row = results_df.loc[results_df["F1 Score"].idxmax()]

print("\nBEST THRESHOLD BASED ON F1 SCORE")
print("=" * 100)
print(best_row.round(4).to_string())

print(f"\nResults saved to: {OUTPUT_PATH}")
