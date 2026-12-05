"""
Reproduce the Telco churn train/test split and generate model evaluation
artifacts for the Streamlit Model Performance Dashboard.

Run from the project root:
    python src/evaluate_models.py
"""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = MODEL_DIR / "evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------
# 1. Load and prepare the dataset exactly as in 01_eda.py
# ------------------------------------------------------------
df = pd.read_csv(DATA_PATH)
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(0)
df = df.drop(columns=["customerID"])

X = df.drop(columns=["Churn"])
y = df["Churn"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

categorical_features = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

def make_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                categorical_features,
            ),
        ]
    )

# ------------------------------------------------------------
# 2. Load the already-trained Gradient Boosting pipeline.
#    The original notebook saved this model after fitting it
#    on the same random_state=42 split.
# ------------------------------------------------------------
gradient_boosting_model = joblib.load(
    MODEL_DIR / "gradient_boosting_churn_model.pkl"
)

# Train the other three models with the exact notebook settings.
models = {
    "Logistic Regression": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("classifier", LogisticRegression(
                max_iter=1000,
                random_state=42,
            )),
        ]
    ),
    "Decision Tree": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("classifier", DecisionTreeClassifier(
                random_state=42,
                max_depth=5,
            )),
        ]
    ),
    "Random Forest": Pipeline(
        steps=[
            ("preprocessor", make_preprocessor()),
            ("classifier", RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                random_state=42,
                n_jobs=-1,
            )),
        ]
    ),
    "Gradient Boosting": gradient_boosting_model,
}

for name, model in models.items():
    if name != "Gradient Boosting":
        print(f"Training {name}...")
        model.fit(X_train, y_train)
    else:
        print("Using the saved Gradient Boosting model...")

# ------------------------------------------------------------
# 3. Evaluate every model at the standard 0.50 threshold.
#    This makes the four-model comparison consistent.
# ------------------------------------------------------------
positive_label = "Yes"
y_test_binary = (y_test == positive_label).astype(int)

metric_rows = []
confusion_rows = []
curve_rows = []

for name, model in models.items():
    probabilities = model.predict_proba(X_test)[:, 1]
    classes = list(model.classes_)
    positive_index = classes.index(positive_label)
    probabilities = model.predict_proba(X_test)[:, positive_index]

    predictions = np.where(probabilities >= 0.50, "Yes", "No")

    metric_rows.append({
        "Model": name,
        "Threshold": 0.50,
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
        "ROC AUC": roc_auc_score(y_test_binary, probabilities),
        "Average Precision": average_precision_score(
            y_test_binary, probabilities
        ),
    })

    cm = confusion_matrix(y_test, predictions, labels=["No", "Yes"])
    for actual_index, actual_label in enumerate(["No", "Yes"]):
        for predicted_index, predicted_label in enumerate(["No", "Yes"]):
            confusion_rows.append({
                "Model": name,
                "Actual": actual_label,
                "Predicted": predicted_label,
                "Count": int(cm[actual_index, predicted_index]),
            })

    fpr, tpr, _ = roc_curve(y_test_binary, probabilities)
    for point_index, (fpr_value, tpr_value) in enumerate(zip(fpr, tpr)):
        curve_rows.append({
            "Model": name,
            "Curve": "ROC",
            "X": float(fpr_value),
            "Y": float(tpr_value),
            "Point": point_index,
        })

    precision_values, recall_values, _ = precision_recall_curve(
        y_test_binary, probabilities
    )
    for point_index, (precision_value, recall_value) in enumerate(
        zip(precision_values, recall_values)
    ):
        curve_rows.append({
            "Model": name,
            "Curve": "PR",
            "X": float(recall_value),
            "Y": float(precision_value),
            "Point": point_index,
        })

# Also record the deployed Gradient Boosting threshold (0.35)
# separately; do not mix it into the fair 0.50 model comparison.
gb_probabilities = gradient_boosting_model.predict_proba(X_test)[:, 1]
deployed_threshold = float(joblib.load(MODEL_DIR / "churn_threshold.pkl"))
gb_threshold_predictions = np.where(
    gb_probabilities >= deployed_threshold, "Yes", "No"
)

deployed_threshold_metrics = {
    "Model": "Gradient Boosting",
    "Threshold": deployed_threshold,
    "Accuracy": accuracy_score(y_test, gb_threshold_predictions),
    "Precision": precision_score(
        y_test, gb_threshold_predictions, pos_label="Yes", zero_division=0
    ),
    "Recall": recall_score(
        y_test, gb_threshold_predictions, pos_label="Yes", zero_division=0
    ),
    "F1 Score": f1_score(
        y_test, gb_threshold_predictions, pos_label="Yes", zero_division=0
    ),
    "ROC AUC": roc_auc_score(y_test_binary, gb_probabilities),
    "Average Precision": average_precision_score(
        y_test_binary, gb_probabilities
    ),
}

metrics_df = pd.DataFrame(metric_rows).sort_values(
    "ROC AUC", ascending=False
)
metrics_df.to_csv(OUTPUT_DIR / "model_metrics.csv", index=False)
pd.DataFrame(confusion_rows).to_csv(
    OUTPUT_DIR / "confusion_matrices.csv", index=False
)
pd.DataFrame(curve_rows).to_csv(
    OUTPUT_DIR / "model_curves.csv", index=False
)

with open(OUTPUT_DIR / "deployed_gb_threshold_metrics.json", "w") as file:
    json.dump(deployed_threshold_metrics, file, indent=4)

metadata = {
    "dataset": "Telco-Customer-Churn.csv",
    "total_rows": int(len(df)),
    "train_rows": int(len(X_train)),
    "test_rows": int(len(X_test)),
    "test_size": 0.20,
    "random_state": 42,
    "stratified": True,
    "comparison_threshold": 0.50,
    "positive_class": "Yes",
    "deployed_gradient_boosting_threshold": deployed_threshold,
    "note": (
        "The four-model comparison uses threshold 0.50 for every model. "
        "The deployed Gradient Boosting threshold is reported separately."
    ),
}
with open(OUTPUT_DIR / "evaluation_metadata.json", "w") as file:
    json.dump(metadata, file, indent=4)

print("\nEvaluation complete.")
print(metrics_df.to_string(index=False))
print("\nDeployed Gradient Boosting threshold metrics:")
print(json.dumps(deployed_threshold_metrics, indent=2))
print(f"\nSaved evaluation files to: {OUTPUT_DIR}")
