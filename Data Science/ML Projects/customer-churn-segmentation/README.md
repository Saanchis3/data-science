# Customer Churn Intelligence

An end-to-end Machine Learning application for customer churn prediction, customer segmentation, model explainability, and personalized retention recommendations.

## Project Overview

Customer churn is a major challenge for subscription-based businesses. Identifying customers who are likely to leave allows businesses to take proactive retention measures.

This project uses the IBM Telco Customer Churn dataset to develop an interactive machine learning application that predicts customer churn risk, identifies customer segments, explains model predictions, and provides personalized retention recommendations.

## 📸 Application Screenshots

Explore the key components of the Customer Churn Intelligence application.

### 1. Business Analytics Overview

Displays customer-level business metrics, overall churn rate, customer distribution, and churn patterns by contract type.

![Business Analytics Overview](screenshots/overview.png)

### 2. Model Performance Dashboard

Compares Logistic Regression, Decision Tree, Random Forest, and Gradient Boosting using accuracy, precision, recall, F1-score, and ROC-AUC. Also includes confusion matrices and threshold analysis.

![Model Performance Dashboard](screenshots/model-performance.png)

### 3. Model Explainability with SHAP

Explains why a particular customer might churn by identifying the features that increase or decrease the model's prediction.

![SHAP Explainability](screenshots/shap-explanation.png)

### 4. Personalized Retention Recommendations

Generates customer-specific retention suggestions using the predicted churn risk, customer profile, segment membership, and SHAP evidence.

![Retention Recommendations](screenshots/retention-recommendations.png)

---

## 📊 Model Evaluation Results

The following results were measured on the held-out test set using a 0.50 classification threshold.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 80.48% | 66.89% | 52.41% | 58.77% | 84.41% |
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| Random Forest | 80.13% | 66.10% | 51.60% | 57.96% | 83.86% |
| Decision Tree | 79.84% | 63.47% | 56.68% | 59.89% | 82.97% |

### Threshold Optimization

The deployed Gradient Boosting model uses a classification threshold of **0.35**, selected to improve the precision-recall trade-off.

| Metric | At 0.35 threshold |
|---|---:|
| Accuracy | 77.64% |
| Precision | 56.26% |
| Recall | 70.86% |
| F1-Score | 62.72% |
| ROC-AUC | 84.41% |

This threshold increases churn detection recall compared with the default 0.50 threshold, helping identify more potentially at-risk customers.

## Key Features

- **Customer Churn Prediction:** Predicts the probability of a customer leaving using a trained Gradient Boosting classifier.
- **Customer Segmentation:** Uses K-Means clustering to group customers into three distinct segments.
- **Model Explainability:** Uses SHAP to identify the customer characteristics influencing individual predictions.
- **Retention Recommendations:** Generates personalized, rule-based recommendations based on customer characteristics, churn risk, and segment membership.
- **Business Analytics Dashboard:** Displays customer distribution, overall churn rate, average monthly charges, average tenure, and churn by contract type.
- **Model Performance Dashboard:** Compares multiple classification models using evaluation metrics, confusion matrices, ROC curves, and Precision-Recall curves.
- **Threshold Optimization:** Evaluates different classification thresholds to identify a suitable precision-recall balance.

## Machine Learning Models

Four classification models were evaluated:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Gradient Boosting

### Model Evaluation Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 80.48% | 66.89% | 52.41% | 58.77% | 84.41% |
| Logistic Regression | 80.55% | 65.72% | 55.88% | 60.40% | 84.21% |
| Random Forest | 80.13% | 66.10% | 51.60% | 57.96% | 83.86% |
| Decision Tree | 79.84% | 63.47% | 56.68% | 59.89% | 82.97% |

*The comparison above uses a classification threshold of 0.50.*

### Threshold Optimization

The deployed Gradient Boosting model uses a decision threshold of **0.35**, selected based on the best F1-score among the tested thresholds.

At this threshold:

- Accuracy: 77.64%
- Precision: 56.26%
- Recall: 70.86%
- F1 Score: 62.72%

The lower threshold increases recall, helping identify more potential churners while also increasing false positives.

## Dataset

**Dataset:** IBM Telco Customer Churn

The dataset contains 7,043 customer records and 21 columns, including customer demographics, account information, subscribed services, billing details, and churn status.

## Technology Stack

- **Programming Language:** Python
- **Data Analysis:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Model Explainability:** SHAP
- **Visualization:** Matplotlib
- **Interactive Application:** Streamlit
- **Model Persistence:** Joblib
- **Development Environment:** Jupyter Notebook, VS Code

## Project Structure

```text
customer-churn-segmentation/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│       └── Telco-Customer-Churn.csv
│
├── models/
│   ├── churn_threshold.pkl
│   ├── gradient_boosting_churn_model.pkl
│   ├── kmeans_customer_segmentation.pkl
│   ├── segmentation_preprocessor.pkl
│   ├── segment_summary.csv
│   └── evaluation/
│       ├── confusion_matrices.csv
│       ├── deployed_gb_threshold_metrics.json
│       ├── evaluation_metadata.json
│       ├── model_curves.csv
│       ├── model_metrics.csv
│       └── threshold_comparison.csv
│
├── notebooks/
│   ├── 01_eda.ipynb
│   └── 01_eda.py
│
├── src/
│   ├── evaluate_models.py
│   └── optimize_threshold.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd customer-churn-segmentation
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

**macOS / Linux**
```bash
source venv/bin/activate
```

**Windows**
```bash
venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app/app.py
```

The application will open in your browser.

## Model Evaluation

To reproduce the classification model evaluation:

```bash
python src/evaluate_models.py
```

To run threshold optimization:

```bash
python src/optimize_threshold.py
```

## Future Improvements

- Deploy the application for public access.
- Integrate real-time customer data.
- Explore advanced ensemble and neural network approaches.
- Develop a more automated retention recommendation system.
- Evaluate model performance on additional customer datasets.

## Disclaimer

This project is developed for educational and portfolio purposes using a publicly available customer churn dataset. Predictions and retention recommendations are experimental and should not be treated as guaranteed business outcomes.

## Author

**Saanchi Salve**

Computer Science Student | Data Science & Machine Learning

