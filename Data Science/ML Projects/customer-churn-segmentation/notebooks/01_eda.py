#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

pd.set_option("display.max_columns", None)
pd.set_option("display.max_rows", 100)

print("Libraries imported successfully!")


# 

# In[2]:


df = pd.read_csv("../data/raw/Telco-Customer-Churn.csv")

print("Dataset loaded successfully!")


# In[3]:


df.head()


# In[4]:


print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nMissing values:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())


# In[5]:


print("Dataset shape:", df.shape)

print("\nChurn values:")
print(df["Churn"].value_counts())

print("\nChurn percentages:")
print(df["Churn"].value_counts(normalize=True).mul(100).round(2))

print("\nMissing values:")
print(df.isnull().sum())

print("\nData types:")
print(df.dtypes)


# In[6]:


plt.figure(figsize=(7, 5))

sns.countplot(data=df, x="Churn")

plt.title("Customer Churn Distribution")
plt.xlabel("Churn")
plt.ylabel("Number of Customers")

plt.show()


# In[ ]:


churn_percent = df["Churn"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 5))

sns.barplot(
    x=churn_percent.index,
    y=churn_percent.values
)

plt.title("Customer Churn Rate")
plt.xlabel("Churn")
plt.ylabel("Percentage of Customers")

for i, value in enumerate(churn_percent.values):
    plt.text(i, value + 1, f"{value:.1f}%", ha="center")

plt.ylim(0, 85)
plt.show()


# In[8]:


contract_churn = pd.crosstab(
    df["Contract"],
    df["Churn"],
    normalize="index"
) * 100

contract_churn


# In[9]:


contract_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Rate by Contract Type")
plt.xlabel("Contract Type")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(rotation=0)
plt.show()


# In[10]:


plt.figure(figsize=(8, 5))

sns.boxplot(
    data=df,
    x="Churn",
    y="tenure"
)

plt.title("Customer Tenure vs Churn")
plt.xlabel("Churn")
plt.ylabel("Tenure (Months)")

plt.show()


# In[11]:


sns.boxplot(
    data=df,
    x="Churn",
    y="MonthlyCharges"
)

plt.title("Monthly Charges vs Churn")
plt.xlabel("Churn")
plt.ylabel("Monthly Charges ($)")

plt.show()


# In[12]:


internet_churn = pd.crosstab(
    df["InternetService"],
    df["Churn"],
    normalize="index"
) * 100

print(internet_churn)


# In[13]:


internet_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Rate by Internet Service")
plt.xlabel("Internet Service")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(rotation=0)
plt.show()


# In[14]:


payment_churn = pd.crosstab(
    df["PaymentMethod"],
    df["Churn"],
    normalize="index"
) * 100

print(payment_churn)


# In[15]:


payment_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(10, 5)
)

plt.title("Churn Rate by Payment Method")
plt.xlabel("Payment Method")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(rotation=45, ha="right")
plt.show()


# In[16]:


support_churn = pd.crosstab(
    df["TechSupport"],
    df["Churn"],
    normalize="index"
) * 100

print(support_churn)


# In[17]:


support_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Rate by Technical Support")
plt.xlabel("Technical Support")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(rotation=0)
plt.show()


# In[18]:


security_churn = pd.crosstab(
    df["OnlineSecurity"],
    df["Churn"],
    normalize="index"
) * 100

print(security_churn)


# In[20]:


security_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Rate by Online Security")
plt.xlabel("Online Security")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(rotation=0)
plt.show()


# In[21]:


senior_churn = pd.crosstab(
    df["SeniorCitizen"],
    df["Churn"],
    normalize="index"
) * 100

print(senior_churn)


# In[22]:


senior_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(7, 5)
)

plt.title("Churn Rate by Senior Citizen Status")
plt.xlabel("Senior Citizen")
plt.ylabel("Percentage of Customers")
plt.legend(title="Churn")

plt.xticks(
    ticks=[0, 1],
    labels=["Non-Senior", "Senior"]
)

plt.show()


# In[23]:


print("TotalCharges data type:", df["TotalCharges"].dtype)

print("\nBlank TotalCharges values:")
print((df["TotalCharges"].str.strip() == "").sum())

print("\nExample TotalCharges values:")
print(df["TotalCharges"].head(10))


# In[24]:


print("TotalCharges data type:", df["TotalCharges"].dtype)

print("\nBlank TotalCharges values:")
print((df["TotalCharges"].str.strip() == "").sum())

print("\nExample TotalCharges values:")
print(df["TotalCharges"].head(10))


# In[25]:


print("TotalCharges data type:", df["TotalCharges"].dtype)

print("\nBlank TotalCharges values:")
print((df["TotalCharges"].str.strip() == "").sum())

print("\nExample TotalCharges values:")
print(df["TotalCharges"].head(10))


# In[27]:


df_clean = df.copy()

print("Cleaned copy created!")


# In[28]:


df_clean["TotalCharges"] = pd.to_numeric(
    df_clean["TotalCharges"],
    errors="coerce"
)

print("TotalCharges converted successfully!")


# In[29]:


print("Missing TotalCharges:",
      df_clean["TotalCharges"].isna().sum())


# In[30]:


df_clean[df_clean["TotalCharges"].isna()][
    ["customerID", "tenure", "MonthlyCharges", "TotalCharges", "Churn"]
]


# In[31]:


df_clean["TotalCharges"] = df_clean["TotalCharges"].fillna(0)


# In[32]:


print("Missing TotalCharges after cleaning:",
      df_clean["TotalCharges"].isna().sum())


# In[33]:


df_clean = df_clean.drop(columns=["customerID"])


# In[34]:


X = df_clean.drop(columns=["Churn"])
y = df_clean["Churn"]


# In[35]:


print("X shape:", X.shape)
print("y shape:", y.shape)


# In[36]:


print("Numerical columns:")
print(X.select_dtypes(include=["int64", "float64"]).columns.tolist())

print("\nCategorical columns:")
print(X.select_dtypes(include=["object"]).columns.tolist())


# In[37]:


from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)


# In[38]:


print("Training churn rate:")
print(y_train.value_counts(normalize=True))

print("\nTesting churn rate:")
print(y_test.value_counts(normalize=True))


# In[39]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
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
    "PaymentMethod"
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "num",
            StandardScaler(),
            numeric_features
        ),
        (
            "cat",
            OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ),
            categorical_features
        )
    ]
)

print("Preprocessor created successfully!")


# In[40]:


from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

logistic_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=1000,
            random_state=42
        ))
    ]
)

print("Logistic Regression pipeline created!")


# In[41]:


logistic_model.fit(X_train, y_train)

print("Model trained successfully!")


# In[42]:


y_pred = logistic_model.predict(X_test)

print(y_pred[:20])


# In[43]:


from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")


# In[44]:


from sklearn.metrics import classification_report

print(classification_report(y_test, y_pred))


# In[45]:


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=["No", "Yes"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Churn", "Churn"]
)

disp.plot()

plt.title("Logistic Regression — Confusion Matrix")
plt.show()


# In[46]:


from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline

decision_tree_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            random_state=42,
            max_depth=5
        ))
    ]
)

print("Decision Tree pipeline created!")


# In[47]:


decision_tree_model.fit(X_train, y_train)

print("Decision Tree trained successfully!")


# In[49]:


y_pred_dt = decision_tree_model.predict(X_test)

print(y_pred_dt[:20])


# In[50]:


from sklearn.metrics import accuracy_score, classification_report

accuracy_dt = accuracy_score(y_test, y_pred_dt)

print(f"Decision Tree Accuracy: {accuracy_dt:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_dt))


# In[51]:


from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm_dt = confusion_matrix(
    y_test,
    y_pred_dt,
    labels=["No", "Yes"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_dt,
    display_labels=["No Churn", "Churn"]
)

disp.plot()

plt.title("Decision Tree — Confusion Matrix")
plt.show()


# In[52]:


from sklearn.ensemble import RandomForestClassifier

random_forest_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42,
            n_jobs=-1
        ))
    ]
)

print("Random Forest pipeline created!")


# In[53]:


random_forest_model.fit(X_train, y_train)

print("Random Forest trained successfully!")


# In[54]:


y_pred_rf = random_forest_model.predict(X_test)

print(y_pred_rf[:20])


# In[55]:


from sklearn.metrics import accuracy_score, classification_report

accuracy_rf = accuracy_score(y_test, y_pred_rf)

print(f"Random Forest Accuracy: {accuracy_rf:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_rf))


# In[56]:


cm_rf = confusion_matrix(
    y_test,
    y_pred_rf,
    labels=["No", "Yes"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_rf,
    display_labels=["No Churn", "Churn"]
)

disp.plot()

plt.title("Random Forest — Confusion Matrix")
plt.show()


# In[57]:


from sklearn.ensemble import GradientBoostingClassifier

gradient_boosting_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        ))
    ]
)

print("Gradient Boosting pipeline created!")


# In[58]:


gradient_boosting_model.fit(X_train, y_train)

print("Gradient Boosting trained successfully!")


# In[59]:


y_pred_gb = gradient_boosting_model.predict(X_test)

print(y_pred_gb[:20])


# In[60]:


from sklearn.metrics import accuracy_score, classification_report

accuracy_gb = accuracy_score(y_test, y_pred_gb)

print(f"Gradient Boosting Accuracy: {accuracy_gb:.4f}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_gb))


# In[61]:


cm_gb = confusion_matrix(
    y_test,
    y_pred_gb,
    labels=["No", "Yes"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_gb,
    display_labels=["No Churn", "Churn"]
)

disp.plot()

plt.title("Gradient Boosting — Confusion Matrix")
plt.show()


# In[62]:


from sklearn.metrics import roc_auc_score

y_prob_gb = gradient_boosting_model.predict_proba(X_test)[:, 1]

roc_auc_gb = roc_auc_score(
    (y_test == "Yes").astype(int),
    y_prob_gb
)

print(f"Gradient Boosting ROC-AUC: {roc_auc_gb:.4f}")


# In[63]:


from sklearn.metrics import roc_auc_score

y_prob_lr = logistic_model.predict_proba(X_test)[:, 1]

roc_auc_lr = roc_auc_score(
    (y_test == "Yes").astype(int),
    y_prob_lr
)

print(f"Logistic Regression ROC-AUC: {roc_auc_lr:.4f}")


# In[64]:


y_prob_dt = decision_tree_model.predict_proba(X_test)[:, 1]

roc_auc_dt = roc_auc_score(
    (y_test == "Yes").astype(int),
    y_prob_dt
)

print(f"Decision Tree ROC-AUC: {roc_auc_dt:.4f}")


# In[65]:


y_prob_rf = random_forest_model.predict_proba(X_test)[:, 1]

roc_auc_rf = roc_auc_score(
    (y_test == "Yes").astype(int),
    y_prob_rf
)

print(f"Random Forest ROC-AUC: {roc_auc_rf:.4f}")


# In[66]:


import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

thresholds = [0.50, 0.45, 0.40, 0.35, 0.30]

for threshold in thresholds:
    y_pred_threshold = np.where(
        y_prob_gb >= threshold,
        "Yes",
        "No"
    )

    precision = precision_score(
        y_test,
        y_pred_threshold,
        pos_label="Yes"
    )

    recall = recall_score(
        y_test,
        y_pred_threshold,
        pos_label="Yes"
    )

    f1 = f1_score(
        y_test,
        y_pred_threshold,
        pos_label="Yes"
    )

    print(
        f"Threshold: {threshold:.2f} | "
        f"Precision: {precision:.3f} | "
        f"Recall: {recall:.3f} | "
        f"F1: {f1:.3f}"
    )


# In[67]:


final_threshold = 0.35

y_pred_final = np.where(
    y_prob_gb >= final_threshold,
    "Yes",
    "No"
)

print("Final Classification Report:")
print(
    classification_report(
        y_test,
        y_pred_final
    )
)


# In[68]:


cm_final = confusion_matrix(
    y_test,
    y_pred_final,
    labels=["No", "Yes"]
)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm_final,
    display_labels=["No Churn", "Churn"]
)

disp.plot()

plt.title("Final Gradient Boosting Model — Threshold 0.35")
plt.show()


# In[69]:


import joblib

joblib.dump(
    gradient_boosting_model,
    "../models/gradient_boosting_churn_model.pkl"
)

print("Final churn model saved successfully!")


# In[70]:


joblib.dump(
    0.35,
    "../models/churn_threshold.pkl"
)

print("Churn threshold saved successfully!")


# In[71]:


# Create a copy for customer segmentation
segmentation_df = df_clean.drop(columns=["Churn"]).copy()

print("Segmentation dataset shape:", segmentation_df.shape)
segmentation_df.head()


# In[72]:


numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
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
    "PaymentMethod"
]


# In[73]:


from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

segmentation_preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ), categorical_features)
    ]
)

X_seg = segmentation_preprocessor.fit_transform(
    segmentation_df
)

print("Segmentation feature matrix shape:", X_seg.shape)


# In[74]:


from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

silhouette_scores = {}

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(X_seg)

    score = silhouette_score(
        X_seg,
        cluster_labels
    )

    silhouette_scores[k] = score

    print(f"K = {k} | Silhouette Score = {score:.4f}")


# In[75]:


from sklearn.cluster import KMeans

kmeans_model = KMeans(
    n_clusters=3,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans_model.fit_predict(X_seg)

print("K-Means clustering completed!")


# In[76]:


segmentation_df["Segment"] = cluster_labels

print(segmentation_df["Segment"].value_counts().sort_index())


# In[77]:


segment_profile = segmentation_df.groupby("Segment")[
    numeric_features
].mean()

print(segment_profile)


# In[78]:


segment_size = (
    segmentation_df["Segment"]
    .value_counts()
    .sort_index()
)

print(segment_size)


# In[79]:


segment_churn = pd.crosstab(
    segmentation_df["Segment"],
    df_clean["Churn"],
    normalize="index"
) * 100

print(segment_churn)


# In[80]:


segment_churn.plot(
    kind="bar",
    stacked=True,
    figsize=(8, 5)
)

plt.title("Churn Rate by Customer Segment")
plt.xlabel("Customer Segment")
plt.ylabel("Percentage")
plt.legend(title="Churn")
plt.xticks(rotation=0)

plt.show()


# In[81]:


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
    "PaymentMethod"
]

for feature in categorical_features:
    print(f"\n{'='*60}")
    print(f"{feature}")
    print(f"{'='*60}")

    profile = pd.crosstab(
        segmentation_df["Segment"],
        segmentation_df[feature],
        normalize="index"
    ) * 100

    print(profile.round(1))


# In[82]:


important_features = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "TechSupport",
    "OnlineSecurity",
    "PaperlessBilling"
]

for feature in important_features:
    print(f"\n{'='*60}")
    print(f"{feature}")
    print(f"{'='*60}")

    profile = pd.crosstab(
        segmentation_df["Segment"],
        segmentation_df[feature],
        normalize="index"
    ) * 100

    print(profile.round(1))


# In[83]:


segment_summary = segmentation_df.groupby("Segment").agg(
    Customers=("Segment", "size"),
    Avg_Tenure=("tenure", "mean"),
    Avg_MonthlyCharges=("MonthlyCharges", "mean"),
    Avg_TotalCharges=("TotalCharges", "mean")
)

segment_summary["Churn_Rate"] = (
    df_clean.groupby(segmentation_df["Segment"])["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

print(segment_summary.round(2))


# In[84]:


segment_summary = segmentation_df.groupby("Segment").agg(
    Customers=("Segment", "size"),
    Avg_Tenure=("tenure", "mean"),
    Avg_MonthlyCharges=("MonthlyCharges", "mean"),
    Avg_TotalCharges=("TotalCharges", "mean")
)

segment_summary["Churn_Rate"] = (
    df_clean.groupby(segmentation_df["Segment"])["Churn"]
    .apply(lambda x: (x == "Yes").mean() * 100)
)

segment_summary = segment_summary.round(2)

segment_summary


# In[85]:


import joblib

joblib.dump(
    segmentation_preprocessor,
    "../models/segmentation_preprocessor.pkl"
)

joblib.dump(
    kmeans_model,
    "../models/kmeans_customer_segmentation.pkl"
)

print("Segmentation models saved successfully!")


# In[86]:


segment_summary.to_csv(
    "../models/segment_summary.csv"
)

print("Segment summary saved successfully!")


# In[87]:


import shap

print("SHAP version:", shap.__version__)


# In[88]:


# Extract the preprocessing and Gradient Boosting components
final_preprocessor = gradient_boosting_model.named_steps["preprocessor"]
final_classifier = gradient_boosting_model.named_steps["classifier"]

# Transform the test data
X_test_transformed = final_preprocessor.transform(X_test)

# Get the feature names after one-hot encoding
feature_names = final_preprocessor.get_feature_names_out()

print("Transformed feature shape:", X_test_transformed.shape)
print("Number of feature names:", len(feature_names))


# In[89]:


explainer = shap.TreeExplainer(final_classifier)

shap_values = explainer.shap_values(
    X_test_transformed
)

print("SHAP values shape:", shap_values.shape)


# In[90]:


shap.summary_plot(
    shap_values,
    X_test_transformed,
    feature_names=feature_names,
    plot_type="bar"
)


# In[91]:


shap.summary_plot(
    shap_values,
    X_test_transformed,
    feature_names=feature_names
)


# In[92]:


customer_index = 0

customer = X_test.iloc[[customer_index]]

print(customer)


# In[93]:


customer_probability = gradient_boosting_model.predict_proba(customer)[0, 1]

print(
    f"Predicted churn probability: "
    f"{customer_probability:.2%}"
)


# In[94]:


customer_transformed = final_preprocessor.transform(customer)

customer_shap_values = explainer.shap_values(
    customer_transformed
)

shap.force_plot(
    explainer.expected_value,
    customer_shap_values[0],
    customer_transformed[0],
    feature_names=feature_names,
    matplotlib=True
)

plt.tight_layout()
plt.show()


# In[95]:


customer_index = 0

customer = X_test.iloc[[customer_index]]

print(customer.T)


# In[96]:


customer_probability = gradient_boosting_model.predict_proba(customer)[0, 1]

print(f"Predicted churn probability: {customer_probability:.2%}")


# In[98]:


print("SHAP values shape:", customer_shap_values.shape)
print("Transformed customer shape:", customer_transformed.shape)
print("Feature names:", len(feature_names))
print("Expected value:", explainer.expected_value)


# In[99]:


# Make sure we are using exactly one customer's SHAP values
shap_values_single = np.asarray(customer_shap_values).reshape(-1)

# Make sure the base value is a single number
base_value = float(np.asarray(explainer.expected_value).reshape(-1)[0])

# Make sure the customer's transformed features are one-dimensional
customer_data_single = np.asarray(customer_transformed).reshape(-1)

customer_shap = shap.Explanation(
    values=shap_values_single,
    base_values=base_value,
    data=customer_data_single,
    feature_names=feature_names
)

shap.plots.waterfall(
    customer_shap,
    max_display=10
)


# In[ ]:




