
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from pathlib import Path


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_models():

    churn_model = joblib.load(
        MODEL_DIR / "gradient_boosting_churn_model.pkl"
    )

    churn_threshold = joblib.load(
        MODEL_DIR / "churn_threshold.pkl"
    )

    segmentation_preprocessor = joblib.load(
        MODEL_DIR / "segmentation_preprocessor.pkl"
    )

    kmeans_model = joblib.load(
        MODEL_DIR / "kmeans_customer_segmentation.pkl"
    )

    segment_summary = pd.read_csv(
        MODEL_DIR / "segment_summary.csv",
        index_col="Segment"
    )

    explainer = shap.TreeExplainer(
        churn_model.named_steps["classifier"]
    )

    return (
        churn_model,
        churn_threshold,
        segmentation_preprocessor,
        kmeans_model,
        segment_summary,
        explainer
    )


(
    churn_model,
    churn_threshold,
    segmentation_preprocessor,
    kmeans_model,
    segment_summary,
    explainer
) = load_models()


# --------------------------------------------------
# LOAD DATASET FOR BUSINESS-LEVEL ANALYTICS
# --------------------------------------------------

@st.cache_data
def load_customer_data():
    data_path = BASE_DIR / "data" / "raw" / "Telco-Customer-Churn.csv"

    if not data_path.exists():
        return None

    return pd.read_csv(data_path)


customer_data = load_customer_data()


# ==================================================
# 4. DASHBOARD TITLE
# ==================================================

st.title("📊 Customer Churn Intelligence")

st.write(
    "An ML-powered customer analytics application "
    "for churn prediction, customer segmentation, "
    "and model explainability."
)

st.divider()


# ==================================================
# 5. BUSINESS ANALYTICS OVERVIEW
# ==================================================

st.header("📈 Business Analytics Overview")

if customer_data is None:
    st.warning(
        "The source dataset was not found. Place "
        "Telco-Customer-Churn.csv inside data/raw/ to display "
        "the business-level analytics."
    )
else:
    total_customers = len(customer_data)
    churned_customers = (customer_data["Churn"] == "Yes").sum()
    overall_churn_rate = (
        churned_customers / total_customers * 100
        if total_customers else 0
    )
    average_monthly_charges = customer_data["MonthlyCharges"].mean()
    average_tenure = customer_data["tenure"].mean()

    overview_col1, overview_col2, overview_col3, overview_col4 = st.columns(4)

    with overview_col1:
        st.metric("Total Customers", f"{total_customers:,}")

    with overview_col2:
        st.metric("Overall Churn Rate", f"{overall_churn_rate:.1f}%")

    with overview_col3:
        st.metric("Average Monthly Charges", f"${average_monthly_charges:.2f}")

    with overview_col4:
        st.metric("Average Customer Tenure", f"{average_tenure:.1f} months")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.subheader("Customer Churn Distribution")

        churn_counts = customer_data["Churn"].value_counts().reindex(
            ["No", "Yes"], fill_value=0
        )

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(
            ["Retained", "Churned"],
            churn_counts.values,
            color=["#34D399", "#F87171"]
        )
        ax.set_ylabel("Number of Customers")
        ax.set_title("Retained vs. Churned Customers")
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with chart_col2:
        st.subheader("Churn Rate by Contract")

        contract_churn = (
            pd.crosstab(
                customer_data["Contract"],
                customer_data["Churn"],
                normalize="index"
            ) * 100
        )

        if "Yes" in contract_churn.columns:
            contract_churn = contract_churn.reindex(
                ["Month-to-month", "One year", "Two year"]
            )

            fig, ax = plt.subplots(figsize=(7, 4))
            ax.bar(
                contract_churn.index,
                contract_churn["Yes"],
                color="#F87171"
            )
            ax.set_ylabel("Churn Rate (%)")
            ax.set_xlabel("Contract Type")
            ax.set_ylim(0, 100)
            ax.set_title("Percentage of Customers Who Churned")
            ax.tick_params(axis="x", rotation=15)
            ax.spines[["top", "right"]].set_visible(False)
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

    st.caption(
        "These overview metrics describe the full historical dataset. "
        "They are separate from the individual customer's model prediction."
    )

st.divider()


# ==================================================
# 6. CUSTOMER INFORMATION
# ==================================================

st.header("Customer Information")

col1, col2, col3 = st.columns(3)

with col1:

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior_citizen = st.selectbox(
        "Senior Citizen",
        [0, 1]
    )

    partner = st.selectbox(
        "Partner",
        ["Yes", "No"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["Yes", "No"]
    )


with col2:

    tenure = st.number_input(
        "Tenure (months)",
        min_value=0,
        max_value=100,
        value=12
    )

    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=70.0
    )

    total_charges = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=800.0
    )


with col3:

    phone_service = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    multiple_lines = st.selectbox(
        "Multiple Lines",
        ["Yes", "No", "No phone service"]
    )

    internet_service = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )


# ==================================================
# 7. SERVICES
# ==================================================

st.header("Services")

col1, col2, col3 = st.columns(3)

with col1:

    online_security = st.selectbox(
        "Online Security",
        ["Yes", "No", "No internet service"]
    )

    online_backup = st.selectbox(
        "Online Backup",
        ["Yes", "No", "No internet service"]
    )


with col2:

    device_protection = st.selectbox(
        "Device Protection",
        ["Yes", "No", "No internet service"]
    )

    tech_support = st.selectbox(
        "Tech Support",
        ["Yes", "No", "No internet service"]
    )


with col3:

    streaming_tv = st.selectbox(
        "Streaming TV",
        ["Yes", "No", "No internet service"]
    )

    streaming_movies = st.selectbox(
        "Streaming Movies",
        ["Yes", "No", "No internet service"]
    )


# ==================================================
# 8. CONTRACT AND BILLING
# ==================================================

st.header("Contract & Billing")

col1, col2, col3 = st.columns(3)

with col1:

    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )


with col2:

    paperless_billing = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )


with col3:

    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )


st.divider()


# ==================================================
# 9. ANALYZE CUSTOMER
# ==================================================

if st.button(
    "🔍 Analyze Customer",
    type="primary",
    use_container_width=True
):

    # ----------------------------------------------
    # CREATE CUSTOMER DATAFRAME
    # ----------------------------------------------

    customer = pd.DataFrame({

        "gender": [gender],
        "SeniorCitizen": [senior_citizen],
        "Partner": [partner],
        "Dependents": [dependents],
        "tenure": [tenure],
        "PhoneService": [phone_service],
        "MultipleLines": [multiple_lines],
        "InternetService": [internet_service],
        "OnlineSecurity": [online_security],
        "OnlineBackup": [online_backup],
        "DeviceProtection": [device_protection],
        "TechSupport": [tech_support],
        "StreamingTV": [streaming_tv],
        "StreamingMovies": [streaming_movies],
        "Contract": [contract],
        "PaperlessBilling": [paperless_billing],
        "PaymentMethod": [payment_method],
        "MonthlyCharges": [monthly_charges],
        "TotalCharges": [total_charges]

    })


    # ==================================================
    # 10. CHURN PREDICTION
    # ==================================================

    churn_probability = churn_model.predict_proba(
        customer
    )[0, 1]

    churn_prediction = (
        "Yes"
        if churn_probability >= churn_threshold
        else "No"
    )


    # ==================================================
    # 11. CUSTOMER SEGMENTATION
    # ==================================================

    X_customer_segment = segmentation_preprocessor.transform(
        customer
    )

    segment = int(
        kmeans_model.predict(X_customer_segment)[0]
    )


    # ==================================================
    # 12. PREDICTION RESULTS
    # ==================================================

    st.header("Prediction Results")

    result_col1, result_col2, result_col3 = st.columns(3)

    with result_col1:

        st.metric(
            "Churn Probability",
            f"{churn_probability:.1%}"
        )

    with result_col2:

        st.metric(
            "Churn Risk",
            "HIGH" if churn_prediction == "Yes" else "LOW"
        )

    with result_col3:

        st.metric(
            "Customer Segment",
            f"Segment {segment}"
        )


    # ----------------------------------------------
    # CHURN RISK MESSAGE
    # ----------------------------------------------

    if churn_prediction == "Yes":

        st.warning(
            f"This customer is classified as HIGH churn risk "
            f"using the {churn_threshold:.2f} decision threshold."
        )

    else:

        st.success(
            f"This customer is classified as LOW churn risk "
            f"using the {churn_threshold:.2f} decision threshold."
        )


    st.info(
        f"This customer belongs to **Segment {segment}** "
        "based on the K-Means customer segmentation model."
    )


    # ==================================================
    # 13. CUSTOMER SEGMENT PROFILE
    # ==================================================

    st.divider()

    st.header(
        f"Customer Segment {segment} — Profile"
    )

    profile = segment_summary.loc[segment]

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        st.metric(
            "Customers in Segment",
            f"{int(profile['Customers']):,}"
        )

    with col2:

        st.metric(
            "Average Tenure",
            f"{profile['Avg_Tenure']:.1f} months"
        )

    with col3:

        st.metric(
            "Average Monthly Charges",
            f"${profile['Avg_MonthlyCharges']:.2f}"
        )

    with col4:

        st.metric(
            "Historical Churn Rate",
            f"{profile['Churn_Rate']:.1f}%"
        )


    # ==================================================
    # 14. SEGMENT INTERPRETATION
    # ==================================================

    st.subheader("Segment Insights")

    if segment == 0:

        st.write(
            "This segment represents relatively low-cost "
            "customers with comparatively stable retention."
        )

    elif segment == 1:

        st.write(
            "This segment represents newer, moderate-spending "
            "customers. It has the highest historical churn rate "
            "among the three segments."
        )

    elif segment == 2:

        st.write(
            "This segment represents long-term, higher-value "
            "customers with comparatively stable retention."
        )

    st.caption(
        "Historical segment churn rate describes the overall "
        "segment, not the individual customer's predicted probability."
    )


    # ==================================================
    # 15. GROUPED SHAP EXPLAINABILITY
    # ==================================================

    st.divider()

    st.header("🔍 Why This Customer Might Churn")

    st.write(
        "Explore which original customer characteristics influence "
        "the Gradient Boosting model's churn prediction."
    )

    # ----------------------------------------------
    # TRANSFORM CUSTOMER DATA
    # ----------------------------------------------

    churn_preprocessor = churn_model.named_steps["preprocessor"]

    customer_transformed = churn_preprocessor.transform(customer)

    # ----------------------------------------------
    # CALCULATE SHAP VALUES
    # ----------------------------------------------

    raw_shap_values = explainer.shap_values(customer_transformed)

    if isinstance(raw_shap_values, list):
        customer_shap_values = np.asarray(raw_shap_values[1][0])
    else:
        raw_shap_values = np.asarray(raw_shap_values)

        if raw_shap_values.ndim == 3:
            class_index = 1 if raw_shap_values.shape[-1] > 1 else 0
            customer_shap_values = raw_shap_values[0, :, class_index]
        elif raw_shap_values.ndim == 2:
            customer_shap_values = raw_shap_values[0]
        else:
            customer_shap_values = raw_shap_values.reshape(-1)

    # ----------------------------------------------
    # GET TRANSFORMED FEATURE NAMES
    # ----------------------------------------------

    feature_names = churn_preprocessor.get_feature_names_out()

    if len(feature_names) != len(customer_shap_values):
        st.error(
            "The number of SHAP values does not match "
            "the number of transformed model features."
        )
        st.stop()

    # ----------------------------------------------
    # GROUP ONE-HOT ENCODED FEATURES
    # ----------------------------------------------

    grouped_contributions = []

    for name, shap_value in zip(feature_names, customer_shap_values):

        original_feature = None

        if name.startswith("num__"):
            original_feature = name.replace("num__", "", 1)

        elif name.startswith("cat__"):
            encoded_name = name.replace("cat__", "", 1)

            # Match the original column name, not the category suffix.
            for column in customer.columns:
                prefix = column + "_"

                if encoded_name.startswith(prefix):
                    original_feature = column
                    break

        if original_feature is not None:
            grouped_contributions.append({
                "Feature": original_feature,
                "SHAP Impact": float(shap_value)
            })

    grouped_shap = pd.DataFrame(grouped_contributions)

    if grouped_shap.empty:
        st.error("No feature contributions were available to display.")
        st.stop()

    # Sum the encoded category contributions back to their source feature.
    grouped_shap = (
        grouped_shap
        .groupby("Feature", as_index=False)["SHAP Impact"]
        .sum()
    )

    # ----------------------------------------------
    # ADD THE CUSTOMER'S ACTUAL FEATURE VALUES
    # ----------------------------------------------

    def format_customer_feature(feature):
        value = customer.iloc[0][feature]

        if feature == "MonthlyCharges":
            return f"Monthly charges: ${value:,.2f}"
        elif feature == "TotalCharges":
            return f"Total charges: ${value:,.2f}"
        elif feature == "tenure":
            return f"Tenure: {value} months"
        elif feature == "SeniorCitizen":
            return "Senior citizen: Yes" if value == 1 else "Senior citizen: No"
        else:
            return f"{feature}: {value}"

    grouped_shap["Customer Detail"] = grouped_shap["Feature"].apply(
        format_customer_feature
    )

    grouped_shap["Absolute Impact"] = grouped_shap["SHAP Impact"].abs()

    # ----------------------------------------------
    # SELECT THE 10 MOST INFLUENTIAL ORIGINAL FEATURES
    # ----------------------------------------------

    top_factors = (
        grouped_shap
        .nlargest(10, "Absolute Impact")
        .copy()
    )

    risk_increasing = top_factors[
        top_factors["SHAP Impact"] > 0
    ].sort_values("SHAP Impact", ascending=False)

    risk_reducing = top_factors[
        top_factors["SHAP Impact"] < 0
    ].sort_values("SHAP Impact", ascending=True)

    # ----------------------------------------------
    # SUMMARY METRICS
    # ----------------------------------------------

    st.subheader("Prediction Influencing Factors")

    metric_col1, metric_col2 = st.columns(2)

    with metric_col1:
        st.metric(
            "Factors pushing model output higher",
            len(risk_increasing)
        )

    with metric_col2:
        st.metric(
            "Factors pushing model output lower",
            len(risk_reducing)
        )

    # ----------------------------------------------
    # DISPLAY RISK-INCREASING / RISK-REDUCING FACTORS
    # ----------------------------------------------

    factor_col1, factor_col2 = st.columns(2)

    with factor_col1:
        st.markdown("### 🔴 Pushing output higher")

        if not risk_increasing.empty:
            for _, row in risk_increasing.iterrows():
                st.markdown(f"**{row['Customer Detail']}**")
                st.markdown(f":red[+{row['SHAP Impact']:.3f}]")
        else:
            st.write("No positive contributions among the top 10 factors.")

    with factor_col2:
        st.markdown("### 🟢 Pushing output lower")

        if not risk_reducing.empty:
            for _, row in risk_reducing.iterrows():
                st.markdown(f"**{row['Customer Detail']}**")
                st.markdown(f":green[{row['SHAP Impact']:.3f}]")
        else:
            st.write("No negative contributions among the top 10 factors.")

    # ==================================================
    # 16. GROUPED SHAP IMPACT CHART
    # ==================================================

    st.divider()

    st.subheader("Customer Feature Impact")

    st.write(
        "One bar represents each original customer characteristic. "
        "Categorical SHAP contributions are combined across their "
        "one-hot encoded columns."
    )

    chart_data = top_factors.sort_values(
        "SHAP Impact",
        ascending=True
    )

    colors = [
        "#F87171" if value > 0 else "#34D399"
        for value in chart_data["SHAP Impact"]
    ]

    fig, ax = plt.subplots(figsize=(11, 6))

    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#0E1117")

    ax.barh(
        chart_data["Customer Detail"],
        chart_data["SHAP Impact"],
        color=colors,
        height=0.65
    )

    ax.axvline(
        x=0,
        color="#9CA3AF",
        linewidth=1
    )

    ax.set_xlabel(
        "Grouped SHAP impact on model output",
        color="white",
        fontsize=11
    )

    ax.set_title(
        "Top Customer Characteristics Influencing Churn",
        color="white",
        fontsize=14,
        pad=15
    )

    ax.tick_params(
        axis="both",
        colors="white",
        labelsize=9
    )

    ax.grid(
        axis="x",
        color="#777777",
        alpha=0.15
    )

    ax.set_axisbelow(True)

    for spine in ax.spines.values():
        spine.set_visible(False)

    fig.tight_layout()

    st.pyplot(
        fig,
        use_container_width=True
    )

    plt.close(fig)

    # ----------------------------------------------
    # EXPLANATION NOTE
    # ----------------------------------------------

    st.caption(
        "Positive grouped SHAP contributions push the model output "
        "toward churn. Negative contributions push it away from churn. "
        "For categorical features, contributions from all one-hot "
        "encoded categories are summed for the original feature. "
        "These values are raw model-output contributions, not "
        "percentage-point changes in churn probability."
    )

    # ==================================================
    # 17. PERSONALIZED BUSINESS RECOMMENDATIONS
    # ==================================================

    st.divider()
    st.header("💡 Personalized Retention Recommendations")

    st.write(
        "Recommendations generated from this customer's "
        "churn prediction, customer segment, and profile."
    )

    if churn_prediction == "Yes":
        st.error(
            f"⚠️ This customer is classified as HIGH RISK "
            f"with a churn probability of {churn_probability:.1%}."
        )
    else:
        st.success(
            f"✅ This customer is classified as LOW RISK "
            f"with a churn probability of {churn_probability:.1%}."
        )

    recommendations = []

    # 1. Risk-based recommendation
    if churn_prediction == "Yes":
        recommendations.append({
            "Priority": "High",
            "Area": "Customer Retention",
            "Observation": "The model classifies this customer as high risk.",
            "Recommended Action": (
                "Prioritize personalized customer outreach and "
                "investigate the customer's reasons for dissatisfaction."
            )
        })
    else:
        recommendations.append({
            "Priority": "Normal",
            "Area": "Customer Engagement",
            "Observation": "The model classifies this customer as low risk.",
            "Recommended Action": (
                "Maintain regular engagement and monitor changes "
                "in customer behavior."
            )
        })

    # 2. Contract-based recommendation
    if contract == "Month-to-month":
        recommendations.append({
            "Priority": "High" if churn_prediction == "Yes" else "Medium",
            "Area": "Contract Retention",
            "Observation": "Customer currently has a month-to-month contract.",
            "Recommended Action": (
                "Test suitable annual contract incentives or loyalty "
                "benefits with this customer."
            )
        })

    # 3. Early-tenure recommendation
    if tenure <= 12:
        recommendations.append({
            "Priority": "Medium",
            "Area": "Early Customer Engagement",
            "Observation": f"Customer tenure is only {tenure} months.",
            "Recommended Action": (
                "Provide onboarding support, collect feedback, "
                "and schedule an early customer follow-up."
            )
        })

    # 4. Payment-related recommendation
    if payment_method == "Electronic check":
        recommendations.append({
            "Priority": "Medium",
            "Area": "Payment Experience",
            "Observation": "Customer uses electronic check payments.",
            "Recommended Action": (
                "Explain available payment options and investigate "
                "whether the customer experiences payment difficulties."
            )
        })

    # 5. Online security recommendation
    if internet_service != "No" and online_security == "No":
        recommendations.append({
            "Priority": "Medium",
            "Area": "Service Engagement",
            "Observation": "Customer does not have online security.",
            "Recommended Action": (
                "Explain the available online security service "
                "and offer a demonstration if relevant."
            )
        })

    # 6. Technical support recommendation
    if internet_service != "No" and tech_support == "No":
        recommendations.append({
            "Priority": "Medium",
            "Area": "Customer Support",
            "Observation": "Customer does not have technical support.",
            "Recommended Action": (
                "Make the available technical support options "
                "clear to the customer."
            )
        })

    # 7. Segment-specific recommendation
    if segment == 1:
        recommendations.append({
            "Priority": "High" if churn_prediction == "Yes" else "Medium",
            "Area": "Customer Segment",
            "Observation": (
                "This customer belongs to Segment 1, which has the "
                "highest historical churn rate among the three segments."
            ),
            "Recommended Action": (
                "Monitor this customer's engagement and evaluate "
                "retention initiatives for this segment."
            )
        })
    elif segment == 0:
        recommendations.append({
            "Priority": "Normal",
            "Area": "Customer Segment",
            "Observation": (
                "This customer belongs to the relatively low-cost Segment 0."
            ),
            "Recommended Action": (
                "Focus on maintaining service satisfaction "
                "and understanding this customer's needs."
            )
        })
    elif segment == 2:
        recommendations.append({
            "Priority": "Normal",
            "Area": "Customer Segment",
            "Observation": (
                "This customer belongs to the long-term, higher-value Segment 2."
            ),
            "Recommended Action": (
                "Explore loyalty and relationship-building initiatives "
                "to maintain long-term engagement."
            )
        })

    # Display personalized recommendations
    st.subheader("Recommended Actions")
    st.metric("Personalized Recommendations", len(recommendations))

    recommendations_df = pd.DataFrame(recommendations)
    st.dataframe(
        recommendations_df,
        use_container_width=True,
        hide_index=True
    )

    # Connect recommendations to this customer's SHAP results
    st.subheader("🔍 Model Evidence")
    st.write(
        "These are the strongest positive SHAP contributions "
        "toward the model's churn output for this customer."
    )

    positive_drivers = (
        top_factors[top_factors["SHAP Impact"] > 0]
        .sort_values("SHAP Impact", ascending=False)
        .head(3)
    )

    if not positive_drivers.empty:
        for _, row in positive_drivers.iterrows():
            st.markdown(
                f"- **{row['Customer Detail']}** "
                f"(SHAP: +{row['SHAP Impact']:.3f})"
            )
    else:
        st.write(
            "No positive churn contributions were found "
            "among the top ten features."
        )

    st.caption(
        "Recommendations are rule-based suggestions informed by "
        "customer characteristics, segment membership, and model output. "
        "They are not guaranteed churn-prevention actions. "
        "SHAP contributions explain model behavior, not causation."
    )

# ==================================================
# 18. MODEL PERFORMANCE DASHBOARD
# ==================================================

st.header("📊 Model Performance Dashboard")

EVAL_DIR = BASE_DIR / "models" / "evaluation"

metrics_path = EVAL_DIR / "model_metrics.csv"
confusion_path = EVAL_DIR / "confusion_matrices.csv"
curves_path = EVAL_DIR / "model_curves.csv"
threshold_path = EVAL_DIR / "threshold_comparison.csv"

if all(path.exists() for path in [
    metrics_path, confusion_path, curves_path, threshold_path
]):

    metrics_df = pd.read_csv(metrics_path)
    confusion_df = pd.read_csv(confusion_path)
    curves_df = pd.read_csv(curves_path)
    threshold_df = pd.read_csv(threshold_path)

    st.subheader("1. Model Comparison")

    display_metrics = metrics_df.set_index("Model")[
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"]
    ]

    st.dataframe(
        display_metrics.style.format("{:.2%}"),
        use_container_width=True
    )

    st.bar_chart(
        display_metrics[["Accuracy", "Precision", "Recall", "F1 Score"]]
    )

    st.subheader("2. Confusion Matrices")

    model_names = metrics_df["Model"].tolist()

    selected_model = st.selectbox(
        "Choose a model",
        model_names,
        key="performance_model"
    )

    matrix_data = confusion_df[
        confusion_df["Model"] == selected_model
    ]

    if not matrix_data.empty:
        matrix_pivot = matrix_data.pivot(
            index="Actual",
            columns="Predicted",
            values="Count"
        )

        matrix_pivot = matrix_pivot.reindex(
            index=["No", "Yes"],
            columns=["No", "Yes"],
            fill_value=0
        )

        matrix_pivot.index = ["Actual No", "Actual Yes"]
        matrix_pivot.columns = ["Predicted No", "Predicted Yes"]

        st.dataframe(
            matrix_pivot,
            use_container_width=True
        )

        tn = matrix_pivot.iloc[0, 0]
        fp = matrix_pivot.iloc[0, 1]
        fn = matrix_pivot.iloc[1, 0]
        tp = matrix_pivot.iloc[1, 1]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("True Negatives", int(tn))
        col2.metric("False Positives", int(fp))
        col3.metric("False Negatives", int(fn))
        col4.metric("True Positives", int(tp))

    else:
        st.warning("No confusion matrix data found for this model.")

    st.subheader("3. ROC and Precision-Recall Curves")

    curve_models = curves_df["Model"].unique().tolist()

    selected_curve_model = st.selectbox(
        "Choose model for curve analysis",
        curve_models,
        key="curve_model"
    )

    model_curves = curves_df[
        curves_df["Model"] == selected_curve_model
    ]

    roc_data = model_curves[
        model_curves["Curve"] == "ROC"
    ]

    pr_data = model_curves[
        model_curves["Curve"] == "PR"
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**ROC Curve**")
        if not roc_data.empty:
            st.line_chart(
                roc_data,
                x="X",
                y="Y",
                x_label="False Positive Rate",
                y_label="True Positive Rate"
            )

    with col2:
        st.markdown("**Precision-Recall Curve**")
        if not pr_data.empty:
            st.line_chart(
                pr_data,
                x="X",
                y="Y",
                x_label="Recall",
                y_label="Precision"
            )

    st.subheader("4. Threshold Analysis")

    st.dataframe(
        threshold_df[
            [
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "F1 Score",
                "False Positive Rate",
                "False Negative Rate"
            ]
        ].style.format({
            "Threshold": "{:.2f}",
            "Accuracy": "{:.2%}",
            "Precision": "{:.2%}",
            "Recall": "{:.2%}",
            "F1 Score": "{:.2%}",
            "False Positive Rate": "{:.2%}",
            "False Negative Rate": "{:.2%}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.line_chart(
        threshold_df.set_index("Threshold")[
            ["Precision", "Recall", "F1 Score"]
        ],
        y_label="Score"
    )

else:
    st.warning(
        "Evaluation files are missing. "
        "Run the model evaluation scripts first."
    )


# ==================================================
# END OF APPLICATION
# ==================================================
