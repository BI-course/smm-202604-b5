"""
Streamlit app -- Group B5 model validation demos.

One app, four tabs, one per model. Every tab uses the SAME saved artifacts
that api.py serves (./model/*.joblib). Nothing is retrained here.

Run locally from the REPOSITORY ROOT:
    streamlit run streamlit-sharing-using-streamlit/app.py

Streamlit Community Cloud also runs apps from the repository root, so the
./model folder is found the same way there.
"""

import math
import os

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Group B5 Model Validation Demos", page_icon="📊", layout="centered")

# -----------------------------------------------------------------------
# Locate ./model whether the app is started from the repo root (Streamlit
# Cloud, `streamlit run streamlit-sharing-using-streamlit/app.py`) or from
# inside this folder.
# -----------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = next(
    (d for d in ("model", os.path.join(_HERE, "..", "model"), os.path.join(_HERE, "model"))
     if os.path.isdir(d)),
    "model",
)


# Streamlit re-runs this whole script on every click. @st.cache_resource makes
# joblib.load() run ONCE per server process instead of on every interaction.
@st.cache_resource
def load_artifacts():
    regression = joblib.load(os.path.join(MODEL_DIR, "group_b_ridge_final_exam_score_pipeline.joblib"))
    classification = joblib.load(os.path.join(MODEL_DIR, "fraud_detection_pipeline.joblib"))
    clustering = joblib.load(os.path.join(MODEL_DIR, "bank_wealth_kmeans_bundle.joblib"))
    arm = joblib.load(os.path.join(MODEL_DIR, "20261130_143207_pharmacy_arm_bundle.joblib"))
    return regression, classification, clustering, arm


regression_pipeline, classification_pipeline, clustering_bundle, arm_bundle = load_artifacts()

clustering_scaler = clustering_bundle["scaler"]
clustering_kmeans = clustering_bundle["model"]
clustering_features = list(clustering_bundle["feature_order"])

recommendation_lookup = arm_bundle["recommendation_lookup"]   # frozenset(ids) -> [(id, name, conf, lift)]
item_lookup = arm_bundle["item_lookup"]                       # id -> product name
name_to_id = {name: item_id for item_id, name in item_lookup.items()}

CLUSTER_PROFILES = {
    0: ("High-Frequency, Low-Balance Newcomers",
        "Newer, digitally engaged customers who transact very often but in small amounts."),
    1: ("Established, Digitally-Engaged Mid-to-High Balance",
        "Loyal, long-tenured, most digitally active customers: the bank's core relationship holders."),
    2: ("Low Digital Adoption, Moderate Balance",
        "Mid-range balance and tenure, but still banking through traditional channels."),
    3: ("High-Net-Worth / Wealth Management",
        "Small, long-tenured, very high-balance group making few but very large transactions."),
}

# -----------------------------------------------------------------------
# Page
# -----------------------------------------------------------------------
st.title("Group B5 – Model Validation Demos")
st.caption("Four models trained in earlier labs, loaded from their saved .joblib files. "
           "Switch tabs to try each one.")

tab_reg, tab_clf, tab_clu, tab_arm = st.tabs([
    "🎓 Exam Score Regressor",
    "🛡️ Claim Fraud Classifier",
    "🏦 Bank Customer Segmenter",
    "💊 Pharmacy Recommender",
])

# -----------------------------------------------------------------------
# 1. Regression -- student final exam score (Ridge pipeline)
# -----------------------------------------------------------------------
with tab_reg:
    st.subheader("Predict a student's final exam score")
    st.write("Ridge regression inside a preprocessing pipeline (imputation, scaling, encoding).")
    with st.form("regression_form"):
        c1, c2 = st.columns(2)
        study_hours = c1.number_input("Study hours per week", min_value=0.0, value=14.0, step=0.5, key="r_study")
        tutoring_hours = c2.number_input("Tutoring hours per week", min_value=0.0, value=3.0, step=0.5, key="r_tutor")
        attendance = c1.number_input("Attendance rate (%)", min_value=0.0, max_value=100.0, value=96.0, key="r_att")
        distance = c2.number_input("Distance from home (km)", min_value=0.0, value=4.0, key="r_dist")
        stress = c1.number_input("Stress level score (1-10)", min_value=0.0, max_value=10.0, value=3.5, step=0.5, key="r_stress")
        sleep = c2.number_input("Sleep hours per night", min_value=0.0, max_value=24.0, value=7.5, step=0.5, key="r_sleep")
        extracurricular = c1.number_input("Extracurricular activities (count)", min_value=0.0, value=2.0, step=1.0, key="r_extra")
        study_group = c2.selectbox("Study group participation", ["Yes", "No"], key="r_group")

        st.markdown("**Optional fields** (the pipeline imputes them if unknown)")
        c3, c4 = st.columns(2)
        gpa_known = c3.checkbox("Previous GPA is known", value=True, key="r_gpa_known")
        previous_gpa = c3.number_input("Previous GPA", min_value=0.0, max_value=4.0, value=3.7, step=0.1, key="r_gpa")
        has_job = c4.checkbox("Has a part-time job", value=False, key="r_job")
        job_hours = c4.number_input("Part-time job hours per week", min_value=0.0, value=0.0, key="r_job_hours")
        reg_submitted = st.form_submit_button("Predict exam score")

    if reg_submitted:
        inputs = {
            "study_hours_per_week": float(study_hours),
            "tutoring_hours_per_week": float(tutoring_hours),
            "attendance_rate_pct": float(attendance),
            "distance_from_home_km": float(distance),
            "stress_level_score": float(stress),
            "sleep_hours_per_night": float(sleep),
            "extracurricular_activities_count": float(extracurricular),
            "study_group_participation": study_group,
            # Unknown values must be NaN (not None) so the pipeline's imputers fill them.
            "previous_gpa": float(previous_gpa) if gpa_known else math.nan,
            "part_time_job_hours_per_week": float(job_hours) if has_job else math.nan,
        }
        # The pipeline was fitted on the full student table, so every original
        # column must exist; the columns it does not use can stay empty.
        row = {column: None for column in regression_pipeline.feature_names_in_}
        row.update(inputs)
        score = float(regression_pipeline.predict(pd.DataFrame([row]))[0])
        st.metric("Predicted final exam score", f"{score:.1f}")
        if score > 100:
            st.caption("Note: a linear model can extrapolate above 100 for very strong profiles.")

# -----------------------------------------------------------------------
# 2. Classification -- insurance claim fraud (Decision Tree + SMOTE pipeline)
# -----------------------------------------------------------------------
with tab_clf:
    st.subheader("Is this insurance claim fraudulent?")
    st.write("Tuned Decision Tree; SMOTE was applied only during training.")
    with st.form("classification_form"):
        days_to_report = st.number_input("Days taken to report the claim", min_value=0.0, value=41.0, step=1.0, key="c_days")
        amount_ratio = st.number_input("Claim amount ÷ policy limit", min_value=0.0, value=0.40, step=0.01,
                                       format="%.2f", key="c_ratio")
        clf_submitted = st.form_submit_button("Classify claim")

    if clf_submitted:
        X = pd.DataFrame([{
            "days_to_report_claim": float(days_to_report),
            "claim_amount_to_policy_limit_ratio": float(amount_ratio),
        }])
        prediction = int(classification_pipeline.predict(X)[0])
        fraud_probability = float(classification_pipeline.predict_proba(X)[0][1])
        if prediction == 1:
            st.error(f"🚩 **Fraudulent** (probability of fraud: {fraud_probability:.0%})")
        else:
            st.success(f"✅ **Legitimate** (probability of fraud: {fraud_probability:.0%})")

# -----------------------------------------------------------------------
# 3. Clustering -- bank wealth-management segment (scaler + K-Means)
# -----------------------------------------------------------------------
with tab_clu:
    st.subheader("Which customer segment does this account belong to?")
    st.write("K-Means (k=4) on standardized account features.")
    with st.form("clustering_form"):
        c1, c2 = st.columns(2)
        balance = c1.number_input("Account balance (KES)", min_value=0.0, value=4100000.0, step=10000.0, key="k_bal")
        txn_per_month = c2.number_input("Transactions per month", min_value=0.0, value=8.5, step=0.5, key="k_txn")
        avg_txn = c1.number_input("Average transaction amount (KES)", min_value=0.0, value=95000.0, step=500.0, key="k_avg")
        years = c2.number_input("Years as customer", min_value=0.0, value=9.0, step=0.5, key="k_years")
        digital = c1.number_input("Digital banking usage score (0-100)", min_value=0.0, max_value=100.0, value=50.0, key="k_digital")
        clu_submitted = st.form_submit_button("Assign segment")

    if clu_submitted:
        values = {
            "account_balance_kes": float(balance),
            "transactions_per_month": float(txn_per_month),
            "avg_transaction_amount_kes": float(avg_txn),
            "years_as_customer": float(years),
            "digital_banking_usage_score": float(digital),
        }
        X = pd.DataFrame([values])[clustering_features]           # training column order
        X_scaled = pd.DataFrame(clustering_scaler.transform(X), columns=clustering_features)
        cluster = int(clustering_kmeans.predict(X_scaled)[0])
        name, description = CLUSTER_PROFILES[cluster]
        st.success(f"**Cluster {cluster}: {name}**")
        st.write(description)

# -----------------------------------------------------------------------
# 4. Association rules -- pharmacy product recommendations
# -----------------------------------------------------------------------
with tab_arm:
    st.subheader("Recommend products for a pharmacy basket")
    st.write("Apriori association rules, precomputed into a lookup. No rules are re-mined here.")
    with st.form("arm_form"):
        cart_names = st.multiselect("Products in the basket", sorted(item_lookup.values()),
                                    default=["Vitamin C Tablets", "Tissues"], key="a_cart")
        top_n = st.slider("Number of recommendations", 1, 5, 3, key="a_topn")
        arm_submitted = st.form_submit_button("Recommend")

    if arm_submitted:
        if not cart_names:
            st.warning("Please add at least one product to the basket.")
        else:
            cart = {name_to_id[n] for n in cart_names}
            candidates = {}
            for antecedent, consequents in recommendation_lookup.items():
                if antecedent.issubset(cart):
                    for item_id, product_name, confidence, lift in consequents:
                        if item_id in cart:
                            continue
                        if item_id not in candidates or confidence > candidates[item_id]["Confidence"]:
                            candidates[item_id] = {
                                "Recommended product": product_name,
                                "Item ID": item_id,
                                "Confidence": round(float(confidence), 3),
                                "Lift": round(float(lift), 2),
                                "Because the basket has": ", ".join(sorted(item_lookup[i] for i in antecedent)),
                            }
            ranked = sorted(candidates.values(), key=lambda r: r["Confidence"], reverse=True)[:top_n]
            if ranked:
                st.dataframe(pd.DataFrame(ranked), hide_index=True, width="stretch")
            else:
                st.info("No association rule matches this basket, so there is no recommendation.")

st.divider()
st.caption("Group B5 · Serving ML Models lab · models loaded from the same saved files as api.py")
