import os

import gradio as gr
import joblib
import pandas as pd
import spaces

# -----------------------------------------------------------------------
# Hugging Face's free tier provisions new Gradio Spaces on ZeroGPU hardware.
# None of these four models needs a GPU -- every prediction runs on plain
# scikit-learn arrays -- but some free-tier Spaces fail to start unless at
# least one function is decorated with @spaces.GPU. This function does
# nothing GPU-related; it exists only to satisfy that platform check.
# Calling it once, here, registers it before Gradio launches below.
@spaces.GPU
def _warm_zerogpu():
    return None

_warm_zerogpu()

# -----------------------------------------------------------------------
# Load all four persisted artifacts ONCE, at import time. Never retrain.
# Locally the files live in ./model (run from the repo root). On a Hugging
# Face Space the same four .joblib files sit next to app.py, so "." is used.
# -----------------------------------------------------------------------
MODEL_DIR = "model" if os.path.isdir("model") else "."

reg = joblib.load(os.path.join(MODEL_DIR, "group_b_ridge_final_exam_score_pipeline.joblib"))
clf = joblib.load(os.path.join(MODEL_DIR, "fraud_detection_pipeline.joblib"))
clu = joblib.load(os.path.join(MODEL_DIR, "bank_wealth_kmeans_bundle.joblib"))
arm = joblib.load(os.path.join(MODEL_DIR, "20261130_143207_pharmacy_arm_bundle.joblib"))

clu_cols = list(clu["feature_order"])
recommendation_lookup = arm["recommendation_lookup"]
item_lookup = arm["item_lookup"]  # item_id -> product name
name_to_item_id = {str(name).strip().lower(): item_id for item_id, name in item_lookup.items()}
product_names = sorted(item_lookup.values(), key=str.lower)

CLUSTER_NAMES = {
    0: "High-Frequency, Low-Balance Newcomers",
    1: "Established, Digitally-Engaged Mid-to-High Balance",
    2: "Low Digital Adoption, Moderate Balance",
    3: "High-Net-Worth / Wealth Management",
}


def _optional_float(value):
    """Blank or missing optional numbers become NaN so the pipeline imputes them.

    Numeric fields are always real floats. None and empty strings are not
    passed through, and whole numbers are not left as ints.
    """
    if value is None or value == "":
        return float("nan")
    return float(value)


# -----------------------------------------------------------------------
# 1. Regression -- predict a student's final exam score
# -----------------------------------------------------------------------
def predict_exam_score(
    study_hours_per_week,
    tutoring_hours_per_week,
    attendance_rate_pct,
    distance_from_home_km,
    stress_level_score,
    sleep_hours_per_night,
    extracurricular_activities_count,
    previous_gpa,
    part_time_job_hours_per_week,
    study_group_participation,
):
    row = {c: None for c in reg.feature_names_in_}
    row.update({
        "study_hours_per_week": float(study_hours_per_week),
        "tutoring_hours_per_week": float(tutoring_hours_per_week),
        "attendance_rate_pct": float(attendance_rate_pct),
        "distance_from_home_km": float(distance_from_home_km),
        "stress_level_score": float(stress_level_score),
        "sleep_hours_per_night": float(sleep_hours_per_night),
        "extracurricular_activities_count": float(extracurricular_activities_count),
        "previous_gpa": _optional_float(previous_gpa),
        "part_time_job_hours_per_week": _optional_float(part_time_job_hours_per_week),
        "study_group_participation": study_group_participation,
    })
    score = float(reg.predict(pd.DataFrame([row]))[0])
    return f"Predicted final exam score: {score:.2f}"


# -----------------------------------------------------------------------
# 2. Classification -- is an insurance claim fraudulent?
# -----------------------------------------------------------------------
def predict_claim(days_to_report_claim, claim_amount_to_policy_limit_ratio):
    X = pd.DataFrame([{
        "days_to_report_claim": float(days_to_report_claim),
        "claim_amount_to_policy_limit_ratio": float(claim_amount_to_policy_limit_ratio),
    }])
    predicted = int(clf.predict(X)[0])
    fraud_probability = float(clf.predict_proba(X)[0][1])
    status = "Fraudulent" if predicted == 1 else "Legitimate"
    return (
        f"Predicted claim status: {status}\n"
        f"Probability of fraud: {fraud_probability:.4f}"
    )


# -----------------------------------------------------------------------
# 3. Clustering -- assign a bank customer to a wealth segment
# -----------------------------------------------------------------------
def predict_segment(
    account_balance_kes,
    transactions_per_month,
    avg_transaction_amount_kes,
    years_as_customer,
    digital_banking_usage_score,
):
    values = {
        "account_balance_kes": float(account_balance_kes),
        "transactions_per_month": float(transactions_per_month),
        "avg_transaction_amount_kes": float(avg_transaction_amount_kes),
        "years_as_customer": float(years_as_customer),
        "digital_banking_usage_score": float(digital_banking_usage_score),
    }
    raw = pd.DataFrame([{column: values[column] for column in clu_cols}])
    scaled = pd.DataFrame(clu["scaler"].transform(raw), columns=clu_cols)
    cluster = int(clu["model"].predict(scaled)[0])
    name = CLUSTER_NAMES.get(cluster, "Unknown segment")
    return f"Cluster {cluster}: {name}"


# -----------------------------------------------------------------------
# 4. Association rules -- recommend pharmacy products for a basket
# -----------------------------------------------------------------------
def recommend_products(selected_names):
    if selected_names is None or selected_names == "":
        selected_names = []
    elif isinstance(selected_names, str):
        selected_names = [selected_names]

    if not selected_names:
        return "Select at least one product to see recommendations."

    selected_ids = set()
    unknown = []
    for product_name in selected_names:
        item_id = name_to_item_id.get(str(product_name).strip().lower())
        if item_id is None:
            unknown.append(str(product_name))
        else:
            selected_ids.add(item_id)
    if unknown:
        return "These products are not in the catalogue: " + ", ".join(unknown)

    candidates = {}
    for antecedent, consequents in recommendation_lookup.items():
        if antecedent.issubset(selected_ids):
            for item_id, name, confidence, lift in consequents:
                if item_id in selected_ids:
                    continue
                if item_id not in candidates or confidence > candidates[item_id][0]:
                    candidates[item_id] = (confidence, lift, name)

    if not candidates:
        return "No recommendations match this selection. Try a different combination of products."

    ranked = sorted(candidates.values(), key=lambda item: item[0], reverse=True)
    lines = [
        f"{name} — confidence {float(confidence):.3f}, lift {float(lift):.2f}"
        for confidence, lift, name in ranked
    ]
    return "Recommended products:\n" + "\n".join(lines)


# -----------------------------------------------------------------------
# One gr.Blocks() app, four gr.Tab()s, one gr.Interface per tab.
# -----------------------------------------------------------------------
with gr.Blocks(title="Group B5 Model Validation Demos") as demo:
    gr.Markdown(
        "# Group B5 Model Validation Demos\n"
        "Switch tabs to try a different saved model. Nothing is retrained here."
    )

    with gr.Tab("Regression"):
        gr.Interface(
            fn=predict_exam_score,
            inputs=[
                gr.Number(label="Study hours per week", value=14),
                gr.Number(label="Tutoring hours per week", value=3),
                gr.Number(label="Attendance rate (%)", value=96),
                gr.Number(label="Distance from home (km)", value=4),
                gr.Number(label="Stress level score", value=3.5),
                gr.Number(label="Sleep hours per night", value=7.5),
                gr.Number(label="Extracurricular activities (count)", value=2),
                gr.Number(label="Previous GPA (optional — leave blank if unknown)", value=3.7),
                gr.Number(label="Part-time job hours per week (optional — leave blank if none)"),
                gr.Dropdown(
                    label="Study group participation",
                    choices=["Yes", "No"],
                    value="Yes",
                ),
            ],
            outputs=gr.Textbox(label="Predicted final exam score"),
        )

    with gr.Tab("Classification"):
        gr.Interface(
            fn=predict_claim,
            inputs=[
                gr.Number(label="Days to report the claim", value=41),
                gr.Number(label="Claim amount to policy limit ratio", value=0.4),
            ],
            outputs=gr.Textbox(label="Predicted claim status"),
        )

    with gr.Tab("Clustering"):
        gr.Interface(
            fn=predict_segment,
            inputs=[
                gr.Number(label="Account balance (KES)", value=4100000),
                gr.Number(label="Transactions per month", value=8.5),
                gr.Number(label="Average transaction amount (KES)", value=95000),
                gr.Number(label="Years as customer", value=9),
                gr.Number(label="Digital banking usage score", value=50),
            ],
            outputs=gr.Textbox(label="Assigned segment"),
        )

    with gr.Tab("Recommender"):
        gr.Interface(
            fn=recommend_products,
            inputs=[
                gr.CheckboxGroup(
                    label="Products in the basket",
                    choices=product_names,
                    value=["Vitamin C Tablets", "Tissues"],
                ),
            ],
            outputs=gr.Textbox(label="Recommendations"),
        )

if __name__ == "__main__":
    demo.launch()
