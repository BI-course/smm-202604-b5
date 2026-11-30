"""
api.py

A RESTish API, built with Flask, that serves the FOUR machine learning
artifacts our group (Group B5) trained and saved in earlier labs:

    1. Regression       -- Student final exam score       (Ridge pipeline)
    2. Classification   -- Insurance claim fraud           (Decision Tree + SMOTE pipeline)
    3. Clustering       -- Bank wealth-management segment  (StandardScaler + K-Means, k=4)
    4. Association Rule -- Pharmacy product recommendation (Apriori rules lookup)
       Mining (ARM)

Every model is LOADED FROM DISK (./model/) once at startup. Nothing is
retrained here. The regression and classification artifacts are full
scikit-learn / imbalanced-learn Pipelines, so imputation, scaling and
encoding all happen inside .predict(); this file only validates the incoming
JSON, builds a one-row DataFrame and hands it to the pipeline.

Endpoints
---------
    GET  /                                                         -> API index
    GET  /api/v1/health                                            -> health check
    GET  /api/v1/models                                            -> model catalogue + input schemas
    POST /api/v1/models/student-exam-score-regressor/predictions
    POST /api/v1/models/insurance-fraud-classifier/predictions
    POST /api/v1/models/bank-customer-segmenter/predictions
    POST /api/v1/models/pharmacy-recommender/predictions

Error handling
--------------
Every endpoint returns JSON. Bad requests get HTTP 400 with an "error"
message and, where relevant, a "details" object listing exactly which
fields are missing or invalid. Unknown routes return 404 and wrong HTTP
methods return 405, also as JSON.

Confirm Port 5000 is available first (Git Bash):
    netstat -ano | findstr :5000
    tasklist //FI "PID eq <PID>"
    taskkill //PID <PID> //F
or run the pre-flight check:
    python check_port_5000.py

Run locally with Flask's development server:
    python api.py

Run with Gunicorn (as in Docker / Render):
    gunicorn -w 4 -b 0.0.0.0:8000 api:app
"""

import json
import math
import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

app = Flask(__name__)
# Keep JSON keys in the order we write them (easier to read in Postman/curl).
app.json.sort_keys = False

# -----------------------------------------------------------------------
# CORS (Cross-Origin Resource Sharing)
# -----------------------------------------------------------------------
# Browsers block JavaScript on one origin from calling an API on another
# origin unless the API allows it. cURL, Postman, Gradio and Streamlit (which
# call the models server-side) are NOT affected by CORS.
#
# Extra origins (e.g. a static site hosting our HTML pages that calls the
# Render API) can be added WITHOUT editing this file by setting the
# EXTRA_CORS_ORIGINS environment variable to a comma-separated list, e.g.
#     EXTRA_CORS_ORIGINS=https://our-frontend.onrender.com
ALLOWED_ORIGINS = [
    "http://localhost:5000", "http://127.0.0.1:5000",
    "http://localhost:5500", "http://127.0.0.1:5500",   # VS Code Live Server
    "https://localhost", "https://127.0.0.1",           # Nginx (HTTPS, port 443)
    "https://localhost:443", "https://127.0.0.1:443",
    "http://localhost:63342",                           # JetBrains built-in server
    "null",                                             # .html opened directly (file://)
]
ALLOWED_ORIGINS += [
    origin.strip()
    for origin in os.environ.get("EXTRA_CORS_ORIGINS", "").split(",")
    if origin.strip()
]
CORS(app, resources={r"/api/*": {"origins": ALLOWED_ORIGINS}})

# -----------------------------------------------------------------------
# Load the four persisted artifacts ONCE, at startup (never per request,
# never retrained). The path is resolved relative to this file so it works
# no matter which folder the server is started from.
# -----------------------------------------------------------------------
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")

REGRESSION_FILE = "group_b_ridge_final_exam_score_pipeline.joblib"
CLASSIFICATION_FILE = "fraud_detection_pipeline.joblib"
CLASSIFICATION_METADATA_FILE = "fraud_detection_pipeline_metadata.json"
CLUSTERING_FILE = "bank_wealth_kmeans_bundle.joblib"
ARM_FILE = "20261130_143207_pharmacy_arm_bundle.joblib"

# 1. Regression: a full Pipeline (ColumnTransformer -> Ridge).
regression_pipeline = joblib.load(os.path.join(MODEL_DIR, REGRESSION_FILE))

# 2. Classification: a full imblearn Pipeline (ColumnTransformer -> SMOTE -> DecisionTree).
#    SMOTE only runs during .fit(); at .predict() time imblearn skips it.
classification_pipeline = joblib.load(os.path.join(MODEL_DIR, CLASSIFICATION_FILE))
try:
    with open(os.path.join(MODEL_DIR, CLASSIFICATION_METADATA_FILE)) as f:
        classification_metadata = json.load(f)
except (OSError, ValueError):
    classification_metadata = {}

# 3. Clustering: a dict bundle {"scaler", "model", "feature_order", "k"}.
clustering_bundle = joblib.load(os.path.join(MODEL_DIR, CLUSTERING_FILE))
clustering_scaler = clustering_bundle["scaler"]
clustering_kmeans = clustering_bundle["model"]
clustering_features = list(clustering_bundle["feature_order"])

# 4. ARM: a dict bundle with the cleaned rules and a precomputed lookup:
#    frozenset(antecedent item IDs) -> [(consequent_id, name, confidence, lift), ...]
arm_bundle = joblib.load(os.path.join(MODEL_DIR, ARM_FILE))
recommendation_lookup = arm_bundle["recommendation_lookup"]
item_lookup = arm_bundle["item_lookup"]                       # item_id -> product name
name_to_item_id = {name.lower(): item_id for item_id, name in item_lookup.items()}

print("All four artifacts have been loaded from ./model/. The API is ready.")


# -----------------------------------------------------------------------
# Model-specific reference data (taken from our own notebooks)
# -----------------------------------------------------------------------

# Regression: the 10 features the final Ridge pipeline actually uses.
# previous_gpa and part_time_job_hours_per_week may be null -- the pipeline's
# own imputers handle that (median for GPA; 0 hours when there is no job).
REGRESSION_NUMERIC_REQUIRED = [
    "study_hours_per_week", "tutoring_hours_per_week", "attendance_rate_pct",
    "distance_from_home_km", "stress_level_score", "sleep_hours_per_night",
    "extracurricular_activities_count",
]
REGRESSION_NUMERIC_NULLABLE = ["previous_gpa", "part_time_job_hours_per_week"]
REGRESSION_CATEGORICAL = {"study_group_participation": ["Yes", "No"]}

# Classification: the two features in FEATURE_SET.
CLASSIFICATION_FEATURES = list(
    classification_metadata.get(
        "feature_set", ["days_to_report_claim", "claim_amount_to_policy_limit_ratio"]
    )
)
CLASSIFICATION_LABELS = {0: "Legitimate", 1: "Fraudulent"}

# Clustering: segment names and descriptions from the notebook's
# "Cluster Interpretation" / "Segment-by-Segment Summary" sections.
CLUSTER_PROFILES = {
    0: {
        "segment_name": "High-Frequency, Low-Balance Newcomers",
        "description": "Newer, digitally engaged customers who transact very often "
                       "but in small amounts (everyday spending).",
        "recommended_action": "Starter / everyday products, e.g. fee waivers on "
                              "frequent small transactions.",
    },
    1: {
        "segment_name": "Established, Digitally-Engaged Mid-to-High Balance",
        "description": "Loyal, long-tenured, most digitally active customers; the "
                       "bank's core long-term relationship holders.",
        "recommended_action": "Retention and cross-selling through digital channels.",
    },
    2: {
        "segment_name": "Low Digital Adoption, Moderate Balance",
        "description": "Engaged customers with mid-range balance and tenure who "
                       "still bank through traditional, in-person channels.",
        "recommended_action": "Digital-adoption / onboarding campaign.",
    },
    3: {
        "segment_name": "High-Net-Worth / Wealth Management",
        "description": "Small, long-tenured, very high-balance group making few but "
                       "very large transactions.",
        "recommended_action": "Dedicated relationship-manager touchpoint.",
    },
}


# -----------------------------------------------------------------------
# Small validation helpers -- shared by all four endpoints
# -----------------------------------------------------------------------
class ValidationError(Exception):
    """Raised for any problem with the client's input; becomes an HTTP 400."""

    def __init__(self, message, details=None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


def get_json_object():
    """Return the request body as a dict, or raise ValidationError."""
    payload = request.get_json(silent=True)
    if payload is None:
        raise ValidationError(
            "Request body must be valid JSON sent with the header "
            "'Content-Type: application/json'."
        )
    if not isinstance(payload, dict):
        raise ValidationError("Request body must be a JSON object, e.g. {\"field\": value}.")
    return payload


def to_number(value):
    """Convert a JSON value to float; booleans and non-numeric strings are rejected."""
    if isinstance(value, bool):
        raise ValueError
    number = float(value)
    if math.isnan(number) or math.isinf(number):
        raise ValueError
    return number


def validate_fields(payload, required_numeric=(), nullable_numeric=(), categorical=None):
    """Check required / nullable numeric fields and categorical fields.

    Returns a clean dict of values, or raises ValidationError listing
    every missing and every invalid field in one response.
    """
    categorical = categorical or {}
    clean, missing, invalid = {}, [], {}

    for field in required_numeric:
        if field not in payload or payload[field] is None or payload[field] == "":
            missing.append(field)
            continue
        try:
            clean[field] = to_number(payload[field])
        except (TypeError, ValueError):
            invalid[field] = f"must be a number, got {payload[field]!r}"

    for field in nullable_numeric:
        value = payload.get(field)
        if value is None or value == "":
            clean[field] = float("nan")   # the pipeline's imputer fills this in
            continue
        try:
            clean[field] = to_number(value)
        except (TypeError, ValueError):
            invalid[field] = f"must be a number or null, got {value!r}"

    for field, allowed in categorical.items():
        if field not in payload or payload[field] in (None, ""):
            missing.append(field)
            continue
        match = next((a for a in allowed if str(payload[field]).strip().lower() == a.lower()), None)
        if match is None:
            invalid[field] = f"must be one of {allowed}, got {payload[field]!r}"
        else:
            clean[field] = match

    if missing or invalid:
        details = {}
        if missing:
            details["missing_fields"] = missing
        if invalid:
            details["invalid_fields"] = invalid
        raise ValidationError("Some input fields are missing or invalid.", details)
    return clean


@app.errorhandler(ValidationError)
def handle_validation_error(err):
    body = {"error": err.message}
    if err.details:
        body["details"] = err.details
    return jsonify(body), 400


@app.errorhandler(404)
def handle_not_found(_err):
    return jsonify({
        "error": "Endpoint not found.",
        "hint": "GET /api/v1/models lists every available endpoint and its inputs.",
    }), 404


@app.errorhandler(405)
def handle_method_not_allowed(_err):
    return jsonify({
        "error": "Method not allowed for this endpoint.",
        "hint": "Prediction endpoints accept POST with a JSON body.",
    }), 405


@app.errorhandler(500)
def handle_server_error(_err):
    return jsonify({"error": "Internal server error while making the prediction."}), 500


# -----------------------------------------------------------------------
# Index, health check and model catalogue (self-documenting API)
# -----------------------------------------------------------------------
ENDPOINTS = {
    "regression": "/api/v1/models/student-exam-score-regressor/predictions",
    "classification": "/api/v1/models/insurance-fraud-classifier/predictions",
    "clustering": "/api/v1/models/bank-customer-segmenter/predictions",
    "recommender": "/api/v1/models/pharmacy-recommender/predictions",
}


@app.route("/", methods=["GET"])
def index():
    return jsonify({
        "message": "Group B5 ML model-serving API. All models are loaded from saved files.",
        "model_catalogue": "/api/v1/models",
        "health": "/api/v1/health",
        "prediction_endpoints (POST)": ENDPOINTS,
    })


@app.route("/api/v1/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "models_loaded": 4})


@app.route("/api/v1/models", methods=["GET"])
def list_models():
    return jsonify({
        "models": [
            {
                "task": "regression",
                "name": "Student final exam score regressor",
                "algorithm": "Ridge regression (alpha=10) inside a preprocessing Pipeline",
                "artifact": REGRESSION_FILE,
                "endpoint": ENDPOINTS["regression"],
                "method": "POST",
                "inputs": {
                    "required_numbers": REGRESSION_NUMERIC_REQUIRED,
                    "optional_numbers (null allowed)": REGRESSION_NUMERIC_NULLABLE,
                    "categorical": REGRESSION_CATEGORICAL,
                },
                "output": "predicted_final_exam_score",
            },
            {
                "task": "classification",
                "name": "Insurance claim fraud classifier",
                "algorithm": f"{classification_metadata.get('model_name', 'Decision Tree')} "
                             "with SMOTE (applied at training time only)",
                "artifact": CLASSIFICATION_FILE,
                "endpoint": ENDPOINTS["classification"],
                "method": "POST",
                "inputs": {"required_numbers": CLASSIFICATION_FEATURES},
                "output": "predicted_claim_status + probability_of_fraud",
                "best_params": classification_metadata.get("best_params"),
                "test_set_metrics": classification_metadata.get("test_set_metrics"),
                "library_versions": classification_metadata.get("library_versions"),
            },
            {
                "task": "clustering",
                "name": "Bank wealth-management customer segmenter",
                "algorithm": f"K-Means (k={clustering_bundle.get('k', 4)}) on standardized features",
                "artifact": CLUSTERING_FILE,
                "endpoint": ENDPOINTS["clustering"],
                "method": "POST",
                "inputs": {"required_numbers": clustering_features},
                "output": "assigned_cluster + segment profile",
                "segments": {str(k): v["segment_name"] for k, v in CLUSTER_PROFILES.items()},
            },
            {
                "task": "association_rule_mining",
                "name": "Pharmacy product recommender",
                "algorithm": "Apriori association rules (cleaned, precomputed lookup)",
                "artifact": ARM_FILE,
                "endpoint": ENDPOINTS["recommender"],
                "method": "POST",
                "inputs": {
                    "cart": "list of item IDs (e.g. \"D05\") or product names "
                            "(e.g. \"Vitamin C Tablets\")",
                    "top_n (optional)": "number of recommendations, 1-10 (default 3)",
                },
                "output": "recommendations ranked by confidence",
                "catalogue": item_lookup,
            },
        ]
    })


# -----------------------------------------------------------------------
# 1. REGRESSION -- predict a student's final exam score
# -----------------------------------------------------------------------
# Sample request (cURL, Git Bash):
#   curl -X POST http://127.0.0.1:5000/api/v1/models/student-exam-score-regressor/predictions \
#        -H "Content-Type: application/json" \
#        -d '{"study_hours_per_week": 14, "tutoring_hours_per_week": 3,
#             "attendance_rate_pct": 96, "previous_gpa": 3.7,
#             "distance_from_home_km": 4, "stress_level_score": 3.5,
#             "sleep_hours_per_night": 7.5, "extracurricular_activities_count": 2,
#             "part_time_job_hours_per_week": null,
#             "study_group_participation": "Yes"}'
#
# Note: part_time_job_hours_per_week is null for a student with no job
# (structurally missing); the pipeline's constant imputer turns it into 0.
@app.route(ENDPOINTS["regression"], methods=["POST"])
def predict_exam_score():
    payload = get_json_object()
    clean = validate_fields(
        payload,
        required_numeric=REGRESSION_NUMERIC_REQUIRED,
        nullable_numeric=REGRESSION_NUMERIC_NULLABLE,
        categorical=REGRESSION_CATEGORICAL,
    )

    # The pipeline was fitted on the full raw student table, so it expects
    # every original column to exist. Columns the model does NOT use are
    # filled with None -- the ColumnTransformer drops them anyway.
    row = {column: None for column in regression_pipeline.feature_names_in_}
    row.update(clean)
    input_row = pd.DataFrame([row])

    predicted_score = float(regression_pipeline.predict(input_row)[0])

    return jsonify({
        "predicted_final_exam_score": round(predicted_score, 2),
        "inputs_used": clean_for_json(clean),
        "model": "Ridge Regression (alpha=10) pipeline",
    })


# -----------------------------------------------------------------------
# 2. CLASSIFICATION -- is an insurance claim fraudulent?
# -----------------------------------------------------------------------
# Sample request (cURL, Git Bash):
#   curl -X POST http://127.0.0.1:5000/api/v1/models/insurance-fraud-classifier/predictions \
#        -H "Content-Type: application/json" \
#        -d '{"days_to_report_claim": 2.2, "claim_amount_to_policy_limit_ratio": 0.26}'
@app.route(ENDPOINTS["classification"], methods=["POST"])
def predict_fraud():
    payload = get_json_object()
    clean = validate_fields(payload, required_numeric=CLASSIFICATION_FEATURES)
    input_row = pd.DataFrame([clean])[CLASSIFICATION_FEATURES]

    predicted_class = int(classification_pipeline.predict(input_row)[0])
    probabilities = classification_pipeline.predict_proba(input_row)[0]
    class_labels = classification_pipeline.named_steps["model"].classes_

    return jsonify({
        "predicted_claim_status": CLASSIFICATION_LABELS[predicted_class],
        "is_fraudulent": bool(predicted_class == 1),
        "class_probabilities": {
            CLASSIFICATION_LABELS[int(label)]: round(float(p), 4)
            for label, p in zip(class_labels, probabilities)
        },
        "inputs_used": clean,
        "model": "Decision Tree (tuned; SMOTE applied at training time only)",
    })


# -----------------------------------------------------------------------
# 3. CLUSTERING -- assign a bank customer to a segment
# -----------------------------------------------------------------------
# Sample request (cURL, Git Bash):
#   curl -X POST http://127.0.0.1:5000/api/v1/models/bank-customer-segmenter/predictions \
#        -H "Content-Type: application/json" \
#        -d '{"account_balance_kes": 4100000, "transactions_per_month": 8.5,
#             "avg_transaction_amount_kes": 95000, "years_as_customer": 9,
#             "digital_banking_usage_score": 50}'
#
# K-Means does not bundle its own scaler, so this is the one endpoint where
# scaling is applied explicitly: scaler.transform(...) then kmeans.predict(...),
# using the two objects the clustering notebook saved together.
@app.route(ENDPOINTS["clustering"], methods=["POST"])
def predict_segment():
    payload = get_json_object()
    clean = validate_fields(payload, required_numeric=clustering_features)
    input_row = pd.DataFrame([clean])[clustering_features]   # same column order as training

    # Keep the column names on the scaled data -- K-Means was fitted on a
    # DataFrame, so passing a bare array would trigger a feature-name warning.
    scaled_input = pd.DataFrame(
        clustering_scaler.transform(input_row), columns=clustering_features
    )
    cluster = int(clustering_kmeans.predict(scaled_input)[0])
    profile = CLUSTER_PROFILES.get(cluster, {})

    return jsonify({
        "assigned_cluster": cluster,
        **profile,
        "inputs_used": clean,
        "model": f"K-Means (k={clustering_bundle.get('k', 4)}, standardized features)",
    })


# -----------------------------------------------------------------------
# 4. ASSOCIATION RULE MINING -- recommend pharmacy products for a cart
# -----------------------------------------------------------------------
# Sample requests (cURL, Git Bash):
#   curl -X POST http://127.0.0.1:5000/api/v1/models/pharmacy-recommender/predictions \
#        -H "Content-Type: application/json" \
#        -d '{"cart": ["Vitamin C Tablets", "Tissues"]}'
#
#   curl -X POST http://127.0.0.1:5000/api/v1/models/pharmacy-recommender/predictions \
#        -H "Content-Type: application/json" \
#        -d '{"cart": ["D15"], "top_n": 3}'
#
# No re-mining happens here: the rules were precomputed in the notebook into
# a lookup (antecedent item-set -> ranked consequent). Each request just
# finds every rule whose antecedent is inside the cart and ranks the results.
@app.route(ENDPOINTS["recommender"], methods=["POST"])
def recommend_products():
    payload = get_json_object()

    cart_input = payload.get("cart")
    if cart_input is None or cart_input == [] or cart_input == "":
        raise ValidationError(
            "Field 'cart' is required and must contain at least one item.",
            {"missing_fields": ["cart"], "available_items": item_lookup},
        )
    if isinstance(cart_input, str):
        cart_input = [cart_input]
    if not isinstance(cart_input, list):
        raise ValidationError("Field 'cart' must be a list of item IDs or product names.")

    top_n_raw = payload.get("top_n", 3)
    try:
        top_n = int(top_n_raw)
        if isinstance(top_n_raw, bool) or not 1 <= top_n <= 10:
            raise ValueError
    except (TypeError, ValueError):
        raise ValidationError("Field 'top_n' must be a whole number between 1 and 10.",
                              {"invalid_fields": {"top_n": repr(top_n_raw)}})

    # Accept item IDs ("D05") or product names ("vitamin C Tablets"), any case.
    cart, unknown = set(), []
    for entry in cart_input:
        key = str(entry).strip()
        if key.upper() in item_lookup:
            cart.add(key.upper())
        elif key.lower() in name_to_item_id:
            cart.add(name_to_item_id[key.lower()])
        else:
            unknown.append(entry)
    if unknown:
        raise ValidationError(
            "Some cart items are not in the pharmacy catalogue.",
            {"unknown_items": unknown, "available_items": item_lookup},
        )

    candidates = {}
    for antecedent, consequent in recommendation_lookup.items():
        if antecedent.issubset(cart):
            for item_id, product_name, confidence, lift in consequent:
                if item_id in cart:
                    continue
                if item_id not in candidates or confidence > candidates[item_id]["confidence"]:
                    candidates[item_id] = {
                        "item_id": item_id,
                        "product_name": product_name,
                        "confidence": round(float(confidence), 3),
                        "lift": round(float(lift), 2),
                        "because_cart_has": sorted(item_lookup[i] for i in antecedent),
                    }

    ranked = sorted(candidates.values(), key=lambda r: r["confidence"], reverse=True)[:top_n]

    response = {
        "cart": [{"item_id": i, "product_name": item_lookup[i]} for i in sorted(cart)],
        "recommendations": ranked,
        "model": "Apriori association rules (cleaned, precomputed lookup)",
    }
    if not ranked:
        response["message"] = ("No association rule matches this cart, so there is "
                               "no recommendation for it.")
    return jsonify(response)


def clean_for_json(values):
    """Replace NaN (imputed-by-the-pipeline) values with None so the JSON is valid."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in values.items()}


# -----------------------------------------------------------------------
# Entry point (Flask development server -- local use only)
# -----------------------------------------------------------------------
if __name__ == "__main__":
    # debug=True gives auto-reload and an interactive debugger on errors --
    # fine in class, but NEVER in a deployed/public environment. Gunicorn
    # (Docker, Render) imports `app` directly and never runs this block.
    app.run(debug=True, port=5000)

    # Production-style alternative (no debugger, no auto-reload):
    # app.run(debug=False, host="0.0.0.0", port=5000)