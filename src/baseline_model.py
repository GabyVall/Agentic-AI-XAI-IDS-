import os
import json
from datetime import datetime

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


# -----------------------------
# GLOBAL SETTINGS
# -----------------------------
RANDOM_SEED = 42
LABEL_COLUMN = "label"

AWS_FILE = "data/dec12_18features_ready.csv"
MURHCAD_FILE = "data/HoneyNetEvents_Clean_ready.csv"

RESULTS_DIR = "results"
MODELS_DIR = "models"
LOGS_DIR = "logs/baseline_alert_logs"

BALANCED_MAX_ROWS = 50000

# Validation-based threshold tuning
THRESHOLD_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
MIN_VALIDATION_RECALL = 0.97

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


# -----------------------------
# LEAKAGE / SHORTCUT CONTROL
# -----------------------------
LEAKAGE_COLUMNS = [
    "attackType",
    "attack_type",
    "attack type",
    "attack_category",
    "category",
    "class",
    "dataset_source",
    "errorCode",
    "errorMessage",
    "requestParametersinstanceType"
]

# User-requested identifier fields are intentionally kept in the model.
IDENTIFIER_SHORTCUT_COLUMNS = []

BEHAVIORAL_SOURCE_COLUMNS = [
    "sourceIPAddress",
    "source_ip",
    "src_ip",
    "srcIp",
    "ip",
    "userIdentityuserName",
    "username",
    "user_name",
    "account",
    "principal",
    "srcCountryName",
    "srcGeoIp",
    "dstIp",
    "dstIpInternal",
    "dstHostname",
    "dstGeoIp",
    "dstCountryName"
]


# -----------------------------
# CLOUD / IAM FEATURE ENGINEERING
# -----------------------------
CLOUD_SECURITY_PATTERNS = {
    "is_iam_event": [
        "iam", "identity", "accessmanagement"
    ],
    "is_policy_event": [
        "policy", "attachpolicy", "putpolicy", "createpolicy",
        "deletepolicy", "detachpolicy", "setdefaultpolicyversion"
    ],
    "is_role_event": [
        "role", "assumerole", "createrole", "deleterole",
        "attachrolepolicy", "putrolepolicy", "updaterole"
    ],
    "is_privilege_event": [
        "privilege", "permission", "admin", "administrator",
        "root", "authorization", "authorize"
    ],
    "is_user_management_event": [
        "createuser", "deleteuser", "updateuser", "addusertogroup",
        "removeuserfromgroup", "loginprofile", "password"
    ],
    "is_access_key_event": [
        "accesskey", "createaccesskey", "deleteaccesskey",
        "updateaccesskey", "listaccesskeys"
    ],
    "is_console_login_event": [
        "consolelogin", "signin", "login", "authenticate",
        "authentication"
    ],
    "is_resource_creation_event": [
        "create", "runinstances", "launch", "put", "startinstances",
        "allocate", "register"
    ],
    "is_resource_deletion_event": [
        "delete", "terminate", "stopinstances", "stop",
        "remove", "detach", "revoke", "disable"
    ],
    "is_denied_or_failed_event": [
        "denied", "accessdenied", "access denied", "failed",
        "failure", "unauthorized", "invalid"
    ],
    "is_recon_or_scan_event": [
        "scan", "probe", "recon", "enumerate", "list",
        "describe", "get"
    ]
}


def _combined_row_text(df):
    """
    Creates lowercase row text from object/string/bool columns only.
    Safely converts every value to string before joining.
    """

    object_columns = df.select_dtypes(
        include=["object", "string", "bool"]
    ).columns.tolist()

    if not object_columns:
        return pd.Series([""] * len(df), index=df.index)

    return df[object_columns].apply(
        lambda row: " ".join(
            str(value) for value in row.values if pd.notna(value)
        ).lower(),
        axis=1
    )


def add_cloud_security_behavior_features(df):
    """
    Baseline Feature Engineering:
    Adds cloud/IAM/security behavior indicator features.

    These are not labels.
    They are behavior indicators derived from cloud/security event text.
    """

    df = df.copy()
    row_text = _combined_row_text(df)

    for feature_name, patterns in CLOUD_SECURITY_PATTERNS.items():
        df[feature_name] = row_text.apply(
            lambda text: int(any(pattern in text for pattern in patterns))
        )

    privilege_features = [
        "is_iam_event",
        "is_policy_event",
        "is_role_event",
        "is_privilege_event",
        "is_user_management_event",
        "is_access_key_event"
    ]

    df["cloud_privilege_activity_score"] = df[privilege_features].sum(axis=1)

    high_risk_features = [
        "is_privilege_event",
        "is_access_key_event",
        "is_denied_or_failed_event",
        "is_resource_deletion_event",
        "is_user_management_event",
        "is_role_event"
    ]

    df["cloud_high_risk_activity_score"] = df[high_risk_features].sum(axis=1)

    return df


# -----------------------------
# HELPER FUNCTIONS
# -----------------------------
def make_json_safe(value):
    """
    Converts NumPy/Pandas values into JSON-safe Python values.
    """

    if isinstance(value, dict):
        return {key: make_json_safe(val) for key, val in value.items()}

    if isinstance(value, list):
        return [make_json_safe(item) for item in value]

    if isinstance(value, tuple):
        return tuple(make_json_safe(item) for item in value)

    if isinstance(value, (np.integer, np.int64, np.int32)):
        return int(value)

    if isinstance(value, (np.floating, np.float64, np.float32)):
        return float(value)

    if isinstance(value, np.ndarray):
        return value.tolist()

    try:
        if pd.isna(value):
            return None
    except Exception:
        pass

    return value


def balance_dataset_50_50(df, label_column, max_rows=None):
    """
    Balances the dataset to 50% Normal and 50% Attack using random undersampling.
    """

    normal_df = df[df[label_column] == "Normal"]
    attack_df = df[df[label_column] == "Attack"]

    if len(normal_df) == 0 or len(attack_df) == 0:
        raise ValueError("Cannot balance dataset because one class has 0 records.")

    min_class_size = min(len(normal_df), len(attack_df))

    if max_rows is not None:
        max_per_class = max_rows // 2
        min_class_size = min(min_class_size, max_per_class)

    normal_balanced = normal_df.sample(
        n=min_class_size,
        random_state=RANDOM_SEED
    )

    attack_balanced = attack_df.sample(
        n=min_class_size,
        random_state=RANDOM_SEED
    )

    balanced_df = pd.concat(
        [normal_balanced, attack_balanced],
        ignore_index=True
    )

    balanced_df = balanced_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    return balanced_df


def fit_behavioral_frequency_maps(X_train, possible_columns=BEHAVIORAL_SOURCE_COLUMNS):
    """
    Learns frequency maps from training data only.
    This prevents test-set information from leaking into feature engineering.
    """

    frequency_maps = {}

    for col in possible_columns:
        if col in X_train.columns:
            frequency_maps[col] = X_train[col].astype(str).value_counts().to_dict()

    return frequency_maps


def apply_behavioral_frequency_features(X, frequency_maps):
    """
    Adds frequency and rarity features using training-set frequency maps.

    Created features:
    - <column>_frequency
    - <column>_is_rare
    """

    X = X.copy()

    for col, value_counts in frequency_maps.items():
        if col in X.columns:
            safe_col_name = col.replace(" ", "_")

            frequency_col = f"{safe_col_name}_frequency"
            rarity_col = f"{safe_col_name}_is_rare"

            X[frequency_col] = (
                X[col].astype(str).map(value_counts).fillna(0)
            )

            X[rarity_col] = (
                X[frequency_col] <= 2
            ).astype(int)

    return X


def evaluate(model_name, actual, predicted):
    """
    Calculates standard IDS evaluation metrics.
    """

    cm = confusion_matrix(
        actual,
        predicted,
        labels=["Normal", "Attack"]
    )

    tn, fp, fn, tp = cm.ravel()

    return {
        "model": model_name,
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(
            actual,
            predicted,
            pos_label="Attack",
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            pos_label="Attack",
            zero_division=0
        ),
        "f1_score": f1_score(
            actual,
            predicted,
            pos_label="Attack",
            zero_division=0
        ),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "confusion_matrix": cm.tolist()
    }


def get_attack_probability(model, X_data):
    """
    Returns Attack probability from a classifier that supports predict_proba.
    """

    probabilities = model.predict_proba(X_data)
    class_labels = list(model.classes_)

    if "Attack" not in class_labels:
        raise ValueError("Model does not contain Attack class.")

    attack_index = class_labels.index("Attack")
    return probabilities[:, attack_index]


def predict_with_threshold(attack_probability, threshold):
    """
    Converts attack probabilities into Normal / Attack labels.
    """

    return np.where(
        attack_probability >= threshold,
        "Attack",
        "Normal"
    )


def tune_threshold(model_name, actual, attack_probability):
    """
    Tunes threshold using validation data only.

    Selection rule:
    1. Prefer thresholds with recall >= MIN_VALIDATION_RECALL.
    2. Among those, choose highest F1-score.
    3. If tied, choose highest precision.
    4. If no threshold meets recall target, choose highest F1-score overall.
    """

    rows = []

    for threshold in THRESHOLD_GRID:
        predicted = predict_with_threshold(
            attack_probability,
            threshold
        )

        metrics = evaluate(
            model_name=f"{model_name}_threshold_{threshold}",
            actual=actual,
            predicted=predicted
        )

        metrics["threshold"] = threshold
        rows.append(metrics)

    tuning_df = pd.DataFrame(rows)

    acceptable = tuning_df[
        tuning_df["recall"] >= MIN_VALIDATION_RECALL
    ].copy()

    if len(acceptable) > 0:
        acceptable = acceptable.sort_values(
            by=["f1_score", "precision", "recall"],
            ascending=[False, False, False]
        )
        best_row = acceptable.iloc[0]

    else:
        tuning_df = tuning_df.sort_values(
            by=["f1_score", "recall", "precision"],
            ascending=[False, False, False]
        )
        best_row = tuning_df.iloc[0]

    return float(best_row["threshold"]), tuning_df


def create_baseline_alert(
    event_id,
    model_name,
    predicted_label,
    confidence_score,
    attack_probability,
    threshold_used,
    actual_label=None
):
    """
    Baseline Alert Output Layer:
    Creates a simple baseline alert.

    This is intentionally limited to prediction + confidence.
    It does not include XAI, agent reasoning, shared context,
    risk scoring, severity assignment, or SOC-style explanation.
    """

    if predicted_label == "Attack":
        alert_title = "Baseline IDS Alert"
        basic_alert_message = (
            "The baseline ML model classified this event as Attack."
        )
        recommended_basic_action = "Flag for analyst review."

    else:
        alert_title = "Baseline Normal Activity"
        basic_alert_message = (
            "The baseline ML model classified this event as Normal."
        )
        recommended_basic_action = "No immediate action required."

    if actual_label is not None:
        correct_or_incorrect_prediction = (
            "Correct"
            if predicted_label == actual_label
            else "Incorrect"
        )
    else:
        correct_or_incorrect_prediction = "Not Available"

    alert_text = (
        f"\n{alert_title}\n"
        f"Event {event_id}\n"
        f"Model: {model_name}\n"
        f"Prediction: {predicted_label}\n"
        f"Confidence: {round(float(confidence_score), 4)}\n"
        f"Attack Probability: {round(float(attack_probability), 4)}\n"
        f"Threshold Used: {round(float(threshold_used), 4)}\n"
        f"Message: {basic_alert_message}\n"
        f"Action: {recommended_basic_action}\n"
    )

    return {
        "timestamp": datetime.now().isoformat(),
        "event_id": event_id,
        "model_name": model_name,
        "predicted_binary_label": predicted_label,
        "confidence_score": round(float(confidence_score), 4),
        "attack_probability": round(float(attack_probability), 4),
        "attack_threshold_used": round(float(threshold_used), 4),
        "actual_binary_label": actual_label,
        "correct_or_incorrect_prediction": correct_or_incorrect_prediction,
        "alert_title": alert_title,
        "basic_alert_message": basic_alert_message,
        "recommended_basic_action": recommended_basic_action,
        "alert_text": alert_text,
        "baseline_only": True,
        "xai_explanation_included": False,
        "agent_reasoning_included": False,
        "shared_context_used": False,
        "risk_score_used": False,
        "severity_used": False,
        "simulated_only": True
    }


def save_random_forest_feature_importance(model, output_path):
    """
    Saves global Random Forest feature importance.

    This is baseline-level global importance only.
    It is not SHAP and not event-level XAI.
    """

    try:
        preprocessor = model.named_steps["preprocessor"]
        rf = model.named_steps["model"]

        feature_names = preprocessor.get_feature_names_out()
        importances = rf.feature_importances_

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "importance": importances
        }).sort_values(
            by="importance",
            ascending=False
        )

        importance_df.to_csv(output_path, index=False)
        return importance_df

    except Exception as error:
        print(f"\nCould not save feature importance: {error}")
        return pd.DataFrame()


# -----------------------------
# 1. DATASET LOADING LAYER
# -----------------------------
aws = pd.read_csv(AWS_FILE)
murhcad = pd.read_csv(MURHCAD_FILE)

aws["dataset_source"] = "AWS CloudTrail Public Logs Dataset"
murhcad["dataset_source"] = "MURHCAD"

df = pd.concat([aws, murhcad], ignore_index=True)


# -----------------------------
# 2. INITIAL DATASET PREPARATION
# -----------------------------
df = df.drop_duplicates()
df = df.dropna(axis=1, how="all")

if LABEL_COLUMN not in df.columns:
    print("Available columns:")
    print(df.columns.tolist())
    raise ValueError(
        "Label column not found. Rename the binary target label column to 'label'."
    )

df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(str).str.strip().str.lower()

df[LABEL_COLUMN] = df[LABEL_COLUMN].map({
    "normal": "Normal",
    "benign": "Normal",
    "0": "Normal",
    "attack": "Attack",
    "malicious": "Attack",
    "1": "Attack"
})

df = df.dropna(subset=[LABEL_COLUMN]).reset_index(drop=True)


# -----------------------------
# 3. CLOUD / IAM FEATURE ENGINEERING
# -----------------------------
df = add_cloud_security_behavior_features(df)

print("\nCloud/IAM behavior features added to baseline model:")
for col in list(CLOUD_SECURITY_PATTERNS.keys()) + [
    "cloud_privilege_activity_score",
    "cloud_high_risk_activity_score"
]:
    if col in df.columns:
        print(col)


# -----------------------------
# 4. BALANCE DATASET 50/50
# -----------------------------
df = balance_dataset_50_50(
    df,
    LABEL_COLUMN,
    max_rows=BALANCED_MAX_ROWS
)

print("\nBalanced baseline dataset class distribution:")
print(df[LABEL_COLUMN].value_counts())

df["event_id"] = range(1, len(df) + 1)


# -----------------------------
# 5. LEAKAGE / SHORTCUT CHECKS
# -----------------------------
print("\nPossible leakage-related columns:")
for col in df.columns:
    lowered = col.lower()
    if any(term in lowered for term in [
        "label", "attack", "class", "category", "target", "malicious",
        "threat", "alert", "signature", "rule", "detection", "result",
        "ioc", "incident", "severity", "risk", "score"
    ]):
        print(col)

print("\nColumns removed from baseline ML input if present:")
for col in LEAKAGE_COLUMNS + IDENTIFIER_SHORTCUT_COLUMNS:
    if col in df.columns:
        print(col)


# -----------------------------
# 6. LABEL / TARGET LAYER
# -----------------------------
y = df[LABEL_COLUMN]

X = df.drop(
    columns=[LABEL_COLUMN, "event_id"] + LEAKAGE_COLUMNS + IDENTIFIER_SHORTCUT_COLUMNS,
    errors="ignore"
)

event_ids = df["event_id"]

metadata_columns = [
    "event_id",
    "dataset_source",
    "sourceIPAddress",
    "source_ip",
    "src_ip",
    "srcIp",
    "ip",
    "userIdentityuserName",
    "username",
    "user_name",
    "account",
    "principal",
    "srcCountryName",
    "srcGeoIp",
    "dstIp",
    "dstIpInternal",
    "dstHostname",
    "dstGeoIp",
    "dstCountryName",
    "is_iam_event",
    "is_policy_event",
    "is_role_event",
    "is_privilege_event",
    "is_user_management_event",
    "is_access_key_event",
    "is_console_login_event",
    "is_resource_creation_event",
    "is_resource_deletion_event",
    "is_denied_or_failed_event",
    "is_recon_or_scan_event",
    "cloud_privilege_activity_score",
    "cloud_high_risk_activity_score"
]

available_metadata_columns = [
    col for col in metadata_columns if col in df.columns
]

metadata_df = df[available_metadata_columns].copy()


# -----------------------------
# 7. TRAIN / VALIDATION / TEST SPLIT LAYER
# -----------------------------
# First split: reserve 15% final test data.
X_train_val, X_test, y_train_val, y_test, event_id_train_val, event_id_test, metadata_train_val, metadata_test = train_test_split(
    X,
    y,
    event_ids,
    metadata_df,
    test_size=0.15,
    random_state=RANDOM_SEED,
    stratify=y
)

# Second split: create validation data from remaining 85%.
# This gives approximately 70% train, 15% validation, 15% test.
validation_fraction_of_train_val = 0.15 / 0.85

X_train, X_val, y_train, y_val, event_id_train, event_id_val, metadata_train, metadata_val = train_test_split(
    X_train_val,
    y_train_val,
    event_id_train_val,
    metadata_train_val,
    test_size=validation_fraction_of_train_val,
    random_state=RANDOM_SEED,
    stratify=y_train_val
)

print("\nBaseline training set distribution:")
print(y_train.value_counts())

print("\nBaseline validation set distribution:")
print(y_val.value_counts())

print("\nBaseline test set distribution:")
print(y_test.value_counts())


# -----------------------------
# 8. BEHAVIORAL FREQUENCY FEATURE ENGINEERING
# -----------------------------
frequency_maps = fit_behavioral_frequency_maps(
    X_train
)

X_train = apply_behavioral_frequency_features(
    X_train,
    frequency_maps
)

X_val = apply_behavioral_frequency_features(
    X_val,
    frequency_maps
)

X_test = apply_behavioral_frequency_features(
    X_test,
    frequency_maps
)

print("\nBehavioral frequency features added to baseline model.")


# -----------------------------
# 9. PREPROCESSING LAYER
# -----------------------------
numeric_columns = X_train.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_columns = X_train.select_dtypes(
    include=["object", "bool", "string"]
).columns

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", max_categories=50))
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, numeric_columns),
    ("cat", categorical_pipeline, categorical_columns)
])


# -----------------------------
# 10. BASELINE DETECTION MODEL LAYER
# -----------------------------
baseline_models = {
    "Random Forest Baseline": Pipeline([
        ("preprocessor", preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=25,
            max_depth=12,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ))
    ]),

    "Logistic Regression Baseline": Pipeline([
        ("preprocessor", preprocessor),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1
        ))
    ])
}


# -----------------------------
# 11. TRAINING + VALIDATION THRESHOLD TUNING
# -----------------------------
validation_results = []
threshold_tuning_tables = {}
trained_models = {}

for model_name, model in baseline_models.items():
    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)
    trained_models[model_name] = model

    val_attack_probability = get_attack_probability(
        model,
        X_val
    )

    best_threshold_for_model, tuning_df = tune_threshold(
        model_name,
        y_val,
        val_attack_probability
    )

    threshold_tuning_tables[model_name] = tuning_df

    val_pred = predict_with_threshold(
        val_attack_probability,
        best_threshold_for_model
    )

    metrics = evaluate(
        model_name,
        y_val,
        val_pred
    )

    metrics["selected_threshold"] = best_threshold_for_model
    validation_results.append(metrics)

    tuning_file = os.path.join(
        RESULTS_DIR,
        f"{model_name.lower().replace(' ', '_')}_threshold_tuning.csv"
    )

    tuning_df.to_csv(tuning_file, index=False)


validation_results_df = pd.DataFrame(validation_results)

validation_results_df = validation_results_df.sort_values(
    by=["f1_score", "recall", "precision"],
    ascending=[False, False, False]
).reset_index(drop=True)

best_model_name = validation_results_df.iloc[0]["model"]
best_threshold = float(validation_results_df.iloc[0]["selected_threshold"])
best_model = trained_models[best_model_name]

print("\nValidation Results:")
print(validation_results_df)

print("\nBest baseline model selected from validation data:")
print(best_model_name)

print("\nBest threshold selected from validation data:")
print(best_threshold)


# -----------------------------
# 12. OPTIONAL ISOLATION FOREST ANOMALY BASELINE
# -----------------------------
# This is included as a separate traditional anomaly-only comparison.
# It is NOT included in the main baseline_evaluation_results.csv.
iso_preprocessor = preprocessor

X_train_processed_for_iso = iso_preprocessor.fit_transform(X_train)
X_val_processed_for_iso = iso_preprocessor.transform(X_val)
X_test_processed_for_iso = iso_preprocessor.transform(X_test)

iso_model = IsolationForest(
    n_estimators=100,
    max_samples=5000,
    contamination=0.15,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

iso_model.fit(X_train_processed_for_iso)

iso_val_raw = iso_model.predict(X_val_processed_for_iso)
iso_val_pred = np.where(iso_val_raw == -1, "Attack", "Normal")

iso_test_raw = iso_model.predict(X_test_processed_for_iso)
iso_test_pred = np.where(iso_test_raw == -1, "Attack", "Normal")

iso_validation_metrics = evaluate(
    "Isolation Forest Anomaly Baseline",
    y_val,
    iso_val_pred
)

iso_test_metrics = evaluate(
    "Isolation Forest Anomaly Baseline",
    y_test,
    iso_test_pred
)

isolation_forest_results = pd.DataFrame([
    iso_test_metrics
])

isolation_forest_results.to_csv(
    "results/baseline_isolation_forest_comparison.csv",
    index=False
)


# -----------------------------
# 13. FINAL TEST PREDICTION USING BEST VALIDATION MODEL
# -----------------------------
test_attack_probability = get_attack_probability(
    best_model,
    X_test
)

test_pred = predict_with_threshold(
    test_attack_probability,
    best_threshold
)

test_normal_probability = 1.0 - test_attack_probability

test_confidence = np.where(
    test_pred == "Attack",
    test_attack_probability,
    test_normal_probability
)


# -----------------------------
# 14. BASELINE ALERT OUTPUT LAYER
# -----------------------------
baseline_alerts = []

for event_id, actual_label, predicted_label, confidence_score, attack_prob in zip(
    event_id_test,
    y_test,
    test_pred,
    test_confidence,
    test_attack_probability
):
    alert_output = create_baseline_alert(
        event_id=event_id,
        model_name=best_model_name,
        predicted_label=predicted_label,
        confidence_score=confidence_score,
        attack_probability=attack_prob,
        threshold_used=best_threshold,
        actual_label=actual_label
    )

    baseline_alerts.append(alert_output)

    log_file = os.path.join(
        LOGS_DIR,
        f"baseline_event_{event_id}.json"
    )

    with open(log_file, "w", encoding="utf-8") as file:
        json.dump(
            make_json_safe(alert_output),
            file,
            indent=4
        )


# -----------------------------
# 15. FINAL EVALUATION LAYER
# -----------------------------
final_test_metrics = evaluate(
    best_model_name,
    y_test,
    test_pred
)

final_test_metrics["selected_threshold"] = best_threshold
final_test_metrics["threshold_selected_using"] = "validation_set_only"
final_test_metrics["test_set_used_for_threshold_tuning"] = False

# Main baseline evaluation now shows only ONE overall result line.
evaluation_results = pd.DataFrame([
    final_test_metrics
])


# -----------------------------
# 16. RESULT STORAGE LAYER
# -----------------------------
validation_results_df.to_csv(
    "results/baseline_validation_model_comparison.csv",
    index=False
)

evaluation_results.to_csv(
    "results/baseline_evaluation_results.csv",
    index=False
)

rf_predictions = pd.DataFrame({
    "event_id": event_id_test,
    "actual_binary_label": y_test,
    "predicted_binary_label": test_pred,
    "confidence_score": test_confidence,
    "attack_probability": test_attack_probability,
    "attack_threshold_used": best_threshold,
    "model_used": best_model_name
})

rf_predictions["correct_or_incorrect_prediction"] = rf_predictions.apply(
    lambda row: "Correct"
    if row["actual_binary_label"] == row["predicted_binary_label"]
    else "Incorrect",
    axis=1
)

rf_predictions["basic_alert_message"] = rf_predictions["predicted_binary_label"].apply(
    lambda label: (
        "The baseline ML model classified this event as Attack."
        if label == "Attack"
        else "The baseline ML model classified this event as Normal."
    )
)

rf_predictions["recommended_basic_action"] = rf_predictions["predicted_binary_label"].apply(
    lambda label: (
        "Flag for analyst review."
        if label == "Attack"
        else "No immediate action required."
    )
)

rf_predictions.to_csv(
    "results/random_forest_predictions.csv",
    index=False
)

baseline_alerts_df = pd.DataFrame(baseline_alerts)

baseline_alerts_df.to_csv(
    "results/baseline_alert_outputs.csv",
    index=False
)

with open("logs/baseline_all_alert_logs.json", "w", encoding="utf-8") as file:
    json.dump(
        make_json_safe(baseline_alerts),
        file,
        indent=4
    )


# -----------------------------
# 17. FALSE POSITIVE / FALSE NEGATIVE ERROR ANALYSIS
# -----------------------------
test_results_with_metadata = pd.concat(
    [
        metadata_test.reset_index(drop=True),
        rf_predictions.reset_index(drop=True)
    ],
    axis=1
)

false_positives_df = test_results_with_metadata[
    (test_results_with_metadata["actual_binary_label"] == "Normal")
    & (test_results_with_metadata["predicted_binary_label"] == "Attack")
].copy()

false_negatives_df = test_results_with_metadata[
    (test_results_with_metadata["actual_binary_label"] == "Attack")
    & (test_results_with_metadata["predicted_binary_label"] == "Normal")
].copy()

false_positives_df.to_csv(
    "results/baseline_false_positives.csv",
    index=False
)

false_negatives_df.to_csv(
    "results/baseline_false_negatives.csv",
    index=False
)


# -----------------------------
# 18. GLOBAL FEATURE IMPORTANCE
# -----------------------------
if best_model_name == "Random Forest Baseline":
    feature_importance_df = save_random_forest_feature_importance(
        best_model,
        "results/baseline_random_forest_global_feature_importance.csv"
    )
else:
    feature_importance_df = pd.DataFrame()


# -----------------------------
# 19. SAVE TRAINED MODELS
# -----------------------------
joblib.dump(
    best_model,
    "models/best_baseline_model.pkl"
)

joblib.dump(
    iso_model,
    "models/isolation_forest_anomaly_baseline.pkl"
)

joblib.dump(
    frequency_maps,
    "models/baseline_behavioral_frequency_maps.pkl"
)


# -----------------------------
# 20. TERMINAL OUTPUT
# -----------------------------
print("\nBaseline completed.")

print("\nBest baseline model:")
print(best_model_name)

print("\nValidation-selected attack threshold:")
print(best_threshold)

print("\nFinal Overall Baseline Evaluation Result:")
print(evaluation_results)

print("\nIsolation Forest comparison saved separately to:")
print("results/baseline_isolation_forest_comparison.csv")

print("\nFalse Positive Count:")
print(len(false_positives_df))

print("\nFalse Negative Count:")
print(len(false_negatives_df))

if not feature_importance_df.empty:
    print("\nTop 10 Global Random Forest Feature Importances:")
    print(feature_importance_df.head(10))

print("\nExample Baseline Alerts:")
for alert in baseline_alerts[:5]:
    print(alert["alert_text"])