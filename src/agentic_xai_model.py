import os
import json
from datetime import datetime

import numpy as np
import pandas as pd
import joblib

from sklearn.base import clone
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
# AGENT IMPORTS
# -----------------------------
from agents.collection_agent import collection_agent

from agents.processing_agent import (
    processing_agent,
    balance_dataset_50_50,
    print_leakage_checks,
    split_features_and_metadata,
    fit_behavioral_frequency_maps,
    apply_behavioral_frequency_features
)

from agents.detection_agent import detection_agent
from agents.detection_aggregator import detection_aggregator
from agents.explanation_agent import (
    explanation_agent,
    generate_shap_explanation
)
from agents.decision_agent import decision_agent
from agents.alert_agent import alert_agent


# -----------------------------
# GLOBAL SETTINGS
# -----------------------------
RANDOM_SEED = 42
LABEL_COLUMN = "label"

AWS_FILE = "data/dec12_18features_ready.csv"
MURHCAD_FILE = "data/HoneyNetEvents_Clean_ready.csv"

RESULTS_DIR = "results"
MODELS_DIR = "models"
LOGS_DIR = "logs/agentic_incident_logs"

BALANCED_MAX_ROWS = 50000

# Validation tuning grids
RF_THRESHOLD_GRID = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
SUSPICIOUS_TO_ATTACK_RISK_GRID = [50, 55, 60, 65, 70, 75, 80]

MIN_VALIDATION_RECALL = 0.97

# SHAP is limited for runtime control
SHAP_LIMIT = 500

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)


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


def tune_probability_threshold(model_name, actual, attack_probability):
    """
    Tunes supervised attack-probability threshold using validation data only.

    Selection rule:
    1. Prefer thresholds with recall >= MIN_VALIDATION_RECALL.
    2. Among those, choose highest F1-score.
    3. If tied, choose highest precision.
    4. If no threshold meets recall target, choose highest F1-score overall.
    """

    rows = []

    for threshold in RF_THRESHOLD_GRID:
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


def convert_agentic_to_binary(
    agentic_classification,
    risk_score,
    suspicious_to_attack_risk_threshold
):
    """
    Converts Agentic classifications into binary labels for fair comparison.

    Internal Agentic classes:
    - Normal
    - Suspicious
    - Attack

    Binary evaluation classes:
    - Normal
    - Attack
    """

    if agentic_classification == "Attack":
        return "Attack"

    if (
        agentic_classification == "Suspicious"
        and risk_score >= suspicious_to_attack_risk_threshold
    ):
        return "Attack"

    return "Normal"


def tune_suspicious_to_attack_threshold(validation_records, y_val):
    """
    Tunes the Suspicious-to-Attack risk threshold using validation data only.
    """

    rows = []

    for threshold in SUSPICIOUS_TO_ATTACK_RISK_GRID:
        binary_predictions = []

        for record in validation_records:
            binary_label = convert_agentic_to_binary(
                agentic_classification=record["agentic_classification"],
                risk_score=record["risk_score"],
                suspicious_to_attack_risk_threshold=threshold
            )

            binary_predictions.append(binary_label)

        metrics = evaluate(
            model_name=f"Agentic_AI_XAI_risk_threshold_{threshold}",
            actual=y_val,
            predicted=binary_predictions
        )

        metrics["suspicious_to_attack_risk_threshold"] = threshold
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

    return int(best_row["suspicious_to_attack_risk_threshold"]), tuning_df


def normalize_isolation_forest_scores(raw_scores):
    """
    Converts Isolation Forest anomaly scores into a 0-1 confidence-like range.
    Higher value means stronger anomaly confidence.
    """

    raw_scores = np.array(raw_scores)

    min_score = raw_scores.min()
    max_score = raw_scores.max()

    if max_score == min_score:
        return np.full(len(raw_scores), 0.5)

    normalized = (raw_scores - min_score) / (max_score - min_score)

    return np.clip(normalized, 0.0, 1.0)


def combine_row_for_agents(X_row, metadata_row):
    """
    Combines processed feature row and metadata row for agent-level reasoning.
    """

    combined = pd.concat([
        X_row,
        metadata_row
    ])

    combined = combined[~combined.index.duplicated(keep="first")]

    return combined


def initialize_shared_context_from_training(metadata_train, y_train):
    """
    Simulated Shared Context / Memory Layer.

    Since this project is offline, this creates historical context from the training split only.
    The final test set is not used to build shared context.
    """

    context = {
        "known_attack_sources": set(),
        "known_attack_users": set(),
        "seen_sources": {},
        "seen_users": {},
        "referenced_count": 0,
        "updated_count": 0
    }

    source_columns = [
        "sourceIPAddress",
        "source_ip",
        "src_ip",
        "srcIp",
        "ip"
    ]

    user_columns = [
        "userIdentityuserName",
        "username",
        "user_name",
        "account",
        "principal"
    ]

    metadata_train = metadata_train.reset_index(drop=True)
    y_train = y_train.reset_index(drop=True)

    for index, label in enumerate(y_train):
        row = metadata_train.iloc[index]

        if label == "Attack":
            for col in source_columns:
                if col in row.index and pd.notna(row[col]):
                    context["known_attack_sources"].add(str(row[col]))

            for col in user_columns:
                if col in row.index and pd.notna(row[col]):
                    context["known_attack_users"].add(str(row[col]))

    return context


def apply_shared_context_layer(aggregator_output, row, shared_context):
    """
    Applies simulated shared context to the Detection Aggregator result.

    This gives the Agentic model limited offline memory without using live data.
    """

    source_columns = [
        "sourceIPAddress",
        "source_ip",
        "src_ip",
        "srcIp",
        "ip"
    ]

    user_columns = [
        "userIdentityuserName",
        "username",
        "user_name",
        "account",
        "principal"
    ]

    referenced_context = []
    risk_boost = 0

    source_values = []
    user_values = []

    for col in source_columns:
        if col in row.index and pd.notna(row[col]):
            source_values.append(str(row[col]))

    for col in user_columns:
        if col in row.index and pd.notna(row[col]):
            user_values.append(str(row[col]))

    for source in source_values:
        previous_count = shared_context["seen_sources"].get(source, 0)
        shared_context["seen_sources"][source] = previous_count + 1

        if source in shared_context["known_attack_sources"]:
            referenced_context.append(
                "Shared context: source was previously associated with attack records"
            )
            risk_boost += 5

        if previous_count >= 2:
            referenced_context.append(
                "Shared context: repeated activity from the same source was observed"
            )
            risk_boost += 3

    for user in user_values:
        previous_count = shared_context["seen_users"].get(user, 0)
        shared_context["seen_users"][user] = previous_count + 1

        if user in shared_context["known_attack_users"]:
            referenced_context.append(
                "Shared context: user/account was previously associated with attack records"
            )
            risk_boost += 5

        if previous_count >= 2:
            referenced_context.append(
                "Shared context: repeated activity from the same user/account was observed"
            )
            risk_boost += 3

    shared_context["referenced_count"] += len(referenced_context)
    shared_context["updated_count"] += 1

    updated_output = aggregator_output.copy()

    original_risk = int(updated_output.get("risk_score", 0))
    updated_risk = min(100, original_risk + risk_boost)

    updated_output["risk_score"] = updated_risk
    updated_output["shared_context_used"] = len(referenced_context) > 0
    updated_output["shared_context_evidence"] = list(dict.fromkeys(referenced_context))
    updated_output["shared_context_risk_boost"] = risk_boost

    if referenced_context:
        current_evidence = updated_output.get("key_evidence", [])

        for item in referenced_context:
            if item not in current_evidence:
                current_evidence.append(item)

        updated_output["key_evidence"] = current_evidence

    return updated_output


def call_explanation_agent_safely(
    row,
    aggregator_output,
    shap_explanation=None
):
    """
    Calls the Explanation Agent while staying compatible with slightly different
    function signatures from earlier versions.
    """

    try:
        return explanation_agent(
            row=row,
            aggregator_output=aggregator_output,
            shap_explanation=shap_explanation
        )
    except TypeError:
        try:
            return explanation_agent(
                row,
                aggregator_output,
                shap_explanation
            )
        except TypeError:
            try:
                return explanation_agent(
                    aggregator_output,
                    row
                )
            except Exception:
                pass
    except Exception:
        pass

    return {
        "agent": "Explanation Agent",
        "explanation_summary": (
            f"The event was classified as "
            f"{aggregator_output.get('final_classification', 'Unknown')} because "
            f"{aggregator_output.get('triggered_rule', 'no detailed rule was available')}."
        ),
        "inferred_attack_type": "No Attack Type Inferred",
        "key_evidence": aggregator_output.get("key_evidence", []),
        "shap_explanation": shap_explanation,
        "offline_dataset_only": True
    }


def call_decision_agent_safely(aggregator_output, explanation_output):
    """
    Calls the Decision Agent while staying compatible with slightly different
    function signatures from earlier versions.
    """

    try:
        return decision_agent(
            aggregator_output=aggregator_output,
            explanation_output=explanation_output
        )
    except TypeError:
        try:
            return decision_agent(
                aggregator_output,
                explanation_output
            )
        except TypeError:
            try:
                return decision_agent(
                    explanation_output,
                    aggregator_output
                )
            except Exception:
                pass
    except Exception:
        pass

    classification = aggregator_output.get("final_classification", "Normal")
    risk_score = int(aggregator_output.get("risk_score", 0))
    confidence = float(aggregator_output.get("confidence_score", 0.0))

    if classification == "Attack" and risk_score >= 85 and confidence >= 0.80:
        severity = "Critical"
        action = "Escalate Immediately + Simulated Containment"
    elif classification == "Attack":
        severity = "High"
        action = "Escalate + Analyst Review"
    elif classification == "Suspicious":
        severity = "Medium"
        action = "Analyst Review + Monitor"
    else:
        severity = "Low"
        action = "Log Only / No Action Required"

    return {
        "agent": "Decision Agent",
        "severity": severity,
        "recommended_action": action,
        "decision_rationale": (
            f"Severity was assigned based on classification={classification}, "
            f"risk_score={risk_score}, and confidence={round(confidence, 4)}."
        ),
        "simulated_only": True,
        "offline_dataset_only": True
    }


def call_alert_agent_safely(
    event_id,
    aggregator_output,
    explanation_output,
    decision_output
):
    """
    Calls the Alert Agent while staying compatible with slightly different
    function signatures from earlier versions.
    """

    try:
        return alert_agent(
            event_id=event_id,
            aggregator_output=aggregator_output,
            explanation_output=explanation_output,
            decision_output=decision_output
        )
    except TypeError:
        try:
            return alert_agent(
                event_id,
                aggregator_output,
                explanation_output,
                decision_output
            )
        except Exception:
            pass
    except Exception:
        pass

    classification = aggregator_output.get("final_classification", "Unknown")
    confidence = aggregator_output.get("confidence_score", 0.0)
    risk_score = aggregator_output.get("risk_score", 0)
    severity = decision_output.get("severity", "Low")
    action = decision_output.get("recommended_action", "Log Only / No Action Required")
    attack_type = explanation_output.get("inferred_attack_type", "No Attack Type Inferred")
    reason = explanation_output.get("explanation_summary", "No explanation available.")

    alert_title = (
        "Potential Intrusion Detected"
        if classification in ["Attack", "Suspicious"]
        else "Normal Activity"
    )

    alert_text = (
        f"\n{alert_title}\n"
        f"Event {event_id} | {severity} | {classification}\n"
        f"Confidence: {round(float(confidence), 4)} | Risk Score: {risk_score}\n"
        f"Attack Type: {attack_type}\n"
        f"Reason: {reason}\n"
        f"Action: {action}\n"
    )

    return {
        "agent": "Alert Agent",
        "alert_title": alert_title,
        "alert_text": alert_text,
        "severity": severity,
        "classification": classification,
        "confidence_score": confidence,
        "risk_score": risk_score,
        "attack_type": attack_type,
        "recommended_action": action,
        "simulated_only": True,
        "offline_dataset_only": True
    }


def call_detection_agent_safely(
    row,
    iso_prediction,
    iso_confidence,
    rf_prediction,
    rf_confidence,
    rf_attack_probability,
    borderline_threshold,
    cloud_context_threshold
):
    """
    Calls Detection Agent while supporting both older and newer signatures.
    """

    try:
        return detection_agent(
            row=row,
            iso_prediction=iso_prediction,
            iso_confidence=iso_confidence,
            rf_prediction=rf_prediction,
            rf_confidence=rf_confidence,
            rf_attack_probability=rf_attack_probability,
            borderline_threshold=borderline_threshold,
            cloud_context_threshold=cloud_context_threshold
        )
    except TypeError:
        return detection_agent(
            row=row,
            iso_prediction=iso_prediction,
            iso_confidence=iso_confidence,
            rf_prediction=rf_prediction,
            rf_confidence=rf_confidence,
            rf_attack_probability=rf_attack_probability
        )


def run_detection_pipeline_for_split(
    split_name,
    X_split,
    metadata_split,
    event_ids_split,
    y_split,
    rf_attack_probability,
    rf_predictions,
    rf_confidence,
    iso_predictions,
    iso_confidence,
    shared_context,
    suspicious_to_attack_risk_threshold=None,
    create_logs=False,
    create_explanations=False,
    rf_model=None,
    shap_explainer=None,
    borderline_threshold=0.25,
    cloud_context_threshold=0.18
):
    """
    Runs the Agentic detection pipeline for validation or test records.

    Validation:
    - used for tuning Suspicious-to-Attack risk threshold
    - no final logs required

    Test:
    - final evaluation only
    - creates logs, explanations, decisions, alerts
    """

    records = []
    incident_logs = []
    shap_count = 0

    X_split = X_split.reset_index(drop=True)
    metadata_split = metadata_split.reset_index(drop=True)
    y_split = y_split.reset_index(drop=True)
    event_ids_split = event_ids_split.reset_index(drop=True)

    for i in range(len(X_split)):
        event_id = int(event_ids_split.iloc[i])
        actual_label = y_split.iloc[i]

        row = combine_row_for_agents(
            X_row=X_split.iloc[i],
            metadata_row=metadata_split.iloc[i]
        )

        detection_output = call_detection_agent_safely(
            row=row,
            iso_prediction=iso_predictions[i],
            iso_confidence=iso_confidence[i],
            rf_prediction=rf_predictions[i],
            rf_confidence=rf_confidence[i],
            rf_attack_probability=rf_attack_probability[i],
            borderline_threshold=borderline_threshold,
            cloud_context_threshold=cloud_context_threshold
        )

        aggregator_output = detection_aggregator(
            traffic_output=detection_output["traffic_analysis_agent"],
            behavioral_output=detection_output["behavioral_analyst_agent"],
            threat_output=detection_output["threat_intelligence_agent"]
        )

        aggregator_output = apply_shared_context_layer(
            aggregator_output=aggregator_output,
            row=row,
            shared_context=shared_context
        )

        agentic_classification = aggregator_output.get(
            "final_classification",
            "Normal"
        )

        risk_score = int(aggregator_output.get("risk_score", 0))

        if suspicious_to_attack_risk_threshold is not None:
            predicted_binary_label = convert_agentic_to_binary(
                agentic_classification=agentic_classification,
                risk_score=risk_score,
                suspicious_to_attack_risk_threshold=suspicious_to_attack_risk_threshold
            )
        else:
            predicted_binary_label = (
                "Attack"
                if agentic_classification == "Attack"
                else "Normal"
            )

        shap_explanation = None

        if (
            create_explanations
            and shap_count < SHAP_LIMIT
            and agentic_classification in ["Attack", "Suspicious"]
            and rf_model is not None
        ):
            shap_explanation = generate_shap_explanation(
                model=rf_model,
                X_row=X_split.iloc[[i]],
                shap_explainer=shap_explainer,
                max_features=5
            )

            if (
                shap_explanation is not None
                and len(shap_explanation.get("top_features", [])) > 0
            ):
                shap_count += 1

        if create_explanations:
            explanation_output = call_explanation_agent_safely(
                row=row,
                aggregator_output=aggregator_output,
                shap_explanation=shap_explanation
            )

            decision_output = call_decision_agent_safely(
                aggregator_output=aggregator_output,
                explanation_output=explanation_output
            )

            alert_output = call_alert_agent_safely(
                event_id=event_id,
                aggregator_output=aggregator_output,
                explanation_output=explanation_output,
                decision_output=decision_output
            )
        else:
            explanation_output = {}
            decision_output = {}
            alert_output = {}

        record = {
            "event_id": event_id,
            "actual_binary_label": actual_label,
            "predicted_binary_label": predicted_binary_label,
            "agentic_classification": agentic_classification,
            "confidence_score": aggregator_output.get("confidence_score", 0.0),
            "risk_score": risk_score,
            "rf_attack_probability": round(float(rf_attack_probability[i]), 4),
            "rf_prediction": rf_predictions[i],
            "rf_confidence": round(float(rf_confidence[i]), 4),
            "iso_prediction": iso_predictions[i],
            "iso_confidence": round(float(iso_confidence[i]), 4),
            "flagged_agents": aggregator_output.get("flagged_agents", []),
            "flagged_agent_count": aggregator_output.get("flagged_agent_count", 0),
            "strongest_contributing_agent": aggregator_output.get(
                "strongest_contributing_agent",
                "Unknown Agent"
            ),
            "triggered_rule": aggregator_output.get("triggered_rule", ""),
            "shared_context_used": aggregator_output.get("shared_context_used", False),
            "shared_context_risk_boost": aggregator_output.get(
                "shared_context_risk_boost",
                0
            )
        }

        if create_explanations:
            record["inferred_attack_type"] = explanation_output.get(
                "inferred_attack_type",
                "No Attack Type Inferred"
            )
            record["severity"] = decision_output.get("severity", "Low")
            record["recommended_action"] = decision_output.get(
                "recommended_action",
                "Log Only / No Action Required"
            )
            record["shap_explanation_included"] = (
                shap_explanation is not None
                and len(shap_explanation.get("top_features", [])) > 0
            )

        records.append(record)

        if create_logs:
            collection_log_for_event = {
                "agent": "Collection Agent",
                "dataset_source": metadata_split.iloc[i].get(
                    "dataset_source",
                    "Unknown"
                ),
                "event_id": event_id,
                "offline_dataset_only": True
            }

            incident_log = {
                "timestamp": datetime.now().isoformat(),
                "event_id": event_id,
                "dataset_split": split_name,
                "actual_binary_label": actual_label,
                "predicted_binary_label": predicted_binary_label,
                "collection_agent": collection_log_for_event,
                "processing_agent": {
                    "agent": "Processing Agent",
                    "event_id": event_id,
                    "processed_features_available": True,
                    "offline_dataset_only": True
                },
                "detection_agent": detection_output,
                "detection_aggregator": aggregator_output,
                "explanation_agent": explanation_output,
                "decision_agent": decision_output,
                "alert_agent": alert_output,
                "simulated_only": True,
                "offline_dataset_only": True
            }

            incident_logs.append(incident_log)

            log_file = os.path.join(
                LOGS_DIR,
                f"agentic_event_{event_id}.json"
            )

            with open(log_file, "w", encoding="utf-8") as file:
                json.dump(
                    make_json_safe(incident_log),
                    file,
                    indent=4
                )

    return records, incident_logs, shap_count


# -----------------------------
# 1. COLLECTION AGENT
# -----------------------------
collection_output = collection_agent(
    aws_file=AWS_FILE,
    murhcad_file=MURHCAD_FILE
)

# Handles Collection Agent returning:
# - DataFrame
# - (DataFrame, collection_log)
# - {"dataframe": df, ...}
if isinstance(collection_output, tuple):
    df = collection_output[0]

    if len(collection_output) > 1:
        collection_log = collection_output[1]
    else:
        collection_log = {
            "agent": "Collection Agent",
            "status": "Collection completed",
            "offline_dataset_only": True
        }

elif isinstance(collection_output, dict) and "dataframe" in collection_output:
    df = collection_output["dataframe"]
    collection_log = collection_output

else:
    df = collection_output
    collection_log = {
        "agent": "Collection Agent",
        "status": "Collection completed",
        "offline_dataset_only": True
    }

if not isinstance(df, pd.DataFrame):
    raise TypeError(
        f"Collection Agent must return a pandas DataFrame, but returned {type(df)}"
    )


# -----------------------------
# 2. PROCESSING AGENT
# -----------------------------
df = processing_agent(
    df=df,
    label_column=LABEL_COLUMN
)

df = balance_dataset_50_50(
    df=df,
    label_column=LABEL_COLUMN,
    max_rows=BALANCED_MAX_ROWS
)

df["event_id"] = range(1, len(df) + 1)

print("\nBalanced Agentic dataset class distribution:")
print(df[LABEL_COLUMN].value_counts())

print_leakage_checks(df)

X, y, event_ids, metadata_df = split_features_and_metadata(
    df=df,
    label_column=LABEL_COLUMN
)


# -----------------------------
# 3. TRAIN / VALIDATION / TEST SPLIT
# -----------------------------
X_train_val, X_test, y_train_val, y_test, event_id_train_val, event_id_test, metadata_train_val, metadata_test = train_test_split(
    X,
    y,
    event_ids,
    metadata_df,
    test_size=0.15,
    random_state=RANDOM_SEED,
    stratify=y
)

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

print("\nAgentic training set distribution:")
print(y_train.value_counts())

print("\nAgentic validation set distribution:")
print(y_val.value_counts())

print("\nAgentic test set distribution:")
print(y_test.value_counts())


# -----------------------------
# 4. BEHAVIORAL FREQUENCY FEATURES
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


# -----------------------------
# 5. PREPROCESSING PIPELINE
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
# 6. BEHAVIORAL MODEL COMPARISON
# -----------------------------
behavioral_models = {
    "Random Forest Behavioral Model": Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", RandomForestClassifier(
            n_estimators=25,
            max_depth=12,
            random_state=RANDOM_SEED,
            n_jobs=-1
        ))
    ]),

    "Logistic Regression Behavioral Comparison": Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("model", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1
        ))
    ])
}

behavioral_validation_results = []
trained_behavioral_models = {}
threshold_tuning_tables = {}

for model_name, model in behavioral_models.items():
    print(f"\nTraining {model_name}...")

    model.fit(X_train, y_train)
    trained_behavioral_models[model_name] = model

    val_attack_probability_for_model = get_attack_probability(
        model,
        X_val
    )

    selected_threshold_for_model, threshold_tuning_df = tune_probability_threshold(
        model_name=model_name,
        actual=y_val,
        attack_probability=val_attack_probability_for_model
    )

    threshold_tuning_tables[model_name] = threshold_tuning_df

    val_pred_for_model = predict_with_threshold(
        val_attack_probability_for_model,
        selected_threshold_for_model
    )

    metrics = evaluate(
        model_name=model_name,
        actual=y_val,
        predicted=val_pred_for_model
    )

    metrics["selected_threshold"] = selected_threshold_for_model
    behavioral_validation_results.append(metrics)

    tuning_file = os.path.join(
        RESULTS_DIR,
        f"{model_name.lower().replace(' ', '_')}_threshold_tuning.csv"
    )

    threshold_tuning_df.to_csv(tuning_file, index=False)

behavioral_validation_results_df = pd.DataFrame(
    behavioral_validation_results
).sort_values(
    by=["f1_score", "recall", "precision"],
    ascending=[False, False, False]
).reset_index(drop=True)

behavioral_validation_results_df.to_csv(
    "results/agentic_validation_behavioral_model_comparison.csv",
    index=False
)

# Keep Random Forest as the Agentic XAI-compatible behavioral model.
selected_behavioral_model_name = "Random Forest Behavioral Model"
rf_model = trained_behavioral_models[selected_behavioral_model_name]

rf_threshold = float(
    behavioral_validation_results_df[
        behavioral_validation_results_df["model"] == selected_behavioral_model_name
    ].iloc[0]["selected_threshold"]
)

# These thresholds are passed to the Behavioral Analyst Agent.
# They can be changed later if you add a separate validation grid for them.
behavioral_borderline_threshold = rf_threshold
cloud_context_threshold = max(0.10, min(0.25, rf_threshold - 0.07))

print("\nAgentic behavioral validation comparison:")
print(behavioral_validation_results_df)

print("\nSelected Agentic behavioral model:")
print(selected_behavioral_model_name)

print("\nValidation-selected RF attack threshold:")
print(rf_threshold)

print("\nBehavioral borderline threshold used:")
print(behavioral_borderline_threshold)

print("\nCloud-context threshold used:")
print(cloud_context_threshold)


# -----------------------------
# 7. TRAFFIC / ANOMALY MODEL
# -----------------------------
iso_preprocessor = clone(preprocessor)

X_train_iso = iso_preprocessor.fit_transform(X_train)
X_val_iso = iso_preprocessor.transform(X_val)
X_test_iso = iso_preprocessor.transform(X_test)

iso_model = IsolationForest(
    n_estimators=100,
    max_samples=5000,
    contamination=0.15,
    random_state=RANDOM_SEED,
    n_jobs=-1
)

iso_model.fit(X_train_iso)

iso_val_raw = iso_model.predict(X_val_iso)
iso_test_raw = iso_model.predict(X_test_iso)

iso_val_predictions = np.where(iso_val_raw == -1, "Attack", "Normal")
iso_test_predictions = np.where(iso_test_raw == -1, "Attack", "Normal")

# Higher anomaly score = more anomalous.
iso_val_anomaly_score = -iso_model.decision_function(X_val_iso)
iso_test_anomaly_score = -iso_model.decision_function(X_test_iso)

iso_val_confidence = normalize_isolation_forest_scores(iso_val_anomaly_score)
iso_test_confidence = normalize_isolation_forest_scores(iso_test_anomaly_score)


# -----------------------------
# 8. RF VALIDATION / TEST PREDICTIONS
# -----------------------------
val_rf_attack_probability = get_attack_probability(
    rf_model,
    X_val
)

test_rf_attack_probability = get_attack_probability(
    rf_model,
    X_test
)

val_rf_predictions = predict_with_threshold(
    val_rf_attack_probability,
    rf_threshold
)

test_rf_predictions = predict_with_threshold(
    test_rf_attack_probability,
    rf_threshold
)

val_rf_confidence = np.where(
    val_rf_predictions == "Attack",
    val_rf_attack_probability,
    1.0 - val_rf_attack_probability
)

test_rf_confidence = np.where(
    test_rf_predictions == "Attack",
    test_rf_attack_probability,
    1.0 - test_rf_attack_probability
)


# -----------------------------
# 9. VALIDATION AGENTIC PIPELINE
# -----------------------------
validation_shared_context = initialize_shared_context_from_training(
    metadata_train=metadata_train,
    y_train=y_train
)

validation_records, _, _ = run_detection_pipeline_for_split(
    split_name="validation",
    X_split=X_val,
    metadata_split=metadata_val,
    event_ids_split=event_id_val,
    y_split=y_val,
    rf_attack_probability=val_rf_attack_probability,
    rf_predictions=val_rf_predictions,
    rf_confidence=val_rf_confidence,
    iso_predictions=iso_val_predictions,
    iso_confidence=iso_val_confidence,
    shared_context=validation_shared_context,
    suspicious_to_attack_risk_threshold=None,
    create_logs=False,
    create_explanations=False,
    rf_model=None,
    shap_explainer=None,
    borderline_threshold=behavioral_borderline_threshold,
    cloud_context_threshold=cloud_context_threshold
)

selected_suspicious_to_attack_risk_threshold, suspicious_tuning_df = tune_suspicious_to_attack_threshold(
    validation_records=validation_records,
    y_val=y_val.reset_index(drop=True)
)

suspicious_tuning_df.to_csv(
    "results/agentic_validation_suspicious_to_attack_tuning.csv",
    index=False
)

print("\nValidation-selected Suspicious-to-Attack risk threshold:")
print(selected_suspicious_to_attack_risk_threshold)


# -----------------------------
# 10. FINAL TEST AGENTIC PIPELINE
# -----------------------------
test_shared_context = initialize_shared_context_from_training(
    metadata_train=metadata_train,
    y_train=y_train
)

shap_explainer = None

test_records, incident_logs, shap_count = run_detection_pipeline_for_split(
    split_name="test",
    X_split=X_test,
    metadata_split=metadata_test,
    event_ids_split=event_id_test,
    y_split=y_test,
    rf_attack_probability=test_rf_attack_probability,
    rf_predictions=test_rf_predictions,
    rf_confidence=test_rf_confidence,
    iso_predictions=iso_test_predictions,
    iso_confidence=iso_test_confidence,
    shared_context=test_shared_context,
    suspicious_to_attack_risk_threshold=selected_suspicious_to_attack_risk_threshold,
    create_logs=True,
    create_explanations=True,
    rf_model=rf_model,
    shap_explainer=shap_explainer,
    borderline_threshold=behavioral_borderline_threshold,
    cloud_context_threshold=cloud_context_threshold
)


# -----------------------------
# 11. FINAL EVALUATION
# -----------------------------
test_predictions_df = pd.DataFrame(test_records)

final_metrics = evaluate(
    model_name="Agentic AI + XAI",
    actual=y_test.reset_index(drop=True),
    predicted=test_predictions_df["predicted_binary_label"]
)

final_metrics["rf_attack_threshold_selected_using"] = "validation_set_only"
final_metrics["rf_attack_threshold"] = rf_threshold
final_metrics["behavioral_borderline_threshold"] = behavioral_borderline_threshold
final_metrics["cloud_context_threshold"] = cloud_context_threshold
final_metrics["suspicious_to_attack_risk_threshold_selected_using"] = "validation_set_only"
final_metrics["suspicious_to_attack_risk_threshold"] = selected_suspicious_to_attack_risk_threshold
final_metrics["test_set_used_for_threshold_tuning"] = False
final_metrics["shap_explanations_generated"] = shap_count

evaluation_results = pd.DataFrame([
    final_metrics
])


# -----------------------------
# 12. RESULT STORAGE
# -----------------------------
evaluation_results.to_csv(
    "results/agentic_xai_evaluation_results.csv",
    index=False
)

test_predictions_df["correct_or_incorrect_prediction"] = test_predictions_df.apply(
    lambda row: "Correct"
    if row["actual_binary_label"] == row["predicted_binary_label"]
    else "Incorrect",
    axis=1
)

test_predictions_df.to_csv(
    "results/agentic_xai_predictions.csv",
    index=False
)

with open("logs/agentic_all_incident_logs.json", "w", encoding="utf-8") as file:
    json.dump(
        make_json_safe(incident_logs),
        file,
        indent=4
    )


# -----------------------------
# 13. FALSE POSITIVE / FALSE NEGATIVE ANALYSIS
# -----------------------------
test_results_with_metadata = pd.concat(
    [
        metadata_test.reset_index(drop=True),
        test_predictions_df.reset_index(drop=True)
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
    "results/agentic_false_positives.csv",
    index=False
)

false_negatives_df.to_csv(
    "results/agentic_false_negatives.csv",
    index=False
)


# -----------------------------
# 14. AGENTIC BEHAVIOR ANALYSIS OUTPUTS
# -----------------------------
severity_distribution = (
    test_predictions_df["severity"].value_counts()
    if "severity" in test_predictions_df.columns
    else pd.Series(dtype=int)
)

classification_distribution = test_predictions_df[
    "agentic_classification"
].value_counts()

strongest_agent_distribution = test_predictions_df[
    "strongest_contributing_agent"
].value_counts()

agentic_behavior_summary = {
    "agentic_classification_distribution": classification_distribution.to_dict(),
    "severity_distribution": severity_distribution.to_dict(),
    "strongest_contributing_agent_distribution": strongest_agent_distribution.to_dict(),
    "shap_explanations_generated": shap_count,
    "false_positive_count": len(false_positives_df),
    "false_negative_count": len(false_negatives_df),
    "rf_attack_threshold": rf_threshold,
    "behavioral_borderline_threshold": behavioral_borderline_threshold,
    "cloud_context_threshold": cloud_context_threshold,
    "suspicious_to_attack_risk_threshold": selected_suspicious_to_attack_risk_threshold,
    "validation_only_tuning": True,
    "test_set_used_for_threshold_tuning": False
}

with open("results/agentic_behavior_summary.json", "w", encoding="utf-8") as file:
    json.dump(
        make_json_safe(agentic_behavior_summary),
        file,
        indent=4
    )


# -----------------------------
# 15. SAVE MODELS
# -----------------------------
joblib.dump(
    rf_model,
    "models/agentic_random_forest.pkl"
)

joblib.dump(
    iso_model,
    "models/agentic_isolation_forest.pkl"
)

joblib.dump(
    iso_preprocessor,
    "models/agentic_isolation_forest_preprocessor.pkl"
)

joblib.dump(
    frequency_maps,
    "models/agentic_behavioral_frequency_maps.pkl"
)


# -----------------------------
# 16. TERMINAL OUTPUT
# -----------------------------
print("\nAgentic AI + XAI model completed.")

print("\nSelected behavioral model:")
print(selected_behavioral_model_name)

print("\nValidation-selected RF attack threshold:")
print(rf_threshold)

print("\nBehavioral borderline threshold:")
print(behavioral_borderline_threshold)

print("\nCloud-context threshold:")
print(cloud_context_threshold)

print("\nValidation-selected Suspicious-to-Attack risk threshold:")
print(selected_suspicious_to_attack_risk_threshold)

print("\nFinal Overall Agentic Evaluation Result:")
print(evaluation_results)

print("\nFalse Positive Count:")
print(len(false_positives_df))

print("\nFalse Negative Count:")
print(len(false_negatives_df))

print("\nSHAP explanations generated:")
print(shap_count)

print("\nAgentic classification distribution:")
print(classification_distribution)

if len(severity_distribution) > 0:
    print("\nSeverity distribution:")
    print(severity_distribution)

print("\nExample Agentic Alerts With SHAP:")

shap_supported_logs = [
    log for log in incident_logs
    if log.get("explanation_agent", {}).get("xai_used") is True
]

diverse_logs = []
seen_attack_types = set()

for log in shap_supported_logs:
    attack_type = log.get(
        "explanation_agent",
        {}
    ).get(
        "inferred_attack_type",
        "Unknown"
    )

    if attack_type not in seen_attack_types:
        diverse_logs.append(log)
        seen_attack_types.add(attack_type)

    if len(diverse_logs) >= 5:
        break

if diverse_logs:
    for log in diverse_logs:
        alert_output = log.get("alert_agent", {})
        print(alert_output.get("alert_text", "No alert text available."))
else:
    print("No SHAP-supported alert examples were generated.")

shap_supported_logs = [
    log for log in incident_logs
    if log.get("explanation_agent", {}).get("xai_used") is True
]

if shap_supported_logs:
    for log in shap_supported_logs[:5]:
        alert_output = log.get("alert_agent", {})
        print(alert_output.get("alert_text", "No alert text available."))
else:
    print("No SHAP-supported alert examples were generated.")

    print("\nFallback Example Agentic Alerts:")
    for log in incident_logs[:5]:
        alert_output = log.get("alert_agent", {})
        print(alert_output.get("alert_text", "No alert text available."))
