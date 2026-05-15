import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


def evaluate_binary_model(
    model_name,
    actual,
    predicted,
    positive_label="Attack"
):
    """
    Evaluation Layer:
    Calculates standard IDS detection metrics.

    Used by:
    - Baseline ML IDS
    - Agentic AI + XAI IDS

    Metrics:
    - accuracy
    - precision
    - recall
    - F1-score
    - confusion matrix
    - true positives
    - true negatives
    - false positives
    - false negatives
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
            pos_label=positive_label,
            zero_division=0
        ),
        "recall": recall_score(
            actual,
            predicted,
            pos_label=positive_label,
            zero_division=0
        ),
        "f1_score": f1_score(
            actual,
            predicted,
            pos_label=positive_label,
            zero_division=0
        ),
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "confusion_matrix": cm.tolist()
    }


def evaluate_agentic_xai_behavior(predictions_df):
    """
    Evaluation Layer:
    Calculates Agentic AI + XAI-specific behavior metrics.

    This goes beyond baseline ML metrics by evaluating:
    - how often normal traffic was flagged by severity
    - severity distribution
    - attack type distribution
    - strongest contributing agent distribution
    - flagged agent combinations
    - SHAP explanation count
    """

    behavior_results = {}

    # -----------------------------
    # Normal traffic incorrectly flagged
    # -----------------------------
    normal_flagged = predictions_df[
        (predictions_df["actual_binary_label"] == "Normal")
        & (predictions_df["predicted_binary_label"] == "Attack")
    ]

    normal_flagged_by_severity = (
        normal_flagged["severity"].value_counts().to_dict()
        if "severity" in predictions_df.columns
        else {}
    )

    behavior_results["normal_flagged_low"] = normal_flagged_by_severity.get("Low", 0)
    behavior_results["normal_flagged_medium"] = normal_flagged_by_severity.get("Medium", 0)
    behavior_results["normal_flagged_high"] = normal_flagged_by_severity.get("High", 0)
    behavior_results["normal_flagged_critical"] = normal_flagged_by_severity.get("Critical", 0)

    # -----------------------------
    # Severity distribution
    # -----------------------------
    if "severity" in predictions_df.columns:
        severity_distribution = predictions_df["severity"].value_counts().to_dict()
    else:
        severity_distribution = {}

    behavior_results["severity_distribution"] = severity_distribution

    # -----------------------------
    # Agent-inferred attack type distribution
    # -----------------------------
    if "agent_inferred_attack_type" in predictions_df.columns:
        attack_type_distribution = (
            predictions_df["agent_inferred_attack_type"]
            .value_counts()
            .to_dict()
        )
    else:
        attack_type_distribution = {}

    behavior_results["attack_type_distribution"] = attack_type_distribution

    # -----------------------------
    # Strongest contributing agent distribution
    # -----------------------------
    if "strongest_contributing_agent" in predictions_df.columns:
        strongest_agent_distribution = (
            predictions_df["strongest_contributing_agent"]
            .value_counts()
            .to_dict()
        )
    else:
        strongest_agent_distribution = {}

    behavior_results["strongest_agent_distribution"] = strongest_agent_distribution

    # -----------------------------
    # Flagged agent combination distribution
    # -----------------------------
    if "flagged_agents" in predictions_df.columns:
        flagged_agent_distribution = (
            predictions_df["flagged_agents"]
            .fillna("None")
            .value_counts()
            .to_dict()
        )
    else:
        flagged_agent_distribution = {}

    behavior_results["flagged_agent_distribution"] = flagged_agent_distribution

    # -----------------------------
    # SHAP explanation count
    # -----------------------------
    if "shap_available" in predictions_df.columns:
        shap_explanations_generated = int(
            predictions_df["shap_available"].astype(bool).sum()
        )
    else:
        shap_explanations_generated = 0

    behavior_results["shap_explanations_generated"] = shap_explanations_generated

    return behavior_results


def evaluate_agentic_xai_model(predictions_df):
    """
    Evaluation Layer:
    Combines standard IDS metrics with Agentic AI + XAI behavior metrics.

    Input:
    predictions_df must include:
    - actual_binary_label
    - predicted_binary_label

    Optional Agentic/XAI columns:
    - severity
    - agent_inferred_attack_type
    - strongest_contributing_agent
    - flagged_agents
    - shap_available
    """

    actual = predictions_df["actual_binary_label"]
    predicted = predictions_df["predicted_binary_label"]

    standard_metrics = evaluate_binary_model(
        model_name="Agentic AI + XAI",
        actual=actual,
        predicted=predicted
    )

    agentic_behavior = evaluate_agentic_xai_behavior(predictions_df)

    combined_results = {
        **standard_metrics,
        **agentic_behavior
    }

    return pd.DataFrame([combined_results])


def evaluate_baseline_model(actual, predicted):
    """
    Evaluation Layer:
    Evaluates the baseline ML IDS using standard IDS metrics only.
    """

    baseline_results = evaluate_binary_model(
        model_name="Random Forest Baseline",
        actual=actual,
        predicted=predicted
    )

    return pd.DataFrame([baseline_results])