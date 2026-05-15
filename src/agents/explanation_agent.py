def _safe_str(value):
    """
    Safely converts a value to lowercase string.
    """

    try:
        return str(value).lower()
    except Exception:
        return ""


def _row_to_text(row):
    """
    Converts a row-like object into lowercase searchable text.
    """

    if row is None:
        return ""

    try:
        return " ".join([str(value).lower() for value in row.values])
    except Exception:
        return str(row).lower()


def _contains_any(text, patterns):
    """
    Checks whether any pattern appears in text.
    """

    return any(pattern in text for pattern in patterns)


def _unique_list(items):
    """
    Returns unique list items while preserving order.
    """

    seen = set()
    output = []

    for item in items:
        item = str(item)

        if item not in seen:
            seen.add(item)
            output.append(item)

    return output


def _clean_feature_name(feature_name):
    """
    Converts encoded/raw feature names into readable explanation categories.
    """

    feature = str(feature_name)

    feature = feature.replace("num__", "")
    feature = feature.replace("cat__", "")

    lowered = feature.lower()

    if "cloud_privilege_activity_score" in lowered:
        return "cloud privilege activity score"

    if "cloud_high_risk_activity_score" in lowered:
        return "cloud high-risk activity score"

    if "is_iam_event" in lowered:
        return "IAM-related event indicator"

    if "is_policy_event" in lowered:
        return "policy activity indicator"

    if "is_role_event" in lowered:
        return "role activity indicator"

    if "is_privilege_event" in lowered:
        return "privilege activity indicator"

    if "is_user_management_event" in lowered:
        return "user/account management indicator"

    if "is_access_key_event" in lowered:
        return "access key activity indicator"

    if "is_console_login_event" in lowered:
        return "console login activity indicator"

    if "is_resource_creation_event" in lowered:
        return "resource creation activity indicator"

    if "is_resource_deletion_event" in lowered:
        return "resource deletion activity indicator"

    if "is_denied_or_failed_event" in lowered:
        return "denied or failed access indicator"

    if "is_recon_or_scan_event" in lowered:
        return "reconnaissance or scanning indicator"

    if "frequency" in lowered and (
        "sourceip" in lowered
        or "sourceipaddress" in lowered
        or "src_ip" in lowered
    ):
        return "source IP frequency"

    if "is_rare" in lowered and (
        "sourceip" in lowered
        or "sourceipaddress" in lowered
        or "src_ip" in lowered
    ):
        return "rare source IP behavior"

    if "frequency" in lowered and (
        "user" in lowered
        or "account" in lowered
        or "principal" in lowered
    ):
        return "user/account frequency"

    if "is_rare" in lowered and (
        "user" in lowered
        or "account" in lowered
        or "principal" in lowered
    ):
        return "rare user/account behavior"

    if "frequency" in lowered and (
        "dst" in lowered
        or "destination" in lowered
    ):
        return "destination frequency"

    if "is_rare" in lowered and (
        "dst" in lowered
        or "destination" in lowered
    ):
        return "rare destination behavior"

    if "eventname" in lowered or "event_name" in lowered:
        return "AWS event name"

    if "eventsource" in lowered or "event_source" in lowered:
        return "AWS event source"

    if "awsregion" in lowered or "region" in lowered:
        return "AWS region"

    if "eventtime" in lowered or "timestamp" in lowered or "time" in lowered:
        return "event time"

    if (
        "sourceipaddress" in lowered
        or "source_ip" in lowered
        or "src_ip" in lowered
        or "srcip" in lowered
    ):
        return "source IP behavior"

    if (
        "useridentity" in lowered
        or "username" in lowered
        or "user_name" in lowered
    ):
        return "user identity/account behavior"

    if "requestparameters" in lowered:
        return "request parameter behavior"

    if "responseelements" in lowered:
        return "response element behavior"

    if "readonly" in lowered:
        return "read/write activity behavior"

    if "recipientaccountid" in lowered or "account" in lowered:
        return "account activity"

    if "protocol" in lowered:
        return "protocol behavior"

    if "port" in lowered:
        return "port behavior"

    if "bytes" in lowered or "packet" in lowered:
        return "traffic volume behavior"

    if "country" in lowered or "geo" in lowered or "location" in lowered:
        return "location/geographic behavior"

    if "_" in feature and len(feature) > 45:
        return feature[:45] + "..."

    return feature


def _summarize_shap(shap_explanation):
    """
    Converts raw SHAP explanation into a readable summary.
    """

    if not shap_explanation:
        return {
            "shap_available": False,
            "summary": "SHAP explanation was not generated for this event.",
            "top_features": []
        }

    top_features = shap_explanation.get("top_features", [])

    cleaned_features = []

    for feature in top_features:
        raw_feature_name = feature.get("feature", "Unknown feature")
        clean_name = _clean_feature_name(raw_feature_name)

        shap_value = feature.get("shap_value", 0.0)
        direction = feature.get("direction", "unknown direction")

        cleaned_features.append({
            "feature": clean_name,
            "raw_feature": raw_feature_name,
            "shap_value": round(float(shap_value), 6),
            "direction": direction
        })

    if cleaned_features:
        summary_parts = []

        for item in cleaned_features[:3]:
            summary_parts.append(
                f"{item['feature']} pushed the model {item['direction']}"
            )

        summary = "; ".join(summary_parts) + "."
    else:
        summary = "SHAP explanation was generated, but no top features were available."

    return {
        "shap_available": True,
        "method": shap_explanation.get("method", "SHAP"),
        "scope": shap_explanation.get("scope", "local event-level explanation"),
        "summary": summary,
        "top_features": cleaned_features
    }


def _infer_attack_type(row, aggregator_output):
    """
    Infers likely attack type from event text, agent evidence, and aggregator output.
    """

    row_text = _row_to_text(row)

    evidence_text = " ".join(
        aggregator_output.get("key_evidence", [])
    ).lower()

    triggered_rule = _safe_str(
        aggregator_output.get("triggered_rule", "")
    )

    combined_text = " ".join([
        row_text,
        evidence_text,
        triggered_rule
    ])

    support_summary = aggregator_output.get("support_summary", {})

    behavioral_privilege_context = support_summary.get(
        "behavioral_privilege_misuse_context",
        False
    )

    behavioral_cloud_privilege_context = support_summary.get(
        "behavioral_cloud_privilege_context",
        False
    )

    behavioral_cloud_high_risk_context = support_summary.get(
        "behavioral_cloud_high_risk_context",
        False
    )

    threat_cloud_action_count = support_summary.get(
        "threat_cloud_action_count",
        0
    )

    threat_suspicious_combo_used = support_summary.get(
        "threat_suspicious_combo_used",
        False
    )

    if _contains_any(
        combined_text,
        [
            "failed login",
            "loginfailure",
            "consolelogin failure",
            "authentication failure",
            "failed authentication",
            "accessdenied",
            "access denied",
            "unauthorized",
            "invalid password",
            "invalid credential",
            "denied access"
        ]
    ):
        return "Brute Force / Unauthorized Access"

        if _contains_any(
        combined_text,
        [
            "createaccesskey",
            "deleteaccesskey",
            "updateaccesskey",
            "listaccesskeys",
            "accesskey",
            "access key"
        ]
    ):
            return "Access Key Abuse"

    if _contains_any(
        combined_text,
        [
            "putuserpolicy",
            "putrolepolicy",
            "attachuserpolicy",
            "attachrolepolicy",
            "detachuserpolicy",
            "detachrolepolicy",
            "createpolicy",
            "deletepolicy",
            "setdefaultpolicyversion",
            "policy"
        ]
    ):
        return "IAM Policy Manipulation"

    if _contains_any(
        combined_text,
        [
            "assumerole",
            "createrole",
            "deleterole",
            "attachrolepolicy",
            "putrolepolicy",
            "admin",
            "administrator",
            "root",
            "privilege escalation",
            "privilege",
            "permission"
        ]
    ):
        return "Privilege Escalation / Role Abuse"

    if _contains_any(
        combined_text,
        [
            "createuser",
            "deleteuser",
            "updateuser",
            "addusertogroup",
            "removeuserfromgroup",
            "loginprofile",
            "password"
        ]
    ):
        return "Suspicious User / Account Management"

    if (
        behavioral_privilege_context
        or behavioral_cloud_privilege_context
        or threat_cloud_action_count >= 1
        or threat_suspicious_combo_used
        or _contains_any(
            combined_text,
            [
                "iam",
                "identity",
                "accessmanagement",
                "role",
                "policy",
                "permission",
                "privilege"
            ]
        )
    ):
        return "Privilege Misuse / IAM Abuse"

    if _contains_any(
        combined_text,
        [
            "delete",
            "terminate",
            "disable",
            "remove",
            "revoke",
            "detach",
            "stopinstances",
            "stop instance",
            "destroy",
            "shutdown"
        ]
    ):
        return "Destructive Cloud Activity"

    if _contains_any(
        combined_text,
        [
            "scan",
            "probe",
            "recon",
            "enumerate",
            "list",
            "describe",
            "nmap",
            "portsweep",
            "ipsweep"
        ]
    ):
        return "Reconnaissance / Scanning"

    if _contains_any(
        combined_text,
        [
            "malware",
            "exploit",
            "payload",
            "shell",
            "command execution",
            "backdoor",
            "cowrie",
            "dionaea",
            "sentrypeer",
            "honeypot"
        ]
    ):
        return "Malware / Exploitation Attempt"

    flagged_agents = aggregator_output.get("flagged_agents", [])

    if (
        "Traffic Analysis Agent" in flagged_agents
        and len(flagged_agents) == 1
    ):
        return "Network / Traffic Anomaly"

    if (
        support_summary.get("behavioral_support", False)
        or behavioral_cloud_high_risk_context
    ):
        return "Behavioral Cloud Intrusion"

    if support_summary.get("threat_intelligence_support", False):
        return "Threat Intelligence Match"

    return "No Attack Type Inferred"


def _build_shap_statement(shap_summary):
    if not shap_summary.get("shap_available"):
        return (
            " SHAP attribution was not available for this event, so the explanation "
            "is based on agent evidence, risk scoring, triggered rules, and cloud/security context."
        )

    top_features = shap_summary.get("top_features", [])

    attack_features = [
        item["feature"]
        for item in top_features
        if "attack" in item.get("direction", "").lower()
    ]

    normal_features = [
        item["feature"]
        for item in top_features
        if "normal" in item.get("direction", "").lower()
    ]

    statement = (
        " SHAP attribution was used for this event. "
        "SHAP showed which features most influenced the Random Forest Behavioral Analyst model. "
    )

    if attack_features:
        statement += (
            "The features most associated with pushing this prediction toward Attack were "
            + ", ".join(attack_features[:3])
            + ". "
        )

    if normal_features:
        statement += (
            "The features most associated with pushing this prediction toward Normal were "
            + ", ".join(normal_features[:3])
            + ". "
        )

    statement += (
        "SHAP explains model influence, not whether each feature is automatically malicious."
    )

    return statement

def _build_explanation_summary(
    aggregator_output,
    attack_type,
    shap_summary
):
    """
    Creates a readable explanation paragraph.
    """

    classification = aggregator_output.get(
        "final_classification",
        "Unknown"
    )

    triggered_rule = aggregator_output.get(
        "triggered_rule",
        "No rule was provided"
    )

    risk_score = aggregator_output.get(
        "risk_score",
        0
    )

    confidence = aggregator_output.get(
        "confidence_score",
        0.0
    )

    strongest_agent = aggregator_output.get(
        "strongest_contributing_agent",
        "Unknown Agent"
    )

    flagged_agents = aggregator_output.get(
        "flagged_agents",
        []
    )

    key_evidence = aggregator_output.get(
        "key_evidence",
        []
    )

    if flagged_agents:
        flagged_agent_text = ", ".join(flagged_agents)
    else:
        flagged_agent_text = "no detection agents"

    if key_evidence:
        evidence_text = "; ".join(key_evidence[:3])
    else:
        evidence_text = "No strong suspicious evidence was produced."

    explanation = (
        f"The event was classified as {classification} because {triggered_rule}. "
        f"The strongest contributing source was the {strongest_agent}. "
        f"Key evidence included {evidence_text}. "
        f"The model assigned a risk score of {risk_score} and confidence of "
        f"{round(float(confidence), 4)}. "
        f"Flagged agents: {flagged_agent_text}. "
        f"This supports the inferred attack type: {attack_type}."
    )

    explanation += _build_shap_statement(shap_summary)

    return explanation

def generate_shap_explanation(
    model,
    X_row,
    shap_explainer=None,
    max_features=5
):
    """
    Explanation Agent:
    Generates local event-level SHAP feature attribution for one event.
    """

    if model is None or X_row is None:
        return None

    try:
        import shap
        import numpy as np

        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["model"]

        transformed_row = preprocessor.transform(X_row)

        if hasattr(transformed_row, "toarray"):
            transformed_row = transformed_row.toarray()

        feature_names = preprocessor.get_feature_names_out()

        if shap_explainer is None:
            shap_explainer = shap.TreeExplainer(classifier)

        shap_values = shap_explainer.shap_values(transformed_row)

        class_labels = list(classifier.classes_)

        if "Attack" in class_labels:
            attack_index = class_labels.index("Attack")
        else:
            attack_index = 1

        if isinstance(shap_values, list):
            values = shap_values[attack_index][0]
        else:
            values = shap_values

            if len(values.shape) == 3:
                values = values[0, :, attack_index]
            elif len(values.shape) == 2:
                values = values[0]
            else:
                values = values.flatten()

        values = np.array(values).flatten()

        if len(values) != len(feature_names):
            print(
                f"SHAP skipped: value length {len(values)} does not match "
                f"feature length {len(feature_names)}."
            )
            return None

        top_indices = np.argsort(np.abs(values))[-max_features:][::-1]

        top_features = []

        for idx in top_indices:
            shap_value = float(values[idx])

            top_features.append({
                "feature": str(feature_names[idx]),
                "shap_value": shap_value,
                "direction": (
                    "toward Attack"
                    if shap_value > 0
                    else "toward Normal"
                )
            })

        return {
            "method": "SHAP TreeExplainer",
            "scope": "local event-level explanation",
            "top_features": top_features
        }

    except Exception as error:
        print(f"SHAP failed for event. Error: {error}")
        return None


def explanation_agent(
    row=None,
    aggregator_output=None,
    shap_explanation=None
):
    """
    Explanation Agent:
    Produces human-readable explanations for Agentic AI + XAI IDS decisions.
    """

    if aggregator_output is None:
        aggregator_output = {}

    classification = aggregator_output.get(
        "final_classification",
        "Unknown"
    )

    confidence_score = aggregator_output.get(
        "confidence_score",
        0.0
    )

    risk_score = aggregator_output.get(
        "risk_score",
        0
    )

    triggered_rule = aggregator_output.get(
        "triggered_rule",
        "No triggered rule available"
    )

    key_evidence = aggregator_output.get(
        "key_evidence",
        []
    )

    key_evidence = _unique_list(key_evidence)

    support_summary = aggregator_output.get(
        "support_summary",
        {}
    )

    flagged_agents = aggregator_output.get(
        "flagged_agents",
        []
    )

    strongest_contributing_agent = aggregator_output.get(
        "strongest_contributing_agent",
        "Unknown Agent"
    )

    attack_type = _infer_attack_type(
        row=row,
        aggregator_output=aggregator_output
    )

    shap_summary = _summarize_shap(
        shap_explanation=shap_explanation
    )

    explanation_summary = _build_explanation_summary(
        aggregator_output=aggregator_output,
        attack_type=attack_type,
        shap_summary=shap_summary
    )

    if classification == "Attack":
        analyst_reason = (
            "The event was treated as an attack because the detection agents "
            "found strong or mutually supporting suspicious evidence."
        )

    elif classification == "Suspicious":
        analyst_reason = (
            "The event was treated as suspicious because one or more detection "
            "signals require analyst review, but the evidence was not strong "
            "enough to automatically classify it as an attack."
        )

    elif classification == "Normal":
        analyst_reason = (
            "The event was treated as normal because the detection agents did "
            "not find enough suspicious evidence to escalate it."
        )

    else:
        analyst_reason = (
            "The system could not determine a clear classification reason."
        )

    cloud_context_notes = []

    if support_summary.get("behavioral_cloud_privilege_context", False):
        cloud_context_notes.append(
            "Cloud/IAM privilege context was observed."
        )

    if support_summary.get("behavioral_cloud_high_risk_context", False):
        cloud_context_notes.append(
            "High-risk cloud behavior indicators were observed."
        )

    if support_summary.get("behavioral_privilege_misuse_context", False):
        cloud_context_notes.append(
            "Privilege misuse context contributed to the analysis."
        )

    if support_summary.get("threat_suspicious_combo_used", False):
        cloud_context_notes.append(
            "Threat indicators appeared in a suspicious cloud/IAM combination."
        )

    if support_summary.get("traffic_only", False):
        cloud_context_notes.append(
            "The alert was traffic-only, so it was kept as analyst-review evidence rather than automatic attack confirmation."
        )

    if support_summary.get("threat_only", False):
        cloud_context_notes.append(
            "The alert was threat-intelligence-only, so it was kept as analyst-review evidence rather than automatic attack confirmation."
        )

    cloud_context_notes = _unique_list(cloud_context_notes)

    return {
        "agent": "Explanation Agent",
        "final_classification_explained": classification,
        "confidence_score_explained": round(float(confidence_score), 4),
        "risk_score_explained": risk_score,
        "inferred_attack_type": attack_type,
        "triggered_rule": triggered_rule,
        "strongest_contributing_agent": strongest_contributing_agent,
        "flagged_agents": flagged_agents,
        "analyst_reason": analyst_reason,
        "explanation_summary": explanation_summary,
        "key_evidence": key_evidence,
        "cloud_context_notes": cloud_context_notes,
        "shap_explanation": shap_summary,
        "xai_used": shap_summary.get("shap_available", False),
        "xai_method": shap_summary.get("method", "None"),
        "explanation_scope": (
            "event-level explanation"
            if shap_summary.get("shap_available", False)
            else "agent-evidence explanation"
        ),
        "model_transparency_note": (
            "This explanation combines agent evidence, risk scoring, triggered rules, "
            "cloud/IAM context, and SHAP feature attribution when available."
        ),
        "limitations": [
            "The explanation is generated from offline dataset records.",
            "The inferred attack type is based on observable evidence and agent outputs, not live investigation.",
            "SHAP explanations are generated only for selected alert-style events to control runtime.",
            "This system does not perform real containment or live cloud response."
        ],
        "sent_to": "Decision Agent / Alert Agent",
        "offline_dataset_only": True,
        "simulated_only": True
    }