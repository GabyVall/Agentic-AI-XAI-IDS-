def _row_contains_any(row, patterns):
    """
    Safely checks whether any pattern appears in the row text.
    """

    if row is None:
        return False

    try:
        row_text = " ".join([str(value).lower() for value in row.values])
    except Exception:
        row_text = str(row).lower()

    return any(pattern in row_text for pattern in patterns)


def _get_row_value(row, key, default=0):
    """
    Safely gets a value from a row-like object.
    """

    if row is None:
        return default

    try:
        return row.get(key, default)
    except Exception:
        return default


def _safe_float(value, default=None):
    """
    Safely converts a value to float.
    """

    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value, default=0):
    """
    Safely converts a value to int.
    """

    try:
        return int(float(value))
    except Exception:
        return default


def behavioral_analyst_agent(
    rf_prediction,
    rf_confidence,
    rf_attack_probability=None,
    row=None,
    borderline_threshold=0.25,
    cloud_context_threshold=0.18
):
    """
    Behavioral Analyst Agent:
    Analyzes user/account/cloud behavior using the supervised ML output.

    Responsibilities:
    - interpret the supervised ML prediction
    - analyze user, account, cloud API, access, and IAM behavior
    - preserve borderline ML attack probability as Suspicious
    - use cloud/IAM behavior indicators to reduce missed privilege misuse attacks
    - support validation-tuned thresholds when passed by the main Agentic pipeline
    - return standardized output for the Detection Aggregator

    Prototype note:
    This agent analyzes offline dataset records only.
    It does not monitor live users, accounts, or cloud services.
    """

    # -----------------------------
    # SAFE CONFIDENCE CONVERSION
    # -----------------------------
    confidence = _safe_float(rf_confidence, default=0.0)
    confidence = max(0.0, min(1.0, confidence))

    # -----------------------------
    # SAFE ATTACK PROBABILITY CONVERSION
    # -----------------------------
    if rf_attack_probability is not None:
        attack_probability = _safe_float(rf_attack_probability, default=None)
    else:
        attack_probability = None

    if attack_probability is not None:
        attack_probability = max(0.0, min(1.0, attack_probability))

    # -----------------------------
    # SAFE THRESHOLD CONVERSION
    # -----------------------------
    borderline_threshold = _safe_float(
        borderline_threshold,
        default=0.25
    )

    cloud_context_threshold = _safe_float(
        cloud_context_threshold,
        default=0.18
    )

    borderline_threshold = max(0.0, min(1.0, borderline_threshold))
    cloud_context_threshold = max(0.0, min(1.0, cloud_context_threshold))

    # -----------------------------
    # CLOUD/IAM CONTEXT
    # -----------------------------
    cloud_privilege_score = _safe_int(
        _get_row_value(row, "cloud_privilege_activity_score", 0),
        default=0
    )

    cloud_high_risk_score = _safe_int(
        _get_row_value(row, "cloud_high_risk_activity_score", 0),
        default=0
    )

    cloud_feature_flags = {
        "is_iam_event": _safe_int(_get_row_value(row, "is_iam_event", 0), 0),
        "is_policy_event": _safe_int(_get_row_value(row, "is_policy_event", 0), 0),
        "is_role_event": _safe_int(_get_row_value(row, "is_role_event", 0), 0),
        "is_privilege_event": _safe_int(_get_row_value(row, "is_privilege_event", 0), 0),
        "is_user_management_event": _safe_int(_get_row_value(row, "is_user_management_event", 0), 0),
        "is_access_key_event": _safe_int(_get_row_value(row, "is_access_key_event", 0), 0),
        "is_console_login_event": _safe_int(_get_row_value(row, "is_console_login_event", 0), 0),
        "is_resource_creation_event": _safe_int(_get_row_value(row, "is_resource_creation_event", 0), 0),
        "is_resource_deletion_event": _safe_int(_get_row_value(row, "is_resource_deletion_event", 0), 0),
        "is_denied_or_failed_event": _safe_int(_get_row_value(row, "is_denied_or_failed_event", 0), 0),
        "is_recon_or_scan_event": _safe_int(_get_row_value(row, "is_recon_or_scan_event", 0), 0)
    }

    iam_context_patterns = [
        "iam",
        "identity",
        "accessmanagement",
        "assumerole",
        "role",
        "policy",
        "permission",
        "accesskey",
        "access key",
        "createaccesskey",
        "deleteaccesskey",
        "updateaccesskey",
        "putuserpolicy",
        "putrolepolicy",
        "attachuserpolicy",
        "attachrolepolicy",
        "detachuserpolicy",
        "detachrolepolicy",
        "createuser",
        "deleteuser",
        "createrole",
        "deleterole",
        "root",
        "admin",
        "administrator",
        "privilege"
    ]

    high_risk_patterns = [
        "denied",
        "accessdenied",
        "access denied",
        "unauthorized",
        "failed",
        "failure",
        "invalid",
        "delete",
        "terminate",
        "disable",
        "remove",
        "revoke",
        "detach",
        "stopinstances",
        "stop",
        "createaccesskey",
        "putuserpolicy",
        "putrolepolicy",
        "attachuserpolicy",
        "attachrolepolicy",
        "assumerole"
    ]

    has_iam_context = (
        cloud_privilege_score > 0
        or cloud_feature_flags["is_iam_event"] == 1
        or cloud_feature_flags["is_policy_event"] == 1
        or cloud_feature_flags["is_role_event"] == 1
        or cloud_feature_flags["is_privilege_event"] == 1
        or cloud_feature_flags["is_access_key_event"] == 1
        or _row_contains_any(row, iam_context_patterns)
    )

    has_high_risk_context = (
        cloud_high_risk_score > 0
        or cloud_feature_flags["is_denied_or_failed_event"] == 1
        or cloud_feature_flags["is_resource_deletion_event"] == 1
        or cloud_feature_flags["is_user_management_event"] == 1
        or cloud_feature_flags["is_access_key_event"] == 1
        or _row_contains_any(row, high_risk_patterns)
    )

    has_privilege_misuse_context = (
        has_iam_context
        and (
            cloud_feature_flags["is_access_key_event"] == 1
            or cloud_feature_flags["is_policy_event"] == 1
            or cloud_feature_flags["is_role_event"] == 1
            or cloud_feature_flags["is_privilege_event"] == 1
            or _row_contains_any(
                row,
                [
                    "assumerole",
                    "createaccesskey",
                    "attachuserpolicy",
                    "attachrolepolicy",
                    "putuserpolicy",
                    "putrolepolicy",
                    "admin",
                    "root",
                    "privilege"
                ]
            )
        )
    )

    # -----------------------------
    # STRONG ATTACK SIGNAL
    # -----------------------------
    if rf_prediction == "Attack":
        return {
            "agent": "Behavioral Analyst Agent",
            "flagged": True,
            "signal_strength": "strong",
            "confidence": confidence,
            "attack_probability": attack_probability,
            "borderline_threshold_used": borderline_threshold,
            "cloud_context_threshold_used": cloud_context_threshold,
            "cloud_privilege_context": has_iam_context,
            "cloud_high_risk_context": has_high_risk_context,
            "privilege_misuse_context": has_privilege_misuse_context,
            "cloud_privilege_activity_score": cloud_privilege_score,
            "cloud_high_risk_activity_score": cloud_high_risk_score,
            "cloud_feature_flags": cloud_feature_flags,
            "decision": "Attack",
            "evidence": [
                "Primary supervised ML detector classified the event as Attack",
                "Behavioral/cloud activity pattern matched attack behavior"
            ],
            "feature_focus": [
                "user/account behavior",
                "access behavior",
                "cloud API activity",
                "IAM or privilege activity",
                "event metadata",
                "behavioral frequency features",
                "cloud/IAM behavior indicators"
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # STANDARD BORDERLINE SUSPICIOUS SIGNAL
    # -----------------------------
    if (
        attack_probability is not None
        and attack_probability >= borderline_threshold
    ):
        evidence = [
            "Primary supervised ML detector produced a borderline Attack probability",
            "Behavioral/cloud activity pattern requires analyst review"
        ]

        if has_iam_context:
            evidence.append(
                "Cloud/IAM context was present in the event"
            )

        if has_high_risk_context:
            evidence.append(
                "High-risk cloud behavior indicators were present"
            )

        return {
            "agent": "Behavioral Analyst Agent",
            "flagged": True,
            "signal_strength": "borderline",
            "confidence": attack_probability,
            "attack_probability": attack_probability,
            "borderline_threshold_used": borderline_threshold,
            "cloud_context_threshold_used": cloud_context_threshold,
            "cloud_privilege_context": has_iam_context,
            "cloud_high_risk_context": has_high_risk_context,
            "privilege_misuse_context": has_privilege_misuse_context,
            "cloud_privilege_activity_score": cloud_privilege_score,
            "cloud_high_risk_activity_score": cloud_high_risk_score,
            "cloud_feature_flags": cloud_feature_flags,
            "decision": "Suspicious",
            "evidence": evidence,
            "feature_focus": [
                "user/account behavior",
                "access behavior",
                "cloud API activity",
                "IAM or privilege activity",
                "event metadata",
                "behavioral frequency features",
                "cloud/IAM behavior indicators"
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # CLOUD/IAM-ASSISTED LOW-PROBABILITY SUSPICIOUS SIGNAL
    # -----------------------------
    # This targets false negatives where privilege misuse or IAM abuse has low ML probability.
    # It does NOT automatically classify as Attack; it preserves the event as Suspicious.
    if (
        attack_probability is not None
        and attack_probability >= cloud_context_threshold
        and has_iam_context
        and has_high_risk_context
    ):
        return {
            "agent": "Behavioral Analyst Agent",
            "flagged": True,
            "signal_strength": "cloud_context_borderline",
            "confidence": max(attack_probability, 0.30),
            "attack_probability": attack_probability,
            "borderline_threshold_used": borderline_threshold,
            "cloud_context_threshold_used": cloud_context_threshold,
            "cloud_privilege_context": has_iam_context,
            "cloud_high_risk_context": has_high_risk_context,
            "privilege_misuse_context": has_privilege_misuse_context,
            "cloud_privilege_activity_score": cloud_privilege_score,
            "cloud_high_risk_activity_score": cloud_high_risk_score,
            "cloud_feature_flags": cloud_feature_flags,
            "decision": "Suspicious",
            "evidence": [
                "Low-to-borderline ML Attack probability combined with cloud/IAM risk indicators",
                "Cloud privilege, IAM, or access behavior requires analyst review"
            ],
            "feature_focus": [
                "user/account behavior",
                "access behavior",
                "cloud API activity",
                "IAM or privilege activity",
                "cloud security behavior indicators",
                "behavioral frequency features"
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # PRIVILEGE MISUSE CONTEXT ONLY
    # -----------------------------
    # This keeps strong IAM context visible to the Aggregator without creating excessive Attack predictions.
    # It remains unflagged unless probability or high-risk evidence is strong enough.
    if has_privilege_misuse_context:
        return {
            "agent": "Behavioral Analyst Agent",
            "flagged": False,
            "signal_strength": "iam_context_observed",
            "confidence": confidence,
            "attack_probability": attack_probability,
            "borderline_threshold_used": borderline_threshold,
            "cloud_context_threshold_used": cloud_context_threshold,
            "cloud_privilege_context": has_iam_context,
            "cloud_high_risk_context": has_high_risk_context,
            "privilege_misuse_context": has_privilege_misuse_context,
            "cloud_privilege_activity_score": cloud_privilege_score,
            "cloud_high_risk_activity_score": cloud_high_risk_score,
            "cloud_feature_flags": cloud_feature_flags,
            "decision": "Normal",
            "evidence": [
                "IAM or privilege-related context was observed, but ML probability was below the suspicious threshold"
            ],
            "feature_focus": [
                "user/account behavior",
                "access behavior",
                "cloud API activity",
                "IAM or privilege activity",
                "behavioral frequency features",
                "cloud/IAM behavior indicators"
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # NORMAL SIGNAL
    # -----------------------------
    return {
        "agent": "Behavioral Analyst Agent",
        "flagged": False,
        "signal_strength": "normal",
        "confidence": confidence,
        "attack_probability": attack_probability,
        "borderline_threshold_used": borderline_threshold,
        "cloud_context_threshold_used": cloud_context_threshold,
        "cloud_privilege_context": has_iam_context,
        "cloud_high_risk_context": has_high_risk_context,
        "privilege_misuse_context": has_privilege_misuse_context,
        "cloud_privilege_activity_score": cloud_privilege_score,
        "cloud_high_risk_activity_score": cloud_high_risk_score,
        "cloud_feature_flags": cloud_feature_flags,
        "decision": "Normal",
        "evidence": [
            "Primary supervised ML detector classified the event as Normal"
        ],
        "feature_focus": [
            "user/account behavior",
            "access behavior",
            "cloud API activity",
            "IAM or privilege activity when available",
            "event metadata",
            "behavioral frequency features",
            "cloud/IAM behavior indicators"
        ],
        "offline_dataset_only": True
    }