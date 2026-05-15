def _safe_float(value, default=0.0):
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


def _safe_bool(value):
    """
    Safely converts a value to boolean.
    """

    return bool(value)


def _unique_list(items):
    """
    Returns unique items while preserving order.
    """

    seen = set()
    output = []

    for item in items:
        item = str(item)

        if item not in seen:
            seen.add(item)
            output.append(item)

    return output


def detection_aggregator(
    traffic_output,
    behavioral_output,
    threat_output,
    attack_risk_threshold=65,
    borderline_attack_risk_threshold=70,
    traffic_risk_weight=12,
    threat_only_risk_cap=49,
    traffic_only_risk_cap=45
):
    """
    Detection Aggregator:
    Combines outputs from the Traffic Analysis Agent,
    Behavioral Analyst Agent, and Threat Intelligence Agent.

    Responsibilities:
    - combine sub-agent outputs
    - calculate confidence score
    - calculate risk score
    - determine final Agentic classification: Normal / Suspicious / Attack
    - support validation-tuned risk thresholds when passed by the main pipeline
    - reduce false positives from weak traffic-only or threat-only alerts
    - use Behavioral Analyst output as the strongest supervised ML signal
    - preserve cloud/IAM context for explanation and risk scoring
    - preserve explanation-ready evidence
    - identify strongest contributing agent

    Prototype note:
    This aggregator works on offline dataset records only.
    It does not perform live blocking, live containment, or production response.
    """

    # -----------------------------
    # SAFE DEFAULT OUTPUTS
    # -----------------------------
    if traffic_output is None:
        traffic_output = {
            "agent": "Traffic Analysis Agent",
            "flagged": False,
            "confidence": 0.0,
            "decision": "No traffic output available",
            "evidence": []
        }

    if behavioral_output is None:
        behavioral_output = {
            "agent": "Behavioral Analyst Agent",
            "flagged": False,
            "signal_strength": "normal",
            "confidence": 0.0,
            "attack_probability": None,
            "decision": "No behavioral output available",
            "evidence": []
        }

    if threat_output is None:
        threat_output = {
            "agent": "Threat Intelligence Agent",
            "flagged": False,
            "confidence": 0.0,
            "decision": "No threat intelligence output available",
            "evidence": [],
            "strong_indicator_count": 0,
            "cloud_action_indicator_count": 0,
            "suspicious_combo_used": False
        }

    agent_outputs = [
        traffic_output,
        behavioral_output,
        threat_output
    ]

    # -----------------------------
    # FLAGGED AGENT SUMMARY
    # -----------------------------
    flagged_agents = [
        output.get("agent", "Unknown Agent")
        for output in agent_outputs
        if output.get("flagged") is True
    ]

    flagged_agent_count = len(flagged_agents)

    has_traffic_support = "Traffic Analysis Agent" in flagged_agents
    has_behavioral_support = "Behavioral Analyst Agent" in flagged_agents
    has_threat_support = "Threat Intelligence Agent" in flagged_agents

    traffic_only = (
        has_traffic_support
        and not has_behavioral_support
        and not has_threat_support
    )

    behavioral_only = (
        has_behavioral_support
        and not has_traffic_support
        and not has_threat_support
    )

    threat_only = (
        has_threat_support
        and not has_behavioral_support
        and not has_traffic_support
    )

    # -----------------------------
    # BEHAVIORAL SIGNAL DETAILS
    # -----------------------------
    behavioral_signal_strength = behavioral_output.get(
        "signal_strength",
        "normal"
    )

    behavioral_is_strong = behavioral_signal_strength == "strong"
    behavioral_is_borderline = behavioral_signal_strength == "borderline"
    behavioral_is_cloud_context = behavioral_signal_strength == "cloud_context_borderline"
    behavioral_is_iam_context_observed = behavioral_signal_strength == "iam_context_observed"

    behavioral_attack_probability = behavioral_output.get(
        "attack_probability",
        None
    )

    behavioral_attack_probability = _safe_float(
        behavioral_attack_probability,
        default=None
    )

    behavioral_cloud_privilege_context = _safe_bool(
        behavioral_output.get("cloud_privilege_context", False)
    )

    behavioral_cloud_high_risk_context = _safe_bool(
        behavioral_output.get("cloud_high_risk_context", False)
    )

    behavioral_privilege_misuse_context = _safe_bool(
        behavioral_output.get("privilege_misuse_context", False)
    )

    cloud_privilege_activity_score = _safe_int(
        behavioral_output.get("cloud_privilege_activity_score", 0),
        default=0
    )

    cloud_high_risk_activity_score = _safe_int(
        behavioral_output.get("cloud_high_risk_activity_score", 0),
        default=0
    )

    # -----------------------------
    # THREAT INTELLIGENCE DETAILS
    # -----------------------------
    threat_strong_indicator_count = _safe_int(
        threat_output.get("strong_indicator_count", 0),
        default=0
    )

    threat_cloud_action_count = _safe_int(
        threat_output.get("cloud_action_indicator_count", 0),
        default=0
    )

    threat_suspicious_combo_used = _safe_bool(
        threat_output.get("suspicious_combo_used", False)
    )

    # -----------------------------
    # TUNABLE THRESHOLDS / WEIGHTS
    # -----------------------------
    attack_risk_threshold = _safe_int(
        attack_risk_threshold,
        default=65
    )

    borderline_attack_risk_threshold = _safe_int(
        borderline_attack_risk_threshold,
        default=70
    )

    traffic_risk_weight = _safe_int(
        traffic_risk_weight,
        default=12
    )

    threat_only_risk_cap = _safe_int(
        threat_only_risk_cap,
        default=49
    )

    traffic_only_risk_cap = _safe_int(
        traffic_only_risk_cap,
        default=45
    )

    # -----------------------------
    # EVIDENCE COLLECTION
    # -----------------------------
    key_evidence = []

    non_supporting_phrases = [
        "did not identify",
        "classified the event as normal",
        "no suspicious keyword",
        "no strong static threat indicator",
        "weak cloud/security keywords were observed but not enough",
        "no traffic decision available",
        "no behavioral decision available",
        "no threat intelligence decision available",
        "no strong suspicious evidence"
    ]

    for output in agent_outputs:
        evidence_items = output.get("evidence", [])

        for evidence in evidence_items:
            evidence_text = str(evidence)
            lowered = evidence_text.lower()

            if any(phrase in lowered for phrase in non_supporting_phrases):
                continue

            key_evidence.append(evidence_text)

    key_evidence = _unique_list(key_evidence)

    if not key_evidence:
        key_evidence.append(
            "No strong suspicious evidence was produced by the detection agents"
        )

    # -----------------------------
    # CONFIDENCE SCORE
    # -----------------------------
    confidence_scores = [
        _safe_float(output.get("confidence", 0.0), default=0.0)
        for output in agent_outputs
    ]

    confidence_score = max(confidence_scores)

    strongest_output = max(
        agent_outputs,
        key=lambda output: _safe_float(output.get("confidence", 0.0), default=0.0)
    )

    strongest_contributing_agent = strongest_output.get(
        "agent",
        "Unknown Agent"
    )

    # -----------------------------
    # RISK SCORE
    # -----------------------------
    risk_score = 0

    # Behavioral Analyst Agent is the strongest supervised ML signal.
    if behavioral_output.get("flagged"):
        if behavioral_is_strong:
            risk_score += 55

        elif behavioral_is_borderline:
            risk_score += 35

        elif behavioral_is_cloud_context:
            risk_score += 32

        else:
            risk_score += 25

    # Traffic Analysis Agent is anomaly support only.
    # This weight was reduced because Isolation Forest alone was noisy.
    if traffic_output.get("flagged"):
        risk_score += traffic_risk_weight

    # Threat Intelligence Agent contributes more when supported by combinations.
    if threat_output.get("flagged"):
        if threat_only:
            risk_score += 12

            if threat_suspicious_combo_used:
                risk_score += 8

            if threat_cloud_action_count >= 1:
                risk_score += 6

            if threat_strong_indicator_count >= 2:
                risk_score += 5

        else:
            risk_score += 18

            if threat_suspicious_combo_used:
                risk_score += 6

            if threat_cloud_action_count >= 1:
                risk_score += 5

            if threat_strong_indicator_count >= 2:
                risk_score += 5

    # Cloud/IAM context adds modest risk, but should not create Attack alone.
    if behavioral_cloud_privilege_context:
        risk_score += 4

    if behavioral_cloud_high_risk_context:
        risk_score += 6

    if behavioral_privilege_misuse_context:
        risk_score += 5

    if cloud_privilege_activity_score >= 2:
        risk_score += 3

    if cloud_high_risk_activity_score >= 2:
        risk_score += 4

    # Multi-agent agreement increases confidence in the alert.
    if flagged_agent_count >= 2:
        risk_score += 14

    if flagged_agent_count == 3:
        risk_score += 8

    # Confidence contributes slightly to risk.
    risk_score += int(confidence_score * 10)

    risk_score = min(100, risk_score)

    # -----------------------------
    # FINAL CLASSIFICATION LOGIC
    # -----------------------------

    # No agent flagged the event.
    if flagged_agent_count == 0:
        final_classification = "Normal"
        triggered_rule = "No detection agent found strong suspicious evidence"

    # Strong supervised ML support.
    elif has_behavioral_support and behavioral_is_strong:
        if flagged_agent_count >= 2:
            final_classification = "Attack"
            triggered_rule = "Primary supervised ML detection was supported by another detection agent"

        elif confidence_score >= 0.40 and risk_score >= 55:
            final_classification = "Attack"
            triggered_rule = "Primary supervised ML detector classified event as Attack"

        else:
            final_classification = "Suspicious"
            triggered_rule = "Primary supervised ML detector produced a low-confidence attack signal"

    # Borderline behavioral support with additional evidence.
    elif has_behavioral_support and behavioral_is_borderline:
        if flagged_agent_count >= 2 and risk_score >= borderline_attack_risk_threshold:
            final_classification = "Attack"
            triggered_rule = "Borderline Behavioral Analyst signal was strengthened by another detection agent"

        else:
            final_classification = "Suspicious"
            triggered_rule = "Primary supervised ML detector produced a borderline Attack probability"

    # Cloud-context behavioral support with additional evidence.
    elif has_behavioral_support and behavioral_is_cloud_context:
        if (
            flagged_agent_count >= 2
            and risk_score >= borderline_attack_risk_threshold
            and (
                threat_suspicious_combo_used
                or threat_cloud_action_count >= 1
                or behavioral_privilege_misuse_context
            )
        ):
            final_classification = "Attack"
            triggered_rule = "Cloud/IAM behavioral context was strengthened by supporting threat evidence"

        else:
            final_classification = "Suspicious"
            triggered_rule = "Cloud/IAM behavioral context produced a suspicious signal"

    # Multi-agent agreement without strong behavioral signal.
    elif flagged_agent_count >= 2:
        if (
            risk_score >= attack_risk_threshold
            and has_threat_support
            and (
                threat_suspicious_combo_used
                or threat_cloud_action_count >= 1
                or threat_strong_indicator_count >= 2
            )
        ):
            final_classification = "Attack"
            triggered_rule = "Multiple agents flagged suspicious cloud/security behavior"

        else:
            final_classification = "Suspicious"
            triggered_rule = "Multiple detection agents found suspicious behavior requiring analyst review"

    # Traffic-only anomaly.
    elif traffic_only:
        final_classification = "Suspicious"
        triggered_rule = "Traffic-only anomaly requires analyst review"

    # Threat-only rule/indicator match.
    elif threat_only:
        final_classification = "Suspicious"
        triggered_rule = "Threat Intelligence-only detection requires analyst review"

    # Behavioral-only non-strong signal.
    elif behavioral_only:
        final_classification = "Suspicious"
        triggered_rule = "Behavioral Analyst Agent flagged the event"

    # Any other single-agent flag.
    elif flagged_agent_count == 1:
        final_classification = "Suspicious"
        triggered_rule = "One detection agent flagged the event"

    else:
        final_classification = "Normal"
        triggered_rule = "No detection agent found strong suspicious evidence"

    # -----------------------------
    # SAFETY CONTROLS TO REDUCE FALSE POSITIVES
    # -----------------------------

    # Threat-only should never become Attack by itself.
    if threat_only:
        final_classification = "Suspicious"
        triggered_rule = "Threat Intelligence-only detection requires analyst review"

        if (
            threat_suspicious_combo_used
            or threat_cloud_action_count >= 1
            or threat_strong_indicator_count >= 2
        ):
            risk_score = min(risk_score, 59)
        else:
            risk_score = min(risk_score, threat_only_risk_cap)

    # Traffic-only should never become Attack by itself.
    if traffic_only:
        final_classification = "Suspicious"
        triggered_rule = "Traffic-only anomaly requires analyst review"
        risk_score = min(risk_score, traffic_only_risk_cap)

    # Borderline behavioral-only should stay Suspicious, not Attack.
    if behavioral_only and behavioral_is_borderline:
        final_classification = "Suspicious"
        triggered_rule = "Primary supervised ML detector produced a borderline Attack probability"
        risk_score = min(max(risk_score, 40), 64)

    # Cloud-context behavioral-only should stay Suspicious, not Attack.
    if behavioral_only and behavioral_is_cloud_context:
        final_classification = "Suspicious"
        triggered_rule = "Cloud/IAM behavioral context produced a suspicious signal"
        risk_score = min(max(risk_score, 45), 64)

    # IAM context observed without a flag should not escalate.
    if behavioral_is_iam_context_observed and flagged_agent_count == 0:
        final_classification = "Normal"
        triggered_rule = "IAM context was observed but no detection agent produced a suspicious signal"
        risk_score = min(risk_score, 35)

    # If no agents flagged the event, force Normal.
    if flagged_agent_count == 0:
        final_classification = "Normal"
        triggered_rule = "No detection agent found strong suspicious evidence"
        risk_score = min(risk_score, 35)

    # -----------------------------
    # SUPPORT SUMMARY
    # -----------------------------
    support_summary = {
        "traffic_support": has_traffic_support,
        "behavioral_support": has_behavioral_support,
        "threat_intelligence_support": has_threat_support,
        "traffic_only": traffic_only,
        "behavioral_only": behavioral_only,
        "threat_only": threat_only,
        "flagged_agent_count": flagged_agent_count,
        "behavioral_signal_strength": behavioral_signal_strength,
        "behavioral_attack_probability": behavioral_attack_probability,
        "behavioral_cloud_privilege_context": behavioral_cloud_privilege_context,
        "behavioral_cloud_high_risk_context": behavioral_cloud_high_risk_context,
        "behavioral_privilege_misuse_context": behavioral_privilege_misuse_context,
        "cloud_privilege_activity_score": cloud_privilege_activity_score,
        "cloud_high_risk_activity_score": cloud_high_risk_activity_score,
        "threat_strong_indicator_count": threat_strong_indicator_count,
        "threat_cloud_action_count": threat_cloud_action_count,
        "threat_suspicious_combo_used": threat_suspicious_combo_used,
        "attack_risk_threshold": attack_risk_threshold,
        "borderline_attack_risk_threshold": borderline_attack_risk_threshold,
        "traffic_risk_weight": traffic_risk_weight,
        "threat_only_risk_cap": threat_only_risk_cap,
        "traffic_only_risk_cap": traffic_only_risk_cap
    }

    # -----------------------------
    # OUTPUT
    # -----------------------------
    return {
        "agent": "Detection Aggregator",
        "final_classification": final_classification,
        "confidence_score": round(confidence_score, 4),
        "risk_score": risk_score,
        "flagged_agents": flagged_agents,
        "flagged_agent_count": flagged_agent_count,
        "strongest_contributing_agent": strongest_contributing_agent,
        "triggered_rule": triggered_rule,
        "key_evidence": key_evidence,
        "support_summary": support_summary,
        "sub_agent_outputs": {
            "traffic_analysis_agent": traffic_output,
            "behavioral_analyst_agent": behavioral_output,
            "threat_intelligence_agent": threat_output
        },
        "classification_options": [
            "Normal",
            "Suspicious",
            "Attack"
        ],
        "sent_to": "Shared Context Layer / Explanation Agent",
        "offline_dataset_only": True
    }