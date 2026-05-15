def alert_agent(event_id, aggregator_output, explanation_output, decision_output, attack_type):
    """
    Alert Agent:
    Formats the final result as a concise SOC-style explainable alert.

    Responsibilities:
    - create readable SOC-style alert text
    - include classification, severity, confidence, risk score, and attack type
    - include Explanation Agent output
    - include Decision Agent recommended action

    Prototype note:
    This agent only formats simulated alerts.
    It does not send real notifications, block IPs, disable accounts, or perform live response.
    """

    classification = aggregator_output["final_classification"]
    severity = decision_output["severity"]
    confidence = aggregator_output["confidence_score"]
    risk_score = aggregator_output["risk_score"]
    recommended_action = decision_output["recommended_action"]
    explanation = explanation_output["explanation_summary"]

    # -----------------------------
    # ALERT TITLE LOGIC
    # -----------------------------
    if classification == "Attack":
        if confidence < 0.40 or risk_score < 50:
            alert_title = "Low-Confidence Intrusion Alert"
        else:
            alert_title = "Potential Intrusion Detected"

    elif classification == "Suspicious":
        alert_title = "Suspicious Activity Detected"

    else:
        alert_title = "Normal Activity"

    # -----------------------------
    # SOC-STYLE ALERT TEXT
    # -----------------------------
    alert_text = (
        f"\n{alert_title}\n"
        f"Event {event_id} | {severity} | {classification}\n"
        f"Confidence: {confidence} | Risk Score: {risk_score}\n"
        f"Attack Type: {attack_type}\n"
        f"Reason: {explanation}\n"
        f"Action: {recommended_action}\n"
    )

    return {
        "agent": "Alert Agent",
        "alert_title": alert_title,
        "alert_text": alert_text,
        "event_id": event_id,
        "severity": severity,
        "classification": classification,
        "confidence": confidence,
        "risk_score": risk_score,
        "attack_type": attack_type,
        "recommended_action": recommended_action,
        "explanation_summary": explanation,
        "simulated_only": True,
        "live_notification_sent": False,
        "live_response_performed": False
    }