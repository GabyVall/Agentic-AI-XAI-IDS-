def _safe_float(value, default=0.0):
    """
    Safely converts a value to float.
    """

    try:
        return float(value)
    except Exception:
        return default


def traffic_analysis_agent(
    iso_prediction,
    iso_confidence,
    anomaly_support_only=True
):
    """
    Traffic Analysis Agent:
    Analyzes anomaly/traffic-style output from the Isolation Forest model.

    Responsibilities:
    - interpret Isolation Forest anomaly output
    - treat traffic/anomaly findings as supporting evidence, not automatic Attack
    - reduce false positives from anomaly-only detections
    - provide standardized evidence to the Detection Aggregator

    Prototype note:
    This agent analyzes offline dataset records only.
    It does not monitor live traffic, capture packets, or control a cloud/network system.
    """

    confidence = _safe_float(
        iso_confidence,
        default=0.0
    )

    confidence = max(0.0, min(1.0, confidence))

    # Isolation Forest may return:
    # - "Attack" / "Normal" if already converted
    # - -1 / 1 if raw sklearn output is passed
    # - True / False in some older versions
    is_anomaly = False

    if iso_prediction == "Attack":
        is_anomaly = True

    elif iso_prediction == -1:
        is_anomaly = True

    elif iso_prediction is True:
        is_anomaly = True

    # -----------------------------
    # ANOMALY DETECTED
    # -----------------------------
    if is_anomaly:
        if anomaly_support_only:
            decision = "Suspicious"
            evidence = [
                "Isolation Forest detected an anomaly in the event pattern",
                "Traffic/anomaly signal is treated as supporting evidence only"
            ]
        else:
            decision = "Attack"
            evidence = [
                "Isolation Forest detected an anomaly in the event pattern"
            ]

        return {
            "agent": "Traffic Analysis Agent",
            "flagged": True,
            "confidence": confidence,
            "decision": decision,
            "anomaly_detected": True,
            "anomaly_support_only": anomaly_support_only,
            "evidence": evidence,
            "feature_focus": [
                "traffic/network features when available",
                "source/destination behavior",
                "network-adjacent cloud metadata",
                "unusual source behavior",
                "rare access origin",
                "abnormal request pattern"
            ],
            "limitations": [
                "Isolation Forest is used as anomaly support only because anomaly-only detection can be noisy.",
                "This agent should not classify an event as Attack by itself without support from behavioral or threat evidence."
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # NO ANOMALY DETECTED
    # -----------------------------
    return {
        "agent": "Traffic Analysis Agent",
        "flagged": False,
        "confidence": confidence,
        "decision": "Normal",
        "anomaly_detected": False,
        "anomaly_support_only": anomaly_support_only,
        "evidence": [
            "Traffic/anomaly analysis did not identify a strong anomaly"
        ],
        "feature_focus": [
            "traffic/network features when available",
            "source/destination behavior",
            "network-adjacent cloud metadata",
            "unusual source behavior",
            "rare access origin",
            "abnormal request pattern"
        ],
        "limitations": [
            "No traffic anomaly was detected from the Isolation Forest signal.",
            "This agent relies on available offline dataset features, not live packet capture."
        ],
        "offline_dataset_only": True
    }