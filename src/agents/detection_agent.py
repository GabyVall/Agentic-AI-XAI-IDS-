from agents.traffic_analysis_agent import traffic_analysis_agent
from agents.behavioral_analyst_agent import behavioral_analyst_agent
from agents.threat_intelligence_agent import threat_intelligence_agent


def detection_agent(
    row,
    iso_prediction,
    iso_confidence,
    rf_prediction,
    rf_confidence,
    rf_attack_probability=None
):
    """
    Detection Agent:
    Main detection orchestrator for the Agentic AI + XAI IDS.

    Responsibilities:
    - route traffic/anomaly signals to the Traffic Analysis Agent
    - route ML behavioral signals to the Behavioral Analyst Agent
    - pass Random Forest attack probability to preserve borderline suspicious behavior
    - pass the full row to the Behavioral Analyst Agent so it can use cloud/IAM context
    - route rule/IoC-style indicators to the Threat Intelligence Agent
    - continue operating even if one sub-agent has weak or missing evidence
    - return all sub-agent outputs to the Detection Aggregator

    Prototype note:
    This agent only analyzes offline dataset records.
    It does not monitor live traffic or control a production cloud system.
    """

    routing_summary = {
        "traffic_network_features_routed": True,
        "behavioral_access_features_routed": True,
        "rf_attack_probability_routed": rf_attack_probability is not None,
        "cloud_iam_context_routed": row is not None,
        "threat_rule_features_routed": True,
        "cloud_activity_features_supported": True,
        "offline_dataset_only": True
    }

    resilience_status = {
        "traffic_analysis_agent_available": True,
        "behavioral_analyst_agent_available": True,
        "threat_intelligence_agent_available": True,
        "continued_with_available_evidence": True
    }

    # -----------------------------
    # 1. TRAFFIC ANALYSIS AGENT
    # -----------------------------
    try:
        traffic_output = traffic_analysis_agent(
            iso_prediction=iso_prediction,
            iso_confidence=iso_confidence
        )

    except Exception as error:
        resilience_status["traffic_analysis_agent_available"] = False

        traffic_output = {
            "agent": "Traffic Analysis Agent",
            "flagged": False,
            "confidence": 0.0,
            "decision": "No traffic decision available",
            "evidence": [
                f"Traffic Analysis Agent unavailable: {str(error)}"
            ],
            "feature_focus": [
                "traffic/network features",
                "source/destination behavior",
                "port or protocol behavior when available",
                "network-adjacent cloud metadata when available"
            ],
            "offline_dataset_only": True
        }

    # -----------------------------
    # 2. BEHAVIORAL ANALYST AGENT
    # -----------------------------
    try:
        behavioral_output = behavioral_analyst_agent(
            rf_prediction=rf_prediction,
            rf_confidence=rf_confidence,
            rf_attack_probability=rf_attack_probability,
            row=row
        )

    except Exception as error:
        resilience_status["behavioral_analyst_agent_available"] = False

        behavioral_output = {
            "agent": "Behavioral Analyst Agent",
            "flagged": False,
            "signal_strength": "unavailable",
            "confidence": 0.0,
            "attack_probability": rf_attack_probability,
            "cloud_privilege_context": False,
            "cloud_high_risk_context": False,
            "decision": "No behavioral decision available",
            "evidence": [
                f"Behavioral Analyst Agent unavailable: {str(error)}"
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

    # -----------------------------
    # 3. THREAT INTELLIGENCE AGENT
    # -----------------------------
    try:
        threat_output = threat_intelligence_agent(row)

    except Exception as error:
        resilience_status["threat_intelligence_agent_available"] = False

        threat_output = {
            "agent": "Threat Intelligence Agent",
            "flagged": False,
            "confidence": 0.0,
            "decision": "No threat intelligence decision available",
            "evidence": [
                f"Threat Intelligence Agent unavailable: {str(error)}"
            ],
            "matched_indicators": [],
            "weak_context_indicators": [],
            "strong_indicator_count": 0,
            "cloud_action_indicator_count": 0,
            "suspicious_combo_used": False,
            "feature_focus": [
                "IoC-style keyword indicators",
                "rule-based suspicious patterns",
                "unauthorized access indicators",
                "failed or denied access indicators",
                "privilege and IAM indicators only when supported by stronger evidence",
                "destructive action indicators",
                "reconnaissance or malware-related terms",
                "cloud/IAM action combinations"
            ],
            "offline_dataset_only": True
        }

    detection_agent_output = {
        "agent": "Detection Agent",
        "role": "Routes offline security events to detection sub-agents",
        "routing_summary": routing_summary,
        "resilience_status": resilience_status,
        "traffic_analysis_agent": traffic_output,
        "behavioral_analyst_agent": behavioral_output,
        "threat_intelligence_agent": threat_output,
        "sent_to": "Detection Aggregator",
        "offline_dataset_only": True
    }

    return detection_agent_output