def decision_agent(aggregator_output, explanation_output):
    """
    Decision Agent:
    Assigns severity and recommended actions based on:
    - final classification
    - risk score
    - confidence score
    - number of detection agents that flagged the event
    - whether the event has multi-agent support

    Responsibilities:
    - determine alert severity
    - recommend simulated analyst action
    - avoid over-escalating weak or single-agent detections
    - make Critical severity harder to reach

    Prototype note:
    This agent provides simulated response recommendations only.
    It does not block IPs, disable accounts, or perform live containment.
    """

    classification = aggregator_output["final_classification"]
    risk_score = aggregator_output["risk_score"]
    confidence = aggregator_output["confidence_score"]
    flagged_agents = aggregator_output.get("flagged_agents", [])

    flagged_agent_count = len(flagged_agents)

    has_behavioral_support = "Behavioral Analyst Agent" in flagged_agents
    has_traffic_support = "Traffic Analysis Agent" in flagged_agents
    has_threat_support = "Threat Intelligence Agent" in flagged_agents

    multi_agent_support = flagged_agent_count >= 2

    traffic_only = (
        has_traffic_support
        and not has_behavioral_support
        and not has_threat_support
    )

    threat_only = (
        has_threat_support
        and not has_behavioral_support
        and not has_traffic_support
    )

    behavioral_only = (
        has_behavioral_support
        and not has_traffic_support
        and not has_threat_support
    )

    # -----------------------------
    # SEVERITY LOGIC
    # -----------------------------
    if classification == "Attack":

        # Critical should only happen when there is very strong evidence.
        # It requires:
        # - very high risk
        # - high confidence
        # - at least 2 detection agents agreeing
        #
        # This prevents shared-context boosting or one strong ML prediction
        # from making an event Critical by itself.
        if (
            risk_score >= 90
            and confidence >= 0.85
            and multi_agent_support
            and not traffic_only
            and not threat_only
        ):
            severity = "Critical"

        # High means serious attack, but not enough support for Critical.
        elif risk_score >= 75:
            severity = "High"

        elif risk_score >= 55:
            severity = "Medium"

        else:
            severity = "Low"

        # Extra safety:
        # If the only detection support is the Behavioral Analyst Agent,
        # do not make it Critical even if context boosted risk.
        if behavioral_only and severity == "Critical":
            severity = "High"

    elif classification == "Suspicious":

        # Suspicious events should not be over-escalated unless
        # there is multi-agent support and a high risk score.
        if (
            risk_score >= 80
            and multi_agent_support
            and not traffic_only
            and not threat_only
        ):
            severity = "Medium"
        else:
            severity = "Low"

    else:
        severity = "Low"

    # -----------------------------
    # RECOMMENDED ACTION LOGIC
    # -----------------------------
    if classification == "Attack":

        if severity == "Critical":
            recommended_action = (
                "Escalate Immediately + Simulated Containment"
            )

        elif severity == "High":
            recommended_action = (
                "Escalate + Analyst Review + Simulated Containment"
            )

        elif severity == "Medium":
            recommended_action = (
                "Analyst Review + Investigate"
            )

        else:
            recommended_action = (
                "Low-Priority Review + Monitor for Repeated Activity"
            )

    elif classification == "Suspicious":

        if severity == "Medium":
            recommended_action = (
                "Analyst Review + Monitor"
            )
        else:
            recommended_action = (
                "Log + Monitor"
            )

    else:
        recommended_action = (
            "Log Only / No Action Required"
        )

    # -----------------------------
    # DECISION RATIONALE
    # -----------------------------
    if severity == "Critical":
        decision_rationale = (
            f"Severity set to Critical because the event was classified as "
            f"{classification}, had very high risk score {risk_score}, "
            f"high confidence {confidence}, and had support from "
            f"{flagged_agent_count} detection agents."
        )

    elif classification == "Attack" and severity == "High":
        decision_rationale = (
            f"Severity set to High because the event was classified as Attack "
            f"with risk score {risk_score} and confidence {confidence}, but it "
            f"did not meet the stricter Critical threshold requiring stronger "
            f"multi-agent support."
        )

    else:
        decision_rationale = (
            f"Severity set to {severity} because the event was classified as "
            f"{classification} with risk score {risk_score}, confidence "
            f"{confidence}, and {flagged_agent_count} flagged detection agent(s)."
        )

    return {
        "agent": "Decision Agent",
        "severity": severity,
        "recommended_action": recommended_action,
        "classification_used": classification,
        "confidence_used": confidence,
        "risk_score_used": risk_score,
        "flagged_agent_count": flagged_agent_count,
        "flagged_agents_used": flagged_agents,
        "multi_agent_support": multi_agent_support,
        "behavioral_support": has_behavioral_support,
        "traffic_support": has_traffic_support,
        "threat_intelligence_support": has_threat_support,
        "decision_rationale": decision_rationale,
        "reason": explanation_output["explanation_summary"],
        "simulated_only": True,
        "live_containment_performed": False
    }