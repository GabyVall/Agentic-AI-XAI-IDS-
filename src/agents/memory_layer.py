import pandas as pd


def find_column(columns, possible_names):
    """
    Finds a column even if capitalization or naming differs slightly.
    """

    lower_columns = {col.lower(): col for col in columns}

    for name in possible_names:
        if name.lower() in lower_columns:
            return lower_columns[name.lower()]

    for col in columns:
        for name in possible_names:
            if name.lower() in col.lower():
                return col

    return None


def initialize_shared_context(metadata_train, y_train):
    """
    Shared Context / Memory Layer:
    Builds simulated shared context from training metadata only.

    Responsibilities:
    - identify sources previously associated with attacks
    - identify users/accounts previously associated with attacks
    - initialize recent suspicious event memory
    - preserve context for risk scoring and explanations

    Prototype note:
    This is simulated memory from offline training data.
    It is not live production memory.
    """

    source_ip_col = find_column(
        metadata_train.columns,
        [
            "sourceIPAddress",
            "source_ip",
            "src_ip",
            "srcIp",
            "ip"
        ]
    )

    user_col = find_column(
        metadata_train.columns,
        [
            "userIdentityuserName",
            "username",
            "user_name",
            "account",
            "principal"
        ]
    )

    shared_context = {
        "known_suspicious_sources": [],
        "risky_users_or_accounts": [],
        "recent_suspicious_events": {},
        "context_source": "training metadata only",
        "live_memory": False
    }

    if source_ip_col:
        temp = pd.DataFrame({
            "source": metadata_train[source_ip_col].astype(str),
            "label": y_train
        })

        risky_sources = temp[temp["label"] == "Attack"]["source"].value_counts()

        shared_context["known_suspicious_sources"] = (
            risky_sources[risky_sources >= 2].index.tolist()[:50]
        )

    if user_col:
        temp = pd.DataFrame({
            "user": metadata_train[user_col].astype(str),
            "label": y_train
        })

        risky_users = temp[temp["label"] == "Attack"]["user"].value_counts()

        shared_context["risky_users_or_accounts"] = (
            risky_users[risky_users >= 2].index.tolist()[:50]
        )

    return shared_context, source_ip_col, user_col


def apply_shared_context(
    aggregator_output,
    metadata_row,
    shared_context,
    source_ip_col,
    user_col
):
    """
    Shared Context / Memory Layer:
    Applies context to the Aggregator output.

    Responsibilities:
    - increase risk when a source was previously associated with attacks
    - increase risk when a user/account was previously associated with attacks
    - track repeated suspicious events from the same source/user
    - escalate repeated suspicious behavior only when supported by stronger evidence
    """

    context_used = {
        "known_suspicious_source_used": False,
        "risky_user_used": False,
        "repeated_suspicious_event_used": False
    }

    # Known suspicious source context
    if (
        source_ip_col
        and str(metadata_row.get(source_ip_col)) in shared_context["known_suspicious_sources"]
    ):
        context_used["known_suspicious_source_used"] = True

        aggregator_output["risk_score"] = min(
            100,
            aggregator_output["risk_score"] + 10
        )

        aggregator_output["key_evidence"].append(
            "Shared context: source previously associated with attacks"
        )

    # Risky user/account context
    if (
        user_col
        and str(metadata_row.get(user_col)) in shared_context["risky_users_or_accounts"]
    ):
        context_used["risky_user_used"] = True

        aggregator_output["risk_score"] = min(
            100,
            aggregator_output["risk_score"] + 10
        )

        aggregator_output["key_evidence"].append(
            "Shared context: user/account previously associated with attacks"
        )

    # Choose entity for repeated suspicious tracking
    if user_col and pd.notna(metadata_row.get(user_col)):
        entity_key = f"user:{metadata_row.get(user_col)}"

    elif source_ip_col and pd.notna(metadata_row.get(source_ip_col)):
        entity_key = f"ip:{metadata_row.get(source_ip_col)}"

    else:
        entity_key = "unknown"

    if entity_key not in shared_context["recent_suspicious_events"]:
        shared_context["recent_suspicious_events"][entity_key] = 0

    if aggregator_output["final_classification"] == "Suspicious":
        shared_context["recent_suspicious_events"][entity_key] += 1
    else:
        shared_context["recent_suspicious_events"][entity_key] = max(
            0,
            shared_context["recent_suspicious_events"][entity_key] - 1
        )

    # Controlled escalation for repeated suspicious behavior
    if shared_context["recent_suspicious_events"].get(entity_key, 0) >= 5:
        context_used["repeated_suspicious_event_used"] = True

        aggregator_output["risk_score"] = min(
            100,
            aggregator_output["risk_score"] + 8
        )

        aggregator_output["key_evidence"].append(
            "Shared context: repeated suspicious activity from same entity"
        )

        flagged_agents = aggregator_output.get("flagged_agents", [])

        traffic_only = flagged_agents == ["Traffic Analysis Agent"]
        multi_agent = len(flagged_agents) >= 2
        behavioral_present = "Behavioral Analyst Agent" in flagged_agents

        if (
            aggregator_output["final_classification"] == "Suspicious"
            and not traffic_only
            and (multi_agent or behavioral_present)
        ):
            aggregator_output["final_classification"] = "Attack"
            aggregator_output["triggered_rule"] = (
                "Repeated suspicious behavior escalated by shared context with supporting evidence"
            )

    return aggregator_output, context_used, shared_context