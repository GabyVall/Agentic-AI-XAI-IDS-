def threat_intelligence_agent(row):
    """
    Threat Intelligence Agent:
    Performs rule/IoC-style checks against observable offline event fields.

    Responsibilities:
    - scan the offline event record for suspicious security indicators
    - reduce false positives from weak cloud keywords such as iam, role, policy, admin
    - flag stronger combinations such as AssumeRole, CreateAccessKey, AttachPolicy, denied access,
      destructive activity, malware/exploit terms, and suspicious privilege activity
    - return a standardized agent output for the Detection Aggregator

    Prototype note:
    This agent uses static keyword/rule matching for offline dataset records.
    It does not connect to live threat-intelligence feeds.
    """

    row_text = " ".join([str(value).lower() for value in row.values])

    # -----------------------------
    # Strong suspicious indicators
    # -----------------------------
    strong_patterns = {
        "unauthorized": "Unauthorized access indicator detected",
        "accessdenied": "Access denied indicator detected",
        "access denied": "Access denied indicator detected",
        "denied": "Denied access indicator detected",
        "failed": "Failed access or failed action indicator detected",
        "failure": "Failure indicator detected",
        "invalid": "Invalid credential/session/action indicator detected",
        "loginfailure": "Login failure indicator detected",
        "authentication failure": "Authentication failure indicator detected",
        "delete": "Destructive delete action indicator detected",
        "disable": "Disable action indicator detected",
        "terminate": "Resource termination indicator detected",
        "stopinstances": "Instance stop action indicator detected",
        "stop": "Stop/shutdown action indicator detected",
        "remove": "Removal action indicator detected",
        "detach": "Detach action indicator detected",
        "revoke": "Permission revoke indicator detected",
        "scan": "Scanning/reconnaissance indicator detected",
        "probe": "Probing/reconnaissance indicator detected",
        "recon": "Reconnaissance indicator detected",
        "malware": "Malware-related indicator detected",
        "exploit": "Exploit-related indicator detected",
        "payload": "Payload-related indicator detected",
        "shell": "Shell/command execution indicator detected",
        "command": "Command execution indicator detected",
        "cowrie": "Honeypot interaction indicator detected",
        "dionaea": "Malware honeypot interaction indicator detected",
        "sentrypeer": "VoIP/SIP threat interaction indicator detected"
    }

    # -----------------------------
    # Strong IAM/privilege action indicators
    # These are more meaningful than weak standalone terms like "iam" or "policy".
    # -----------------------------
    strong_cloud_action_patterns = {
        "assumerole": "Role assumption activity detected",
        "createaccesskey": "Access key creation activity detected",
        "deleteaccesskey": "Access key deletion activity detected",
        "updateaccesskey": "Access key update activity detected",
        "putuserpolicy": "User policy modification detected",
        "putrolepolicy": "Role policy modification detected",
        "attachuserpolicy": "User policy attachment detected",
        "attachrolepolicy": "Role policy attachment detected",
        "detachuserpolicy": "User policy detachment detected",
        "detachrolepolicy": "Role policy detachment detected",
        "createuser": "User creation activity detected",
        "deleteuser": "User deletion activity detected",
        "createrole": "Role creation activity detected",
        "deleterole": "Role deletion activity detected",
        "addusertogroup": "User added to group activity detected",
        "removeuserfromgroup": "User removed from group activity detected",
        "createpolicy": "Policy creation activity detected",
        "deletepolicy": "Policy deletion activity detected"
    }

    # -----------------------------
    # Weak cloud/security keywords
    # These are common in normal AWS/cloud logs.
    # They should NOT flag an event by themselves.
    # -----------------------------
    weak_context_patterns = {
        "iam": "IAM-related activity observed",
        "policy": "Policy or permission activity observed",
        "permission": "Permission-related activity observed",
        "role": "Role-related activity observed",
        "root": "Root or privileged account term observed",
        "admin": "Administrative activity term observed",
        "privilege": "Privilege-related term observed",
        "user": "User/account activity observed",
        "account": "Account activity observed",
        "cloudtrail": "CloudTrail activity observed",
        "ec2": "EC2 activity observed",
        "s3": "S3 activity observed",
        "lambda": "Lambda activity observed"
    }

    strong_matches = []
    weak_matches = []
    strong_cloud_action_matches = []

    for pattern, description in strong_patterns.items():
        if pattern in row_text:
            strong_matches.append({
                "pattern": pattern,
                "description": description,
                "strength": "strong"
            })

    for pattern, description in strong_cloud_action_patterns.items():
        if pattern in row_text:
            strong_cloud_action_matches.append({
                "pattern": pattern,
                "description": description,
                "strength": "strong_cloud_action"
            })

    for pattern, description in weak_context_patterns.items():
        if pattern in row_text:
            weak_matches.append({
                "pattern": pattern,
                "description": description,
                "strength": "weak_context"
            })

    strong_count = len(strong_matches)
    cloud_action_count = len(strong_cloud_action_matches)
    weak_count = len(weak_matches)

    total_strong_count = strong_count + cloud_action_count

    # -----------------------------
    # Combination logic
    # -----------------------------
    has_privilege_context = any(
        item["pattern"] in [
            "iam", "policy", "permission", "role", "root", "admin", "privilege"
        ]
        for item in weak_matches
    )

    has_denied_or_failed = any(
        item["pattern"] in [
            "unauthorized", "accessdenied", "access denied",
            "denied", "failed", "failure", "invalid"
        ]
        for item in strong_matches
    )

    has_destructive_action = any(
        item["pattern"] in [
            "delete", "disable", "terminate", "stopinstances",
            "stop", "remove", "detach", "revoke"
        ]
        for item in strong_matches
    )

    suspicious_combo = (
        (has_privilege_context and has_denied_or_failed)
        or (has_privilege_context and has_destructive_action)
        or cloud_action_count >= 1
    )

    # -----------------------------
    # Decision logic
    # -----------------------------
    if total_strong_count == 0 and not suspicious_combo:
        return {
            "agent": "Threat Intelligence Agent",
            "flagged": False,
            "confidence": 0.10 if weak_count > 0 else 0.0,
            "decision": "No strong static threat indicator detected",
            "evidence": [
                "Weak cloud/security keywords were observed but not enough to flag the event"
            ] if weak_count > 0 else [
                "No suspicious keyword or IoC-style pattern matched"
            ],
            "matched_indicators": [],
            "weak_context_indicators": weak_matches[:5],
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
                "reconnaissance or malware-related terms"
            ],
            "offline_dataset_only": True
        }

    # Confidence scoring.
    confidence = min(
        1.0,
        0.55
        + (0.10 * total_strong_count)
        + (0.05 if suspicious_combo else 0.0)
        + (0.03 * min(weak_count, 3))
    )

    evidence = []

    for indicator in strong_matches[:5]:
        evidence.append(
            f"Static suspicious pattern match: {indicator['pattern']}"
        )

    for indicator in strong_cloud_action_matches[:5]:
        evidence.append(
            f"Suspicious cloud/IAM action match: {indicator['pattern']}"
        )

    if suspicious_combo:
        evidence.append(
            "Suspicious cloud/IAM indicator combination detected"
        )

    if weak_matches:
        evidence.append(
            "Supporting cloud/security context observed: "
            + ", ".join([indicator["pattern"] for indicator in weak_matches[:3]])
        )

    return {
        "agent": "Threat Intelligence Agent",
        "flagged": True,
        "confidence": round(confidence, 4),
        "decision": "Strong suspicious threat indicator detected",
        "evidence": evidence,
        "matched_indicators": strong_matches + strong_cloud_action_matches,
        "weak_context_indicators": weak_matches[:5],
        "strong_indicator_count": total_strong_count,
        "cloud_action_indicator_count": cloud_action_count,
        "suspicious_combo_used": suspicious_combo,
        "feature_focus": [
            "IoC-style keyword indicators",
            "rule-based suspicious patterns",
            "unauthorized access indicators",
            "failed or denied access indicators",
            "privilege and IAM indicators when supported by stronger evidence",
            "destructive action indicators",
            "reconnaissance or malware-related terms",
            "cloud/IAM action combinations"
        ],
        "offline_dataset_only": True
    }