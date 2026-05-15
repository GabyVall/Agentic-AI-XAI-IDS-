import pandas as pd


RANDOM_SEED = 42


# Columns removed from ML input to prevent direct leakage or overly obvious shortcut learning.
LEAKAGE_COLUMNS = [
    "attackType",
    "attack_type",
    "attack type",
    "attack_category",
    "category",
    "class",
    "dataset_source",
    "errorCode",
    "errorMessage",
    "requestParametersinstanceType"
]


# User-requested identifier fields are intentionally kept in the model.
IDENTIFIER_SHORTCUT_COLUMNS = []


# Columns used to create behavioral frequency / rarity features.
BEHAVIORAL_SOURCE_COLUMNS = [
    "sourceIPAddress",
    "source_ip",
    "src_ip",
    "srcIp",
    "ip",
    "userIdentityuserName",
    "username",
    "user_name",
    "account",
    "principal",
    "srcCountryName",
    "srcGeoIp",
    "dstIp",
    "dstIpInternal",
    "dstHostname",
    "dstGeoIp",
    "dstCountryName"
]


# Cloud/IAM behavior feature patterns.
# These are not labels. They are behavior indicators derived from cloud/security event text.
CLOUD_SECURITY_PATTERNS = {
    "is_iam_event": [
        "iam", "identity", "accessmanagement"
    ],
    "is_policy_event": [
        "policy", "attachpolicy", "putpolicy", "createpolicy",
        "deletepolicy", "detachpolicy", "setdefaultpolicyversion"
    ],
    "is_role_event": [
        "role", "assumerole", "createrole", "deleterole",
        "attachrolepolicy", "putrolepolicy", "updaterole"
    ],
    "is_privilege_event": [
        "privilege", "permission", "admin", "administrator",
        "root", "authorization", "authorize"
    ],
    "is_user_management_event": [
        "createuser", "deleteuser", "updateuser", "addusertogroup",
        "removeuserfromgroup", "loginprofile", "password"
    ],
    "is_access_key_event": [
        "accesskey", "createaccesskey", "deleteaccesskey",
        "updateaccesskey", "listaccesskeys"
    ],
    "is_console_login_event": [
        "consolelogin", "signin", "login", "authenticate",
        "authentication"
    ],
    "is_resource_creation_event": [
        "create", "runinstances", "launch", "put", "startinstances",
        "allocate", "register"
    ],
    "is_resource_deletion_event": [
        "delete", "terminate", "stopinstances", "stop",
        "remove", "detach", "revoke", "disable"
    ],
    "is_denied_or_failed_event": [
        "denied", "accessdenied", "access denied", "failed",
        "failure", "unauthorized", "invalid"
    ],
    "is_recon_or_scan_event": [
        "scan", "probe", "recon", "enumerate", "list",
        "describe", "get"
    ]
}


def _combined_row_text(df):
    """
    Creates lowercase row text from object/string/bool columns only.
    Safely converts every value to string before joining.
    """

    object_columns = df.select_dtypes(
        include=["object", "string", "bool"]
    ).columns.tolist()

    if not object_columns:
        return pd.Series([""] * len(df), index=df.index)

    return df[object_columns].apply(
        lambda row: " ".join(
            str(value) for value in row.values if pd.notna(value)
        ).lower(),
        axis=1
    )


def add_cloud_security_behavior_features(df):
    """
    Processing Agent:
    Adds cloud/IAM/security behavior indicator features.

    These features help the model detect privilege misuse and IAM-style attacks
    without using direct leakage columns such as attackType, errorCode, or errorMessage.

    Created features:
    - is_iam_event
    - is_policy_event
    - is_role_event
    - is_privilege_event
    - is_user_management_event
    - is_access_key_event
    - is_console_login_event
    - is_resource_creation_event
    - is_resource_deletion_event
    - is_denied_or_failed_event
    - is_recon_or_scan_event
    - cloud_privilege_activity_score
    - cloud_high_risk_activity_score
    """

    df = df.copy()
    row_text = _combined_row_text(df)

    for feature_name, patterns in CLOUD_SECURITY_PATTERNS.items():
        df[feature_name] = row_text.apply(
            lambda text: int(any(pattern in text for pattern in patterns))
        )

    # Aggregate privilege/IAM-related behavior.
    privilege_features = [
        "is_iam_event",
        "is_policy_event",
        "is_role_event",
        "is_privilege_event",
        "is_user_management_event",
        "is_access_key_event"
    ]

    df["cloud_privilege_activity_score"] = df[privilege_features].sum(axis=1)

    # Aggregate higher-risk cloud activity.
    high_risk_features = [
        "is_privilege_event",
        "is_access_key_event",
        "is_denied_or_failed_event",
        "is_resource_deletion_event",
        "is_user_management_event",
        "is_role_event"
    ]

    df["cloud_high_risk_activity_score"] = df[high_risk_features].sum(axis=1)

    return df


def processing_agent(df, label_column):
    """
    Processing Agent:
    Cleans and standardizes records collected by the Collection Agent.

    Responsibilities:
    - remove duplicate records
    - remove fully empty columns
    - confirm target label column exists
    - standardize labels into Normal / Attack
    - remove rows with invalid labels
    - add cloud/IAM behavior features
    """

    df = df.drop_duplicates()
    df = df.dropna(axis=1, how="all")

    if label_column not in df.columns:
        print("Available columns:")
        print(df.columns.tolist())
        raise ValueError(
            f"Label column '{label_column}' not found. "
            "Rename the binary target label column to 'label'."
        )

    df[label_column] = df[label_column].astype(str).str.strip().str.lower()

    df[label_column] = df[label_column].map({
        "normal": "Normal",
        "benign": "Normal",
        "0": "Normal",
        "attack": "Attack",
        "malicious": "Attack",
        "1": "Attack"
    })

    df = df.dropna(subset=[label_column]).reset_index(drop=True)

    # Add cloud/IAM behavior features after labels are cleaned.
    # These features do not use the label column.
    df = add_cloud_security_behavior_features(df)

    return df


def balance_dataset_50_50(df, label_column, max_rows=None):
    """
    Processing Agent:
    Balances the dataset to 50% Normal and 50% Attack using random undersampling.
    """

    normal_df = df[df[label_column] == "Normal"]
    attack_df = df[df[label_column] == "Attack"]

    if len(normal_df) == 0 or len(attack_df) == 0:
        raise ValueError("Cannot balance dataset because one class has 0 records.")

    min_class_size = min(len(normal_df), len(attack_df))

    if max_rows is not None:
        max_per_class = max_rows // 2
        min_class_size = min(min_class_size, max_per_class)

    normal_balanced = normal_df.sample(
        n=min_class_size,
        random_state=RANDOM_SEED
    )

    attack_balanced = attack_df.sample(
        n=min_class_size,
        random_state=RANDOM_SEED
    )

    balanced_df = pd.concat(
        [normal_balanced, attack_balanced],
        ignore_index=True
    )

    balanced_df = balanced_df.sample(
        frac=1,
        random_state=RANDOM_SEED
    ).reset_index(drop=True)

    return balanced_df


def print_leakage_checks(df):
    """
    Processing Agent:
    Prints suspicious column names for manual leakage review.
    """

    print("\nPossible leakage-related columns:")
    for col in df.columns:
        lowered = col.lower()
        if any(term in lowered for term in [
            "label", "attack", "class", "category", "target", "malicious",
            "threat", "alert", "signature", "rule", "detection", "result",
            "ioc", "incident", "severity", "risk", "score"
        ]):
            print(col)

    print("\nColumns removed from ML input if present:")
    for col in LEAKAGE_COLUMNS + IDENTIFIER_SHORTCUT_COLUMNS:
        if col in df.columns:
            print(col)

    print("\nCloud/IAM behavior features added if present:")
    for col in list(CLOUD_SECURITY_PATTERNS.keys()) + [
        "cloud_privilege_activity_score",
        "cloud_high_risk_activity_score"
    ]:
        if col in df.columns:
            print(col)


def split_features_and_metadata(df, label_column):
    """
    Processing Agent:
    Separates the processed data into:
    - X: ML model input features
    - y: binary target labels
    - event_ids: event tracking IDs
    - metadata_df: fields preserved for logs/shared context

    Leakage columns are removed from X but may still be preserved as metadata.
    """

    metadata_columns = [
        "event_id",
        "dataset_source",
        "sourceIPAddress",
        "source_ip",
        "src_ip",
        "srcIp",
        "ip",
        "userIdentityuserName",
        "username",
        "user_name",
        "account",
        "principal",
        "is_iam_event",
        "is_policy_event",
        "is_role_event",
        "is_privilege_event",
        "is_user_management_event",
        "is_access_key_event",
        "is_console_login_event",
        "is_resource_creation_event",
        "is_resource_deletion_event",
        "is_denied_or_failed_event",
        "cloud_privilege_activity_score",
        "cloud_high_risk_activity_score"
    ]

    available_metadata_columns = [
        col for col in metadata_columns if col in df.columns
    ]

    metadata_df = df[available_metadata_columns].copy()

    y = df[label_column]

    X = df.drop(
        columns=[label_column, "event_id"] + LEAKAGE_COLUMNS + IDENTIFIER_SHORTCUT_COLUMNS,
        errors="ignore"
    )

    event_ids = df["event_id"]

    return X, y, event_ids, metadata_df


def fit_behavioral_frequency_maps(X_train, possible_columns=BEHAVIORAL_SOURCE_COLUMNS):
    """
    Processing Agent:
    Learns frequency maps from training data only.

    This prevents test-set information from leaking into feature engineering.
    """

    frequency_maps = {}

    for col in possible_columns:
        if col in X_train.columns:
            frequency_maps[col] = X_train[col].astype(str).value_counts().to_dict()

    return frequency_maps


def apply_behavioral_frequency_features(X, frequency_maps):
    """
    Processing Agent:
    Adds behavioral features using training-set frequency maps.

    Created features:
    - <column>_frequency
    - <column>_is_rare
    """

    X = X.copy()

    for col, value_counts in frequency_maps.items():
        if col in X.columns:
            safe_col_name = col.replace(" ", "_")

            frequency_col = f"{safe_col_name}_frequency"
            rarity_col = f"{safe_col_name}_is_rare"

            X[frequency_col] = (
                X[col].astype(str).map(value_counts).fillna(0)
            )

            X[rarity_col] = (
                X[frequency_col] <= 2
            ).astype(int)

    return X