import pandas as pd


def collection_agent(aws_file, murhcad_file):
    """
    Collection Agent:
    Loads the offline datasets used by the Agentic AI + XAI IDS prototype.

    Responsibilities:
    - load AWS CloudTrail dataset
    - load MURHCAD / HoneyNet dataset
    - tag each row with dataset source metadata
    - combine datasets into one dataframe
    - create a collection log for auditability

    Prototype note:
    This agent uses offline CSV files only.
    It does not collect live cloud traffic or connect to real cloud APIs.
    """

    aws = pd.read_csv(aws_file)
    murhcad = pd.read_csv(murhcad_file)

    aws["dataset_source"] = "AWS CloudTrail Public Logs Dataset"
    murhcad["dataset_source"] = "MURHCAD"

    df = pd.concat([aws, murhcad], ignore_index=True)

    collection_log = {
        "agent": "Collection Agent",
        "datasets_loaded": [
            "AWS CloudTrail Public Logs Dataset",
            "MURHCAD"
        ],
        "source_files": {
            "aws_file": aws_file,
            "murhcad_file": murhcad_file
        },
        "aws_records_loaded": len(aws),
        "murhcad_records_loaded": len(murhcad),
        "total_records_loaded": len(df),
        "dataset_source_metadata_added": True,
        "offline_only": True,
        "live_cloud_monitoring": False,
        "forwarded_to": "Processing Agent"
    }

    return df, collection_log