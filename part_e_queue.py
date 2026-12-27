
from pathlib import Path
import json

import pandas as pd


OUTPUT = Path("outputs")

EXTRACTIONS_FILE = OUTPUT / "extraction_results.csv"
TICKETS_FILE = Path("data/clean/tickets.csv")
SCORES_FILE = OUTPUT / "churn_scores.csv"
FEATURES_FILE = OUTPUT / "subscriber_features.csv"


URGENCY_ORDER = {
    "urgent": 0,
    "normal": 1,
    "low": 2,
}

RISK_ORDER = {
    "High": 0,
    "Medium": 1,
    "Low": 2,
}


def queue_churn_rate(queue, features):
    subscriber_ids = queue["subscriber_id"].drop_duplicates()

    selected = features[
        features["subscriber_id"].isin(subscriber_ids)
    ]

    if selected.empty:
        return 0.0, 0

    return float(selected["churned"].mean()), int(
        selected["subscriber_id"].nunique()
    )


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    extractions = pd.read_csv(EXTRACTIONS_FILE).fillna("")
    tickets = pd.read_csv(TICKETS_FILE)
    scores = pd.read_csv(SCORES_FILE)
    features = pd.read_csv(FEATURES_FILE)

    accepted = extractions[
        extractions["status"] == "accepted"
    ].copy()

    if len(accepted) != 293:
        raise ValueError(
            f"Expected 293 accepted extractions, found {len(accepted)}"
        )

    # Attach timestamps from the clean ticket table.
    accepted = accepted.merge(
        tickets[["ticket_id", "subscriber_id", "created_at"]],
        on="ticket_id",
        how="left",
        validate="one_to_one",
    )

    # Attach the subscriber's out-of-fold churn probability.
    accepted = accepted.merge(
        scores[
            ["subscriber_id", "risk_band", "churn_probability"]
        ],
        on="subscriber_id",
        how="left",
        validate="many_to_one",
    )

    if accepted["created_at"].isna().any():
        raise ValueError("Some extracted tickets have no created_at")

    if accepted["risk_band"].isna().any():
        raise ValueError("Some subscribers have no churn risk score")

    accepted["urgency_rank"] = (
        accepted["urgency"].map(URGENCY_ORDER)
    )

    accepted["risk_rank"] = (
        accepted["risk_band"].map(RISK_ORDER)
    )

    if accepted["urgency_rank"].isna().any():
        raise ValueError("Unknown urgency value in extraction results")

    if accepted["risk_rank"].isna().any():
        raise ValueError("Unknown risk band in churn scores")

    accepted["created_at"] = pd.to_datetime(
        accepted["created_at"],
        errors="raise",
    )

    # Queue A: urgency, then timestamp, then ticket ID.
    urgency_only = accepted.sort_values(
        [
            "urgency_rank",
            "created_at",
            "ticket_id",
        ],
        ascending=True,
        kind="stable",
    ).head(25).copy()

    # Queue B: urgency, risk band, timestamp, then ticket ID.
    risk_aware = accepted.sort_values(
        [
            "urgency_rank",
            "risk_rank",
            "created_at",
            "ticket_id",
        ],
        ascending=True,
        kind="stable",
    ).head(25).copy()

    queue_columns = [
        "ticket_id",
        "subscriber_id",
        "urgency",
        "issue_type",
        "risk_band",
        "churn_probability",
    ]

    risk_aware[queue_columns].to_csv(
        OUTPUT / "priority_queue.csv",
        index=False,
    )

    base_churn_rate = float(features["churned"].mean())

    urgency_rate, urgency_distinct = queue_churn_rate(
        urgency_only,
        features,
    )

    risk_rate, risk_distinct = queue_churn_rate(
        risk_aware,
        features,
    )

    risk_aware_lift = (
        risk_rate / base_churn_rate
        if base_churn_rate > 0
        else 0.0
    )

    urgency_only_low_band_tickets = int(
        (urgency_only["risk_band"] == "Low").sum()
    )

    evaluation = {
        "base_churn_rate": base_churn_rate,
        "urgency_only_distinct_subscribers": urgency_distinct,
        "urgency_only_churn_rate": urgency_rate,
        "risk_aware_distinct_subscribers": risk_distinct,
        "risk_aware_churn_rate": risk_rate,
        "risk_aware_lift": risk_aware_lift,
        "urgency_only_low_band_tickets": (
            urgency_only_low_band_tickets
        ),
    }

    with open(
        OUTPUT / "queue_evaluation.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(evaluation, f, indent=4)

    print("Priority queue written.")
    print(json.dumps(evaluation, indent=4))


if __name__ == "__main__":
    main()
