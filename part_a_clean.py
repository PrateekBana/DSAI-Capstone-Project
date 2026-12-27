# part_a_clean.py

import hashlib
import io
import json
import os
import random
import re

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import fetch_all, write_ingest_report
from schema_check import SCHEMA, validate_record


SUBSCRIBER_COLUMNS = [
    "subscriber_id",
    "name",
    "phone",
    "city",
    "plan_id",
    "contract",
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "signup_date",
    "cancellation_reason",
    "retention_offer_declined",
    "churned",
    "tenure_months_imputed",
    "monthly_charges_inr_imputed",
    "support_calls_30d_imputed",
    "billing_mismatch",
    "signup_date_invalid",
]

TICKET_COLUMNS = [
    "ticket_id",
    "subscriber_id",
    "created_at",
    "category",
    "channel",
    "priority",
    "city",
    "agent_id",
    "resolution_hours",
    "text",
]

USAGE_COLUMNS = [
    "subscriber_id",
    "month",
    "data_gb",
]

MISSING_VALUES = {"", "na", "null", "none"}

NUMERIC_COLUMNS = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
]


def ensure_directories():
    os.makedirs("outputs", exist_ok=True)
    os.makedirs("data/clean", exist_ok=True)


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
    )


def is_missing(value):
    if pd.isna(value):
        return True

    return str(value).strip().lower() in MISSING_VALUES


def clean_whitespace(df):
    """
    Trim every column and collapse repeated inner spaces.
    """

    result = df.copy()

    for column in result.columns:
        result[column] = result[column].map(
            lambda value: re.sub(
                r"\s+",
                " ",
                str(value).strip(),
            )
        )

    return result


def normalize_missing_values(df):
    """
    Replace empty, NA, null and None values with pd.NA.

    Empty cancellation_reason values are legitimate and
    therefore remain empty strings.
    """

    result = df.copy()

    for column in result.columns:
        if column == "cancellation_reason":
            continue

        result[column] = result[column].map(
            lambda value: (
                pd.NA if is_missing(value) else value
            )
        )

    return result


def normalize_subscriber_fields(df):
    result = df.copy()

    result["name"] = result["name"].map(
        lambda value: (
            value.title() if not pd.isna(value) else value
        )
    )

    result["city"] = result["city"].map(
        lambda value: (
            value.title() if not pd.isna(value) else value
        )
    )

    result["phone"] = result["phone"].map(
        lambda value: (
            re.sub(r"\D", "", str(value))[-10:]
            if not pd.isna(value)
            else value
        )
    )

    def normalize_contract(value):
        if pd.isna(value):
            return value

        value = str(value).lower().replace(" ", "-")

        if value == "mnth-to-month":
            value = "month-to-month"

        return value

    result["contract"] = result["contract"].map(
        normalize_contract
    )

    return result


def load_plan_ids():
    plans = read_csv("data/plans.csv")

    return set(
        plans["plan_id"].dropna().astype(str)
    )


def numeric_value(value):
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return np.nan


def write_audit_report(raw, plan_ids):
    """
    Generate the 14 required audit checks.

    Counts are calculated from the raw input before cleaning.
    """

    df = raw.copy()

    def missing_count(column):
        return int(df[column].map(is_missing).sum())

    exact_duplicates = int(df.duplicated().sum())

    after_exact = df.drop_duplicates(keep="first")

    key_duplicates = int(
        after_exact.duplicated(
            subset=["subscriber_id"],
            keep="first",
        ).sum()
    )

    tenure = df["tenure_months"].map(numeric_value)
    charges = df["monthly_charges_inr"].map(numeric_value)
    total_billed = df["total_billed_inr"].map(numeric_value)

    tenure_in_range = tenure.between(1, 72)
    charges_positive = charges > 0

    billing_mismatch = (
        tenure_in_range
        & charges_positive
        & (
            (total_billed - tenure * charges).abs() > 0.01
        )
    )

    signup_dates = pd.to_datetime(
        df["signup_date"],
        errors="coerce",
    )

    nonempty_plans = ~df["plan_id"].map(is_missing)

    unknown_plans = (
        nonempty_plans
        & ~df["plan_id"].isin(plan_ids)
    )

    checks = [
        ("rows", len(df)),
        ("exact_duplicate_rows", exact_duplicates),
        ("key_duplicate_rows_after_exact", key_duplicates),
        ("missing_tenure_months", missing_count("tenure_months")),
        ("missing_monthly_charges_inr", missing_count("monthly_charges_inr")),
        ("missing_support_calls_30d", missing_count("support_calls_30d")),
        ("missing_plan_id", missing_count("plan_id")),
        ("contract_distinct_raw", df["contract"].nunique(dropna=False)),
        ("city_distinct_raw", df["city"].nunique(dropna=False)),
        (
            "tenure_out_of_range",
            int(
                (
                    tenure.notna()
                    & ~tenure.between(1, 72)
                ).sum()
            ),
        ),
        (
            "monthly_charges_not_positive",
            int((charges.notna() & (charges <= 0)).sum()),
        ),
        ("billing_total_mismatch", int(billing_mismatch.sum())),
        ("unparseable_signup_date", int(signup_dates.isna().sum())),
        ("unknown_plan_id", int(unknown_plans.sum())),
    ]

    report = pd.DataFrame(
        checks,
        columns=["check", "value"],
    )

    report.to_csv(
        "outputs/audit_report.csv",
        index=False,
    )


def write_validation_report(raw, clean):
    """
    Validate raw and clean subscriber records.

    Writes one row for every field-rule pair that occurs,
    plus one aggregate rows_with_any_violation row per stage.
    """

    report_rows = []

    for stage, df in [
        ("raw", raw),
        ("clean", clean),
    ]:
        counts = {}
        rows_with_violation = 0

        for record in df.to_dict(orient="records"):
            violations = validate_record(record, SCHEMA)

            if violations:
                rows_with_violation += 1

            for field, rule in violations:
                key = (field, rule)
                counts[key] = counts.get(key, 0) + 1

        for (field, rule), count in sorted(counts.items()):
            report_rows.append({
                "stage": stage,
                "field": field,
                "rule": rule,
                "violations": count,
            })

        report_rows.append({
            "stage": stage,
            "field": "ALL",
            "rule": "rows_with_any_violation",
            "violations": rows_with_violation,
        })

    pd.DataFrame(
        report_rows,
        columns=["stage", "field", "rule", "violations"],
    ).to_csv(
        "outputs/validation_report.csv",
        index=False,
    )


def deduplicate_subscribers(df):
    """
    Drop exact duplicates, then keep the latest record for
    each subscriber_id.

    If last_updated ties, the later file row is retained.
    """

    result = df.copy()

    exact_dropped = int(result.duplicated().sum())

    result = result.drop_duplicates(
        keep="first",
    ).copy()

    key_duplicates = int(
        result.duplicated(
            subset=["subscriber_id"],
            keep="first",
        ).sum()
    )

    result["_file_order"] = np.arange(len(result))

    result["_last_updated_sort"] = pd.to_datetime(
        result["last_updated"],
        errors="coerce",
    )

    result = result.sort_values(
        by=[
            "subscriber_id",
            "_last_updated_sort",
            "_file_order",
        ],
        ascending=[True, True, True],
        na_position="first",
        kind="stable",
    )

    result = result.drop_duplicates(
        subset=["subscriber_id"],
        keep="last",
    )

    result = result.drop(
        columns=[
            "_file_order",
            "_last_updated_sort",
        ]
    )

    return result, exact_dropped, key_duplicates


def reject_invalid_plans(df, plan_ids):
    result = df.copy()

    missing_mask = result["plan_id"].map(is_missing)

    unknown_mask = (
        ~missing_mask
        & ~result["plan_id"].isin(plan_ids)
    )

    rejected = []

    for _, row in result[missing_mask].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "missing_plan_id",
        })

    for _, row in result[unknown_mask].iterrows():
        rejected.append({
            "entity": "subscriber",
            "record_id": row["subscriber_id"],
            "reason": "unknown_plan_id",
        })

    valid = result[~(missing_mask | unknown_mask)].copy()

    return valid, rejected


def clean_numeric_columns(df):
    """
    Convert numeric columns and impute missing/invalid values.

    Tenure and support calls use their overall medians.
    Monthly charges use the median within plan_id.
    """

    result = df.copy()

    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(
            result[column],
            errors="coerce",
        )

    invalid_tenure = ~result["tenure_months"].between(
        1,
        72,
    )

    invalid_charges = result["monthly_charges_inr"] <= 0

    result.loc[
        invalid_tenure,
        "tenure_months",
    ] = np.nan

    result.loc[
        invalid_charges,
        "monthly_charges_inr",
    ] = np.nan

    result["tenure_months_imputed"] = (
        result["tenure_months"].isna()
    )

    result["monthly_charges_inr_imputed"] = (
        result["monthly_charges_inr"].isna()
    )

    result["support_calls_30d_imputed"] = (
        result["support_calls_30d"].isna()
    )

    tenure_median = result["tenure_months"].median()
    support_median = result["support_calls_30d"].median()

    result["tenure_months"] = (
        result["tenure_months"].fillna(tenure_median)
    )

    result["support_calls_30d"] = (
        result["support_calls_30d"].fillna(support_median)
    )

    plan_medians = result.groupby(
        "plan_id"
    )["monthly_charges_inr"].transform("median")

    result["monthly_charges_inr"] = (
        result["monthly_charges_inr"].fillna(plan_medians)
    )

    if result["monthly_charges_inr"].isna().any():
        raise ValueError(
            "Could not impute monthly charges for one or more plans"
        )

    # The dataset's numeric output columns must be integers
    # where specified by the brief.
    result["tenure_months"] = (
        result["tenure_months"].round().astype(int)
    )

    result["support_calls_30d"] = (
        result["support_calls_30d"].round().astype(int)
    )

    return result


def clean_signup_dates(df):
    result = df.copy()

    parsed = pd.to_datetime(
        result["signup_date"],
        errors="coerce",
    )

    result["signup_date_invalid"] = parsed.isna()

    result["signup_date"] = parsed.dt.strftime(
        "%Y-%m-%d"
    )

    result["signup_date"] = (
        result["signup_date"].fillna("")
    )

    return result


def add_billing_mismatch(df):
    result = df.copy()

    tenure_was_imputed = result["tenure_months_imputed"]
    charges_were_imputed = result["monthly_charges_inr_imputed"]

    eligible = (
        ~tenure_was_imputed
        & ~charges_were_imputed
    )

    total_billed = pd.to_numeric(
        result["total_billed_inr"],
        errors="coerce",
    )

    expected_total = (
        result["tenure_months"]
        * result["monthly_charges_inr"]
    )

    mismatch = (
        eligible
        & total_billed.notna()
        & (
            (total_billed - expected_total).abs() > 0.01
        )
    )

    result["billing_mismatch"] = mismatch.astype(bool)

    return result


def build_clean_subscribers(raw, plan_ids):
    """
    Run the subscriber cleaning steps in the order specified
    by the project brief.
    """

    df = raw.copy()

    df = clean_whitespace(df)
    df = normalize_missing_values(df)
    df = normalize_subscriber_fields(df)

    df, exact_dropped, stale_dropped = (
        deduplicate_subscribers(df)
    )

    df, rejected = reject_invalid_plans(
        df,
        plan_ids,
    )

    df = clean_numeric_columns(df)
    df = clean_signup_dates(df)
    df = add_billing_mismatch(df)

    df["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"],
        errors="raise",
    ).astype(int)

    df["churned"] = pd.to_numeric(
        df["churned"],
        errors="raise",
    ).astype(int)

    df = df.sort_values(
        "subscriber_id",
        kind="stable",
    ).reset_index(drop=True)

    df = df[SUBSCRIBER_COLUMNS]

    return df, rejected, exact_dropped, stale_dropped


def dataframe_csv_bytes(df):
    """
    Serialize a dataframe consistently for hashing.
    """

    buffer = io.StringIO()

    df.to_csv(
        buffer,
        index=False,
        lineterminator="\n",
    )

    return buffer.getvalue().encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def run_subscriber_cleaning_twice(raw, plan_ids):
    """
    Execute the subscriber cleaning logic twice independently.

    The two resulting CSV hashes must be identical.
    """

    first, rejected, exact_dropped, stale_dropped = (
        build_clean_subscribers(raw, plan_ids)
    )

    second, _, _, _ = build_clean_subscribers(
        raw,
        plan_ids,
    )

    first_hash = sha256_bytes(
        dataframe_csv_bytes(first)
    )

    second_hash = sha256_bytes(
        dataframe_csv_bytes(second)
    )

    if first_hash != second_hash:
        raise RuntimeError(
            "Cleaning is not deterministic: SHA-256 hashes differ"
        )

    return (
        first,
        rejected,
        exact_dropped,
        stale_dropped,
        first_hash,
        second_hash,
    )


def clean_tickets(rows, valid_subscriber_ids):
    """
    Remove tickets for subscribers that did not survive cleaning.
    Parse created_at and preserve open-ticket resolution_hours.
    """

    tickets = pd.DataFrame(
        rows,
        columns=TICKET_COLUMNS,
    )

    rejected = []

    if tickets.empty:
        return tickets, rejected

    orphan_mask = ~tickets["subscriber_id"].isin(
        valid_subscriber_ids
    )

    for _, row in tickets[orphan_mask].iterrows():
        rejected.append({
            "entity": "ticket",
            "record_id": row["ticket_id"],
            "reason": "orphan_subscriber",
        })

    tickets = tickets[~orphan_mask].copy()

    parsed_dates = pd.to_datetime(
        tickets["created_at"],
        errors="coerce",
    )

    tickets["created_at"] = parsed_dates.map(
        lambda value: (
            value.isoformat()
            if not pd.isna(value)
            else ""
        )
    )

    tickets["resolution_hours"] = tickets[
        "resolution_hours"
    ].map(
        lambda value: (
            ""
            if is_missing(value)
            else value
        )
    )

    tickets = tickets.sort_values(
        "ticket_id",
        kind="stable",
    ).reset_index(drop=True)

    return tickets[TICKET_COLUMNS], rejected


def clean_monthly_usage(valid_subscriber_ids):
    usage = read_csv(
        "data/monthly_usage.csv"
    )

    usage = clean_whitespace(usage)
    usage = normalize_missing_values(usage)

    orphan_mask = ~usage["subscriber_id"].isin(
        valid_subscriber_ids
    )

    rejected = []

    for _, row in usage[orphan_mask].iterrows():
        rejected.append({
            "entity": "monthly_usage",
            "record_id": (
                f"{row['subscriber_id']}|{row['month']}"
            ),
            "reason": "orphan_subscriber",
        })

    usage = usage[~orphan_mask].copy()

    usage["data_gb"] = pd.to_numeric(
        usage["data_gb"],
        errors="raise",
    )

    usage = usage.sort_values(
        ["subscriber_id", "month"],
        kind="stable",
    ).reset_index(drop=True)

    return usage[USAGE_COLUMNS], rejected


def write_rejected_rows(rejected):
    pd.DataFrame(
        rejected,
        columns=["entity", "record_id", "reason"],
    ).to_csv(
        "outputs/rejected_rows.csv",
        index=False,
    )


def write_clean_log(
    subscribers,
    tickets,
    usage,
    rejected_subscribers,
    rejected_tickets,
    rejected_usage,
    exact_dropped,
    stale_dropped,
    hash_one,
    hash_two,
):
    log = {
        "exact_duplicates_dropped": exact_dropped,
        "stale_key_duplicates_dropped": stale_dropped,
        "rejected_subscribers": len(rejected_subscribers),
        "imputed_tenure_months": int(
            subscribers["tenure_months_imputed"].sum()
        ),
        "imputed_monthly_charges_inr": int(
            subscribers["monthly_charges_inr_imputed"].sum()
        ),
        "imputed_support_calls_30d": int(
            subscribers["support_calls_30d_imputed"].sum()
        ),
        "billing_mismatch_flagged": int(
            subscribers["billing_mismatch"].sum()
        ),
        "signup_date_invalid_flagged": int(
            subscribers["signup_date_invalid"].sum()
        ),
        "subscribers_out": len(subscribers),
        "tickets_out": len(tickets),
        "usage_rows_out": len(usage),
        "rejected_tickets": len(rejected_tickets),
        "rejected_usage_rows": len(rejected_usage),
        "sha256_run1": hash_one,
        "sha256_run2": hash_two,
    }

    with open(
        "outputs/clean_log.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(log, file, indent=4)

    return log


def run_imputation_experiment(raw, cleaned):
    """
    Compare global mean, global median and per-plan median.

    Eligible records are those whose raw monthly charges
    were neither missing nor invalid.

    Uses random.Random(7) and exactly 200 sampled rows.
    """

    raw_charges = raw[
        ["subscriber_id", "plan_id", "monthly_charges_inr"]
    ].copy()

    raw_charges["monthly_charges_inr"] = pd.to_numeric(
        raw_charges["monthly_charges_inr"],
        errors="coerce",
    )

    eligible_ids = set(
        raw_charges.loc[
            raw_charges["monthly_charges_inr"].notna()
            & (raw_charges["monthly_charges_inr"] > 0),
            "subscriber_id",
        ]
    )

    eligible = cleaned[
        cleaned["subscriber_id"].isin(eligible_ids)
    ].copy()

    eligible = eligible.sort_values(
        "subscriber_id",
        kind="stable",
    ).reset_index(drop=True)

    if len(eligible) < 200:
        raise ValueError(
            "Imputation experiment requires at least 200 eligible rows"
        )

    rng = random.Random(7)

    selected_indices = rng.sample(
        range(len(eligible)),
        200,
    )

    selected = eligible.iloc[selected_indices].copy()

    remaining = eligible.drop(
        index=selected.index
    )

    actual = selected["monthly_charges_inr"].to_numpy(
        dtype=float
    )

    global_mean = remaining["monthly_charges_inr"].mean()
    global_median = remaining["monthly_charges_inr"].median()

    plan_medians = remaining.groupby(
        "plan_id"
    )["monthly_charges_inr"].median()

    plan_predictions = selected["plan_id"].map(
        plan_medians
    ).to_numpy(dtype=float)

    mean_mae = float(
        np.mean(np.abs(actual - global_mean))
    )

    median_mae = float(
        np.mean(np.abs(actual - global_median))
    )

    plan_mae = float(
        np.mean(np.abs(actual - plan_predictions))
    )

    results = pd.DataFrame([
        {
            "strategy": "global_mean",
            "mae_inr": mean_mae,
        },
        {
            "strategy": "global_median",
            "mae_inr": median_mae,
        },
        {
            "strategy": "plan_median",
            "mae_inr": plan_mae,
        },
    ])

    results.to_csv(
        "outputs/imputation_experiment.csv",
        index=False,
    )

    return results


def main():
    ensure_directories()

    # -----------------------------------------------------
    # 1. Read raw subscriber records.
    # -----------------------------------------------------

    raw = read_csv(
        "data/raw_subscribers.csv"
    )

    plan_ids = load_plan_ids()

    # -----------------------------------------------------
    # 2. Audit the raw subscriber data.
    # -----------------------------------------------------

    write_audit_report(
        raw,
        plan_ids,
    )

    # -----------------------------------------------------
    # 3. Fetch tickets from the mock API.
    # -----------------------------------------------------

    api = MockTicketAPI()

    ticket_rows, ingest_stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None,
    )

    ingest_report = write_ingest_report(
        ingest_stats
    )

    print("Ingestion report:")
    print(json.dumps(ingest_report, indent=4))

    # -----------------------------------------------------
    # 4. Clean subscribers twice and compare hashes.
    # -----------------------------------------------------

    (
        subscribers,
        rejected_subscribers,
        exact_dropped,
        stale_dropped,
        hash_one,
        hash_two,
    ) = run_subscriber_cleaning_twice(
        raw,
        plan_ids,
    )

    # -----------------------------------------------------
    # 5. Validate raw and cleaned subscriber records.
    # -----------------------------------------------------

    clean_as_strings = subscribers.astype(str)

    write_validation_report(
        raw,
        clean_as_strings,
    )

    # -----------------------------------------------------
    # 6. Clean tickets and monthly usage.
    # -----------------------------------------------------

    valid_subscriber_ids = set(
        subscribers["subscriber_id"]
    )

    tickets, rejected_tickets = clean_tickets(
        ticket_rows,
        valid_subscriber_ids,
    )

    usage, rejected_usage = clean_monthly_usage(
        valid_subscriber_ids
    )

    # -----------------------------------------------------
    # 7. Write the three clean datasets.
    # -----------------------------------------------------

    subscribers.to_csv(
        "data/clean/subscribers.csv",
        index=False,
        lineterminator="\n",
    )

    tickets.to_csv(
        "data/clean/tickets.csv",
        index=False,
        lineterminator="\n",
    )

    usage.to_csv(
        "data/clean/monthly_usage.csv",
        index=False,
        lineterminator="\n",
    )

    # -----------------------------------------------------
    # 8. Write rejected records.
    # -----------------------------------------------------

    all_rejected = (
        rejected_subscribers
        + rejected_tickets
        + rejected_usage
    )

    write_rejected_rows(
        all_rejected
    )

    # -----------------------------------------------------
    # 9. Write the cleaning log.
    # -----------------------------------------------------

    clean_log = write_clean_log(
        subscribers=subscribers,
        tickets=tickets,
        usage=usage,
        rejected_subscribers=rejected_subscribers,
        rejected_tickets=rejected_tickets,
        rejected_usage=rejected_usage,
        exact_dropped=exact_dropped,
        stale_dropped=stale_dropped,
        hash_one=hash_one,
        hash_two=hash_two,
    )

    # -----------------------------------------------------
    # 10. Measure the cost of the imputation choice.
    # -----------------------------------------------------

    experiment = run_imputation_experiment(
        raw,
        subscribers,
    )

    print("\nCleaning report:")
    print(json.dumps(clean_log, indent=4))

    print("\nImputation experiment:")
    print(experiment.to_string(index=False))

    print("\nPart A cleaning complete.")


if __name__ == "__main__":
    main()