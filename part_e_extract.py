
from pathlib import Path
import json

import pandas as pd

from contract import clean_for_prompt, build_prompt, parse, check
from mock_llm import mock_extract


OUTPUT = Path("outputs")
TICKETS = Path("data/clean/tickets.csv")


def extract(ticket_id, text, max_attempts):
    feedback = ""
    prompt_chars = 0
    last_failure = ""

    for attempt in range(1, max_attempts + 1):
        prompt = build_prompt(text, feedback)
        prompt_chars += len(prompt)

        raw = mock_extract(prompt, ticket_id, attempt)

        try:
            result = parse(raw)
        except ValueError as exc:
            last_failure = str(exc)
            feedback = (
                "Your previous response was invalid: "
                + last_failure
            )
            continue

        problems = check(result)

        if problems:
            last_failure = "validation: " + "; ".join(problems)
            feedback = (
                "Your previous response was invalid: "
                + last_failure
            )
            continue

        return {
            "status": "accepted",
            "attempts": attempt,
            "failure_reason": "",
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
            "prompt_chars": prompt_chars,
            "result": result,
        }

    return {
        "status": "rejected",
        "attempts": max_attempts,
        "failure_reason": last_failure,
        "issue_type": "",
        "urgency": "",
        "prompt_chars": prompt_chars,
        "result": None,
    }


def expected_issue_type(category):
    category = str(category).strip().lower()

    mapping = {
        "billing": "billing",
        "router": "technical",
        "roaming": "technical",
        "sim": "technical",
        "cancellation": "cancellation",
        "other": "other",
    }

    return mapping.get(category, "other")


def run_experiment(tickets, max_attempts):
    records = []
    total_prompt_chars = 0

    for row in tickets.itertuples(index=False):
        cleaned = clean_for_prompt(row.text)

        result = extract(
            row.ticket_id,
            cleaned,
            max_attempts,
        )

        total_prompt_chars += result["prompt_chars"]

        records.append({
            "ticket_id": row.ticket_id,
            "status": result["status"],
            "attempts": result["attempts"],
            "failure_reason": result["failure_reason"],
            "issue_type": result["issue_type"],
            "urgency": result["urgency"],
        })

    accepted = sum(
        record["status"] == "accepted"
        for record in records
    )

    return records, {
        "max_attempts": max_attempts,
        "accepted": accepted,
        "rejected": len(records) - accepted,
        "mean_attempts": sum(
            record["attempts"] for record in records
        ) / len(records),
        "prompt_chars": total_prompt_chars,
    }


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    tickets = pd.read_csv(TICKETS)
    tickets = tickets.sort_values(
        "ticket_id",
        kind="stable",
    ).head(300).reset_index(drop=True)

    tradeoff_rows = []
    two_attempt_records = None

    for max_attempts in [1, 2, 3]:
        records, summary = run_experiment(
            tickets,
            max_attempts,
        )

        tradeoff_rows.append(summary)

        if max_attempts == 2:
            two_attempt_records = records

    pd.DataFrame(tradeoff_rows).to_csv(
        OUTPUT / "extraction_tradeoff.csv",
        index=False,
    )

    results = pd.DataFrame(two_attempt_records)

    results.to_csv(
        OUTPUT / "extraction_results.csv",
        index=False,
    )

    before = sum(len(str(text)) for text in tickets["text"])
    after = sum(
        len(clean_for_prompt(str(text)))
        for text in tickets["text"]
    )

    reduction_pct = (
        (before - after) / before * 100
        if before else 0
    )

    with open(
        OUTPUT / "prompt_cleaning.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({
            "chars_before": int(before),
            "chars_after": int(after),
            "reduction_pct": round(reduction_pct, 2),
        }, f, indent=4)

    accepted = results[results["status"] == "accepted"]

    joined = accepted.merge(
        tickets[["ticket_id", "category"]],
        on="ticket_id",
        how="left",
    )

    if len(joined):
        agreement = (
            joined.apply(
                lambda row: row["issue_type"]
                == expected_issue_type(row["category"]),
                axis=1,
            ).mean()
        )
    else:
        agreement = 0.0

    with open(
        OUTPUT / "extraction_quality.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump({
            "accepted": int(len(accepted)),
            "issue_type_agreement": float(agreement),
        }, f, indent=4)

    print("Extraction complete.")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))


if __name__ == "__main__":
    main()
