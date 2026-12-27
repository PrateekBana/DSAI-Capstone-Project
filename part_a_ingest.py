# part_a_ingest.py

import json
import os
import time

import requests

from mock_api import MockTicketAPI


def fetch_all(api, per_page=50, sleep=time.sleep):
    """
    Fetch every ticket from the paginated API.

    Returns:
        rows: deduplicated ticket records
        stats: ingestion statistics
    """

    token = os.environ.get("CARE_API_TOKEN", "demo-key")

    headers = {
        "Authorization": f"Bearer {token}"
    }

    stats = {
        "raw_rows_fetched": 0,
        "unique_tickets": 0,
        "duplicates_removed": 0,
        "api_calls": 0,
        "pages_with_data": 0,
        "rate_limited_429": 0,
        "timeouts": 0,
        "simulated_wait_seconds": 0,
    }

    rows = []
    page = 1

    while True:
        consecutive_failures = 0

        while True:
            stats["api_calls"] += 1

            try:
                response = api.get(
                    page=page,
                    per_page=per_page,
                    headers=headers,
                )

            except requests.exceptions.Timeout:
                stats["timeouts"] += 1
                consecutive_failures += 1

                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive attempts"
                    )

                wait_seconds = 2 ** (consecutive_failures - 1)

                stats["simulated_wait_seconds"] += wait_seconds
                sleep(wait_seconds)
                continue

            status = response.status_code

            if status == 429:
                stats["rate_limited_429"] += 1
                consecutive_failures += 1

                if consecutive_failures >= 5:
                    raise RuntimeError(
                        f"Page {page} failed after 5 consecutive attempts"
                    )

                retry_after = response.headers.get("Retry-After")

                if retry_after is not None:
                    wait_seconds = float(retry_after)
                else:
                    wait_seconds = 2 ** (consecutive_failures - 1)

                stats["simulated_wait_seconds"] += wait_seconds
                sleep(wait_seconds)
                continue

            if status in (400, 401):
                raise RuntimeError(
                    f"Ticket API request failed with HTTP status {status}"
                )

            if not response.ok:
                raise RuntimeError(
                    f"Ticket API request failed with HTTP status {status}"
                )

            page_rows = response.json()
            break

        # The first empty page ends pagination.
        # Its request has already been counted in api_calls.
        if not page_rows:
            break

        stats["pages_with_data"] += 1
        stats["raw_rows_fetched"] += len(page_rows)

        rows.extend(page_rows)
        page += 1

    # Keep the first occurrence of each ticket_id.
    unique_rows = []
    seen_ticket_ids = set()

    for row in rows:
        ticket_id = row.get("ticket_id")

        if ticket_id in seen_ticket_ids:
            continue

        seen_ticket_ids.add(ticket_id)
        unique_rows.append(row)

    stats["unique_tickets"] = len(unique_rows)
    stats["duplicates_removed"] = (
        stats["raw_rows_fetched"] - stats["unique_tickets"]
    )

    return unique_rows, stats


def check_auth_failure():
    """
    Make one request without an Authorization header.

    The expected result from MockTicketAPI is HTTP 401.
    The request must not be retried.
    """

    api = MockTicketAPI()

    status = None
    retried = False

    try:
        response = api.get(
            page=1,
            per_page=50,
            headers={},
        )

        status = response.status_code

        if status in (400, 401):
            raise RuntimeError(
                f"Ticket API request failed with HTTP status {status}"
            )

    except RuntimeError as error:
        message = str(error)

        if "401" in message:
            status = 401
        else:
            raise

    return status, retried


def write_ingest_report(stats):
    os.makedirs("outputs", exist_ok=True)

    auth_status, auth_retried = check_auth_failure()

    report = {
        "raw_rows_fetched": stats["raw_rows_fetched"],
        "unique_tickets": stats["unique_tickets"],
        "duplicates_removed": stats["duplicates_removed"],
        "api_calls": stats["api_calls"],
        "pages_with_data": stats["pages_with_data"],
        "rate_limited_429": stats["rate_limited_429"],
        "timeouts": stats["timeouts"],
        "simulated_wait_seconds": stats["simulated_wait_seconds"],
        "auth_failure_status": auth_status,
        "auth_failure_retried": auth_retried,
    }

    with open(
        "outputs/ingest_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=4)

    return report


def main():
    api = MockTicketAPI()

    rows, stats = fetch_all(
        api,
        per_page=50,
        sleep=lambda seconds: None,
    )

    report = write_ingest_report(stats)

    print("Ticket ingestion complete")
    print(json.dumps(report, indent=4))

    return rows


if __name__ == "__main__":
    main()