import csv
import os
import sqlite3

import pandas as pd


DB_PATH = "data/care.db"


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    enabled = con.execute(
        "PRAGMA foreign_keys"
    ).fetchone()[0]

    if enabled != 1:
        raise RuntimeError("SQLite foreign keys are not enabled")

    return con


def read_csv(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False,
    )


def sql_value(value):
    if value is None:
        return None

    if pd.isna(value):
        return None

    value = str(value).strip()

    if value == "":
        return None

    return value


def number(value, cast=float):
    value = sql_value(value)

    if value is None:
        return None

    return cast(value)


def autopay_value(value):
    value = str(value).strip().lower()

    if value == "yes":
        return 1

    if value == "no":
        return 0

    raise ValueError(f"Unexpected autopay value: {value!r}")


def load_plans(con):
    df = read_csv("data/plans.csv")

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["plan_id"],
            r["plan_name"],
            r["line"],
            number(r["monthly_price_inr"]),
            number(r["data_cap_gb"]),
        ))

    con.executemany(
        """
        INSERT INTO plans (
            plan_id,
            plan_name,
            line,
            monthly_price_inr,
            data_cap_gb
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_agents(con):
    df = read_csv("data/agents.csv")

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["agent_id"],
            r["agent_name"],
            r["city"],
            number(r["hours_before"]),
            number(r["hours_after"]),
        ))

    con.executemany(
        """
        INSERT INTO agents (
            agent_id,
            agent_name,
            city,
            hours_before,
            hours_after
        )
        VALUES (?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_subscribers(con):
    df = read_csv("data/clean/subscribers.csv")

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["subscriber_id"],
            r["name"],
            r["phone"],
            r["city"],
            r["plan_id"],
            r["contract"],
            number(r["tenure_months"], int),
            number(r["monthly_charges_inr"]),
            number(r["support_calls_30d"], int),
            autopay_value(r["autopay"]),
            sql_value(r["signup_date"]),
            sql_value(r["cancellation_reason"]),
            number(r["retention_offer_declined"], int),
            number(r["churned"], int),
        ))

    con.executemany(
        """
        INSERT INTO subscribers (
            subscriber_id,
            name,
            phone,
            city,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            support_calls_30d,
            autopay,
            signup_date,
            cancellation_reason,
            retention_offer_declined,
            churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_tickets(con):
    df = read_csv("data/clean/tickets.csv")

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["ticket_id"],
            r["subscriber_id"],
            r["created_at"],
            r["category"],
            r["channel"],
            r["priority"],
            r["city"],
            r["agent_id"],
            number(r["resolution_hours"]),
        ))

    con.executemany(
        """
        INSERT INTO tickets (
            ticket_id,
            subscriber_id,
            created_at,
            category,
            channel,
            priority,
            city,
            agent_id,
            resolution_hours
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def load_usage(con):
    df = read_csv("data/clean/monthly_usage.csv")

    rows = []

    for _, r in df.iterrows():
        rows.append((
            r["subscriber_id"],
            r["month"],
            number(r["data_gb"]),
        ))

    con.executemany(
        """
        INSERT INTO monthly_usage (
            subscriber_id,
            month,
            data_gb
        )
        VALUES (?, ?, ?)
        """,
        rows,
    )


def write_db_counts(con):
    tables = [
        "plans",
        "subscribers",
        "agents",
        "tickets",
        "monthly_usage",
    ]

    rows = []

    for table in tables:
        count = con.execute(
            f"SELECT COUNT(*) FROM {table}"
        ).fetchone()[0]

        rows.append((table, count))

    os.makedirs("outputs", exist_ok=True)

    pd.DataFrame(
        rows,
        columns=["table", "rows"],
    ).to_csv(
        "outputs/db_counts.csv",
        index=False,
    )


def subscriber_test_values(con, subscriber_id):
    row = con.execute(
        """
        SELECT
            subscriber_id,
            name,
            phone,
            city,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            support_calls_30d,
            autopay,
            signup_date,
            cancellation_reason,
            retention_offer_declined,
            churned
        FROM subscribers
        WHERE subscriber_id = ?
        """,
        (subscriber_id,),
    ).fetchone()

    return row


def run_constraint_test(con, name, insert_sql, values):
    """
    Each test is isolated in a savepoint and rolled back.
    """

    con.execute("SAVEPOINT constraint_test")

    raised = False
    message = ""

    try:
        con.execute(insert_sql, values)
    except sqlite3.IntegrityError as error:
        raised = True
        message = str(error)
    finally:
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")

    return {
        "test": name,
        "raised": raised,
        "message": message,
    }


def run_defaults_test(con):
    """
    Insert a valid temporary subscriber without country
    or support_calls_30d and inspect their defaults.
    """

    con.execute("SAVEPOINT defaults_test")

    message = ""

    try:
        con.execute(
            """
            INSERT INTO subscribers (
                subscriber_id,
                name,
                phone,
                city,
                plan_id,
                contract,
                tenure_months,
                monthly_charges_inr,
                autopay,
                retention_offer_declined,
                churned
            )
            VALUES (
                'STEST_DEFAULT',
                'Default Test',
                '9999999999',
                'Test City',
                'P01',
                'month-to-month',
                1,
                100,
                0,
                0,
                0
            )
            """
        )

        row = con.execute(
            """
            SELECT country, support_calls_30d
            FROM subscribers
            WHERE subscriber_id = 'STEST_DEFAULT'
            """
        ).fetchone()

        message = (
            f"country={row[0]};"
            f"support_calls_30d={row[1]}"
        )

    finally:
        con.execute("ROLLBACK TO defaults_test")
        con.execute("RELEASE defaults_test")

    return {
        "test": "defaults",
        "raised": False,
        "message": message,
    }


def write_constraint_tests(con):
    base = subscriber_test_values(
        con,
        "S0001",
    )

    if base is None:
        raise RuntimeError("S0001 was not found in subscribers")

    (
        subscriber_id,
        name,
        phone,
        city,
        plan_id,
        contract,
        tenure,
        charges,
        support_calls,
        autopay,
        signup_date,
        cancellation_reason,
        declined,
        churned,
    ) = base

    subscriber_insert = """
        INSERT INTO subscribers (
            subscriber_id,
            name,
            phone,
            city,
            plan_id,
            contract,
            tenure_months,
            monthly_charges_inr,
            support_calls_30d,
            autopay,
            signup_date,
            cancellation_reason,
            retention_offer_declined,
            churned
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """

    def subscriber_values(**overrides):
        values = {
            "subscriber_id": "STEST",
            "name": "Constraint Test",
            "phone": "8888888888",
            "city": "Test City",
            "plan_id": "P01",
            "contract": "month-to-month",
            "tenure_months": 1,
            "monthly_charges_inr": 100.0,
            "support_calls_30d": 0,
            "autopay": 0,
            "signup_date": None,
            "cancellation_reason": None,
            "retention_offer_declined": 0,
            "churned": 0,
        }

        values.update(overrides)

        return tuple(values.values())

    results = []

    # 1. Foreign key: unknown plan.
    results.append(
        run_constraint_test(
            con,
            "fk_unknown_plan",
            subscriber_insert,
            subscriber_values(
                plan_id="P99",
            ),
        )
    )

    # 2. Primary key: duplicate subscriber ID.
    results.append(
        run_constraint_test(
            con,
            "pk_duplicate",
            subscriber_insert,
            subscriber_values(
                subscriber_id="S0001",
                phone="8888888888",
            ),
        )
    )

    # 3. Unique phone: reuse S0001's phone.
    results.append(
        run_constraint_test(
            con,
            "unique_phone",
            subscriber_insert,
            subscriber_values(
                phone=phone,
            ),
        )
    )

    # 4. NOT NULL: missing subscriber name.
    results.append(
        run_constraint_test(
            con,
            "not_null_name",
            subscriber_insert,
            subscriber_values(
                name=None,
            ),
        )
    )

    # 5. Foreign key: unknown subscriber in ticket.
    results.append(
        run_constraint_test(
            con,
            "fk_unknown_subscriber",
            """
            INSERT INTO tickets (
                ticket_id,
                subscriber_id,
                created_at,
                category,
                channel,
                priority,
                city,
                agent_id,
                resolution_hours
            )
            VALUES (
                'TSTEST',
                'S9999',
                '2026-10-01T00:00:00',
                'Billing',
                'App',
                'Low',
                'Test City',
                'A01',
                1.0
            )
            """,
            (),
        )
    )

    # 6. Defaults.
    results.append(
        run_defaults_test(con)
    )

    pd.DataFrame(
        results,
        columns=["test", "raised", "message"],
    ).to_csv(
        "outputs/constraint_tests.csv",
        index=False,
    )


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    # This connection enables foreign keys before schema creation.
    con = connect()

    try:
        with open(
            "schema.sql",
            "r",
            encoding="utf-8",
        ) as file:
            schema = file.read()

        con.executescript(schema)

        load_plans(con)
        load_agents(con)
        load_subscribers(con)
        load_tickets(con)
        load_usage(con)

        con.commit()

        write_db_counts(con)
        write_constraint_tests(con)

        # Constraint tests must not change the actual table counts.
        write_db_counts(con)

    finally:
        con.close()

    print("SQLite database created:", DB_PATH)
    print("Database counts: outputs/db_counts.csv")
    print("Constraint tests: outputs/constraint_tests.csv")


if __name__ == "__main__":
    main()