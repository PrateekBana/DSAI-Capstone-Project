import os
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd


DB_PATH = "data/care.db"


def read_table(con, table):
    return pd.read_sql_query(
        f"SELECT * FROM {table}",
        con,
    )


def read_sql_output(name):
    return pd.read_csv(
        f"outputs/sql_{name}.csv"
    )


def sorted_frame(df, columns):
    return df.sort_values(
        columns,
        kind="stable",
    ).reset_index(drop=True)


def compare_frames(sql_df, other_df, sort_columns):
    """
    Compare two result frames by column names and values.

    Numeric values use the project tolerance.
    """

    sql_df = sql_df.copy()
    other_df = other_df.copy()

    if list(sql_df.columns) != list(other_df.columns):
        return False

    sql_df = sorted_frame(sql_df, sort_columns)
    other_df = sorted_frame(other_df, sort_columns)

    if len(sql_df) != len(other_df):
        return False

    for column in sql_df.columns:
        left = sql_df[column]
        right = other_df[column]

        if (
            pd.api.types.is_numeric_dtype(left)
            or pd.api.types.is_numeric_dtype(right)
        ):
            a = pd.to_numeric(left, errors="coerce").to_numpy(
                dtype=float
            )
            b = pd.to_numeric(right, errors="coerce").to_numpy(
                dtype=float
            )

            if not np.allclose(
                a,
                b,
                atol=0.01 + 1e-9,
                rtol=0,
                equal_nan=True,
            ):
                return False

        else:
            a = left.fillna("").astype(str).to_numpy()
            b = right.fillna("").astype(str).to_numpy()

            if not np.array_equal(a, b):
                return False

    return True


def pandas_q02(subscribers, plans):
    joined = subscribers.merge(
        plans[["plan_id"]],
        on="plan_id",
        how="inner",
    )

    result = (
        joined.groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", "mean"),
        )
    )

    result["avg_charges_inr"] = (
        result["avg_charges_inr"].round(2)
    )

    result["churn_rate_pct"] = (
        result["churn_rate_pct"] * 100
    ).round(2)

    return result[
        [
            "plan_id",
            "subscribers",
            "avg_charges_inr",
            "churn_rate_pct",
        ]
    ].sort_values("plan_id").reset_index(drop=True)


def pandas_q03(subscribers, plans):
    counts = (
        subscribers.groupby("plan_id")
        .size()
        .rename("subscribers")
        .reset_index()
    )

    result = plans[
        ["plan_id", "plan_name"]
    ].merge(
        counts,
        on="plan_id",
        how="left",
    )

    result["subscribers"] = (
        result["subscribers"].fillna(0).astype(int)
    )

    return result.sort_values(
        "plan_id"
    ).reset_index(drop=True)


def pandas_q05(tickets):
    billing = set(
        tickets.loc[
            tickets["category"].str.lower() == "billing",
            "subscriber_id",
        ].unique()
    )

    router = set(
        tickets.loc[
            tickets["category"].str.lower() == "router",
            "subscriber_id",
        ].unique()
    )

    return pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])


def pandas_q07(subscribers):
    df = subscribers.copy()

    df["row_num"] = (
        df.sort_values(
            ["monthly_charges_inr", "subscriber_id"],
            ascending=[False, True],
            kind="stable",
        )
        .groupby("city")
        .cumcount()
        .add(1)
    )

    df["rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="min", ascending=False)
    )

    df["dense_rnk"] = (
        df.groupby("city")["monthly_charges_inr"]
        .rank(method="dense", ascending=False)
    )

    df["city_avg_charges_inr"] = (
        df.groupby("city")["monthly_charges_inr"]
        .transform("mean")
        .round(2)
    )

    df = df[df["row_num"] <= 3].copy()

    df["row_num"] = df["row_num"].astype(int)
    df["rnk"] = df["rnk"].astype(int)
    df["dense_rnk"] = df["dense_rnk"].astype(int)

    return df[
        [
            "city",
            "subscriber_id",
            "monthly_charges_inr",
            "row_num",
            "rnk",
            "dense_rnk",
            "city_avg_charges_inr",
        ]
    ].sort_values(
        ["city", "row_num"]
    ).reset_index(drop=True)


def pandas_q08(usage):
    df = usage.copy()

    df["month"] = pd.to_datetime(
        df["month"],
        format="%Y-%m",
    )

    df = df.sort_values(
        ["subscriber_id", "month"],
        kind="stable",
    ).copy()

    grouped = df.groupby("subscriber_id", sort=False)

    df["usage_sep_gb"] = grouped["data_gb"].shift(1)

    df["usage_change_pct"] = (
        100
        * (df["data_gb"] - df["usage_sep_gb"])
        / df["usage_sep_gb"].replace(0, np.nan)
    ).round(2)

    df["usage_3m_avg_gb"] = (
        df.groupby("subscriber_id", sort=False)["data_gb"]
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
        .round(2)
    )

    october = df[
        df["month"] == pd.Timestamp("2026-10-01")
    ].copy()

    result = october.rename(
        columns={
            "data_gb": "usage_oct_gb",
        }
    )

    return result[
        [
            "subscriber_id",
            "usage_oct_gb",
            "usage_sep_gb",
            "usage_change_pct",
            "usage_3m_avg_gb",
        ]
    ].sort_values(
        "subscriber_id"
    ).reset_index(drop=True)


def duckdb_q07(subscribers):
    duckdb.register(
        "subscribers_df",
        subscribers,
    )

    result = duckdb.sql(
        """
        WITH ranked AS (
            SELECT
                city,
                subscriber_id,
                monthly_charges_inr,

                ROW_NUMBER() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC, subscriber_id
                ) AS row_num,

                RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS rnk,

                DENSE_RANK() OVER (
                    PARTITION BY city
                    ORDER BY monthly_charges_inr DESC
                ) AS dense_rnk,

                ROUND(
                    AVG(monthly_charges_inr) OVER (
                        PARTITION BY city
                    ),
                    2
                ) AS city_avg_charges_inr

            FROM subscribers_df
        )
        SELECT
            city,
            subscriber_id,
            monthly_charges_inr,
            row_num,
            rnk,
            dense_rnk,
            city_avg_charges_inr
        FROM ranked
        WHERE row_num <= 3
        ORDER BY city, row_num
        """
    ).df()

    return result


def duckdb_q08(usage):
    duckdb.register(
        "usage_df",
        usage,
    )

    return duckdb.sql(
        """
        WITH usage_windows AS (
            SELECT
                subscriber_id,
                month,
                data_gb,

                LAG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                ) AS usage_sep_gb,

                AVG(data_gb) OVER (
                    PARTITION BY subscriber_id
                    ORDER BY month
                    ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                ) AS usage_3m_avg_gb

            FROM usage_df
        )
        SELECT
            subscriber_id,
            data_gb AS usage_oct_gb,
            usage_sep_gb,
            ROUND(
                100.0 * (data_gb - usage_sep_gb)
                / NULLIF(usage_sep_gb, 0),
                2
            ) AS usage_change_pct,
            ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
        FROM usage_windows
        WHERE month = '2026-10'
        ORDER BY subscriber_id
        """
    ).df()


def run_unpaged_q01(con):
    sql = """
        SELECT COUNT(*)
        FROM subscribers
        WHERE city IN ('Delhi', 'Pune')
          AND monthly_charges_inr BETWEEN 600 AND 900
          AND name LIKE 'A%'
    """

    count = con.execute(sql).fetchone()[0]

    with open(
        "outputs/q01_unpaged_rows.txt",
        "w",
        encoding="utf-8",
    ) as file:
        file.write(f"{count}\n")

    return count


def time_call(function):
    start = time.perf_counter()
    result = function()
    elapsed = time.perf_counter() - start

    return result, elapsed


def main():
    os.makedirs("outputs", exist_ok=True)

    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")

    try:
        subscribers = read_table(con, "subscribers")
        plans = read_table(con, "plans")
        tickets = read_table(con, "tickets")
        usage = read_table(con, "monthly_usage")

        # Convert database numeric fields explicitly.
        for column in [
            "monthly_charges_inr"
        ]:
            subscribers[column] = pd.to_numeric(
                subscribers[column]
            )

        for column in [
            "tenure_months",
            "support_calls_30d",
            "autopay",
            "retention_offer_declined",
            "churned",
        ]:
            subscribers[column] = pd.to_numeric(
                subscribers[column]
            )

        usage["data_gb"] = pd.to_numeric(
            usage["data_gb"]
        )

        # -------------------------------------------------
        # Reconciliation: SQL versus pandas.
        # -------------------------------------------------

        pandas_results = {
            "q02_plan_summary": (
                pandas_q02(subscribers, plans),
                ["plan_id"],
            ),
            "q03_plan_leftjoin": (
                pandas_q03(subscribers, plans),
                ["plan_id"],
            ),
            "q05_set_operations": (
                pandas_q05(tickets),
                [],
            ),
            "q07_top_per_city": (
                pandas_q07(subscribers),
                ["city", "row_num"],
            ),
            "q08_usage_trend": (
                pandas_q08(usage),
                ["subscriber_id"],
            ),
        }

        reconciliation_rows = []

        for name, (other, sort_columns) in pandas_results.items():
            sql_result = read_sql_output(name)

            match = compare_frames(
                sql_result,
                other,
                sort_columns,
            )

            reconciliation_rows.append({
                "query": name,
                "engine": "pandas",
                "rows_sql": len(sql_result),
                "rows_other": len(other),
                "match": bool(match),
            })

        # DuckDB independently recomputes q07.
        sql_q07 = read_sql_output("q07_top_per_city")
        duck_q07 = duckdb_q07(subscribers)

        duck_match = compare_frames(
            sql_q07,
            duck_q07,
            ["city", "row_num"],
        )

        reconciliation_rows.append({
            "query": "q07_top_per_city",
            "engine": "duckdb",
            "rows_sql": len(sql_q07),
            "rows_other": len(duck_q07),
            "match": bool(duck_match),
        })

        pd.DataFrame(
            reconciliation_rows,
            columns=[
                "query",
                "engine",
                "rows_sql",
                "rows_other",
                "match",
            ],
        ).to_csv(
            "outputs/sql_pandas_reconciliation.csv",
            index=False,
        )

        # -------------------------------------------------
        # q01 without LIMIT/OFFSET.
        # -------------------------------------------------

        unpaged_count = run_unpaged_q01(con)

        print("q01 unpaged rows:", unpaged_count)

        # -------------------------------------------------
        # Engine timing for q07 and q08.
        # -------------------------------------------------

        q07_sql = """
            WITH ranked AS (
                SELECT
                    city,
                    subscriber_id,
                    monthly_charges_inr,
                    ROW_NUMBER() OVER (
                        PARTITION BY city
                        ORDER BY monthly_charges_inr DESC, subscriber_id
                    ) AS row_num,
                    RANK() OVER (
                        PARTITION BY city
                        ORDER BY monthly_charges_inr DESC
                    ) AS rnk,
                    DENSE_RANK() OVER (
                        PARTITION BY city
                        ORDER BY monthly_charges_inr DESC
                    ) AS dense_rnk,
                    ROUND(
                        AVG(monthly_charges_inr) OVER (
                            PARTITION BY city
                        ),
                        2
                    ) AS city_avg_charges_inr
                FROM subscribers
            )
            SELECT *
            FROM ranked
            WHERE row_num <= 3
            ORDER BY city, row_num
        """

        q08_sql = """
            WITH usage_windows AS (
                SELECT
                    subscriber_id,
                    month,
                    data_gb,
                    LAG(data_gb) OVER (
                        PARTITION BY subscriber_id
                        ORDER BY month
                    ) AS usage_sep_gb,
                    AVG(data_gb) OVER (
                        PARTITION BY subscriber_id
                        ORDER BY month
                        ROWS BETWEEN 2 PRECEDING AND CURRENT ROW
                    ) AS usage_3m_avg_gb
                FROM monthly_usage
            )
            SELECT
                subscriber_id,
                data_gb AS usage_oct_gb,
                usage_sep_gb,
                ROUND(
                    100.0 * (data_gb - usage_sep_gb)
                    / NULLIF(usage_sep_gb, 0),
                    2
                ) AS usage_change_pct,
                ROUND(usage_3m_avg_gb, 2) AS usage_3m_avg_gb
            FROM usage_windows
            WHERE month = '2026-10'
            ORDER BY subscriber_id
        """

        engine_rows = []

        # SQLite timings.
        for query_name, sql in [
            ("q07", q07_sql),
            ("q08", q08_sql),
        ]:
            _, seconds = time_call(
                lambda sql=sql: pd.read_sql_query(sql, con)
            )

            engine_rows.append({
                "engine": "SQLite",
                "query": query_name,
                "seconds": seconds,
            })

        # pandas timings.
        for query_name, function in [
            ("q07", lambda: pandas_q07(subscribers)),
            ("q08", lambda: pandas_q08(usage)),
        ]:
            _, seconds = time_call(function)

            engine_rows.append({
                "engine": "pandas",
                "query": query_name,
                "seconds": seconds,
            })

        # DuckDB timings.
        for query_name, function in [
            ("q07", lambda: duckdb_q07(subscribers)),
            ("q08", lambda: duckdb_q08(usage)),
        ]:
            _, seconds = time_call(function)

            engine_rows.append({
                "engine": "DuckDB",
                "query": query_name,
                "seconds": seconds,
            })

        pd.DataFrame(
            engine_rows,
            columns=["engine", "query", "seconds"],
        ).to_csv(
            "outputs/engine_comparison.csv",
            index=False,
        )

        print("\nReconciliation:")
        print(
            pd.read_csv(
                "outputs/sql_pandas_reconciliation.csv"
            ).to_string(index=False)
        )

        print("\nEngine comparison:")
        print(
            pd.read_csv(
                "outputs/engine_comparison.csv"
            ).to_string(index=False)
        )

    finally:
        con.close()


if __name__ == "__main__":
    main()