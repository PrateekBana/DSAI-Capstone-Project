
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]
ALPHA = 0.05


def ensure_output_directory():
    OUTPUTS.mkdir(parents=True, exist_ok=True)


def load_data():
    tickets = pd.read_csv(DATA / "clean" / "tickets.csv")
    agents = pd.read_csv(DATA / "agents.csv")

    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )

    tickets["created_at"] = pd.to_datetime(
        tickets["created_at"], errors="coerce"
    )

    agents["hours_before"] = pd.to_numeric(
        agents["hours_before"], errors="coerce"
    )

    agents["hours_after"] = pd.to_numeric(
        agents["hours_after"], errors="coerce"
    )

    closed = tickets.loc[
        tickets["resolution_hours"].notna()
    ].copy()

    return tickets, agents, closed


def write_descriptives(closed):
    values = closed["resolution_hours"]

    rows = [
        ("n", len(values)),
        ("mean", values.mean()),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", values.std(ddof=0)),
        ("skew", values.skew()),
        ("q1", values.quantile(0.25)),
        ("q3", values.quantile(0.75)),
    ]

    result = pd.DataFrame(rows, columns=["metric", "value"])
    result.to_csv(OUTPUTS / "descriptives.csv", index=False)


def write_outliers(closed):
    values = closed["resolution_hours"].to_numpy(dtype=float)

    q1 = np.quantile(values, 0.25)
    q3 = np.quantile(values, 0.75)
    iqr = q3 - q1

    rows = []

    for multiplier in [1.0, 1.5, 3.0]:
        upper_fence = q3 + multiplier * iqr

        count = int(np.sum(values > upper_fence))

        rows.append({
            "method": "IQR",
            "parameter": multiplier,
            "count": count,
        })

    population_mean = np.mean(values)
    population_std = np.std(values, ddof=0)

    z_scores = (
        values - population_mean
    ) / population_std

    z_count = int(np.sum(np.abs(z_scores) > 3))

    rows.append({
        "method": "z-score",
        "parameter": 3,
        "count": z_count,
    })

    pd.DataFrame(rows).to_csv(
        OUTPUTS / "outliers.csv",
        index=False,
    )


def city_tvd(sample, population):
    sample_shares = sample["city"].value_counts(
        normalize=True
    )

    population_shares = population["city"].value_counts(
        normalize=True
    )

    all_cities = sorted(
        set(sample_shares.index)
        | set(population_shares.index)
    )

    sample_shares = sample_shares.reindex(
        all_cities, fill_value=0
    )

    population_shares = population_shares.reindex(
        all_cities, fill_value=0
    )

    return float(
        0.5 * np.abs(
            sample_shares - population_shares
        ).sum()
    )


def write_sampling(closed):
    population_mean = closed["resolution_hours"].mean()

    srs = closed.sample(
        n=400,
        random_state=7,
    )

    stratified = (
        closed.groupby("city", group_keys=False)
        .sample(
            frac=400 / len(closed),
            random_state=7,
        )
    )

    convenience = (
        closed.sort_values(
            ["city", "ticket_id"],
            kind="stable",
        )
        .head(400)
    )

    samples = [
        ("srs", srs),
        ("stratified", stratified),
        ("convenience", convenience),
    ]

    rows = []

    for method, sample in samples:
        sample_mean = sample["resolution_hours"].mean()

        rows.append({
            "method": method,
            "n": len(sample),
            "mean_error": abs(
                sample_mean - population_mean
            ),
            "city_tvd": city_tvd(sample, closed),
        })

    pd.DataFrame(rows).to_csv(
        OUTPUTS / "sampling.csv",
        index=False,
    )


def write_clt(closed):
    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    rng = np.random.default_rng(42)

    means = []

    for _ in range(500):
        sample = rng.choice(
            values,
            size=50,
            replace=True,
        )

        means.append(np.mean(sample))

    means = np.asarray(means)

    population_std = np.std(values, ddof=0)

    empirical_sd = np.std(means, ddof=1)

    theoretical_se = population_std / np.sqrt(50)

    result = {
        "empirical_sd_of_means": float(empirical_sd),
        "theoretical_se": float(theoretical_se),
        "ratio": float(empirical_sd / theoretical_se),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(pd.Series(values).skew()),
    }

    with open(
        OUTPUTS / "clt.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(result, f, indent=4)


def two_sided_t_pvalue(statistic, degrees_of_freedom):
    return float(
        2 * stats.t.sf(
            abs(statistic),
            df=degrees_of_freedom,
        )
    )


def make_test_row(
    test_id,
    description,
    statistic,
    df,
    p_value,
):
    return {
        "test_id": test_id,
        "description": description,
        "statistic": float(statistic),
        "df": int(df),
        "p_value": float(p_value),
        "decision": (
            "reject_H0"
            if p_value < ALPHA
            else "fail_to_reject_H0"
        ),
    }


def write_hypothesis_tests(closed, agents, tickets):
    rows = []

    # T1: One-sample t-test.
    # H0: Mean closed-ticket resolution time = 24 hours.

    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    n = len(values)
    mean = np.mean(values)
    sample_std = np.std(values, ddof=1)

    t1_statistic = (
        (mean - 24)
        / (sample_std / np.sqrt(n))
    )

    t1_df = n - 1

    t1_p = two_sided_t_pvalue(
        t1_statistic,
        t1_df,
    )

    rows.append(make_test_row(
        "T1",
        "One-sample test: mean resolution time equals 24 hours",
        t1_statistic,
        t1_df,
        t1_p,
    ))

    # T2: Independent two-sample t-test.
    # H0: Weekday and weekend mean resolution times are equal.

    weekday_mask = (
        closed["created_at"].dt.day_of_week < 5
    )

    weekday = closed.loc[
        weekday_mask, "resolution_hours"
    ].to_numpy(dtype=float)

    weekend = closed.loc[
        ~weekday_mask, "resolution_hours"
    ].to_numpy(dtype=float)

    n1 = len(weekday)
    n2 = len(weekend)

    mean1 = np.mean(weekday)
    mean2 = np.mean(weekend)

    variance1 = np.var(weekday, ddof=1)
    variance2 = np.var(weekend, ddof=1)

    t2_statistic = (
        (mean1 - mean2)
        / np.sqrt(
            variance1 / n1
            + variance2 / n2
        )
    )

    # The assignment explicitly requires this simplified df.
    t2_df = n1 + n2 - 2

    t2_p = two_sided_t_pvalue(
        t2_statistic,
        t2_df,
    )

    rows.append(make_test_row(
        "T2",
        "Independent two-sample test: weekday versus weekend resolution time",
        t2_statistic,
        t2_df,
        t2_p,
    ))

    # T3: Paired t-test.
    # H0: Mean agent improvement is zero.

    paired = agents[
        ["hours_before", "hours_after"]
    ].dropna()

    differences = (
        paired["hours_before"]
        - paired["hours_after"]
    ).to_numpy(dtype=float)

    n3 = len(differences)

    difference_mean = np.mean(differences)
    difference_std = np.std(
        differences,
        ddof=1,
    )

    t3_statistic = (
        difference_mean
        / (difference_std / np.sqrt(n3))
    )

    t3_df = n3 - 1

    t3_p = two_sided_t_pvalue(
        t3_statistic,
        t3_df,
    )

    rows.append(make_test_row(
        "T3",
        "Paired test: agent hours before versus after",
        t3_statistic,
        t3_df,
        t3_p,
    ))

    # T4: One-way ANOVA.
    # H0: All four metro cities have equal mean resolution time.

    metro = closed[
        closed["city"].isin(METRO_CITIES)
    ]

    groups = [
        metro.loc[
            metro["city"] == city,
            "resolution_hours",
        ].to_numpy(dtype=float)
        for city in METRO_CITIES
    ]

    f_statistic, t4_p = stats.f_oneway(*groups)

    t4_df = len(groups) - 1

    rows.append(make_test_row(
        "T4",
        "One-way ANOVA: resolution time across four metro cities",
        f_statistic,
        t4_df,
        t4_p,
    ))

    # T5: Chi-square test of independence.
    # H0: Channel mix does not depend on city.

    contingency = pd.crosstab(
        metro["city"],
        metro["channel"],
    )

    chi2_statistic, t5_p, t5_df, _ = (
        stats.chi2_contingency(
            contingency,
            correction=False,
        )
    )

    rows.append(make_test_row(
        "T5",
        "Chi-square independence test: city versus channel",
        chi2_statistic,
        t5_df,
        t5_p,
    ))

    pd.DataFrame(rows).to_csv(
        OUTPUTS / "hypothesis_tests.csv",
        index=False,
    )


def write_confidence_intervals(closed):
    rows = []

    for city in METRO_CITIES:
        values = closed.loc[
            closed["city"] == city,
            "resolution_hours",
        ].to_numpy(dtype=float)

        n = len(values)
        mean = np.mean(values)
        sample_std = np.std(values, ddof=1)

        critical_value = stats.t.ppf(
            0.975,
            df=n - 1,
        )

        margin = (
            critical_value
            * sample_std
            / np.sqrt(n)
        )

        rows.append({
            "city": city,
            "n": n,
            "mean": mean,
            "ci_low": mean - margin,
            "ci_high": mean + margin,
        })

    pd.DataFrame(rows).to_csv(
        OUTPUTS / "confidence_intervals.csv",
        index=False,
    )


def write_error_rates(closed):
    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    original_mean = np.mean(values)

    scenarios = [
        (24, 40),
        (28, 40),
        (24, 160),
        (28, 160),
    ]

    rows = []

    for true_mean, sample_size in scenarios:
        shifted_values = (
            values - original_mean + true_mean
        )

        # A fresh generator is required for each scenario.
        rng = np.random.default_rng(11)

        critical_value = stats.t.ppf(
            0.975,
            df=sample_size - 1,
        )

        rejected = 0

        for _ in range(2000):
            sample = rng.choice(
                shifted_values,
                size=sample_size,
                replace=True,
            )

            sample_mean = np.mean(sample)
            sample_std = np.std(sample, ddof=1)

            statistic = (
                (sample_mean - 24)
                / (sample_std / np.sqrt(sample_size))
            )

            if abs(statistic) > critical_value:
                rejected += 1

        rows.append({
            "true_mean": true_mean,
            "sample_size": sample_size,
            "rejection_rate": rejected / 2000,
        })

    pd.DataFrame(rows).to_csv(
        OUTPUTS / "error_rates.csv",
        index=False,
    )


def main():
    ensure_output_directory()

    tickets, agents, closed = load_data()

    if len(closed) != 3492:
        raise ValueError(
            f"Expected 3492 closed tickets, found {len(closed)}"
        )

    write_descriptives(closed)
    write_outliers(closed)
    write_sampling(closed)
    write_clt(closed)
    write_hypothesis_tests(closed, agents, tickets)
    write_confidence_intervals(closed)
    write_error_rates(closed)

    print("Part C statistical outputs generated.")
    print(f"Closed tickets: {len(closed)}")
    print(f"Outputs directory: {OUTPUTS}")


if __name__ == "__main__":
    main()
