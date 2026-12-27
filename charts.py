
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRO_CITIES = [
    "Bengaluru",
    "Delhi",
    "Hyderabad",
    "Mumbai",
]


def closed_tickets(tickets):
    result = tickets.copy()

    result["resolution_hours"] = pd.to_numeric(
        result["resolution_hours"],
        errors="coerce",
    )

    return result.loc[
        result["resolution_hours"].notna()
    ].copy()


def chart_city_bar(tickets):
    """
    Bar chart of mean closed-ticket resolution time
    for the four metro cities.
    """
    closed = closed_tickets(tickets)

    metro = closed[
        closed["city"].isin(METRO_CITIES)
    ]

    means = (
        metro.groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )

    highest_city = means.idxmax()
    highest_mean = means.max()

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.bar(
        means.index,
        means.values,
    )

    ax.set_title(
        f"Slowest metro: {highest_city} ({highest_mean:.2f} hours)"
    )

    ax.set_xlabel("City")
    ax.set_ylabel("Mean resolution time (hours)")

    ax.set_ylim(bottom=0)

    ax.tick_params(
        axis="x",
        rotation=15,
    )

    fig.tight_layout()

    return fig


def chart_resolution_hist(tickets):
    """
    Histogram of closed-ticket resolution times.
    """
    closed = closed_tickets(tickets)

    values = closed["resolution_hours"].to_numpy(
        dtype=float
    )

    mean = np.mean(values)
    median = np.median(values)

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.hist(
        values,
        bins=30,
    )

    ax.set_title(
        f"Resolution-time distribution: n={len(values)}, mean={mean:.2f} hours"
    )

    ax.set_xlabel("Resolution time (hours)")
    ax.set_ylabel("Number of tickets")

    fig.tight_layout()

    return fig


def chart_corr_heatmap(features):
    """
    Correlation heatmap for numeric subscriber features.
    """
    numeric = features.select_dtypes(
        include=[np.number, "bool"]
    )

    correlation = numeric.corr()

    n_features = len(correlation.columns)

    fig, ax = plt.subplots(
        figsize=(
            max(8, n_features * 0.8),
            max(7, n_features * 0.7),
        )
    )

    image = ax.imshow(
        correlation.to_numpy(),
        vmin=-1,
        vmax=1,
        aspect="auto",
        cmap="coolwarm",
    )

    ax.set_xticks(
        np.arange(n_features)
    )

    ax.set_yticks(
        np.arange(n_features)
    )

    ax.set_xticklabels(
        correlation.columns,
        rotation=45,
        ha="right",
    )

    ax.set_yticklabels(
        correlation.columns
    )

    ax.set_title(
        f"Subscriber feature correlations ({n_features} numeric features)"
    )

    fig.colorbar(
        image,
        ax=ax,
        label="Correlation",
    )

    fig.tight_layout()

    return fig
