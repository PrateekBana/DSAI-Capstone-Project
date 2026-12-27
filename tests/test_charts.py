
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import (
    chart_city_bar,
    chart_resolution_hist,
    chart_corr_heatmap,
)


ROOT = Path(__file__).resolve().parent.parent


def load_tickets():
    return pd.read_csv(
        ROOT / "data" / "clean" / "tickets.csv"
    )


def load_features():
    return pd.read_csv(
        ROOT / "outputs" / "subscriber_features.csv"
    )


def title_has_digit(ax):
    return any(
        character.isdigit()
        for character in ax.get_title()
    )


def test_city_bar():
    tickets = load_tickets()

    fig = chart_city_bar(tickets)

    try:
        ax = fig.axes[0]

        assert title_has_digit(ax)
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None

    finally:
        plt.close(fig)


def test_resolution_hist():
    tickets = load_tickets()

    fig = chart_resolution_hist(tickets)

    try:
        ax = fig.axes[0]

        assert title_has_digit(ax)
        assert len(ax.patches) > 5

    finally:
        plt.close(fig)


def test_corr_heatmap():
    features = load_features()

    fig = chart_corr_heatmap(features)

    try:
        ax = fig.axes[0]

        assert title_has_digit(ax)
        assert len(ax.get_xticklabels()) > 0
        assert len(ax.get_yticklabels()) > 0

    finally:
        plt.close(fig)
