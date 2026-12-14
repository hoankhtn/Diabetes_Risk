from io import BytesIO

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def _get_axes(ax):
    if ax is None:
        _, ax = plt.subplots()
    return ax


def _format_chart(ax, title, x_label, x_unit, y_label, y_unit):
    labels = (title, x_label, x_unit, y_label, y_unit)
    if any(not isinstance(value, str) or not value.strip() for value in labels):
        raise ValueError("Chart title, axis labels, and units must not be empty.")

    ax.set_title(title)
    ax.set_xlabel(f"{x_label} ({x_unit})")
    ax.set_ylabel(f"{y_label} ({y_unit})")
    ax.legend()


def plot_distribution(data: pd.DataFrame, column: str, unit: str, bins: int = 20, ax=None):
    if column not in data.columns:
        raise ValueError(f"Missing column: {column!r}")
    if bins < 1:
        raise ValueError("bins must be at least 1.")

    values = data[column].dropna()
    if values.empty:
        raise ValueError(f"{column!r} has no values to plot.")

    ax = _get_axes(ax)
    ax.hist(values, bins=bins, label=column)
    _format_chart(
        ax,
        f"Distribution of {column}",
        column,
        unit,
        "Count",
        "observations",
    )
    return ax



def plot_scatter(
    data: pd.DataFrame,
    x_column: str,
    y_column: str,
    x_unit: str,
    y_unit: str,
    ax=None,
):
    missing_columns = {x_column, y_column}.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Missing columns: {sorted(missing_columns)}")

    values = data[[x_column, y_column]].dropna()
    if values.empty:
        raise ValueError("There are no complete rows to plot.")

    ax = _get_axes(ax)
    ax.scatter(values[x_column], values[y_column], label=f"{y_column} values")
    _format_chart(
        ax,
        f"{y_column} by {x_column}",
        x_column,
        x_unit,
        y_column,
        y_unit,
    )
    return ax


def plot_category_counts(
    data: pd.DataFrame,
    column: str,
    ax=None,
):
    if column not in data.columns:
        raise ValueError(f"Missing column: {column!r}")
    if data.empty:
        raise ValueError("There are no rows to plot.")

    counts = data[column].value_counts(dropna=False)
    ax = _get_axes(ax)
    ax.bar(counts.index.astype(str), counts.values, label="Observations")
    _format_chart(
        ax,
        f"Count by {column}",
        column,
        "categories",
        "Count",
        "observations",
    )
    return ax


def show_plot(fig: Figure, ax: Axes) -> None:
    """Display a styled figure as an inline PNG."""
    from IPython.display import Image, display

    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.2)
    buffer = BytesIO()
    FigureCanvasAgg(fig).print_png(buffer)
    display(Image(data=buffer.getvalue()))
