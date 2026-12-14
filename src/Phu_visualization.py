"""Render notebook charts as inline PNG images."""

from io import BytesIO

from IPython.display import Image, display
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def show_plot(fig: Figure, ax: Axes) -> None:
    ax.spines[['top', 'right']].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='y', alpha=0.2)
    buffer = BytesIO()
    FigureCanvasAgg(fig).print_png(buffer)
    display(Image(data=buffer.getvalue()))
