"""Figures: the article style file and the K-Shape centroid plot."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure

STYLE_PATH = Path(__file__).with_name("article.mplstyle")  # shared Medium article style


def apply_article_style() -> None:
    """Load the shared article style for every later figure."""
    plt.style.use(STYLE_PATH)


def plot_cluster_centroids(centroids: np.ndarray, title: str) -> Figure:
    """Plot each cluster centroid as one line.

    Args:
        centroids: Array of shape (n_clusters, timestamps, features).
        title: Figure title.

    Returns:
        The figure.
    """
    fig, ax = plt.subplots()
    for idx, centroid in enumerate(centroids):
        ax.plot(centroid.ravel(), label=f"Cluster {idx}")
    ax.set_title(title)
    ax.set_xlabel("Time step")
    ax.set_ylabel("Z-normalized value")
    ax.legend()
    return fig


def save_figure(fig: Figure, path: Path, show: bool) -> Path:
    """Save a figure, then optionally show it, then close it.

    Args:
        fig: Figure to save.
        path: Output file path; parent directories are created.
        show: Display the figure after saving.

    Returns:
        The path written.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    if show:
        plt.show()
    plt.close(fig)
    return path
