"""Datasets used in the article: the typed toy arrays and the random series."""

from dataclasses import dataclass

import numpy as np

from tslearn_tour.config import DTW_SERIES_A, DTW_SERIES_B, EXAMPLE_SERIES, DataConfig


@dataclass(frozen=True)
class RandomDatasets:
    """Random arrays drawn in the order the article's code fences draw them.

    Attributes:
        scaling_X: Series for "Scaling Without Leakage", shape (n, length, features).
        scaling_y: Labels drawn with ``scaling_X``.
        cluster_X: Series for both clustering sections.
        classify_X: Series for classification; SAX reuses them, as in the article.
        classify_y: Labels for classification.
    """

    scaling_X: np.ndarray
    scaling_y: np.ndarray
    cluster_X: np.ndarray
    classify_X: np.ndarray
    classify_y: np.ndarray


def build_example_dataset() -> np.ndarray:
    """Build the three-sequence toy dataset in tslearn's (n, timestamps, features) layout.

    Returns:
        Array of shape (3, 5, 1).
    """
    return np.asarray(EXAMPLE_SERIES)[:, :, np.newaxis]


def build_dtw_pair() -> tuple[np.ndarray, np.ndarray]:
    """Build the two series the article compares with DTW, each shaped (5, 1).

    Returns:
        The two series.
    """
    return np.asarray(DTW_SERIES_A)[:, np.newaxis], np.asarray(DTW_SERIES_B)[:, np.newaxis]


def draw_random_datasets(config: DataConfig) -> RandomDatasets:
    """Draw every random dataset from one seeded generator, in the article's order.

    Args:
        config: Dataset sizes and seed.

    Returns:
        The random arrays.
    """
    rng = np.random.RandomState(config.seed)
    labelled = (config.n_labelled_series, config.series_length_steps, config.n_features)
    clustered = (config.n_cluster_series, config.series_length_steps, config.n_features)
    scaling_X = rng.rand(*labelled)
    scaling_y = rng.randint(0, config.n_classes, size=config.n_labelled_series)
    cluster_X = rng.rand(*clustered)
    classify_X = rng.rand(*labelled)
    classify_y = rng.randint(0, config.n_classes, size=config.n_labelled_series)
    return RandomDatasets(scaling_X, scaling_y, cluster_X, classify_X, classify_y)
