"""Run settings for the article's tour of tslearn.

Every default is the value used in the article's code, so ``python -m tslearn_tour``
reproduces the article. Series values are dimensionless (uniform random draws on [0, 1));
lengths are counted in time steps.
"""

from dataclasses import dataclass, field
from pathlib import Path

# Repository layout: this file is src/tslearn_tour/config.py, so the root is two up.
REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_LOG = REPO_ROOT / "output.log"  # copy of every reported line, rewritten each run
FIGURES_DIR = REPO_ROOT / "figures"  # figures written by the CLI
KSHAPE_FIGURE = "kshape_centroids.png"  # file name of the K-Shape centroid plot

# Toy dataset typed in "Building a Time-Series Dataset": three sequences, five steps each,
# each sequence one step higher than the last.
EXAMPLE_SERIES = (
    (1.0, 2.0, 3.0, 4.0, 5.0),
    (2.0, 3.0, 4.0, 5.0, 6.0),
    (3.0, 4.0, 5.0, 6.0, 7.0),
)
# The pair compared in "Measuring Similarity with DTW".
DTW_SERIES_A = (1.0, 2.0, 3.0, 4.0, 5.0)
DTW_SERIES_B = (2.0, 3.0, 4.0, 5.0, 6.0)


@dataclass(frozen=True)
class DataConfig:
    """Sizes of the random datasets the article draws with ``np.random``.

    The article calls ``np.random.rand``/``np.random.randint`` without a seed; ``seed`` seeds
    the legacy global generator once, and the draws happen in the article's order.

    Attributes:
        seed: Seed for ``numpy.random.RandomState``.
        n_labelled_series: Series in the scaling and classification datasets.
        n_cluster_series: Series in the clustering dataset.
        series_length_steps: Time steps per random series.
        n_features: Values per time step (1 = univariate).
        n_classes: Number of binary class labels drawn for classification.
    """

    seed: int = 0
    n_labelled_series: int = 200
    n_cluster_series: int = 100
    series_length_steps: int = 50
    n_features: int = 1
    n_classes: int = 2


@dataclass(frozen=True)
class ModelConfig:
    """Estimator settings from the article's code fences.

    Attributes:
        resample_length_steps: Target length of ``TimeSeriesResampler``.
        train_fraction: Leading share of series used for fitting the scaler.
        n_clusters: Clusters for K-Shape and DTW K-Means.
        cluster_seed: ``random_state`` of both clustering models.
        n_neighbors: Neighbours of the DTW k-NN classifier.
        n_splits: Folds of ``TimeSeriesSplit``.
        sax_segments: Piecewise segments of the SAX transform.
        sax_alphabet_size: Symbols of the SAX alphabet.
        sax_rows_shown: Leading SAX rows the article prints.
    """

    resample_length_steps: int = 10
    train_fraction: float = 0.8
    n_clusters: int = 3
    cluster_seed: int = 0
    n_neighbors: int = 3
    n_splits: int = 5
    sax_segments: int = 5
    sax_alphabet_size: int = 3
    sax_rows_shown: int = 2


@dataclass(frozen=True)
class TourConfig:
    """All settings for one end-to-end run of the article.

    Attributes:
        data: Random dataset sizes and seed.
        model: Estimator settings.
        figures_dir: Directory that receives the figures.
        show: Display figures after saving them.
    """

    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    figures_dir: Path = FIGURES_DIR
    show: bool = False
