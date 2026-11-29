"""tslearn workflows from the article: resampling, scaling, clustering, classification."""

from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import Pipeline, make_pipeline
from tslearn.clustering import KShape, TimeSeriesKMeans
from tslearn.metrics import dtw
from tslearn.neighbors import KNeighborsTimeSeriesClassifier
from tslearn.piecewise import SymbolicAggregateApproximation
from tslearn.preprocessing import TimeSeriesResampler, TimeSeriesScalerMeanVariance

DTW_METRIC = "dtw"  # tslearn metric name for Dynamic Time Warping


@dataclass(frozen=True)
class ScaledSplit:
    """Chronological split scaled with statistics learned on the training part only.

    Attributes:
        X_train: Scaled leading series.
        X_test: Scaled trailing series.
        y_train: Labels of the leading series.
        y_test: Labels of the trailing series.
    """

    X_train: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_test: np.ndarray


@dataclass(frozen=True)
class CrossValidationResult:
    """Accuracy of the DTW k-NN pipeline under expanding-window validation.

    Attributes:
        fold_scores: Accuracy of each ``TimeSeriesSplit`` fold.
        holdout_accuracy: Accuracy on the most recent fold after refitting on its training part.
    """

    fold_scores: np.ndarray
    holdout_accuracy: float


def resample_series(X: np.ndarray, length_steps: int) -> np.ndarray:
    """Resample every series to a common number of time steps.

    Args:
        X: Dataset of shape (n, timestamps, features).
        length_steps: Target number of time steps.

    Returns:
        Array of shape (n, length_steps, features).
    """
    return TimeSeriesResampler(sz=length_steps).fit_transform(X)


def split_and_scale_chronologically(
    X: np.ndarray, y: np.ndarray, train_fraction: float
) -> ScaledSplit:
    """Split in time order, fit the scaler on the leading part, transform both parts.

    Args:
        X: Dataset of shape (n, timestamps, features), oldest series first.
        y: Labels aligned with ``X``.
        train_fraction: Leading share of series used for training.

    Returns:
        The scaled split.
    """
    split_idx = int(len(X) * train_fraction)
    scaler = TimeSeriesScalerMeanVariance()
    scaler.fit(X[:split_idx])  # learn scaling on the training portion only
    return ScaledSplit(
        X_train=scaler.transform(X[:split_idx]),
        X_test=scaler.transform(X[split_idx:]),
        y_train=y[:split_idx],
        y_test=y[split_idx:],
    )


def build_scaling_pipeline() -> Pipeline:
    """Build the scikit-learn pipeline that wraps the scaler, as in the article.

    Returns:
        A pipeline whose only step is ``TimeSeriesScalerMeanVariance``.
    """
    return make_pipeline(TimeSeriesScalerMeanVariance())


def cluster_with_kshape(X: np.ndarray, n_clusters: int, seed: int) -> tuple[KShape, np.ndarray]:
    """Cluster series by shape with K-Shape.

    Args:
        X: Dataset of shape (n, timestamps, features).
        n_clusters: Number of clusters.
        seed: ``random_state`` of the model.

    Returns:
        The fitted model and the cluster label of each series.
    """
    model = KShape(n_clusters=n_clusters, random_state=seed)
    return model, model.fit_predict(X)


def cluster_with_dtw_kmeans(
    X: np.ndarray, n_clusters: int, seed: int
) -> tuple[TimeSeriesKMeans, np.ndarray]:
    """Cluster series with k-means under the DTW distance.

    Args:
        X: Dataset of shape (n, timestamps, features).
        n_clusters: Number of clusters.
        seed: ``random_state`` of the model.

    Returns:
        The fitted model and the cluster label of each series.
    """
    model = TimeSeriesKMeans(n_clusters=n_clusters, metric=DTW_METRIC, random_state=seed)
    return model, model.fit_predict(X)


def build_dtw_knn_pipeline(n_neighbors: int) -> Pipeline:
    """Build the scale-then-classify pipeline so scaling is refit inside every fold.

    Args:
        n_neighbors: Neighbours of the DTW k-NN classifier.

    Returns:
        The unfitted pipeline.
    """
    return make_pipeline(
        TimeSeriesScalerMeanVariance(),
        KNeighborsTimeSeriesClassifier(n_neighbors=n_neighbors, metric=DTW_METRIC),
    )


def cross_validate_dtw_knn(
    X: np.ndarray, y: np.ndarray, n_neighbors: int, n_splits: int
) -> CrossValidationResult:
    """Score the DTW k-NN pipeline with expanding windows, then refit on the last fold.

    Args:
        X: Dataset of shape (n, timestamps, features), oldest series first.
        y: Labels aligned with ``X``.
        n_neighbors: Neighbours of the classifier.
        n_splits: Number of ``TimeSeriesSplit`` folds.

    Returns:
        Fold accuracies and the hold-out accuracy of the most recent fold.
    """
    clf = build_dtw_knn_pipeline(n_neighbors)
    tscv = TimeSeriesSplit(n_splits=n_splits)
    scores = cross_val_score(clf, X, y, cv=tscv)
    train_idx, test_idx = list(tscv.split(X))[-1]
    clf.fit(X[train_idx], y[train_idx])
    return CrossValidationResult(scores, float(clf.score(X[test_idx], y[test_idx])))


def compute_dtw_distance(series_a: np.ndarray, series_b: np.ndarray) -> float:
    """Compute the Dynamic Time Warping distance between two series.

    Args:
        series_a: Series of shape (timestamps, features).
        series_b: Series of shape (timestamps, features).

    Returns:
        The DTW distance (square root of the summed squared differences on the best path).
    """
    return float(dtw(series_a, series_b))


def transform_to_sax(X: np.ndarray, n_segments: int, alphabet_size: int) -> np.ndarray:
    """Encode series as Symbolic Aggregate approXimation words.

    Args:
        X: Dataset of shape (n, timestamps, features).
        n_segments: Piecewise segments per series.
        alphabet_size: Number of symbols.

    Returns:
        Integer symbols of shape (n, n_segments, features).
    """
    sax = SymbolicAggregateApproximation(n_segments=n_segments, alphabet_size_avg=alphabet_size)
    return sax.fit_transform(X)
