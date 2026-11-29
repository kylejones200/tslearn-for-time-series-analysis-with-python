"""Tests for the tslearn workflow functions."""

import numpy as np
import pytest

from tslearn_tour.analysis import (
    build_scaling_pipeline,
    cluster_with_dtw_kmeans,
    cluster_with_kshape,
    compute_dtw_distance,
    cross_validate_dtw_knn,
    resample_series,
    split_and_scale_chronologically,
    transform_to_sax,
)
from tslearn_tour.data import build_dtw_pair, build_example_dataset


@pytest.fixture
def two_shape_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Noisy sine and square waves: two clearly different shapes, eight series each."""
    rng = np.random.default_rng(7)
    t = np.linspace(0, 2 * np.pi, 40)
    sines = np.sin(t) + 0.05 * rng.standard_normal((8, 40))
    squares = np.sign(np.sin(t)) + 0.05 * rng.standard_normal((8, 40))
    X = np.concatenate([sines, squares])[:, :, np.newaxis]
    y = np.repeat([0, 1], 8)
    return X, y


def same_partition(labels: np.ndarray, truth: np.ndarray) -> bool:
    """True when the labels split the series exactly like ``truth`` (up to renaming)."""
    return len({(a, b) for a, b in zip(labels, truth, strict=True)}) == len(set(truth))


def test_resample_series_stretches_linear_series():
    resampled = resample_series(build_example_dataset(), 10)
    assert resampled.shape == (3, 10, 1)  # the shape the article prints
    np.testing.assert_allclose(resampled[0, [0, -1], 0], [1.0, 5.0])


def test_split_and_scale_keeps_time_order():
    X = np.arange(10 * 6, dtype=float).reshape(10, 6, 1)
    y = np.arange(10)
    split = split_and_scale_chronologically(X, y, train_fraction=0.8)
    assert split.X_train.shape == (8, 6, 1)
    assert split.y_test.tolist() == [8, 9]
    np.testing.assert_allclose(split.X_train.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(split.X_test.std(axis=1), 1.0)


def test_scaling_pipeline_wraps_the_scaler():
    assert [name for name, _ in build_scaling_pipeline().steps] == ["timeseriesscalermeanvariance"]


def test_dtw_distance_of_offset_pair_is_root_two():
    # Best path pairs 2-2, 3-3, 4-4, 5-5 for free; only the two ends cost 1 each.
    assert compute_dtw_distance(*build_dtw_pair()) == pytest.approx(np.sqrt(2))


def test_dtw_distance_is_zero_for_identical_series():
    a, _ = build_dtw_pair()
    assert compute_dtw_distance(a, a) == 0.0


@pytest.mark.parametrize("cluster", [cluster_with_kshape, cluster_with_dtw_kmeans])
def test_clustering_separates_two_shapes(cluster, two_shape_dataset):
    X, y = two_shape_dataset
    model, labels = cluster(X, n_clusters=2, seed=0)
    assert model.cluster_centers_.shape == (2, 40, 1)
    assert same_partition(labels, y)


def test_dtw_knn_classifies_two_shapes(two_shape_dataset):
    X, y = two_shape_dataset
    order = np.random.default_rng(0).permutation(len(y))  # mix classes across folds
    result = cross_validate_dtw_knn(X[order], y[order], n_neighbors=1, n_splits=3)
    assert result.fold_scores.shape == (3,)
    assert result.fold_scores.min() == 1.0
    assert result.holdout_accuracy == 1.0


def test_sax_symbols_have_expected_shape_and_alphabet(two_shape_dataset):
    X, _ = two_shape_dataset
    symbols = transform_to_sax(X, n_segments=5, alphabet_size=3)
    assert symbols.shape == (16, 5, 1)
    assert set(np.unique(symbols)) <= {0, 1, 2}
