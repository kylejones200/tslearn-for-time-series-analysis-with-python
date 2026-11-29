"""Tests for the article's datasets."""

import numpy as np

from tslearn_tour.config import DataConfig
from tslearn_tour.data import build_dtw_pair, build_example_dataset, draw_random_datasets


def test_example_dataset_has_tslearn_layout():
    data = build_example_dataset()
    assert data.shape == (3, 5, 1)  # the shape the article prints
    assert data[:, 0, 0].tolist() == [1.0, 2.0, 3.0]


def test_dtw_pair_is_offset_by_one():
    a, b = build_dtw_pair()
    assert a.shape == b.shape == (5, 1)
    np.testing.assert_array_equal(b - a, np.ones((5, 1)))


def test_random_datasets_follow_config_and_seed():
    cfg = DataConfig(n_labelled_series=12, n_cluster_series=6, series_length_steps=7)
    first, second = draw_random_datasets(cfg), draw_random_datasets(cfg)
    assert first.scaling_X.shape == first.classify_X.shape == (12, 7, 1)
    assert first.cluster_X.shape == (6, 7, 1)
    assert set(np.unique(first.classify_y)) <= {0, 1}
    np.testing.assert_array_equal(first.classify_X, second.classify_X)


def test_random_datasets_draw_in_article_order():
    cfg = DataConfig(n_labelled_series=4, n_cluster_series=3, series_length_steps=5)
    np.random.seed(cfg.seed)
    expected_scaling = np.random.rand(4, 5, 1)
    np.random.randint(0, 2, size=4)
    expected_cluster = np.random.rand(3, 5, 1)
    drawn = draw_random_datasets(cfg)
    np.testing.assert_array_equal(drawn.scaling_X, expected_scaling)
    np.testing.assert_array_equal(drawn.cluster_X, expected_cluster)
