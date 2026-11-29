"""Parity: the article's published code fences and the package give the same results."""

import contextlib
import io
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from tslearn_tour.cli import run_tour
from tslearn_tour.config import TourConfig

ARTICLE = Path(__file__).resolve().parents[1] / "article.md"
FENCE = re.compile(r"```\w*\n(.*?)```", re.S)


@pytest.fixture(scope="module")
def article_namespace() -> dict:
    """Execute the article's code fences in one namespace, as a reader would.

    The article draws with unseeded ``np.random``; seeding the global generator with the
    package's default seed makes the two runs comparable.
    """
    blocks = [
        b for b in FENCE.findall(ARTICLE.read_text(encoding="utf-8")) if "pip install" not in b
    ]
    np.random.seed(TourConfig().data.seed)
    namespace: dict = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for block in blocks:
            exec(block, namespace)  # noqa: S102 - trusted, repo-local article code
            # Each section rebinds generic names (X, y, labels); keep what we compare.
            if "KShape(" in block:
                namespace["kshape_labels"] = namespace["labels"]
            if "TimeSeriesKMeans(" in block:
                namespace["dtw_labels"] = namespace["labels"]
    plt.close("all")
    return namespace


@pytest.fixture(scope="module")
def package_results(tmp_path_factory) -> dict:
    return run_tour(TourConfig(figures_dir=tmp_path_factory.mktemp("figures")))


def test_article_has_ten_code_fences():
    assert len(FENCE.findall(ARTICLE.read_text(encoding="utf-8"))) == 10


def test_shapes_match_article(article_namespace, package_results):
    assert package_results["data_shape"] == article_namespace["data"].shape == (3, 5, 1)
    assert package_results["resampled_shape"] == article_namespace["resampled"].shape
    assert package_results["resampled_shape"] == (3, 10, 1)


def test_clustering_parity(article_namespace, package_results):
    np.testing.assert_array_equal(
        package_results["kshape_labels"], article_namespace["kshape_labels"]
    )
    np.testing.assert_array_equal(package_results["dtw_labels"], article_namespace["dtw_labels"])


def test_classification_parity(article_namespace, package_results):
    np.testing.assert_allclose(package_results["cv_scores"], article_namespace["scores"])
    clf, X, y = article_namespace["clf"], article_namespace["X"], article_namespace["y"]
    test_idx = article_namespace["test_idx"]
    assert package_results["holdout_accuracy"] == pytest.approx(clf.score(X[test_idx], y[test_idx]))


def test_dtw_and_sax_parity(article_namespace, package_results):
    assert package_results["dtw_distance"] == pytest.approx(
        article_namespace["dtw"](article_namespace["ts1"], article_namespace["ts2"])
    )
    np.testing.assert_array_equal(package_results["sax"], article_namespace["X_sax"])


def test_figure_written(package_results):
    assert package_results["figure"].stat().st_size > 0
