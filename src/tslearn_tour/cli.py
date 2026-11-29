"""Command line entry point: run every example in the article and log its results."""

import argparse
import logging
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np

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
from tslearn_tour.config import KSHAPE_FIGURE, OUTPUT_LOG, REPO_ROOT, TourConfig
from tslearn_tour.data import build_dtw_pair, build_example_dataset, draw_random_datasets
from tslearn_tour.plotting import apply_article_style, plot_cluster_centroids, save_figure

LOG_FORMAT = "%(message)s"  # bare report lines, no timestamps, so output.log is reproducible
STAT_DECIMALS = 4  # decimals for scaled means and standard deviations

logger = logging.getLogger(__name__)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command line options; every default is the article's value.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.

    Returns:
        Parsed options.
    """
    defaults = TourConfig()
    parser = argparse.ArgumentParser(prog="tslearn_tour", description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=defaults.data.seed, help="Seed of the random datasets."
    )
    parser.add_argument("--n-clusters", type=int, default=defaults.model.n_clusters)
    parser.add_argument("--n-neighbors", type=int, default=defaults.model.n_neighbors)
    parser.add_argument("--n-splits", type=int, default=defaults.model.n_splits)
    parser.add_argument("--figures-dir", type=Path, default=defaults.figures_dir)
    parser.add_argument("--show", action="store_true", help="Display figures after saving.")
    parser.add_argument(
        "--output-log",
        type=Path,
        default=OUTPUT_LOG,
        help=f"File that receives a copy of every reported line (default: {OUTPUT_LOG.name}).",
    )
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> TourConfig:
    """Turn parsed options into a ``TourConfig``.

    Args:
        args: Output of ``parse_args``.

    Returns:
        Configuration with command line overrides applied.
    """
    defaults = TourConfig()
    return TourConfig(
        data=replace(defaults.data, seed=args.seed),
        model=replace(
            defaults.model,
            n_clusters=args.n_clusters,
            n_neighbors=args.n_neighbors,
            n_splits=args.n_splits,
        ),
        figures_dir=args.figures_dir,
        show=args.show,
    )


def describe_path(path: Path) -> str:
    """Show a path relative to the repository root when it lies inside it.

    Args:
        path: Any path.

    Returns:
        The relative path, or the path unchanged when it is outside the repository.
    """
    resolved = path.resolve()
    return str(resolved.relative_to(REPO_ROOT)) if resolved.is_relative_to(REPO_ROOT) else str(path)


def count_labels(labels: np.ndarray, n_clusters: int) -> list[int]:
    """Count series per cluster label.

    Args:
        labels: Cluster label of each series.
        n_clusters: Number of clusters.

    Returns:
        Series count of each cluster, in label order.
    """
    return np.bincount(labels, minlength=n_clusters).tolist()


def run_tour(config: TourConfig) -> dict[str, object]:
    """Run every section of the article, log its results and save the figure.

    Args:
        config: Run settings.

    Returns:
        Key results keyed by name.
    """
    m = config.model
    data = build_example_dataset()
    resampled = resample_series(data, m.resample_length_steps)
    random = draw_random_datasets(config.data)
    split = split_and_scale_chronologically(random.scaling_X, random.scaling_y, m.train_fraction)
    pipeline = build_scaling_pipeline()
    kshape, kshape_labels = cluster_with_kshape(random.cluster_X, m.n_clusters, m.cluster_seed)
    _, dtw_labels = cluster_with_dtw_kmeans(random.cluster_X, m.n_clusters, m.cluster_seed)
    cv = cross_validate_dtw_knn(random.classify_X, random.classify_y, m.n_neighbors, m.n_splits)
    distance = compute_dtw_distance(*build_dtw_pair())
    sax = transform_to_sax(random.classify_X, m.sax_segments, m.sax_alphabet_size)

    apply_article_style()
    figure = save_figure(
        plot_cluster_centroids(kshape.cluster_centers_, "K-Shape cluster centroids"),
        config.figures_dir / KSHAPE_FIGURE,
        config.show,
    )

    d = STAT_DECIMALS
    logger.info("Building a Time-Series Dataset")
    logger.info("  data shape: %s", data.shape)
    logger.info("Resampling Series to a Common Length")
    logger.info("  resampled shape: %s", resampled.shape)
    logger.info("Scaling Without Leakage (seed %d)", config.data.seed)
    logger.info("  train shape: %s   test shape: %s", split.X_train.shape, split.X_test.shape)
    logger.info(
        "  train mean: %.*f   train std: %.*f",
        d,
        split.X_train.mean(),
        d,
        split.X_train.std(),
    )
    logger.info("  test mean: %.*f   test std: %.*f", d, split.X_test.mean(), d, split.X_test.std())
    logger.info("  pipeline steps: %s", [name for name, _ in pipeline.steps])
    logger.info("Clustering Time Series")
    logger.info("  K-Shape cluster sizes: %s", count_labels(kshape_labels, m.n_clusters))
    logger.info("  DTW K-Means cluster sizes: %s", count_labels(dtw_labels, m.n_clusters))
    logger.info("  figure: %s", describe_path(figure))
    logger.info("Classification with Leakage-Safe Workflow")
    logger.info("  Mean CV accuracy: %.2f ± %.2f", cv.fold_scores.mean(), cv.fold_scores.std())
    logger.info("  Hold-out accuracy: %.2f", cv.holdout_accuracy)
    logger.info("Measuring Similarity with DTW")
    logger.info("  DTW distance: %.2f", distance)
    logger.info("Feature Extraction via SAX")
    for row in sax[: m.sax_rows_shown]:
        logger.info("  SAX symbols: %s", row.ravel().tolist())
    return {
        "data_shape": data.shape,
        "resampled_shape": resampled.shape,
        "kshape_labels": kshape_labels,
        "dtw_labels": dtw_labels,
        "cv_scores": cv.fold_scores,
        "holdout_accuracy": cv.holdout_accuracy,
        "dtw_distance": distance,
        "sax": sax,
        "figure": figure,
    }


def configure_logging(output_log: Path) -> logging.FileHandler:
    """Send report lines to stdout and to ``output_log`` (rewritten each run).

    Library warnings use the ``warnings`` module and go to stderr, so they stay
    out of the file.

    Args:
        output_log: File that receives a copy of every reported line.

    Returns:
        The file handler, for the caller to remove and close when the run ends.
    """
    output_log.parent.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(output_log, mode="w", encoding="utf-8")
    file_handler.setFormatter(logging.Formatter(LOG_FORMAT))
    logging.basicConfig(
        level=logging.INFO,
        format=LOG_FORMAT,
        handlers=[logging.StreamHandler(sys.stdout), file_handler],
    )
    root = logging.getLogger()
    if file_handler not in root.handlers:  # basicConfig is a no-op once root has handlers
        root.addHandler(file_handler)
    return file_handler


def main(argv: Sequence[str] | None = None) -> None:
    """Run the article's examples from the command line.

    Args:
        argv: Arguments to parse; ``sys.argv[1:]`` when None.
    """
    args = parse_args(argv)
    file_handler = configure_logging(args.output_log)
    try:
        run_tour(build_config(args))
    finally:
        logging.getLogger().removeHandler(file_handler)
        file_handler.close()


if __name__ == "__main__":
    main()
