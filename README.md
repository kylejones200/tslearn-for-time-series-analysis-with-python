# tslearn for Time Series Analysis with Python

Companion code for the Medium article
[tslearn for Time Series Analysis with Python](https://medium.com/@kyle-t-jones/tslearn-for-time-series-analysis-with-python-237b5139c67e)
(published 2025-11-21). The post as published, with its code, is in [`article.md`](article.md).

## What the article shows

A short tour of [tslearn](https://tslearn.readthedocs.io/), with attention to information leakage:

- tslearn's `(n_samples, n_timestamps, n_features)` array layout and resampling to a common length.
- Scaling learned on the training part of a chronological split, and the same scaler inside a
  scikit-learn pipeline.
- Clustering with K-Shape and with k-means under Dynamic Time Warping (DTW).
- A DTW k-nearest-neighbour classifier cross-validated with `TimeSeriesSplit`, so preprocessing
  is refit inside every expanding-window fold.
- The DTW distance between two series, and Symbolic Aggregate approXimation (SAX) features.

## Quick start

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync --frozen
uv run python -m tslearn_tour     # logs every section's results, writes figures/
uv run pytest -q
```

Options (defaults are the article's values): `--seed`, `--n-clusters`, `--n-neighbors`,
`--n-splits`, `--figures-dir`, `--show`, `--output-log`. All settings live in
`src/tslearn_tour/config.py`.

## Results

`uv run python -m tslearn_tour` prints:

```
Building a Time-Series Dataset
  data shape: (3, 5, 1)
Resampling Series to a Common Length
  resampled shape: (3, 10, 1)
Scaling Without Leakage (seed 0)
  train shape: (160, 50, 1)   test shape: (40, 50, 1)
  train mean: -0.0000   train std: 1.0000
  test mean: 0.0000   test std: 1.0000
  pipeline steps: ['timeseriesscalermeanvariance']
Clustering Time Series
  K-Shape cluster sizes: [36, 1, 63]
  DTW K-Means cluster sizes: [34, 31, 35]
  figure: figures/kshape_centroids.png
Classification with Leakage-Safe Workflow
  Mean CV accuracy: 0.50 ± 0.03
  Hold-out accuracy: 0.45
Measuring Similarity with DTW
  DTW distance: 1.41
Feature Extraction via SAX
  SAX symbols: [1, 2, 2, 2, 2]
  SAX symbols: [2, 2, 2, 2, 2]
```

The same lines are saved in [`output.log`](output.log) (`--output-log` writes them elsewhere).
The K-Shape centroid plot is [`figures/kshape_centroids.png`](figures/kshape_centroids.png).

The shapes `(3, 5, 1)` and `(3, 10, 1)` are the values the article prints. The other sections
use random data: the article draws it with unseeded `np.random`, the package seeds that generator
(`--seed`, default 0) and draws in the same order, so its results equal the article's code fences
run after `np.random.seed(0)` (checked by `tests/test_article_parity.py`). The labels are random,
so the classifier's accuracy near 0.50 is chance level, as expected. `TimeSeriesScalerMeanVariance`
normalizes each series on its own, which is why the test part also has mean 0 and standard
deviation 1.

## Article section to code

| Article section | Code |
|---|---|
| Building a Time-Series Dataset | `data.build_example_dataset` |
| Resampling Series to a Common Length | `analysis.resample_series` |
| Scaling Without Leakage | `analysis.split_and_scale_chronologically`, `analysis.build_scaling_pipeline` |
| K-Shape | `analysis.cluster_with_kshape`, `plotting.plot_cluster_centroids` |
| DTW-based K-Means | `analysis.cluster_with_dtw_kmeans` |
| Classification with Leakage-Safe Workflow | `analysis.build_dtw_knn_pipeline`, `analysis.cross_validate_dtw_knn` |
| Measuring Similarity with DTW | `data.build_dtw_pair`, `analysis.compute_dtw_distance` |
| Feature Extraction via SAX | `analysis.transform_to_sax` |
| All sections | `config.TourConfig`, `data.draw_random_datasets`, `cli.run_tour` |

## Data

No external data. The toy arrays are the ones typed in the article (`config.py` constants); the
random series come from `numpy.random.RandomState` seeded with `--seed`.

## Layout

```
article.md            the post as published
src/tslearn_tour/     config.py, data.py, analysis.py, plotting.py, cli.py (python -m tslearn_tour)
tests/                data, analysis, CLI, and parity with the article's code fences
figures/              written by the CLI
```

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Verify results
independently before any production or operational use.

## License

MIT, see [LICENSE](LICENSE).
