# tslearn for Time Series Analysis with Python

**tslearn** is a purpose-built machine learning library for time-series data. It ships with utilities for preprocessing, clustering, classification, and regression that handle both univariate and multivariate sequences. Its standout features are advanced distance measures — such as Dynamic Time Warping (DTW) — and algorithms tailored to time-series structure.

Below is a short tour of the core workflows plus reminders on how to avoid information leakage when you move from exploration to modeling.

# Installation

```typescript
pip install tslearn
```

# Building a Time-Series Dataset

tslearn expects data in NumPy arrays with shape (n_samples, n_timestamps, n_features).

```lua
import numpy as np

# Three sequences, five time steps, one feature
data = np.array([
    [[1], [2], [3], [4], [5]],
    [[2], [3], [4], [5], [6]],
    [[3], [4], [5], [6], [7]],
])
print(data.shape)  # (3, 5, 1)
```

# Resampling Series to a Common Length

```python
from tslearn.preprocessing import TimeSeriesResampler
resampler = TimeSeriesResampler(sz=10)
resampled = resampler.fit_transform(data)
print(resampled.shape)  # (3, 10, 1)
```

# Scaling Without Leakage

Scaling must be learned on the training set only. TimeSeriesScalerMeanVariance follows the fit/transform API, so you can wrap it inside a scikit-learn pipeline.

```python
from tslearn.preprocessing import TimeSeriesScalerMeanVariance

X = np.random.rand(200, 50, 1)
y = np.random.randint(0, 2, size=200)
# Chronological train/test split (first 80% train, last 20% test)
split_idx = int(len(X) * 0.8)
X_train, X_test = X[:split_idx], X[split_idx:]
y_train, y_test = y[:split_idx], y[split_idx:]
scaler = TimeSeriesScalerMeanVariance()
scaler.fit(X_train)           # learn scaling on train portion only
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
```

Or, more succinctly:

```python
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(
    TimeSeriesScalerMeanVariance(),
    # downstream estimator (added later)
)
```

# Clustering Time Series

# K-Shape

```javascript
from tslearn.clustering import KShape
import matplotlib.pyplot as plt

X = np.random.rand(100, 50, 1)
model = KShape(n_clusters=3, random_state=0)
labels = model.fit_predict(X)
for centroid in model.cluster_centers_:
    plt.plot(centroid.ravel())
plt.title("K-Shape cluster centroids")
plt.show()
```

# DTW-based K-Means

```python
from tslearn.clustering import TimeSeriesKMeans

dtw_model = TimeSeriesKMeans(
    n_clusters=3,
    metric="dtw",
    random_state=0,
)
labels = dtw_model.fit_predict(X)
```

# Classification with Leakage-Safe Workflow

Use pipelines so preprocessing and estimation are cross-validated together without contaminating future observations. TimeSeriesSplit yields expanding windows that preserve temporal order.

```python
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from tslearn.neighbors import KNeighborsTimeSeriesClassifier

X = np.random.rand(200, 50, 1)
y = np.random.randint(0, 2, size=200)
clf = make_pipeline(
    TimeSeriesScalerMeanVariance(),
    KNeighborsTimeSeriesClassifier(n_neighbors=3, metric="dtw"),
)
tscv = TimeSeriesSplit(n_splits=5)
scores = cross_val_score(clf, X, y, cv=tscv)
print(f"Mean CV accuracy: {scores.mean():.2f} ± {scores.std():.2f}")
# Optional: inspect the most recent fold as a hold-out
train_idx, test_idx = list(tscv.split(X))[-1]
clf.fit(X[train_idx], y[train_idx])
print(f"Hold-out accuracy: {clf.score(X[test_idx], y[test_idx]):.2f}")
```

# Measuring Similarity with DTW

```python
from tslearn.metrics import dtw
ts1 = np.array([[1], [2], [3], [4], [5]])
ts2 = np.array([[2], [3], [4], [5], [6]])
print(f"DTW distance: {dtw(ts1, ts2):.2f}")
```

# Feature Extraction via SAX

```python
from tslearn.piecewise import SymbolicAggregateApproximation
sax = SymbolicAggregateApproximation(
    n_segments=5,
    alphabet_size_avg=3,
)
X_sax = sax.fit_transform(X)
print(X_sax[:2])
```

# Takeaways

tslearn provides advanced time-series distances and clustering methods (DTW, K-Shape, SAX) out of the box.

For simple classification or regression, scikit-learn remains a good default. Reach for tslearn when you need shape-aware distances, time-series-specific clustering, or specialized utilities missing from the general-purpose stack.
