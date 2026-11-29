"""Shared test setup: headless matplotlib."""

import matplotlib

matplotlib.use("Agg")  # tests never open windows; the article's plt.show() becomes a no-op
