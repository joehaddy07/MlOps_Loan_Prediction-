
"""
Loan Application Monitoring

OOP concepts:
    🔵 Abstraction: BaseMonitor defines the monitoring interface.
    🟣 Encapsulation: internal metrics and drift statistics are private.
    🟢 Inheritance: NullMonitor and PrometheusMonitor inherit BaseMonitor.
    🔴 Polymorphism: both monitors implement the same methods.
    🟡 Composition: PrometheusMonitor can contain a DriftDetector.
"""

from abc import ABC, abstractmethod
from collections import deque
from pathlib import Path
import json

import numpy as np
import pandas as pd

from prometheus_client import (
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
)


# ============================================================
# 🔵 ABSTRACTION
# ============================================================

class BaseMonitor(ABC):
    """
    Abstract base class for loan application monitoring.

    Every monitoring implementation must provide these methods.
    """

    @abstractmethod
    def record_prediction(
        self,
        prediction,
        latency_seconds,
        features=None
    ):
        pass

    @abstractmethod
    def record_error(self, error_type):
        pass

    @abstractmethod
    def record_drift(self, scores):
        pass


# ============================================================
# 🔴 POLYMORPHISM
# ============================================================

class NullMonitor(BaseMonitor):
    """
    Monitoring implementation that intentionally does nothing.

    Useful when monitoring is disabled or not required.
    """

    def record_prediction(
        self,
        prediction,
        latency_seconds,
        features=None
    ):
        pass

    def record_error(self, error_type):
        pass

    def record_drift(self, scores):
        pass


# ============================================================
# DRIFT DETECTOR
# ============================================================

class DriftDetector:
    """
    Detects changes between reference data and incoming data.

    Uses Population Stability Index (PSI).

    Higher PSI indicates a larger difference between
    the reference distribution and current distribution.
    """

    def __init__(self):

        # 🟣 Encapsulation
        self.__reference_stats = None

    # --------------------------------------------------------
    # FIT REFERENCE DATA
    # --------------------------------------------------------

    def fit(self, reference_data):

        if not isinstance(reference_data, pd.DataFrame):
            raise TypeError("Reference data must be a pandas DataFrame.")

        if reference_data.empty:
            raise ValueError("Reference data cannot be empty.")

        self.__reference_stats = {}

        for column in reference_data.columns:

            series = reference_data[column].dropna()

            if series.empty:
                continue

            # Numeric feature
            if pd.api.types.is_numeric_dtype(series):

                values = series.astype(float).to_numpy()

                # Create bins based on reference-data quantiles
                quantiles = np.linspace(0, 1, 11)

                internal_edges = np.unique(
                    np.quantile(values, quantiles)
                )

                # Remove minimum and maximum.
                # Infinite outer boundaries include future values.
                internal_edges = internal_edges[1:-1]

                edges = np.concatenate((
                    [-np.inf],
                    internal_edges,
                    [np.inf]
                ))

                counts, _ = np.histogram(
                    values,
                    bins=edges
                )

                proportions = counts / len(values)

                self.__reference_stats[column] = {
                    "type": "numeric",
                    "edges": edges.tolist(),
                    "proportions": proportions.tolist()
                }

            # Categorical feature
            else:

                values = series.astype(str)

                proportions = values.value_counts(
                    normalize=True
                ).to_dict()

                self.__reference_stats[column] = {
                    "type": "categorical",
                    "proportions": proportions
                }

        return self

    # --------------------------------------------------------
    # CALCULATE PSI
    # --------------------------------------------------------

    @staticmethod
    def __calculate_psi(reference, current):

        epsilon = 1e-6

        reference = np.asarray(reference, dtype=float)
        current = np.asarray(current, dtype=float)

        reference = np.clip(reference, epsilon, None)
        current = np.clip(current, epsilon, None)

        reference = reference / reference.sum()
        current = current / current.sum()

        psi = np.sum(
            (current - reference)
            * np.log(current / reference)
        )

        return float(psi)

    # --------------------------------------------------------
    # SCORE CURRENT DATA
    # --------------------------------------------------------

    def score(self, current_data):

        if self.__reference_stats is None:
            raise RuntimeError(
                "DriftDetector must be fitted before scoring."
            )

        if not isinstance(current_data, pd.DataFrame):
            raise TypeError("Current data must be a pandas DataFrame.")

        scores = {}

        for column, reference in self.__reference_stats.items():

            if column not in current_data.columns:
                continue

            series = current_data[column].dropna()

            if series.empty:
                continue

            # Numeric feature
            if reference["type"] == "numeric":

                values = pd.to_numeric(
                    series,
                    errors="coerce"
                ).dropna().to_numpy()

                if len(values) == 0:
                    continue

                edges = np.asarray(reference["edges"])

                counts, _ = np.histogram(
                    values,
                    bins=edges
                )

                current_proportions = counts / len(values)

                reference_proportions = reference["proportions"]

                scores[column] = self.__calculate_psi(
                    reference_proportions,
                    current_proportions
                )

            # Categorical feature
            else:

                values = series.astype(str)

                reference_proportions = reference["proportions"]

                categories = set(reference_proportions)

                categories.update(values.unique())

                reference_distribution = [
                    reference_proportions.get(category, 0)
                    for category in categories
                ]

                current_distribution = [
                    (values == category).mean()
                    for category in categories
                ]

                scores[column] = self.__calculate_psi(
                    reference_distribution,
                    current_distribution
                )

        return scores

    # --------------------------------------------------------
    # DRIFT STATUS
    # --------------------------------------------------------

    @staticmethod
    def status(score):

        if score > 0.25:
            return "alert"

        return "ok"

    # --------------------------------------------------------
    # SAVE REFERENCE STATISTICS
    # --------------------------------------------------------

    def save(self, path):

        if self.__reference_stats is None:
            raise RuntimeError(
                "Fit the detector before saving it."
            )

        path = Path(path)

        path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        with path.open("w", encoding="utf-8") as file:

            json.dump(
                self.__reference_stats,
                file,
                indent=4
            )

    # --------------------------------------------------------
    # LOAD REFERENCE STATISTICS
    # --------------------------------------------------------

    @classmethod
    def load(cls, path):

        path = Path(path)

        with path.open("r", encoding="utf-8") as file:

            reference_stats = json.load(file)

        detector = cls()

        detector.__reference_stats = reference_stats

        return detector


# ============================================================
# 🟢 INHERITANCE + 🟡 COMPOSITION
# ============================================================

class PrometheusMonitor(BaseMonitor):
    """
    Collects loan prediction metrics for Prometheus.

    Each instance owns an independent CollectorRegistry.

    An optional DriftDetector can be composed with this class.
    """

    def __init__(
        self,
        outcome_labels=None,
        window_size=100,
        drift_detector=None,
        min_samples=100,
        drift_every=50
    ):

        if window_size < 1:
            raise ValueError("window_size must be at least 1.")

        if min_samples < 1 or drift_every < 1:
            raise ValueError(
                "min_samples and drift_every must be positive."
            )

        # 🟣 Encapsulation
        self.__registry = CollectorRegistry()

        self.__outcome_labels = outcome_labels or {}

        self.__window_size = window_size

        self.__recent_predictions = deque(
            maxlen=window_size
        )

        self.__prediction_count = 0

        # 🟡 Composition
        self.__drift_detector = drift_detector

        self.__min_samples = min_samples
        self.__drift_every = drift_every

        self.__feature_history = []

        # ----------------------------------------------------
        # PROMETHEUS METRICS
        # ----------------------------------------------------

        self.__prediction_counter = Counter(
            "loan_predictions",
            "Total number of loan predictions",
            ["outcome"],
            registry=self.__registry
        )

        self.__error_counter = Counter(
            "loan_prediction_errors",
            "Total number of loan prediction errors",
            ["error_type"],
            registry=self.__registry
        )

        self.__latency_histogram = Histogram(
            "loan_prediction_latency_seconds",
            "Time taken to generate loan predictions",
            registry=self.__registry
        )

        self.__positive_rate = Gauge(
            "loan_recent_positive_rate",
            "Positive prediction rate in the recent rolling window",
            registry=self.__registry
        )

        self.__drift_gauge = Gauge(
            "loan_feature_drift_psi",
            "Population Stability Index for loan features",
            ["feature"],
            registry=self.__registry
        )

    # --------------------------------------------------------
    # REGISTRY ACCESS
    # --------------------------------------------------------

    @property
    def registry(self):

        return self.__registry

    # --------------------------------------------------------
    # RECORD PREDICTIONS
    # --------------------------------------------------------

    def record_prediction(
        self,
        prediction,
        latency_seconds,
        features=None
    ):

        outcome = self.__outcome_labels.get(
            prediction,
            str(prediction)
        )

        self.__prediction_counter.labels(
            outcome=outcome
        ).inc()

        self.__latency_histogram.observe(
            latency_seconds
        )

        # Update rolling positive prediction rate
        try:
            is_positive = float(prediction) == 1.0
        except (TypeError, ValueError):
            is_positive = False

        self.__recent_predictions.append(
            int(is_positive)
        )

        self.__positive_rate.set(
            sum(self.__recent_predictions)
            / len(self.__recent_predictions)
        )

        self.__prediction_count += 1

        # Save incoming features for drift monitoring
        if features is not None:

            self.__feature_history.append(
                dict(features)
            )

        # ----------------------------------------------------
        # COMPOSITION: USE DRIFT DETECTOR
        # ----------------------------------------------------

        if (
            self.__drift_detector is not None
            and self.__prediction_count >= self.__min_samples
            and self.__prediction_count % self.__drift_every == 0
            and self.__feature_history
        ):

            current_data = pd.DataFrame(
                self.__feature_history
            )

            scores = self.__drift_detector.score(
                current_data
            )

            self.record_drift(scores)

    # --------------------------------------------------------
    # RECORD ERRORS
    # --------------------------------------------------------

    def record_error(self, error_type):

        self.__error_counter.labels(
            error_type=str(error_type)
        ).inc()

    # --------------------------------------------------------
    # RECORD DRIFT
    # --------------------------------------------------------

    def record_drift(self, scores):

        for feature, score in scores.items():

            self.__drift_gauge.labels(
                feature=str(feature)
            ).set(float(score))
