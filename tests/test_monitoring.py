"""
Tests for src/monitoring/metrics.py

Demonstrates:
    - 🔵 Abstraction: BaseMonitor cannot be created, and an incomplete subclass is rejected.
    - 🟣 Encapsulation: the app only uses record_*; two monitors never share state.
    - 🟢 Inheritance: both monitors are BaseMonitors.
    - 🔴 Polymorphism: the same loop of calls works on every monitor.
    - 🟡 Composition: PrometheusMonitor works with and without a DriftDetector.
"""
import numpy as np
import pandas as pd
import pytest

from src.monitoring.metrics import BaseMonitor, DriftDetector, NullMonitor, PrometheusMonitor


@pytest.fixture
def reference():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "income": rng.normal(5000, 1000, 1000),
        "area": rng.choice(["Urban", "Rural", "Semiurban"], 1000),
    })


def value(monitor, name, labels=None):
    return monitor.registry.get_sample_value(name, labels or {})


# ---------------- 🔵 Abstraction / 🟢 Inheritance ----------------
def test_base_monitor_cannot_be_created():
    with pytest.raises(TypeError):
        BaseMonitor()


def test_incomplete_monitor_is_rejected():
    class Half(BaseMonitor):
        def record_prediction(self, prediction, latency_seconds, features=None): pass
    with pytest.raises(TypeError):
        Half()


@pytest.mark.parametrize("cls", [NullMonitor, PrometheusMonitor])
def test_monitors_inherit_from_base(cls):
    assert issubclass(cls, BaseMonitor)


# ---------------- 🔴 Polymorphism ----------------
@pytest.mark.parametrize("monitor", [NullMonitor(), PrometheusMonitor()])
def test_same_calls_work_on_every_monitor(monitor):
    monitor.record_prediction(1, 0.01, features={"income": 5000, "area": "Urban"})
    monitor.record_error("ValueError")
    monitor.record_drift({"income": 0.05})


# ---------------- PrometheusMonitor behaviour ----------------
def test_predictions_are_counted_by_outcome():
    m = PrometheusMonitor(outcome_labels={1: "approved", 0: "rejected"})
    for p in [1, 1, 0]:
        m.record_prediction(p, 0.02)
    assert value(m, "loan_predictions_total", {"outcome": "approved"}) == 2
    assert value(m, "loan_predictions_total", {"outcome": "rejected"}) == 1


def test_unlabeled_outcome_falls_back_to_its_value():
    m = PrometheusMonitor()
    m.record_prediction(1, 0.02)
    assert value(m, "loan_predictions_total", {"outcome": "1"}) == 1


def test_latency_and_errors_are_recorded():
    m = PrometheusMonitor()
    m.record_prediction(1, 0.25)
    m.record_error("KeyError")
    assert value(m, "loan_prediction_latency_seconds_count") == 1
    assert value(m, "loan_prediction_latency_seconds_sum") == pytest.approx(0.25)
    assert value(m, "loan_prediction_errors_total", {"error_type": "KeyError"}) == 1


def test_recent_positive_rate_uses_a_rolling_window():
    m = PrometheusMonitor(window_size=4)
    for p in [1, 1, 1, 1, 0, 0]:          # the window keeps only the last four: 1, 1, 0, 0
        m.record_prediction(p, 0.01)
    assert value(m, "loan_recent_positive_rate") == pytest.approx(0.5)


# ---------------- 🟣 Encapsulation ----------------
def test_two_monitors_do_not_share_counters():
    a, b = PrometheusMonitor(), PrometheusMonitor()      # would crash on a shared registry
    a.record_prediction(1, 0.01)
    assert value(a, "loan_predictions_total", {"outcome": "1"}) == 1
    assert value(b, "loan_predictions_total", {"outcome": "1"}) is None


# ---------------- DriftDetector ----------------
def test_no_drift_on_same_distribution(reference):
    detector = DriftDetector().fit(reference)
    rng = np.random.default_rng(1)
    same = pd.DataFrame({"income": rng.normal(5000, 1000, 500),
                         "area": rng.choice(["Urban", "Rural", "Semiurban"], 500)})
    scores = detector.score(same)
    assert all(v < 0.1 for v in scores.values())
    assert detector.status(scores["income"]) == "ok"


def test_numeric_shift_is_detected(reference):
    detector = DriftDetector().fit(reference)
    shifted = pd.DataFrame({"income": np.random.default_rng(2).normal(8000, 1000, 500),
                            "area": "Urban"})
    assert detector.score(shifted)["income"] > 0.25
    assert detector.status(detector.score(shifted)["income"]) == "alert"


def test_category_shift_and_unseen_category_are_detected(reference):
    detector = DriftDetector().fit(reference)
    only_urban = pd.DataFrame({"income": [5000] * 100, "area": ["Urban"] * 100})
    assert detector.score(only_urban)["area"] > 0.25
    unseen = pd.DataFrame({"income": [5000] * 100, "area": ["Mars"] * 100})
    assert detector.score(unseen)["area"] > 0.25         # unseen category must not crash


def test_score_before_fit_raises():
    with pytest.raises(RuntimeError):
        DriftDetector().score(pd.DataFrame({"a": [1]}))


def test_detector_can_be_saved_and_loaded(reference, tmp_path):
    path = tmp_path / "reference_stats.json"
    DriftDetector().fit(reference).save(path)
    loaded = DriftDetector.load(path)
    shifted = pd.DataFrame({"income": np.random.default_rng(3).normal(8000, 1000, 300), "area": "Urban"})
    assert loaded.score(shifted)["income"] > 0.25


# ---------------- 🟡 Composition ----------------
def test_drift_gauges_update_after_enough_predictions(reference):
    m = PrometheusMonitor(drift_detector=DriftDetector().fit(reference),
                          min_samples=20, drift_every=10)
    rng = np.random.default_rng(4)
    for _ in range(30):
        m.record_prediction(1, 0.01, features={"income": float(rng.normal(8000, 500)), "area": "Urban"})
    assert value(m, "loan_feature_drift_psi", {"feature": "income"}) > 0.25


def test_monitor_works_without_a_detector():
    m = PrometheusMonitor()
    m.record_prediction(1, 0.01, features={"income": 5000})
    assert value(m, "loan_feature_drift_psi", {"feature": "income"}) is None