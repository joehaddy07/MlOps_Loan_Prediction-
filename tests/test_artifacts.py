
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import pytest

from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.artifacts.artifact_manager import ArtifactManager


# ============================================================
# FIXTURE: CREATE ARTIFACT MANAGER
# ============================================================

@pytest.fixture
def artifact_manager(tmp_path):
    """
    Create an ArtifactManager using a temporary directory.

    tmp_path is a pytest fixture that provides a temporary folder.

    This prevents our tests from changing the real project
    artifacts directory.
    """

    # Arrange: create the artifact manager.
    manager = ArtifactManager(output_dir=str(tmp_path / "artifacts"))

    # Return the object for the tests.
    return manager


# ============================================================
# TEST AUTOMATIC DIRECTORY CREATION
# ============================================================

def test_artifact_directories_are_created(artifact_manager):
    """Test that all artifact directories are created."""

    # Access the temporary output directory through the
    # known directory structure.
    output_dir = artifact_manager._ArtifactManager__output_dir

    # Assert: verify that all required directories exist.
    assert (output_dir / "models").is_dir()
    assert (output_dir / "plots").is_dir()
    assert (output_dir / "reports").is_dir()
    assert (output_dir / "metrics").is_dir()
    assert (output_dir / "predictions").is_dir()


# ============================================================
# TEST MODEL SAVING AND LOADING
# ============================================================

def test_save_and_load_model(artifact_manager):
    """Test that a trained model can be saved and loaded."""

    # Arrange: create and train a sample model.
    model = LogisticRegression()

    X_train = [[20, 1], [25, 0], [35, 1], [40, 0]]
    y_train = [0, 0, 1, 1]

    model.fit(X_train, y_train)

    # Act: save the trained model.
    saved_path = artifact_manager.save_model(model)

    # Load the saved model.
    loaded_model = artifact_manager.load_model()

    # Assert: verify that the model was saved and loaded.
    assert saved_path.exists()
    assert isinstance(loaded_model, LogisticRegression)

    # Verify that the loaded model can make predictions.
    predictions = loaded_model.predict([[22, 1], [38, 0]])

    assert len(predictions) == 2


# ============================================================
# TEST PREPROCESSOR SAVING
# ============================================================

def test_save_preprocessor(artifact_manager):
    """Test that a fitted preprocessor can be saved."""

    # Arrange: create and fit a sample preprocessor.
    preprocessor = StandardScaler()

    X_train = [[1000], [2000], [3000]]

    preprocessor.fit(X_train)

    # Act: save the fitted preprocessor.
    saved_path = artifact_manager.save_preprocessor(preprocessor)

    # Assert: verify that the file exists.
    assert saved_path.exists()

    # Load the saved preprocessor.
    loaded_preprocessor = joblib.load(saved_path)

    assert isinstance(loaded_preprocessor, StandardScaler)


# ============================================================
# TEST PLOT SAVING
# ============================================================

def test_save_plot(artifact_manager):
    """Test that a Matplotlib plot is saved successfully."""

    # Arrange: create a sample plot.
    figure, axis = plt.subplots()

    axis.plot([1, 2, 3], [10, 20, 30])
    axis.set_title("Loan Prediction Test Plot")

    # Act: save the plot.
    saved_path = artifact_manager.save_plot(
        figure,
        "test_plot.png"
    )

    # Assert: verify that the image file exists.
    assert saved_path.exists()
    assert saved_path.stat().st_size > 0


# ============================================================
# TEST CLASSIFICATION REPORT SAVING
# ============================================================

def test_save_report(artifact_manager):
    """Test that the classification report is saved."""

    # Arrange: create a sample classification report.
    report = """
    Loan Prediction Classification Report

    Accuracy: 0.90
    Precision: 0.88
    Recall: 0.91
    F1 Score: 0.89
    """

    # Act: save the report.
    saved_path = artifact_manager.save_report(report)

    # Read the saved report.
    saved_report = saved_path.read_text(encoding="utf-8")

    # Assert: verify that the report was saved correctly.
    assert saved_path.exists()
    assert "Accuracy: 0.90" in saved_report


# ============================================================
# TEST METRICS JSON SAVING
# ============================================================

def test_save_metrics(artifact_manager):
    """Test that model evaluation metrics are saved as JSON."""

    # Arrange: create sample evaluation metrics.
    metrics = {
        "accuracy": 0.90,
        "precision": 0.88,
        "recall": 0.91,
        "f1_score": 0.89
    }

    # Act: save the metrics.
    saved_path = artifact_manager.save_metrics(metrics)

    # Load the saved JSON file.
    with open(saved_path, "r", encoding="utf-8") as file:
        saved_metrics = json.load(file)

    # Assert: verify that the metrics were saved correctly.
    assert saved_path.exists()
    assert saved_metrics["accuracy"] == 0.90
    assert saved_metrics["precision"] == 0.88
    assert saved_metrics["recall"] == 0.91
    assert saved_metrics["f1_score"] == 0.89


# ============================================================
# TEST PREDICTIONS CSV SAVING
# ============================================================

def test_save_predictions(artifact_manager):
    """Test that actual and predicted loan statuses are saved."""

    # Arrange: create sample actual and predicted values.
    y_test = [1, 0, 1, 0]
    predictions = [1, 0, 0, 0]

    # Act: save the predictions.
    saved_path = artifact_manager.save_predictions(
        y_test,
        predictions
    )

    # Load the saved CSV file.
    saved_predictions = pd.read_csv(saved_path)

    # Assert: verify that the CSV file exists.
    assert saved_path.exists()

    # Verify the expected columns.
    assert list(saved_predictions.columns) == [
        "actual_status",
        "predicted_status"
    ]

    # Verify the saved values.
    assert saved_predictions["actual_status"].tolist() == y_test

    assert saved_predictions["predicted_status"].tolist() == predictions

    # Verify the number of predictions.
    assert len(saved_predictions) == 4
