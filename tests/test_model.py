
import numpy as np
import pytest

from src.models.predict import SVMLoanModel
from src.models.train import BaseLoanModel, LogisticLoanModel


# ============================================================
# TEST MODEL INHERITANCE
# ============================================================

def test_models_inherit_from_base_model():
    """Both concrete models should inherit from BaseLoanModel."""

    assert issubclass(LogisticLoanModel, BaseLoanModel)
    assert issubclass(SVMLoanModel, BaseLoanModel)


# ============================================================
# TEST POLYMORPHISM
# ============================================================

@pytest.mark.parametrize(
    "model_class",
    [LogisticLoanModel, SVMLoanModel]
)
def test_model_can_train_and_predict(model_class):
    """
    Test both model classes through the same interface.

    pytest runs this test once for LogisticLoanModel
    and once for SVMLoanModel.
    """

    # Arrange: create a small numerical training dataset.
    X_train = np.array([
        [20, 1],
        [25, 1],
        [30, 0],
        [35, 0],
        [40, 1],
        [45, 0]
    ])

    y_train = np.array([0, 0, 0, 1, 1, 1])

    # Prepare data for prediction.
    X_test = np.array([
        [22, 1],
        [42, 0]
    ])

    # Create whichever model class pytest supplied.
    model = model_class()

    # Act: train the model and generate predictions.
    trained_model = model.train(X_train, y_train)
    predictions = trained_model.predict(X_test)

    # Assert: verify that training and prediction succeeded.
    assert trained_model is model
    assert len(predictions) == len(X_test)
    assert set(np.asarray(predictions).tolist()).issubset({0, 1})


# ============================================================
# TEST MODEL PREDICTION OUTPUT
# ============================================================

def test_logistic_model_returns_predictions():
    """Predictions should contain one result per input row."""

    X_train = np.array([
        [20, 1],
        [25, 0],
        [35, 1],
        [40, 0]
    ])

    y_train = np.array([0, 0, 1, 1])

    X_test = np.array([
        [22, 1],
        [38, 0],
        [30, 1]
    ])

    model = LogisticLoanModel()
    model.train(X_train, y_train)

    predictions = model.predict(X_test)

    assert len(predictions) == 3
    assert all(prediction in (0, 1) for prediction in predictions)
