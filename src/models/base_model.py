from abc import ABC, abstractmethod


class BaseLoanModel(ABC):

    @abstractmethod
    def train(self, X_train, y_train):
        """Train the model on processed training data."""

    @abstractmethod
    def predict(self, X_test):
        """Predict outcomes for processed test data."""