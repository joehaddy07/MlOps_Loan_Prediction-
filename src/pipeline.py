
"""
Loan Status Prediction Pipeline

This class coordinates the complete machine-learning workflow.

OOP concepts:
1. Abstraction
2. Encapsulation
3. Inheritance
4. Polymorphism
5. Composition
"""


# ============================================================
# IMPORTS
# ============================================================

from abc import ABC, abstractmethod

from src.data.load_data import LoanDataLoader
from src.features.preprocessing import LoanPreprocessor
from src.models.train import LogisticLoanModel
from src.evaluation.evaluate import ModelEvaluator
from src.visualization.visualize import LoanDataVisualizer
from src.artifacts.artifact_manager import ArtifactManager


# ============================================================
# ABSTRACTION: BASE PIPELINE
# ============================================================

class BasePipeline(ABC):

    @abstractmethod
    def run(self):
        pass


# ============================================================
# LOAN PIPELINE
# ============================================================

class LoanPipeline(BasePipeline):

    def __init__(
        self,
        file_path="data/raw/loan_data.csv",
        target_col="Loan_Status",
        model=None
    ):

        # COMPOSITION: Create the required objects.
        self.__loader = LoanDataLoader(
            file_path=file_path
        )

        self.__preprocessor = LoanPreprocessor(
            target_col=target_col
        )

        # Allow another model to be supplied.
        self.__model = (
            model if model is not None
            else LogisticLoanModel()
        )

        # Create one shared artifact manager.
        self.__artifact_manager = ArtifactManager()

        # Give the artifact manager to the evaluator.
        self.__evaluator = ModelEvaluator(
            artifact_manager=self.__artifact_manager
        )

        # Give the same artifact manager to the visualizer.
        self.__visualizer = LoanDataVisualizer(
            artifact_manager=self.__artifact_manager
        )

        # Store the target column name.
        self.__target_col = target_col

    # ========================================================
    # RUN COMPLETE WORKFLOW
    # ========================================================

    def run(self):

        # STEP 1: LOAD THE RAW DATA.
        data = self.__loader.get_data

        # STEP 2: CREATE DATA VISUALIZATIONS.
        self.__visualizer.create_plots(
            data,
            self.__target_col
        )

        # STEP 3: PREPROCESS THE DATA.
        X_train, X_test, y_train, y_test = (
            self.__preprocessor.fit_transform(data)
        )

        # STEP 4: SAVE THE FITTED PREPROCESSOR.
        self.__artifact_manager.save_preprocessor(
            self.__preprocessor
        )

        # STEP 5: TRAIN THE MODEL.
        self.__model.train(
            X_train,
            y_train
        )

        # STEP 6: SAVE THE TRAINED MODEL.
        self.__artifact_manager.save_model(
            self.__model
        )

        # STEP 7: MAKE PREDICTIONS.
        predictions = self.__model.predict(
            X_test
        )

        # STEP 8: EVALUATE THE MODEL.
        metrics = self.__evaluator.evaluate(
            y_test,
            predictions
        )

        # STEP 9: RETURN THE RESULTS.
        return {
            "predictions": predictions,
            "metrics": metrics
        }


