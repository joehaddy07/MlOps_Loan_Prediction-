
# ============================================================
# MODEL EVALUATOR
# ============================================================

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

from src.artifacts.artifact_manager import ArtifactManager

# ============================================================
# MODEL EVALUATOR CLASS
# ============================================================

class ModelEvaluator:

    def __init__(self, artifact_manager=None):

        # Use an existing manager or create a new one.
        self.__artifact_manager = (
            artifact_manager
            if artifact_manager is not None
            else ArtifactManager()
        )

    # ========================================================
    # EVALUATE MODEL
    # ========================================================

    def evaluate(self, y_test, predictions):

        # Calculate accuracy.
        accuracy = accuracy_score(y_test, predictions)

        # Calculate precision for approved loans.
        precision = precision_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Calculate recall for approved loans.
        recall = recall_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Calculate F1-score.
        f1 = f1_score(
            y_test,
            predictions,
            zero_division=0
        )

        # Calculate confusion matrix.
        matrix = confusion_matrix(
            y_test,
            predictions,
            labels=[0, 1]
        )

        # Generate classification report.
        report = classification_report(
            y_test,
            predictions,
            labels=[0, 1],
            target_names=["Rejected", "Approved"],
            zero_division=0
        )

        # Organize metrics in a dictionary.
        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1)
        }

        # Create confusion matrix visualization.
        display = ConfusionMatrixDisplay(
            confusion_matrix=matrix,
            display_labels=["Rejected", "Approved"]
        )

        figure, axis = display.plot().figure_, display.ax_

        axis.set_title("Loan Status Confusion Matrix")

        # Save confusion matrix plot.
        self.__artifact_manager.save_plot(
            figure,
            "confusion_matrix.png"
        )

        # Save classification report.
        self.__artifact_manager.save_report(report)

        # Save evaluation metrics.
        self.__artifact_manager.save_metrics(metrics)

        # Save actual and predicted loan statuses.
        self.__artifact_manager.save_predictions(
            y_test,
            predictions
        )

        # Return metrics to the pipeline.
        return metrics