
"""
Artifact Manager

Responsible for saving and loading project artifacts.

OOP concepts:
🟣 Encapsulation
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt


class ArtifactManager:

    def __init__(self, output_dir="artifacts"):

        # 🟣 ENCAPSULATION:
        # Keep artifact directory paths private.
        self.__output_dir = Path(output_dir)

        self.__model_dir = self.__output_dir / "models"
        self.__plot_dir = self.__output_dir / "plots"
        self.__report_dir = self.__output_dir / "reports"
        self.__metric_dir = self.__output_dir / "metrics"
        self.__prediction_dir = self.__output_dir / "predictions"

        # Create all artifact directories.
        self.__create_directories()

    def __create_directories(self):

        directories = [
            self.__model_dir,
            self.__plot_dir,
            self.__report_dir,
            self.__metric_dir,
            self.__prediction_dir
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    # ========================================================
    # SAVE AND LOAD MODEL
    # ========================================================

    def save_model(self, model, filename="loan_model.joblib"):

        model_path = self.__model_dir / filename

        joblib.dump(model, model_path)

        print(f"Model saved: {model_path}")

        return model_path

    def load_model(self, filename="loan_model.joblib"):

        model_path = self.__model_dir / filename

        return joblib.load(model_path)

    # ========================================================
    # SAVE PREPROCESSOR
    # ========================================================

    def save_preprocessor(self, preprocessor,
                          filename="preprocessor.joblib"):

        preprocessor_path = self.__model_dir / filename

        joblib.dump(preprocessor, preprocessor_path)

        print(f"Preprocessor saved: {preprocessor_path}")

        return preprocessor_path

    # ========================================================
    # SAVE PLOTS
    # ========================================================

    def save_plot(self, figure, filename):

        plot_path = self.__plot_dir / filename

        figure.savefig(plot_path, bbox_inches="tight")

        plt.close(figure)

        print(f"Plot saved: {plot_path}")

        return plot_path

    # ========================================================
    # SAVE CLASSIFICATION REPORT
    # ========================================================

    def save_report(self, report,
                    filename="classification_report.txt"):

        report_path = self.__report_dir / filename

        report_path.write_text(report, encoding="utf-8")

        print(f"Report saved: {report_path}")

        return report_path

    # ========================================================
    # SAVE METRICS
    # ========================================================

    def save_metrics(self, metrics, filename="metrics.json"):

        metrics_path = self.__metric_dir / filename

        with open(metrics_path, "w", encoding="utf-8") as file:

            json.dump(metrics, file, indent=4, default=float)

        print(f"Metrics saved: {metrics_path}")

        return metrics_path

    # ========================================================
    # SAVE PREDICTIONS
    # ========================================================

    def save_predictions(self, y_test, predictions,
                         filename="loan_predictions.csv"):

        prediction_df = pd.DataFrame({
            "actual_status": y_test,
            "predicted_status": predictions
        })

        prediction_path = self.__prediction_dir / filename

        prediction_df.to_csv(prediction_path, index=False)

        print(f"Predictions saved: {prediction_path}")

        return prediction_path
