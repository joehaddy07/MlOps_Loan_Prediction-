import math

import mlflow
import mlflow.sklearn
import math
from numbers import Real


# ============================================================
# 🔵 Abstraction:defines what tracking operations are 
# needed without implementing their details here.
#
# 🟢 INHERITANCE:allows a child class to inherit these method definitions.
# 
# 
# ============================================================
class BaseTracker:
    """Abstract tracker that defines the required methods."""

    def start(self):
        raise NotImplementedError("start() must be implemented in child class.")

    def log_params(self, params: dict):
        raise NotImplementedError("log_params() must be implemented in child class.")

    def log_metrics(self, metrics: dict):
        raise NotImplementedError("log_metrics() must be implemented in child class.")

    def log_model(self, model):
        raise NotImplementedError("log_model() must be implemented in child class.")

    def log_artifact(self, file_path: str):
        raise NotImplementedError("log_artifact() must be implemented in child class.")

    def end(self):
        raise NotImplementedError("end() must be implemented in child class.")


# ============================================================
# 🔴 POLYMORPHISM
# MLflowTracker implements the BaseTracker interface.
# It uses the SAME method names but DIFFERENT internal behavior.
# ============================================================
class MLflowTracker(BaseTracker):
    """
    Beginner-friendly MLflow tracker for the Loan Status Prediction project.

    Demonstrates:
    - 🔵 Abstraction: simple methods hide MLflow complexity
    - 🟣 Encapsulation: internal MLflow details are private
    - 🟢 Inheritance: inherits from BaseTracker
    - 🔴 Polymorphism: overrides BaseTracker methods
    - 🟡 Composition: Pipeline will contain MLflowTracker
    """

    # ------------------------------------------------------------
    # Constructor
    # ------------------------------------------------------------
    def __init__(
        self,
        tracking_uri: str = "http://localhost:5000",
        experiment_name: str = "Oop_Loan_Prediction_Status"
    ):
        # 🟣 ENCAPSULATION: private attributes (underscore prefix)
        self._tracking_uri = tracking_uri
        self._experiment_name = experiment_name
        self._run = None  # will store the active MLflow run

        # Try connecting to the MLflow server
        try:
            mlflow.set_tracking_uri(self._tracking_uri)
            mlflow.set_experiment(self._experiment_name)
        except Exception:
            # If server fails, fall back to local file storage
            print("[WARNING] Could not connect to MLflow server. Using local storage instead.")
            mlflow.set_tracking_uri("file:./mlruns")
            mlflow.set_experiment(self._experiment_name)

        print(f"[INFO] Tracking URI set to: {mlflow.get_tracking_uri()}")
        print(f"[INFO] Experiment set to: {self._experiment_name}")

    # ------------------------------------------------------------
    # Context Manager Support (Beginner-friendly)
    # Allows:  with MLflowTracker() as tracker:
    # ------------------------------------------------------------
    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        # If an error happens inside the "with" block
        if exc_type:
            print(f"[ERROR] Something went wrong: {exc_val}")
        self.end()

    # ------------------------------------------------------------
    # Start MLflow Run
    # ------------------------------------------------------------
    def start(self, run_name: str = "Loan_Model_Run"):
        """Start a new MLflow run."""
        self._run = mlflow.start_run(run_name=run_name)
        print(f"[INFO] MLflow run started. Run ID: {self._run.info.run_id}")

    # ------------------------------------------------------------
    # End MLflow Run
    # ------------------------------------------------------------
    def end(self):
        """End the current MLflow run."""
        if mlflow.active_run():
            mlflow.end_run()
            print("[INFO] MLflow run ended.")

    # ------------------------------------------------------------
    # Log Parameters
    # ------------------------------------------------------------
    def log_params(self, params: dict):
        """Log model parameters (like max_iter, C, kernel)."""
        for name, value in params.items():
            mlflow.log_param(name, value)
        print("[INFO] Parameters logged.")

    # ------------------------------------------------------------
    # Log Metrics
    # ------------------------------------------------------------
    
    # ------------------------------------------------------------
    # Log Metrics
    # ------------------------------------------------------------
    
    # ------------------------------------------------------------
    # Log Metrics
    # ------------------------------------------------------------
    def log_metrics(self, metrics: dict):
        """Log numeric evaluation metrics to MLflow."""

        for name, value in metrics.items():

            # MLflow metrics must be numeric.
            # Skip strings, arrays, and other non-numeric values.
            if isinstance(value, Real) and not isinstance(value, bool):

                # Skip NaN and infinity.
                if math.isfinite(float(value)):
                    mlflow.log_metric(name, float(value))

        print("[INFO] Numeric metrics logged.")


    # ------------------------------------------------------------
    # Log Model
    # ------------------------------------------------------------
    def log_model(self, model, artifact_path="model"):
        """Save the trained model to MLflow."""
        mlflow.sklearn.log_model(model, artifact_path)
        print("[INFO] Model logged.")

    # ------------------------------------------------------------
    # Log Artifact (files)
    # ------------------------------------------------------------
    def log_artifact(self, file_path: str):
        """Log files such as confusion_matrix.png or report.txt."""
        mlflow.log_artifact(file_path)
        print(f"[INFO] Artifact logged: {file_path}")
