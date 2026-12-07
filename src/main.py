
# ============================================================
# IMPORTS
# ============================================================

from src.pipeline import LoanPipeline
from src.mlflow.tracking import MLflowTracker

# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # Create the MLflow tracker.
    tracker = MLflowTracker()

    # Create the pipeline and inject the tracker.
    # 🟡 COMPOSITION: LoanPipeline contains MLflowTracker.
    pipeline = LoanPipeline(
        tracker=tracker
    )

    # Execute the complete workflow.
    results = pipeline.run()

    # Display predictions.
    print("\nLoan Status Predictions:")
    print(results["predictions"])

    # Display evaluation metrics.
    print("\nModel Evaluation Metrics:")

    for metric, value in results["metrics"].items():

        # Display numeric metrics only.
        if isinstance(value, (int, float)):
            print(f"{metric}: {value:.4f}")
        else:
            print(f"{metric}: {value}")

# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()