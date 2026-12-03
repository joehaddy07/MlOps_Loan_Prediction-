
# ============================================================
# IMPORTS
# ============================================================

from src.pipeline import LoanPipeline


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():

    # Create the pipeline object.
    pipeline = LoanPipeline()

    # Execute the complete workflow.
    results = pipeline.run()

    # Display predictions.
    print("\nLoan Status Predictions:")
    print(results["predictions"])

    # Display evaluation metrics.
    print("\nModel Evaluation Metrics:")

    for metric, value in results["metrics"].items():
        print(f"{metric}: {value:.4f}")


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":

    main()
