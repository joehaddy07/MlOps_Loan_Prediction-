from src.pipeline import LoanPipeline


# ============================================================
# TEST PIPELINE COMPOSITION AND EXECUTION
# ============================================================

def test_pipeline_can_be_created():
    """Test that the pipeline object can be created."""

    # Arrange: create the pipeline.
    pipeline = LoanPipeline()

    # Assert: verify that an object was created.
    assert pipeline is not None


def test_pipeline_has_run_method():
    """Test that the pipeline exposes its execution method."""

    pipeline = LoanPipeline()

    # The pipeline should provide a run() method.
    assert callable(pipeline.run)


def test_pipeline_runs():
    """
    Integration test: check that the complete pipeline runs.

    This test uses the actual project dataset and components.
    """

    # Arrange: create the pipeline.
    pipeline = LoanPipeline()

    # Act: execute the complete workflow.
    result = pipeline.run()

    # Assert: if run() completes without raising an exception,
    # the workflow has at least executed successfully.
    #
    # If your run() method returns metrics or a result object,
    # add assertions for those outputs here.
    assert result is not None
