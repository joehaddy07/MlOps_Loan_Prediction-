
import pandas as pd
import pytest

from src.data.load_data import LoanDataLoader

# ============================================================
# TEST DATA LOADER
# ============================================================

@pytest.fixture
def sample_loan_csv(tmp_path):
    """
    Create a small temporary loan dataset for testing.

    tmp_path is a pytest fixture that provides a temporary folder.
    We do not need to use the real loan_data.csv for this test.
    """

    # Create a small DataFrame with representative loan data.
    df = pd.DataFrame({
        "Loan_ID": ["L001", "L002", "L003"],
        "Gender": ["Male", "Female", "Male"],
        "ApplicantIncome": [5000, 4000, 6000],
        "Loan_Status": ["Y", "N", "Y"]
    })

    # Save the DataFrame as a temporary CSV file.
    csv_path = tmp_path / "loan_test.csv"
    df.to_csv(csv_path, index=False)

    # Return the temporary file path for the tests.
    return csv_path


def test_loader_reads_csv(sample_loan_csv):
    """Test that the loader reads the CSV correctly."""

    # Arrange: create the loader with the temporary CSV path.
    loader = LoanDataLoader(file_path=str(sample_loan_csv))

    # Act: get the loaded DataFrame.
    data = loader.get_data

    # Assert: verify that the expected data was loaded.
    assert isinstance(data, pd.DataFrame)
    assert data.shape == (3, 4)
    assert "ApplicantIncome" in data.columns
    assert "Loan_Status" in data.columns


def test_loader_returns_a_copy(sample_loan_csv):
    """
    Test encapsulation: changing the returned DataFrame
    should not change the loader's internal DataFrame.
    """

    # Arrange: create the loader.
    loader = LoanDataLoader(file_path=str(sample_loan_csv))

    # Act: retrieve the DataFrame through the public property.
    data_copy = loader.get_data

    # Change the copy, not the loader's internal DataFrame.
    data_copy.loc[0, "ApplicantIncome"] = 999999

    # Retrieve the data again.
    original_data = loader.get_data

    # Assert: the internal value should remain unchanged.
    assert original_data.loc[0, "ApplicantIncome"] == 5000


def test_loader_has_expected_columns(sample_loan_csv):
    """Test that required loan columns are available."""

    loader = LoanDataLoader(file_path=str(sample_loan_csv))
    data = loader.get_data

    required_columns = {
        "Loan_ID",
        "Gender",
        "ApplicantIncome",
        "Loan_Status"
    }

    assert required_columns.issubset(set(data.columns))
