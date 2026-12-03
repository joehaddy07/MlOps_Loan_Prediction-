
"""
Loan Data Loader

Responsible for loading the loan dataset.

OOP concepts:
🟣 Encapsulation
"""

import pandas as pd


class LoanDataLoader:

    def __init__(self, file_path):

        # 🟣 ENCAPSULATION:
        # Keep the file path and DataFrame private.
        self.__file_path = file_path

        # Load the CSV file into a DataFrame.
        self.__data = pd.read_csv(self.__file_path)

    @property
    def get_data(self):

        # Return a copy instead of exposing the original DataFrame.
        # This protects the internal data from outside modifications.
        return self.__data.copy()
