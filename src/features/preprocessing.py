from abc import ABC, abstractmethod
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ============================================================
# Base Data Transformer: ABSTRACTION
# ============================================================

class BaseDataTransformer(ABC):
    """Define the common interface for data transformers."""

    @abstractmethod
    def fit(self, X):
        # Learn preprocessing rules from the training features.
        pass

    @abstractmethod
    def transform(self, X):
        # Apply the learned preprocessing rules.
        pass

    def fit_transform(self, X):
        # Fit the transformer and transform the supplied data.
        return self.fit(X).transform(X)


# ============================================================
# Loan Preprocessor
# ============================================================

class LoanPreprocessor(BaseDataTransformer):

    def __init__(self,target_col="Loan_Status",id_columns=None,test_size=0.2,random_state=42):
        # Store the target column name.
        self.target_col = target_col

        # Loan_ID is an identifier, not a useful predictive feature.
        self.id_columns = id_columns if id_columns is not None else ["Loan_ID"]

        # Reserve 20% of the data for testing by default.
        self.test_size = test_size

        # Make the split reproducible.
        self.random_state = random_state

        # Store the preprocessing pipeline after it is created.
        self.__preprocessor = None

    # --------------------------------------------------------
    # STEP 1: FEATURE CREATION
    # --------------------------------------------------------

    def create_features(self, df):
        # Work on a copy so the original DataFrame is unchanged.
        df = df.copy()

        # Make sure the target column exists.
        if self.target_col not in df.columns:
            raise ValueError(
                f"Target column '{self.target_col}' was not found."
            )

        # Remove the target and identifier columns from the features.
        columns_to_drop = [
            column
            for column in [self.target_col] + self.id_columns
            if column in df.columns
        ]

        X = df.drop(columns=columns_to_drop)

        # Return the input features.
        return X

    # --------------------------------------------------------
    # STEP 2: TARGET CREATION
    # --------------------------------------------------------

    def create_target(self, df):
        # Work on a copy of the target column.
        y = df[self.target_col].copy()

        # Convert approval labels to consistent numeric values.
        y = (
            y.astype("string")
             .str.strip()
             .str.upper()
             .map({"Y": 1, "N": 0})
        )

        # Stop if the target contains missing or unexpected labels.
        if y.isna().any():
            raise ValueError(
                "Loan_Status contains missing or invalid labels. "
                "Expected 'Y' for approved and 'N' for rejected."
            )

        # Return the target labels.
        return y.astype(int)

    # --------------------------------------------------------
    # STEP 3: TRAIN/TEST SPLIT
    # --------------------------------------------------------

    def split_data(self, df):
        # Create the input features (X).
        X = self.create_features(df)

        # Create the target labels (y).
        y = self.create_target(df)

        # Split the data before fitting the preprocessing pipeline.
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )

        # Learn preprocessing rules using training features only.
        self.fit(X_train)

        # Apply the same learned rules to training and test features.
        X_train_processed = self.transform(X_train)
        X_test_processed = self.transform(X_test)

        # Return the four datasets needed for machine learning.
        return (
            X_train_processed,
            X_test_processed,
            y_train,
            y_test
        )

    # --------------------------------------------------------
    # STEP 4: FIT THE PREPROCESSOR
    # --------------------------------------------------------

    def fit(self, X):
        # Work on a copy of the training features.
        X = X.copy()

        # Identify numerical columns automatically.
        numeric_columns = X.select_dtypes(
            include=["number"]
        ).columns.tolist()

        # Identify categorical columns automatically.
        categorical_columns = X.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        # Pipeline for numerical features:
        # Replace missing numerical values with the median.
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        # Pipeline for categorical features:
        # Replace missing values with the most common category.
        # Then convert categories into numerical indicator columns.
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            ))
        ])

        # Apply the appropriate pipeline to each column group.
        self.__preprocessor = ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ])

        # Learn imputation values and categories from X only.
        self.__preprocessor.fit(X)

        # Return the object so methods can be chained.
        return self

    # --------------------------------------------------------
    # STEP 5: TRANSFORM FEATURES
    # --------------------------------------------------------

    def transform(self, X):
        # Make sure fit() has been called first.
        if self.__preprocessor is None:
            raise RuntimeError(
                "Preprocessor must be fitted first."
            )

        # Work on a copy of the input features.
        X = X.copy()

        # Apply the learned preprocessing rules.
        processed_data = self.__preprocessor.transform(X)

        # Return the processed feature data.
        return processed_data