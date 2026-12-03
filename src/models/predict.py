
"""
Loan Model Prediction

SVMLoanModel is defined in train.py.
We import it here instead of creating another copy.

This ensures both models use the same BaseLoanModel.
"""

# Import the existing SVM model.
from src.models.train import SVMLoanModel


# Make SVMLoanModel available from this module.
__all__ = ["SVMLoanModel"]
