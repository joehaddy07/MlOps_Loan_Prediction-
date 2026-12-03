
"""
Loan Models

Demonstrates:
🟣 Encapsulation
🟢 Inheritance
🔴 Polymorphism
"""

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from src.models.base_model import BaseLoanModel


# ============================================================
# 🟢 INHERITANCE: LOGISTIC REGRESSION MODEL
# ============================================================

class LogisticLoanModel(BaseLoanModel):

    def __init__(self):

        # 🟣 ENCAPSULATION:
        # Keep the machine learning algorithm private.
        self.__model = LogisticRegression(max_iter=1000)

    def train(self, X_train, y_train):

        self.__model.fit(X_train, y_train)

        return self

    def predict(self, X_test):

        return self.__model.predict(X_test)


# ============================================================
# 🟢 INHERITANCE: SUPPORT VECTOR MACHINE MODEL
# ============================================================

class SVMLoanModel(BaseLoanModel):

    def __init__(self):

        # 🟣 ENCAPSULATION:
        # Keep the SVM algorithm private.
        self.__model = SVC(kernel="rbf")

    def train(self, X_train, y_train):

        self.__model.fit(X_train, y_train)

        return self

    def predict(self, X_test):

        return self.__model.predict(X_test)
