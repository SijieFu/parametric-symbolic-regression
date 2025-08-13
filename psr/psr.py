"""
Parametric Symbolic Regression
"""

from sklearn.base import BaseEstimator, RegressorMixin


class ParametricSR(RegressorMixin, BaseEstimator):
    def __init__(self, model):
        self.model = model

    def fit(self, X, y):
        self.model.fit(X, y)
        return self

    def predict(self, X):
        return self.model.predict(X)
