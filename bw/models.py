"""Small model helpers shared by the scripts and the app (kept importable so saved models can be loaded)."""
import numpy as np
from sklearn.linear_model import LogisticRegression


class LR:
    """Logistic regression on z-features; missing = 0 (= 'as usual')."""
    def __init__(self, C):
        self.m = LogisticRegression(C=C, max_iter=1000)

    def fit(self, X, y):
        self.m.fit(X.fillna(0), y); return self

    def predict_proba(self, X):
        return self.m.predict_proba(X.fillna(0))


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


def apply_platt(p, ab):
    """Calibrated probability = sigmoid(a * logit(p) + b) (Platt scaling, fitted on validation days)."""
    return 1 / (1 + np.exp(-(ab[0] * logit(p) + ab[1])))
