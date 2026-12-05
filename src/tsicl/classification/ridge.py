"""Kernel ridge classifier with exact leave-one-out choice of the regularization.

One eigendecomposition of the training kernel gives, for every alpha of the grid, the fit and the exact leave-one-out
predictions (as scikit-learn's ``RidgeClassifierCV``): alpha is the one with the smallest leave-one-out squared error.
Labels are one-vs-rest targets in {-1, +1}, with an intercept (centered targets).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# Grid of the normalized kernels (each block's kernel has a diagonal of about 1).
ALPHAS = np.logspace(-6, 8, 29)
# Smallest 1 - leverage for which a leave-one-out residual is trusted: below it the fit interpolates the training set
# and the leave-one-out residuals are 0 / 0 in floating point (seen on PigAirwayPressure at alpha 1e-6).
LOO_EPS = 1e-6


@dataclass
class RidgeFit:
    alpha: float
    loo_accuracy: float      # exact leave-one-out accuracy on the training set at this alpha
    dual_coef: np.ndarray    # (n_train, n_classes): scores = K_test_train @ dual_coef + intercept
    intercept: np.ndarray    # (n_classes,)

    def decision_function(self, K_test_train: np.ndarray) -> np.ndarray:
        return K_test_train @ self.dual_coef + self.intercept


def one_vs_rest(y: np.ndarray, classes: np.ndarray) -> np.ndarray:
    return np.where(np.asarray(y)[:, None] == classes[None, :], 1.0, -1.0)


def fit_kernel_ridge(K: np.ndarray, Y: np.ndarray, alphas=ALPHAS, eig=None) -> RidgeFit:
    """K (n, n) training kernel (float64), Y (n, n_classes) in {-1, +1}. ``eig`` = (eigenvalues, eigenvectors) of K if
    already computed."""
    lam, U = eig if eig is not None else np.linalg.eigh(K)
    lam = np.clip(lam, 0, None)
    n = len(U)
    ym = Y.mean(0)
    UtY = U.T @ (Y - ym)
    best = None
    for a in sorted(alphas, reverse=True):
        f = lam / (lam + a)
        h = (U ** 2) @ f + 1.0 / n                          # leverages (the intercept adds 1 / n)
        if best is not None and (1 - h).min() < LOO_EPS:
            break                                           # smaller alphas are closer still to interpolation
        loo = (U @ (f[:, None] * UtY) + ym - h[:, None] * Y) / (1 - h[:, None])
        mse = float(((loo - Y) ** 2).mean())
        if best is None or mse < best[0]:
            best = (mse, a, loo)
    _, a, loo = best # type: ignore
    return RidgeFit(alpha=float(a), loo_accuracy=float((loo.argmax(1) == Y.argmax(1)).mean()),
                    dual_coef=U @ (UtY / (lam + a)[:, None]), intercept=ym)
