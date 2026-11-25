"""Numpy Poisson MLE/MAP and Laplace estimates, without sklearn/scipy.

COSE361 ML lecture 6 p.35,66-74: maximize
  sum_i [y_i x_i beta - exp(x_i beta) - log Gamma(y_i+1)]
  - (l2/2) sum_{j != intercept} beta_j**2.
The unpenalized intercept preserves the training mean; L2 is a Gaussian prior
(MAP, lecture 7). Fractional nonnegative xG uses the same score equations as
Poisson quasi-likelihood. It is not a probability mass function over xG.
Newton/IRLS with backtracking minimizes the convex negative objective.
Laplace smoothing is lecture 6 p.36: (count+k)/(N+k*|X|).
"""

from __future__ import annotations

import math

import numpy as np


def poisson_log_likelihood(targets: np.ndarray, rates: np.ndarray) -> float:
    """Mean log-likelihood per row, summing outcomes if there are two columns."""
    y, mu = np.asarray(targets, dtype=float), np.asarray(rates, dtype=float)
    if y.shape != mu.shape or y.size == 0:
        raise ValueError("targets and rates must have the same nonempty shape")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("targets must be finite and nonnegative")
    if not np.isfinite(mu).all() or (mu <= 0).any():
        raise ValueError("rates must be finite and positive")
    constants = np.array([math.lgamma(float(v) + 1) for v in y.flat]).reshape(y.shape)
    return float(np.sum(y * np.log(mu) - mu - constants) / len(y))


def fit_poisson(
    design: np.ndarray,
    targets: np.ndarray,
    *,
    l2: float = 1.0,
    max_iterations: int = 200,
    tolerance: float = 1e-9,
) -> np.ndarray:
    """Fit reference-coded regressors whose first column is an intercept.

    L2 multiplies the SUM likelihood, not its mean. Zero-total targets have an
    intercept-only limiting MLE, represented by the numerical rate floor 1e-12.
    A minimum-norm Newton direction handles unused columns at l2=0.
    """
    x, y = np.asarray(design, dtype=float), np.asarray(targets, dtype=float)
    if x.ndim != 2 or not len(x) or x.shape[1] == 0 or y.shape != (len(x),):
        raise ValueError("design must be nonempty 2-D and targets one per row")
    if not np.isfinite(x).all() or not np.all(x[:, 0] == 1):
        raise ValueError("design must be finite with an intercept in its first column")
    if not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("targets must be finite and nonnegative")
    if not math.isfinite(l2) or l2 < 0 or tolerance <= 0 or max_iterations < 1:
        raise ValueError("invalid L2 strength or convergence settings")
    beta = np.zeros(x.shape[1])
    beta[0] = math.log(max(1e-12, float(y.mean())))
    if y.sum() == 0:
        return beta
    penalty = np.full(x.shape[1], l2)
    penalty[0] = 0

    def objective(coef: np.ndarray) -> float:
        eta = x @ coef
        if not np.isfinite(eta).all() or np.max(eta) > 700:
            return math.inf
        return float(np.sum(np.exp(eta) - y * eta) + 0.5 * np.dot(penalty * coef, coef))

    for _ in range(max_iterations):
        mu = np.exp(x @ beta)
        gradient = x.T @ (mu - y) + penalty * beta
        if np.max(np.abs(gradient)) <= tolerance * max(1.0, float(y.sum())):
            return beta
        hessian = x.T @ (mu[:, None] * x) + np.diag(penalty)
        direction = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
        old = objective(beta)
        step = 1.0
        while step >= 2**-30:
            candidate = beta - step * direction
            # Cluster refits can reach machine precision before the score test.
            # Allow objective roundoff so backtracking does not stall there.
            roundoff = 8 * np.finfo(float).eps * max(1.0, abs(old))
            if objective(candidate) <= old - 1e-4 * step * float(gradient @ direction) + roundoff:
                break
            step *= 0.5
        else:
            raise RuntimeError("Poisson Newton backtracking failed")
        beta = candidate
    raise RuntimeError("Poisson regression did not converge")


def laplace_probabilities(counts: np.ndarray, k: float) -> np.ndarray:
    """Normalize counts; an empty k=0 cell falls back to a uniform distribution."""
    values = np.asarray(counts, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("counts must be a finite nonnegative vector")
    if not math.isfinite(k) or k < 0:
        raise ValueError("smoothing k must be finite and nonnegative")
    total = float(values.sum()) + k * len(values)
    return (values + k) / total if total else np.full(len(values), 1 / len(values))
