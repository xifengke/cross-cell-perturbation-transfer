"""Shared, gene-wise and low-rank calibrators for the locked V3 response axis."""

from dataclasses import dataclass

import numpy as np

from evaluate_formal import fit_linear_calibration
from split_formal import RIDGE_STRENGTH


GENE_SHRINKAGE = (0.25, 1.0, 4.0, 16.0)
RANK = 24
PCA_SEED = 20261125
HIDDEN = 32
MLP_STEPS = 80
LINEAR_L2 = 0.1
RESIDUAL_GAIN_SHRINKAGE = 0.1


def ridge_predict(fit, query):
    x, y, slope = fit
    return y + slope * (query - x)


def gene_fit(x, y, ridge, strength):
    mean_x, mean_y, shared = ridge
    x_centered = x - mean_x
    energy = np.square(x_centered).sum(axis=0)
    covariance = (x_centered * (y - mean_y)).sum(axis=0)
    penalty = strength * energy.mean()
    slope = np.divide(covariance + shared * penalty, energy + penalty,
                      out=np.full_like(energy, shared), where=energy + penalty > 0)
    return mean_x, mean_y, slope


def loo_ridge_errors(x, y):
    """Each adaptation residual has a baseline fitted without that row."""
    positions = np.arange(len(y))
    rows = []
    for i in positions:
        others = positions != i
        baseline = fit_linear_calibration(x[others], y[others], RIDGE_STRENGTH)
        rows.append(y[i] - ridge_predict(baseline, x[i]))
    return np.stack(rows)


@dataclass
class PCA:
    mean: np.ndarray
    basis: np.ndarray

    def encode(self, rows):
        return (rows - self.mean) @ self.basis.T


def fit_pca(rows, rank, seed):
    """Seeded randomized PCA with oversampling and one power iteration."""
    mean = rows.mean(axis=0)
    centered = rows - mean
    rng = np.random.default_rng(seed)
    probe = rng.normal(size=(rows.shape[1], min(rank + 12, *rows.shape)))
    q, _ = np.linalg.qr(centered @ probe)
    v, _ = np.linalg.qr(centered.T @ q)
    q, _ = np.linalg.qr(centered @ v)
    _, _, basis = np.linalg.svd(q.T @ centered, full_matrices=False)
    basis = basis[:rank]
    signs = np.sign(basis[np.arange(rank), np.abs(basis).argmax(axis=1)])
    return PCA(mean, basis * signs[:, None])


def fit_mlp(x, y, seed):
    """A full-batch tanh MLP with a fixed Adam schedule on source development rows."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(x.shape[1], HIDDEN)) * np.sqrt(2 / (x.shape[1] + HIDDEN))
    b = np.zeros(HIDDEN)
    v = rng.normal(size=(HIDDEN, y.shape[1])) * np.sqrt(2 / (HIDDEN + y.shape[1]))
    c = np.zeros(y.shape[1])
    params = (w, b, v, c)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    initial = np.square(np.tanh(x @ w + b) @ v + c - y).mean()
    for step in range(1, MLP_STEPS + 1):
        h = np.tanh(x @ w + b)
        error = h @ v + c - y
        grad_y = (2 / error.size) * error
        grad_h = (grad_y @ v.T) * (1 - np.square(h))
        grads = (x.T @ grad_h + 0.0002 * w, grad_h.sum(axis=0),
                 h.T @ grad_y + 0.0002 * v, grad_y.sum(axis=0))
        for j, (param, grad) in enumerate(zip(params, grads)):
            first[j] = 0.9 * first[j] + 0.1 * grad
            second[j] = 0.999 * second[j] + 0.001 * np.square(grad)
            param -= 0.01 * (first[j] / (1 - 0.9 ** step)) / (np.sqrt(second[j] / (1 - 0.999 ** step)) + 1e-8)
    final = np.square(np.tanh(x @ w + b) @ v + c - y).mean()
    return params, float(initial), float(final)


@dataclass
class ResidualModels:
    source: PCA
    output: PCA
    x_scale: np.ndarray
    y_scale: np.ndarray
    linear: np.ndarray
    mlp: tuple

    def latents(self, query):
        z = self.source.encode(query) / self.x_scale
        w, b, v, c = self.mlp
        return {"linear_residual": (z @ self.linear) * self.y_scale,
                "mlp_residual": (np.tanh(z @ w + b) @ v + c) * self.y_scale}


def fit_residual_models(sources, residuals, seed=PCA_SEED):
    source = fit_pca(sources, RANK, seed)
    output = fit_pca(residuals, RANK, seed + 1)
    x, y = source.encode(sources), output.encode(residuals)
    x_scale = np.maximum(x.std(axis=0), 1e-10)
    y_scale = np.maximum(y.std(axis=0), 1e-10)
    x /= x_scale
    y /= y_scale
    linear = np.linalg.solve(x.T @ x + len(x) * LINEAR_L2 * np.eye(RANK), x.T @ y)
    mlp, initial, final = fit_mlp(x, y, seed + 2)
    models = ResidualModels(source, output, x_scale, y_scale, linear, mlp)
    return models, {"training_rows": len(x), "rank": RANK, "mlp_hidden": HIDDEN, "mlp_steps": MLP_STEPS,
                    "linear_training_latent_mse": float(np.square(x @ linear - y).mean()),
                    "mlp_initial_latent_mse": initial, "mlp_training_latent_mse": final}


def residual_gain(loo_errors, output, support_latent):
    anchor = support_latent.mean(axis=0)
    centered = support_latent - anchor
    energy = np.square(centered).sum()
    # Project to the same orthonormal output basis to fit one gain over all genes.
    covariance = (centered * (loo_errors @ output.basis.T)).sum()
    gain = float(np.clip(covariance / ((1 + RESIDUAL_GAIN_SHRINKAGE) * energy), 0, 1)) if energy else 0.0
    return anchor, gain
