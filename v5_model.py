"""Summary-statistic transfer of batch-matched expression effects."""

import numpy as np

from evaluate_cpu import pearson
from evaluate_v3_holdout import softmax
from v3_calibration import fit_pca


STAGES = ("fixed_effects", "random_effects", "context", "target_weighted", "quality",
          "centered", "residual", "screened")
STUDY = {"K562": "Replogle", "RPE1": "Replogle", "HepG2": "Nadig", "Jurkat": "Nadig"}
RANK = 12
CONTEXT_GENES = 1024
CONTEXT_STRENGTH = 8
CONTEXT_RIDGE = 0.5
SCREEN_ATTENUATION = 0.35
FIXED_SCREEN_FRACTION = 0.10


def average_ranks(values):
    """Zero-based ranks with tied values receiving the mean of their ranks."""
    _, positions, counts = np.unique(values, return_inverse=True, return_counts=True)
    ranks = np.cumsum(counts) - (counts + 1) / 2
    return ranks[positions]


def pool(effects, variance, context=1.0, quality=1.0, heterogeneity=True):
    """DerSimonian-Laird pooling followed by context and quality reweighting."""
    precision = 1 / variance
    total = precision.sum(axis=0)
    fixed = (precision * effects).sum(axis=0) / total
    tau = np.zeros_like(fixed)
    if heterogeneity and len(effects) > 1:
        q = (precision * np.square(effects - fixed)).sum(axis=0)
        c = total - np.square(precision).sum(axis=0) / total
        tau = np.maximum(q - (len(effects) - 1), 0) / c
    variance_with_heterogeneity = variance + tau
    weights = context * quality / variance_with_heterogeneity
    weights /= weights.sum(axis=0)
    mean = (weights * effects).sum(axis=0)
    error = np.sqrt((np.square(weights) * variance_with_heterogeneity).sum(axis=0))
    signed_evidence = (weights * effects / np.sqrt(variance_with_heterogeneity)).sum(axis=0)
    signed_evidence /= np.sqrt(np.square(weights).sum(axis=0))
    return mean, error, signed_evidence


def choose_response_genes(effect, error, signed_evidence, target_control, own_target, fraction):
    """Prefer effects with directional support and reasonable detection in controls."""
    ranking = np.minimum(np.abs(effect) / error, np.abs(signed_evidence))
    same_direction = np.sign(effect) == np.sign(signed_evidence)
    eligible = same_direction & (target_control[None, :] >= 0.01) & (ranking >= 1)
    ranking = np.where(eligible, ranking, -np.inf)
    keep = max(1, round(ranking.shape[1] * fraction))
    top = np.argpartition(-ranking, keep - 1, axis=1)[:, :keep]
    chosen = np.zeros_like(eligible)
    np.put_along_axis(chosen, top, np.take_along_axis(eligible, top, axis=1), axis=1)
    present = own_target >= 0
    chosen[np.flatnonzero(present), own_target[present]] = True
    return np.where(chosen, effect, SCREEN_ATTENUATION * effect)


class SummaryTransfer:
    def __init__(self, controls, control_noise, development, development_variance, development_target):
        self.controls = controls
        self.sources = tuple(development)
        self.centers = {line: rows.mean(axis=0) for line, rows in development.items()}
        self.floor = np.maximum(
            0.1 * np.median(np.concatenate(list(development_variance.values())), axis=0), 1e-6)
        variable = np.stack([control_noise[line] for line in controls]).mean(axis=0)
        self.variable_genes = np.argsort(-variable, kind="stable")[:CONTEXT_GENES]
        self.ranks = {line: average_ranks(ctrl[self.variable_genes])
                      for line, ctrl in controls.items()}
        reference_residuals = self.source_residuals(development, development_variance, development_target)
        self.basis = fit_pca(np.concatenate(list(reference_residuals.values())), RANK, 20261209).basis

    def context(self, lines, target):
        # Bounded relative odds avoid placing all weight on one control profile.
        similarity = [pearson(self.ranks[line], self.ranks[target]) for line in lines]
        raw = softmax(np.asarray(similarity, dtype=float), CONTEXT_STRENGTH)
        relative = np.clip(raw * len(lines), 0.25, 4.0)
        return relative[:, None, None]

    def target_weight(self, lines, effects, own_target):
        quality = np.ones(effects.shape[:2])
        present = own_target >= 0
        rows, genes = np.flatnonzero(present), own_target[present]
        for i, line in enumerate(lines):
            signal = -effects[i, rows, genes] / (self.controls[line][genes] + 0.1)
            quality[i, rows] = 0.5 + 0.5 * np.clip(signal, 0, 1)
        return quality[:, :, None]

    def study_weight(self, lines):
        peers = [sum(STUDY[other] == STUDY[line] for other in lines) for line in lines]
        return 1 / np.sqrt(np.asarray(peers)[:, None, None])

    def source_residuals(self, responses, variances, own_target):
        residuals = {}
        for target, rows in responses.items():
            lines = tuple(line for line in responses if line != target)
            effects = np.stack([responses[line] for line in lines])
            variance = np.maximum(np.stack([variances[line] for line in lines]), self.floor)
            offsets = np.stack([self.centers[line] for line in lines])
            expected, _, _ = pool(effects - offsets[:, None], variance, self.context(lines, target),
                                  self.target_weight(lines, effects, own_target) * self.study_weight(lines))
            residuals[target] = rows - expected
        return residuals

    def residual(self, responses, variances, own_target, target):
        x = np.stack([self.controls[line][self.variable_genes] for line in self.sources])
        center = x.mean(axis=0)
        features = x - center
        new = self.controls[target][self.variable_genes] - center
        kernel = features @ features.T / len(self.variable_genes)
        ridge = CONTEXT_RIDGE * max(float(np.trace(kernel) / len(x)), 1e-6)
        weights = np.linalg.solve(kernel + ridge * np.eye(len(x)),
                                  features @ new / len(self.variable_genes))
        errors = self.source_residuals(responses, variances, own_target)
        weighted = np.einsum("s,scg->cg", weights, np.stack(list(errors.values())))
        return (weighted @ self.basis.T) @ self.basis

    def predict(self, target, responses, variances, own_target):
        lines = self.sources
        effects = np.stack([responses[line] for line in lines])
        variance = np.maximum(np.stack([variances[line] for line in lines]), self.floor)
        context = self.context(lines, target)
        target_weight = self.target_weight(lines, effects, own_target)
        quality = target_weight * self.study_weight(lines)
        centers = np.stack([self.centers[line] for line in lines])
        candidate = {
            "fixed_effects": pool(effects, variance, heterogeneity=False)[0],
            "random_effects": pool(effects, variance)[0],
            "context": pool(effects, variance, context)[0],
            "target_weighted": pool(effects, variance, context, target_weight)[0],
            "quality": pool(effects, variance, context, quality)[0],
        }
        center, error, evidence = pool(effects - centers[:, None], variance, context, quality)
        candidate["centered"] = center
        candidate["residual"] = center + self.residual(responses, variances, own_target, target)
        candidate["screened"] = choose_response_genes(candidate["residual"], error, evidence,
                                                      self.controls[target], own_target, FIXED_SCREEN_FRACTION)
        return candidate
