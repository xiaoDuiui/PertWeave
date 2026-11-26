"""Minimal identifiable source-anchored functional-context modulation.

Input q is an externally inferred gene-dependency state for each perturbation
in source and target contexts. This module does not train that external model.
"""

from __future__ import annotations

import numpy as np


def functional_gate(
    source_effects: np.ndarray,
    source_functional_state: np.ndarray,
    target_functional_state: np.ndarray,
    rho: float = 0.5,
    ridge_ratio: float = 1.0,
) -> tuple[np.ndarray, dict[str, float]]:
    """Fit one scalar on source responses; apply bounded centered target gate."""
    effects = np.asarray(source_effects, dtype=np.float64)
    q_source = np.asarray(source_functional_state, dtype=np.float64)
    q_target = np.asarray(target_functional_state, dtype=np.float64)
    if effects.ndim != 3 or q_source.shape != effects.shape[:2] or q_target.shape != (effects.shape[1],):
        raise ValueError("expected effects[C,P,G], source state[C,P], target state[P]")
    if len(effects) < 2 or not np.all(np.isfinite(effects)) or not np.all(np.isfinite(q_source)) or not np.all(np.isfinite(q_target)):
        raise ValueError("at least two finite source contexts and finite target state are required")
    if not 0 < rho < 1 or ridge_ratio < 0:
        raise ValueError("rho must be in (0,1) and ridge_ratio nonnegative")
    core = effects.mean(axis=0)
    q_mean = q_source.mean(axis=0)
    deviation = q_source - q_mean[None, :]
    feature = deviation[:, :, None] * core[None, :, :]
    residual = effects - core[None, :, :]
    energy = float(np.sum(feature * feature))
    if energy < 1e-12:
        return core, {"coefficient": 0.0, "mean_abs_gate_deviation": 0.0, "source_gate_center_error": 0.0}
    coefficient = float(np.sum(feature * residual) / ((1.0 + ridge_ratio) * energy))
    source_raw = np.tanh(coefficient * deviation)
    target_raw = np.tanh(coefficient * (q_target - q_mean))
    source_center = source_raw.mean(axis=0)
    centered_source = source_raw - source_center[None, :]
    centered_target = target_raw - source_center
    normalizer = np.maximum(1.0, np.maximum(np.max(np.abs(centered_source), axis=0), np.abs(centered_target)))
    source_gate = 1.0 + rho * centered_source / normalizer[None, :]
    target_gate = 1.0 + rho * centered_target / normalizer
    return core * target_gate[:, None], {
        "coefficient": coefficient,
        "mean_abs_gate_deviation": float(np.mean(np.abs(target_gate - 1.0))),
        "max_abs_gate_deviation": float(np.max(np.abs(target_gate - 1.0))),
        "source_gate_center_error": float(np.max(np.abs(source_gate.mean(axis=0) - 1.0))),
        "source_feature_energy": energy,
    }
