"""Mapping documented OpticStudio operand values to least-squares residuals."""
from __future__ import annotations

import numpy as np


def weighted_residual(operands: list[dict], engine_merit: float) -> np.ndarray:
    # Boundary operands already return Target when satisfied. Do not clamp
    # them a second time. Zero-weight rows remain available as metadata.
    active = [row for row in operands if row["active"] and row["weight"] != 0]
    if not active:
        raise ValueError("No active nonzero-weight merit operands")
    weights = np.abs(np.array([row["weight"] for row in active], dtype=float))
    values = np.array([row["value"] for row in active], dtype=float)
    targets = np.array([row["target"] for row in active], dtype=float)
    errors = values - targets
    if not np.all(np.isfinite(weights)) or not np.all(np.isfinite(errors)):
        raise ValueError("Non-finite merit operand")
    # Normalize before summing to avoid overflow from large finite weights.
    normalized = weights / np.max(weights)
    normalized /= np.sum(normalized)
    residual = np.sqrt(normalized) * errors
    reconstructed = float(np.linalg.norm(residual))
    if not np.isfinite(engine_merit) or engine_merit < 0:
        raise ValueError("Invalid engine merit")
    if not np.isclose(reconstructed, engine_merit, rtol=1e-8, atol=1e-12):
        raise ValueError(
            f"Operand residual norm {reconstructed:.17g} does not reproduce "
            f"engine merit {engine_merit:.17g}; inspect merit semantics before optimizing"
        )
    return residual
