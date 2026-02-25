"""Quant-oriented CTFC pipeline helpers.

This module bridges market data (price panels) with CTFC embeddings so
quant users can run reproducible workflows in a few lines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from ctfc.discrete.ctfc_approx import compute_ctfc_approx, ctfc_feature_matrix

FillMethod = Literal["ffill", "bfill", "drop"]


@dataclass(frozen=True)
class QuantCTFCResult:
    """Container for quant-oriented CTFC outputs."""

    returns: pd.DataFrame
    embedding: dict[str, np.ndarray]
    features: pd.DataFrame
    regime_score: pd.Series


def prices_to_log_returns(
    prices: pd.DataFrame,
    *,
    fill_method: FillMethod = "ffill",
) -> pd.DataFrame:
    """Convert price panel to cleaned log returns."""

    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if prices.shape[0] < 3:
        raise ValueError("prices must contain at least 3 timestamps")

    clean = prices.sort_index().copy()

    if fill_method == "ffill":
        clean = clean.ffill()
    elif fill_method == "bfill":
        clean = clean.bfill()
    elif fill_method == "drop":
        clean = clean.dropna(axis=0, how="any")
    else:
        raise ValueError("fill_method must be one of: 'ffill', 'bfill', 'drop'")

    if clean.isna().any().any():
        raise ValueError("prices still contain NaNs after preprocessing")

    if (clean <= 0).any().any():
        raise ValueError("prices must be strictly positive for log returns")

    returns = np.log(clean).diff().dropna(axis=0, how="any")

    if returns.shape[0] < 2:
        raise ValueError("not enough return observations after preprocessing")

    return returns


def compute_quant_ctfc(
    prices: pd.DataFrame,
    *,
    window: int = 20,
    kappa: float = 0.9,
    r: int = 1,
    k_eig: int = 1,
    scale: str = "linear",
    fill_method: FillMethod = "ffill",
    seed: int | None = None,
) -> QuantCTFCResult:
    """Run end-to-end CTFC embedding workflow from price data."""

    returns = prices_to_log_returns(prices, fill_method=fill_method)
    X = returns.to_numpy(dtype=float)

    embedding = compute_ctfc_approx(
        X,
        window=window,
        kappa=kappa,
        r=r,
        k_eig=k_eig,
        scale=scale,
        seed=seed,
        validate=True,
    )

    features = ctfc_feature_matrix(
        X,
        window=window,
        kappa=kappa,
        r=r,
        k_eig=k_eig,
        scale=scale,
        seed=seed,
    )

    feature_names = [
        "flux_norm",
        "memory",
        "chrono_derivative",
        "chrono_trace",
        "chrono_contraction",
        "curvature",
    ] + [f"spectral_{i+1}" for i in range(k_eig)]

    feature_df = pd.DataFrame(features, index=returns.index, columns=feature_names)

    regime_score = compute_regime_score(feature_df)

    return QuantCTFCResult(
        returns=returns,
        embedding=embedding,
        features=feature_df,
        regime_score=regime_score,
    )


def compute_regime_score(features: pd.DataFrame) -> pd.Series:
    """Compute a simple turbulence/regime score from CTFC features."""

    required = ["memory", "curvature", "flux_norm"]
    missing = [c for c in required if c not in features.columns]
    if missing:
        raise ValueError(f"features missing required columns: {missing}")

    z = (features[required] - features[required].mean()) / (
        features[required].std(ddof=0).replace(0.0, 1.0)
    )
    score = 0.45 * z["curvature"] + 0.35 * z["memory"] + 0.20 * z["flux_norm"]
    score.name = "regime_score"
    return score
