import numpy as np
import pandas as pd
import pytest

from ctfc.core.embedding import ctfc_embedding
from ctfc.quant.pipeline import compute_quant_ctfc, compute_regime_score, prices_to_log_returns


def _make_prices(rows: int = 40, cols: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(123)
    returns = rng.normal(0.0005, 0.01, size=(rows, cols))
    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    idx = pd.date_range("2024-01-01", periods=rows, freq="D")
    columns = [f"asset_{i}" for i in range(cols)]
    return pd.DataFrame(prices, index=idx, columns=columns)


def test_prices_to_log_returns_valid_output():
    prices = _make_prices()
    rets = prices_to_log_returns(prices)
    assert isinstance(rets, pd.DataFrame)
    assert rets.shape[0] == prices.shape[0] - 1
    assert np.isfinite(rets.to_numpy()).all()


def test_prices_to_log_returns_rejects_non_positive_prices():
    prices = _make_prices()
    prices.iloc[0, 0] = 0.0

    with pytest.raises(ValueError, match="strictly positive"):
        prices_to_log_returns(prices)


def test_compute_quant_ctfc_shapes_and_columns():
    prices = _make_prices(rows=60, cols=3)
    result = compute_quant_ctfc(prices, window=10, kappa=0.9, k_eig=2, seed=7)

    assert result.returns.shape[0] == 59
    assert result.features.shape == (59, 8)
    assert list(result.features.columns) == [
        "flux_norm",
        "memory",
        "chrono_derivative",
        "chrono_trace",
        "chrono_contraction",
        "curvature",
        "spectral_1",
        "spectral_2",
    ]
    assert result.regime_score.shape[0] == 59
    assert result.regime_score.name == "regime_score"


def test_compute_regime_score_requires_columns():
    bad = pd.DataFrame({"memory": [0.1, 0.2]})
    with pytest.raises(ValueError, match="missing required columns"):
        compute_regime_score(bad)


def test_ctfc_embedding_respects_scale_argument():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(80, 5))

    linear = ctfc_embedding(X, window=10, scale="linear", k_eig=2)
    quadratic = ctfc_embedding(X, window=10, scale="quadratic", k_eig=2)

    assert not np.allclose(linear["spectral"], quadratic["spectral"])
