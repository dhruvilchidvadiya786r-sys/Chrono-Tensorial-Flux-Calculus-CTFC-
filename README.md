# Chrono-Tensorial Flux Calculus (CTFC)

CTFC is a geometry-first framework for multivariate time series where dynamics are shaped by **flux**, **memory**, and **covariance curvature**.

## Why this repository is quant-ready

This repo now includes:
- a stable discrete engine (`compute_ctfc_approx`) for production-style runs,
- an end-to-end quant pipeline from price panels to CTFC features,
- deterministic controls for reproducible research,
- pytest coverage for the quant workflow and key API behavior.

## Installation

```bash
pip install -e .
```

Developer setup:

```bash
pip install -e .[dev]
```

## Quick start (array input)

```python
import numpy as np
from ctfc.discrete.ctfc_approx import compute_ctfc_approx

X = np.random.randn(300, 8)
embedding = compute_ctfc_approx(X, window=20, kappa=0.9, k_eig=2, seed=7)
print(embedding.keys())
```

## Quick start (quant pipeline)

```python
import pandas as pd
from ctfc.quant import compute_quant_ctfc

prices = pd.DataFrame(
    {
        "asset_a": [100, 101, 102, 103, 104, 103],
        "asset_b": [50, 50.2, 50.1, 50.4, 50.8, 50.7],
    },
    index=pd.date_range("2024-01-01", periods=6, freq="D"),
)

result = compute_quant_ctfc(prices, window=3, k_eig=1, seed=42)

# feature matrix ready for alpha / regime models
print(result.features.head())

# turbulence-style scalar regime score
print(result.regime_score.tail())
```

## Package layout

- `ctfc/core/`: mathematical operators
- `ctfc/discrete/`: stable finite-sample realization (`CTFC≈`)
- `ctfc/quant/`: finance-oriented pipeline helpers
- `ctfc/utils/`: validation and reproducibility utilities
- `docs/`: conceptual and implementation documentation
- `tests/`: automated test suite

## Reproducibility and controls

- all key APIs expose explicit hyperparameters,
- random behavior is controlled by `seed`,
- inputs are validated before the embedding is computed.

## License

MIT
