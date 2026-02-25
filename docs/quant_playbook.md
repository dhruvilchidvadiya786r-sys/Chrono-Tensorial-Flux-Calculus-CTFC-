# CTFC Quant Playbook

This guide shows how to use CTFC as a **feature engine** for quantitative workflows.

## 1) Input contract

`compute_quant_ctfc` expects a `pandas.DataFrame` of strictly positive prices:

- rows: timestamps
- columns: assets
- values: prices

Missing data can be handled with `fill_method` (`ffill`, `bfill`, `drop`).

## 2) Pipeline stages

1. Prices → log returns
2. Returns → CTFC embedding via `compute_ctfc_approx`
3. Embedding → feature matrix (`flux_norm`, `memory`, `curvature`, etc.)
4. Features → `regime_score` for state labeling / risk gating

## 3) Minimal example

```python
import pandas as pd
from ctfc.quant import compute_quant_ctfc

prices = ...  # price panel
result = compute_quant_ctfc(prices, window=20, kappa=0.92, k_eig=2)

X_features = result.features
y_regime = (result.regime_score > 1.0).astype(int)
```

## 4) Suggested uses in a quant stack

- **Regime detection:** threshold or cluster `regime_score`
- **Risk controls:** reduce leverage when curvature/memory spikes
- **Feature augmentation:** append CTFC features to alpha models
- **Monitoring:** chart rolling CTFC invariants for structural breaks

## 5) Parameter hints

- `window`: 10–60 depending on strategy horizon
- `kappa`: 0.85–0.98 for medium/long memory
- `k_eig`: 1–3 to keep features interpretable
- `scale`: `linear` by default; `quadratic` for stronger flux emphasis

## 6) Validation notes

CTFC validation will fail fast when:

- time series are too short,
- values are NaN/inf,
- parameters violate theoretical constraints.

This is intentional for production safety.
