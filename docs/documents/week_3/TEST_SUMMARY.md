# T11 — Pytest Unit Test Suite Completion Summary

**Date**: 2026-12-04  
**Task**: Complete the pytest unit test suite for task T11 ("Tests pytest : simulateur, P&L, Delta")

---

## Test Results

```
============================== 31 passed in 1.74s ==============================
```

All tests pass cleanly and quickly (under 2 seconds including training smoke tests).

---

## Files Modified

| File | Description |
|------|-------------|
| `tests/test_data.py` | Added 7 new tests for `simulate_gbm` and `get_train_test_datasets` |
| `tests/test_pricing.py` | Added 15 new tests for pricing, delta, P&L, risk measures, and strategy evaluation |
| `tests/test_hedge_net.py` | Fixed existing test + added 6 new tests for HedgeNet training and loaded model |

---

## New Tests Added by Module

### 1. Simulator (`tests/test_data.py` — 7 new tests)

| Test | Description |
|------|-------------|
| `test_simulate_gbm_log_returns` | Statistical log-return check: `ln(S_T/S0)` matches theoretical mean `(r - 0.5σ²)T` and std `σ√T` (200k paths) |
| `test_simulate_gbm_zero_vol` | Zero volatility (`σ=0`) produces deterministic trajectory `S_k = S0·exp(r·k·dt)` |
| `test_simulate_gbm_multi_step_support` | Supports project-range steps: `n_steps=30` and `n_steps=252` |
| `test_simulate_gbm_seed_none` | `seed=None` produces distinct draws across calls |
| `test_get_train_test_datasets` | (existing) Shapes and distinctness of train/test splits |
| `test_get_train_test_datasets_reproducibility` | Reproducible across two identical calls (seeds 42 and 123) |

---

### 2. Pricing, Delta & P&L (`tests/test_pricing.py` — 15 new tests)

| Test | Description |
|------|-------------|
| `test_bs_call_price_properties` | Monotonicity (S0↑→price↑, K↑→price↓, σ↑→price↑) and no-arbitrage bounds `max(S0-K·e^{-rT},0) ≤ C ≤ S0` |
| `test_bs_delta_strategy_advanced` | Deep ITM→delta≈1, Deep OTM→delta≈0; monotonicity in spot S; exact match vs analytical `norm_cdf(d1)` at k=0; `n_steps=252` support |
| `test_naive_strategy` | `mode="no_hedge"`→zeros `(M,n)`; `mode="random"`→`[0,1)` reproducible with seed; invalid mode→`ValueError` |
| `test_compute_hedging_pnl_multi_step_and_expiration` | Multi-step & multi-path transaction costs with `delta_{-1}=0` at k=0 and `c\|Δδ_k\|S_k` at k≥1; negative rebalancing; OTM vs ITM expiration; zero-hedge yields `pnl == -max(S_n-K,0)` and costs=0 |
| `test_risk_measure_invalid_inputs` | `ValueError` on invalid α (≤0, ≥1) for VaR/CVaR; invalid λ (≤0) for entropic risk |
| `test_entropic_risk_properties` | Translation invariance `ρ(X+shift)=ρ(X)-shift`; monotonicity in λ for non-constant P&L |
| `test_summarize_pnl_detailed` | Verifies all keys: `"Moyenne P&L"`, `"Écart-type P&L"`, `"Coût transaction moyen"`, `"Coût transaction total"`; custom α (0.99 → `Quantile 1%`, `VaR 99%`, `CVaR 99%`); `lambda_risk=None` omits `"Risque entropique"`; `lambda_risk=0.5` includes it matching `entropic_risk(pnl, 0.5)` |
| `test_evaluate_all_strategies` | Without `hedgenet_deltas`→2 strategies; with→3 strategies; verifies P&L shapes `(n_paths,)`; metrics keys for all; sanity check: BS delta has strictly lower P&L std than Naive |

---

### 3. HedgeNet (`tests/test_hedge_net.py` — 6 new/updated tests)

| Test | Description |
|------|-------------|
| `test_hedgenet_strategy_shape` | **FIXED**: Uses positive GBM prices (`sample_gbm_paths` fixture) instead of `torch.randn` (which produced NaNs in `log(S/K)`) |
| `test_hedgenet_strategy_gradient_propagation_and_delta_prev` | Outputs in `[0,1]`, finite (no NaN/Inf) on GBM paths; gradients propagate to `model.parameters()` when backpropping `compute_hedging_pnl` loss; `delta_prev` influences subsequent steps |
| `test_train_hedgenet_smoke` | Fast smoke test: `epochs=2`, `batch_size=64`; verifies return types `(HedgeNet, list[float])`, `len(losses)==2`, finite losses, updated weights |
| `test_train_hedgenet_full_smoke` | Fast smoke test: `paths_per_epoch=64`, `val_paths=32`, `batch_size=32`, `max_epochs=3`, `patience=2`; verifies return types `(HedgeNet, dict)`, keys `"train"`/`"val"`, equal history lengths ≤ `max_epochs`, finite losses |
| `test_loaded_hedgenet_pt_model` | `@pytest.mark.skipif` if `models/hedgenet.pt` missing; loads into `HedgeNet(hidden=64)`; generates finite deltas in `[0,1]` on GBM test paths; achieves strictly lower `"Écart-type P&L"` than `"Sans couverture (Naïve)"` via `evaluate_all_strategies` |

---

## Fixtures Used (`tests/conftest.py`)

| Fixture | Description |
|---------|-------------|
| `default_market_params` | Standard params: S0=100, K=100, T=1.0, r=0.03, σ=0.2, n_steps=30 |
| `sample_gbm_paths` | 1000 GBM paths (n_steps=30, seed=42) — positive prices for all tests |
| `hedge_net_model` | `HedgeNet(hidden=32)` for quick unit tests |

---

## Running the Tests

```bash
# Run all tests
python3 -m pytest -v

# Run specific module
python3 -m pytest -v tests/test_data.py
python3 -m pytest -v tests/test_pricing.py
python3 -m pytest -v tests/test_hedge_net.py

# With coverage (if pytest-cov installed)
python3 -m pytest --cov=src tests/
```

---

## Notes

- **No changes to `src/`** — all work was in `tests/` only
- **Training smoke tests** kept under 2 seconds (tiny synthetic batches)
- **Graceful skip** for `models/hedgenet.pt` if missing (won't fail CI)
- **Positive prices** used everywhere (fixed the NaN bug in `test_hedgenet_strategy_shape`)
- Tests cover all requirements from the T11 specification

---





  # Run all tests with verbose output (best for screenshots)
  python3 -m pytest -v

  # Or run individual modules
  python3 -m pytest -v tests/test_data.py
  python3 -m pytest -v tests/test_pricing.py
  python3 -m pytest -v tests/test_hedge_net.py

  # With color and short traceback (cleaner screenshots)
  python3 -m pytest -v --tb=short

