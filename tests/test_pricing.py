import math
import torch
import pytest
from src.pricing import (
    norm_cdf,
    bs_call_price,
    bs_delta_strategy,
    naive_strategy,
    compute_hedging_pnl,
    value_at_risk,
    conditional_value_at_risk,
    entropic_risk,
    summarize_pnl,
    evaluate_all_strategies,
)


def test_bs_call_price():
    price = bs_call_price(100.0, 100.0, 1.0, 0.03, 0.2)
    assert price > 0
    assert 9.4 < price < 9.5


def test_bs_call_price_properties():
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.2
    price = bs_call_price(S0, K, T, r, sigma)
    # Bounds: max(S0 - K*exp(-r*T), 0) <= Call <= S0
    assert max(S0 - K * math.exp(-r * T), 0) <= price <= S0
    # Monotonicity checks
    assert bs_call_price(110.0, K, T, r, sigma) > price  # S0 up -> price up
    assert bs_call_price(S0, 110.0, T, r, sigma) < price  # K up -> price down
    assert bs_call_price(S0, K, T, r, 0.3) > price       # sigma up -> price up


def test_bs_delta_strategy_range():
    S = torch.tensor([[100.0, 105.0, 110.0]], dtype=torch.float32)
    K = 100.0
    T = 1.0
    r = 0.03
    sigma = 0.2

    deltas = bs_delta_strategy(S, K, T, r, sigma)
    assert deltas.shape == (1, 2)  # n_steps=2
    assert (deltas >= 0).all()
    assert (deltas <= 1).all()


def test_bs_delta_strategy_advanced():
    S0, K, T, r, sigma = 100.0, 100.0, 1.0, 0.03, 0.2
    # Deep ITM -> delta ~ 1.0
    S_itm = torch.tensor([[200.0, 200.0]], dtype=torch.float32)
    assert torch.all(bs_delta_strategy(S_itm, K, T, r, sigma) > 0.95)

    # Deep OTM -> delta ~ 0.0
    S_otm = torch.tensor([[50.0, 50.0]], dtype=torch.float32)
    assert torch.all(bs_delta_strategy(S_otm, K, T, r, sigma) < 0.05)

    # Monotonicity w.r.t Spot S
    S1 = torch.tensor([[90.0, 95.0]], dtype=torch.float32)
    S2 = torch.tensor([[105.0, 110.0]], dtype=torch.float32)
    d1 = bs_delta_strategy(S1, K, T, r, sigma)
    d2 = bs_delta_strategy(S2, K, T, r, sigma)
    assert torch.all(d2 > d1)

    # Analytical match at k=0 (tau = T)
    d1_calc = (math.log(S0 / K) + (r + 0.5 * sigma**2) * T) / (sigma * math.sqrt(T))
    expected_delta_0 = 0.5 * (1.0 + math.erf(d1_calc / math.sqrt(2.0)))
    S_single = torch.tensor([[S0, S0]], dtype=torch.float32)
    delta_res = bs_delta_strategy(S_single, K, T, r, sigma)
    assert pytest.approx(delta_res[0, 0].item(), abs=1e-5) == expected_delta_0

    # n_steps = 252 support
    S_252 = torch.full((5, 253), S0, dtype=torch.float32)
    deltas_252 = bs_delta_strategy(S_252, K, T, r, sigma)
    assert deltas_252.shape == (5, 252)


def test_naive_strategy():
    S = torch.ones(10, 31) * 100.0
    # mode="no_hedge" returns zeros (M, n)
    d_no_hedge = naive_strategy(S, mode="no_hedge")
    assert d_no_hedge.shape == (10, 30)
    assert (d_no_hedge == 0).all()

    # mode="random" returns values in [0, 1), shape (M, n), reproducible with seed
    d_rand1 = naive_strategy(S, mode="random", seed=42)
    d_rand2 = naive_strategy(S, mode="random", seed=42)
    assert d_rand1.shape == (10, 30)
    assert (d_rand1 >= 0).all() and (d_rand1 <= 1).all()
    assert torch.equal(d_rand1, d_rand2)

    # Invalid mode raises ValueError
    with pytest.raises(ValueError):
        naive_strategy(S, mode="invalid_mode")


def test_pnl_calculation():
    S = torch.tensor([[100.0, 101.0, 102.0]], dtype=torch.float32)
    deltas = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    K = 100.0
    c = 0.0

    pnl, costs = compute_hedging_pnl(S, deltas, K, c=c)
    assert torch.isclose(pnl[0], torch.tensor(-1.0))
    assert torch.isclose(costs[0], torch.tensor(0.0))


def test_transaction_costs():
    S = torch.tensor([[100.0, 110.0]], dtype=torch.float32)
    deltas = torch.tensor([[0.5]], dtype=torch.float32)

    pnl, costs = compute_hedging_pnl(S, deltas, K=100.0, c=0.01)

    assert torch.isclose(pnl[0], torch.tensor(-5.5))
    assert torch.isclose(costs[0], torch.tensor(0.5))


def test_compute_hedging_pnl_multi_step_and_expiration():
    # Path 1: ITM (S_n=110 > K=100) -> Payoff 10. Rebalancing: delta0=0.8, delta1=0.4 (negative rebalancing)
    # Path 2: OTM (S_n=90 < K=100) -> Payoff 0. Zero hedge deltas=0.
    S = torch.tensor([[100.0, 105.0, 110.0], [100.0, 95.0, 90.0]], dtype=torch.float32)
    deltas = torch.tensor([[0.8, 0.4], [0.0, 0.0]], dtype=torch.float32)
    K = 100.0
    c = 0.01

    pnl, costs = compute_hedging_pnl(S, deltas, K, c=c, include_premium=True, premium=5.0)

    # Path 1 calculations:
    # Trading gains: 0.8*(105-100) + 0.4*(110-105) = 4.0 + 2.0 = 6.0
    # Costs: k=0: c*|0.8 - 0|*100 = 0.8; k=1: c*|0.4 - 0.8|*105 = 0.01*0.4*105 = 0.42. Total costs = 1.22
    # Payoff: max(110-100, 0) = 10.0
    # PnL = -10.0 + 6.0 - 1.22 + 5.0 (premium) = -0.22
    assert pytest.approx(pnl[0].item(), abs=1e-5) == -0.22
    assert pytest.approx(costs[0].item(), abs=1e-5) == 1.22

    # Path 2 (Zero hedge):
    # Trading gains = 0, costs = 0, payoff = 0, PnL = premium = 5.0
    assert pytest.approx(pnl[1].item(), abs=1e-5) == 5.0
    assert pytest.approx(costs[1].item(), abs=1e-5) == 0.0


def test_risk_functions():
    pnl = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])

    assert value_at_risk(pnl) == pytest.approx(9.0)
    assert conditional_value_at_risk(pnl) == pytest.approx(10.0)
    assert entropic_risk(torch.zeros(5), 1.0) == pytest.approx(0.0)

    # CVaR >= VaR property
    assert conditional_value_at_risk(pnl, 0.95) >= value_at_risk(pnl, 0.95)


def test_risk_measure_invalid_inputs():
    pnl = torch.randn(100)
    # Invalid alpha for VaR / CVaR
    with pytest.raises(ValueError):
        value_at_risk(pnl, alpha=0.0)
    with pytest.raises(ValueError):
        value_at_risk(pnl, alpha=1.0)
    with pytest.raises(ValueError):
        conditional_value_at_risk(pnl, alpha=-0.1)

    # Invalid lambda for entropic_risk
    with pytest.raises(ValueError):
        entropic_risk(pnl, lambda_risk=0.0)
    with pytest.raises(ValueError):
        entropic_risk(pnl, lambda_risk=-1.0)


def test_entropic_risk_properties():
    pnl = torch.randn(100)
    shift = 3.5
    lam = 0.5
    # Translation invariance: entropic_risk(pnl + shift, lam) == entropic_risk(pnl, lam) - shift
    r1 = entropic_risk(pnl, lam)
    r2 = entropic_risk(pnl + shift, lam)
    assert pytest.approx(r2, abs=1e-4) == r1 - shift

    # Monotonicity in lambda_risk for non-constant P&L (larger lambda -> higher risk metric)
    assert entropic_risk(pnl, lambda_risk=1.0) > entropic_risk(pnl, lambda_risk=0.1)


def test_summarize_pnl_var_and_cvar():
    pnl = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])
    costs = torch.tensor([1.0, 1.0, 1.0, 1.0, 1.0])

    metrics = summarize_pnl(pnl, costs)

    assert torch.isclose(
        torch.tensor(metrics["Quantile 5%"]),
        torch.tensor(-9.0),
    )
    assert torch.isclose(torch.tensor(metrics["VaR 95%"]), torch.tensor(9.0))
    assert torch.isclose(torch.tensor(metrics["CVaR 95%"]), torch.tensor(10.0))


def test_summarize_pnl_detailed():
    pnl = torch.tensor([-10.0, -5.0, 0.0, 5.0, 10.0])
    costs = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])

    # Test custom alpha (0.99) and lambda_risk=0.5
    metrics = summarize_pnl(pnl, costs, alpha=0.99, lambda_risk=0.5)

    assert "Moyenne P&L" in metrics
    assert "Écart-type P&L" in metrics
    assert "Coût transaction moyen" in metrics
    assert "Coût transaction total" in metrics

    assert metrics["Moyenne P&L"] == pytest.approx(0.0)
    assert metrics["Coût transaction moyen"] == pytest.approx(3.0)
    assert metrics["Coût transaction total"] == pytest.approx(15.0)

    assert "Quantile 1%" in metrics
    assert "VaR 99%" in metrics
    assert "CVaR 99%" in metrics
    assert "Risque entropique" in metrics
    assert metrics["Risque entropique"] == pytest.approx(entropic_risk(pnl, 0.5))

    # Test lambda_risk=None omits "Risque entropique"
    metrics_no_risk = summarize_pnl(pnl, costs, lambda_risk=None)
    assert "Risque entropique" not in metrics_no_risk


def test_evaluate_all_strategies(sample_gbm_paths, default_market_params):
    S = sample_gbm_paths
    K = default_market_params["K"]
    T = default_market_params["T"]
    r = default_market_params["r"]
    sigma = default_market_params["sigma"]

    # 1. Without hedgenet_deltas -> 2 strategies
    pnl_dict, metrics_dict = evaluate_all_strategies(
        S, K, T, r, sigma, lambda_risk=None
    )
    assert set(pnl_dict.keys()) == {"Sans couverture (Naïve)", "Delta Black-Scholes"}
    assert set(metrics_dict.keys()) == {"Sans couverture (Naïve)", "Delta Black-Scholes"}
    for strat in pnl_dict:
        assert pnl_dict[strat].shape == (S.shape[0],)
        assert "Risque entropique" not in metrics_dict[strat]

    # Sanity check: Delta Black-Scholes has strictly lower std dev of PnL than Naive
    assert metrics_dict["Delta Black-Scholes"]["Écart-type P&L"] < metrics_dict["Sans couverture (Naïve)"]["Écart-type P&L"]

    # 2. With hedgenet_deltas -> 3 strategies & lambda_risk=0.5
    fake_hedgenet_deltas = torch.full((S.shape[0], S.shape[1] - 1), 0.5, dtype=S.dtype)
    pnl_dict_3, metrics_dict_3 = evaluate_all_strategies(
        S, K, T, r, sigma, hedgenet_deltas=fake_hedgenet_deltas, lambda_risk=0.5
    )
    assert "Deep Hedging (HedgeNet)" in pnl_dict_3
    assert "Deep Hedging (HedgeNet)" in metrics_dict_3
    assert "Risque entropique" in metrics_dict_3["Deep Hedging (HedgeNet)"]
