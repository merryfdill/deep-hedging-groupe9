import math
import torch
import pytest
from src.data import simulate_gbm, get_train_test_datasets


def test_simulate_gbm_shape_and_dtype():
    n_paths = 500
    n_steps = 20
    S = simulate_gbm(n_paths=n_paths, n_steps=n_steps, seed=42)

    assert isinstance(S, torch.Tensor)
    assert S.dtype == torch.float32
    assert S.shape == (n_paths, n_steps + 1)


def test_simulate_gbm_initial_prices():
    S0 = 120.0
    n_paths = 100
    S = simulate_gbm(S0=S0, n_paths=n_paths, seed=42)

    # Initial price across all paths must equal S0
    assert torch.allclose(S[:, 0], torch.tensor(S0, dtype=torch.float32))


def test_simulate_gbm_prices_positive():
    S = simulate_gbm(n_paths=1000, n_steps=50, seed=42)
    assert (S > 0).all()


def test_simulate_gbm_reproducibility():
    S1 = simulate_gbm(n_paths=100, n_steps=10, seed=42)
    S2 = simulate_gbm(n_paths=100, n_steps=10, seed=42)
    S3 = simulate_gbm(n_paths=100, n_steps=10, seed=99)

    assert torch.equal(S1, S2)
    assert not torch.equal(S1, S3)


def test_simulate_gbm_statistical_mean():
    S0 = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0
    n_paths = 100_000

    S = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=50, n_paths=n_paths, seed=42)

    # Theoretical expected price E[S_T] = S0 * exp(r * T)
    expected_S_T = S0 * math.exp(r * T)
    empirical_mean = S[:, -1].mean().item()

    # Relative tolerance of ~1.5% for 100k paths
    assert math.isclose(empirical_mean, expected_S_T, rel_tol=0.015)


def test_simulate_gbm_log_returns():
    n_paths = 200_000
    n_steps = 100
    S0 = 100.0
    r = 0.05
    sigma = 0.2
    T = 1.0

    S = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=n_paths, seed=42)

    # log(S_T / S0)
    log_rets = torch.log(S[:, -1] / S0)

    expected_mean = (r - 0.5 * sigma**2) * T
    expected_std = sigma * math.sqrt(T)

    assert math.isclose(log_rets.mean().item(), expected_mean, abs_tol=0.01)
    assert math.isclose(log_rets.std().item(), expected_std, abs_tol=0.01)


def test_simulate_gbm_zero_vol():
    S0 = 100.0
    r = 0.05
    sigma = 0.0
    T = 1.0
    n_steps = 30
    dt = T / n_steps

    S = simulate_gbm(S0=S0, r=r, sigma=sigma, T=T, n_steps=n_steps, n_paths=10)

    # S_k = S0 * exp(r * k * dt)
    for k in range(n_steps + 1):
        expected_price = S0 * math.exp(r * k * dt)
        assert torch.allclose(S[:, k], torch.tensor(expected_price, dtype=torch.float32))


def test_simulate_gbm_multi_step_support():
    for n_steps in [30, 252]:
        S = simulate_gbm(n_steps=n_steps)
        assert S.shape[1] == n_steps + 1


def test_simulate_gbm_seed_none():
    # Calling with seed=None should produce different draws across calls
    S1 = simulate_gbm(n_paths=1000, seed=None)
    S2 = simulate_gbm(n_paths=1000, seed=None)
    assert not torch.equal(S1, S2)


def test_get_train_test_datasets():
    train_paths = 1000
    test_paths = 200
    n_steps = 15

    train_data, test_data = get_train_test_datasets(
        train_paths=train_paths, test_paths=test_paths, n_steps=n_steps
    )

    assert train_data.shape == (train_paths, n_steps + 1)
    assert test_data.shape == (test_paths, n_steps + 1)
    # Train and test datasets should be generated with different seeds
    assert not torch.equal(train_data[:test_paths], test_data)


def test_get_train_test_datasets_reproducibility():
    # Verify consistency across calls
    t1_1, t2_1 = get_train_test_datasets()
    t1_2, t2_2 = get_train_test_datasets()

    assert torch.equal(t1_1, t1_2)
    assert torch.equal(t2_1, t2_2)
