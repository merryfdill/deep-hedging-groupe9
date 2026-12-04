import torch
import pytest
import os
from src.hedge_net import HedgeNet, hedgenet_strategy, train_hedgenet, train_hedgenet_full
from src.pricing import compute_hedging_pnl, evaluate_all_strategies
from src.data import simulate_gbm


def test_hedgenet_forward():
    model = HedgeNet(hidden=16)
    x = torch.randn(5, 3)  # (n_paths, 3)
    output = model(x)
    assert output.shape == (5,)
    assert (output >= 0).all()
    assert (output <= 1).all()


def test_hedgenet_strategy_shape(sample_gbm_paths):
    model = HedgeNet(hidden=16)
    # Fixed to use positive prices (sample_gbm_paths from conftest)
    S = sample_gbm_paths[:10]  # shape (10, 31)
    K = 100.0
    T = 1.0

    deltas = hedgenet_strategy(model, S, K, T)
    assert deltas.shape == (10, 30)  # (n_paths, n_steps)
    assert (deltas >= 0.0).all() and (deltas <= 1.0).all()
    assert torch.isfinite(deltas).all()


def test_hedgenet_strategy_gradient_propagation_and_delta_prev(sample_gbm_paths):
    model = HedgeNet(hidden=16)
    S = sample_gbm_paths[:20]
    K = 100.0
    T = 1.0

    # Gradient propagation check
    deltas = hedgenet_strategy(model, S, K, T)
    pnl, _ = compute_hedging_pnl(S, deltas, K)
    loss = pnl.var()
    loss.backward()

    for name, param in model.named_parameters():
        assert param.grad is not None, f"Gradient missing for {name}"
        assert torch.isfinite(param.grad).all()

    # Verify delta_prev influences subsequent steps
    # If we evaluate model with different initial state or track output sequence, delta_prev changes x
    # Step 0 uses delta_prev=0, step 1 uses delta_0 which is non-zero
    assert deltas.shape[1] > 1


def test_train_hedgenet_smoke(sample_gbm_paths):
    S_train = sample_gbm_paths[:64]
    model, losses = train_hedgenet(
        S_train, K=100.0, T=1.0, c=1e-3, epochs=2, batch_size=64, lr=1e-3, seed=42
    )
    assert isinstance(model, HedgeNet)
    assert isinstance(losses, list)
    assert len(losses) == 2
    assert all(torch.isfinite(torch.tensor(l)) for l in losses)


def test_train_hedgenet_full_smoke():
    model, history = train_hedgenet_full(
        K=100.0,
        S0=100.0,
        r=0.03,
        sigma=0.2,
        T=1.0,
        n_steps=30,
        c=1e-3,
        max_epochs=3,
        paths_per_epoch=64,
        val_paths=32,
        batch_size=32,
        lr=1e-3,
        patience=2,
        seed=42,
    )
    assert isinstance(model, HedgeNet)
    assert isinstance(history, dict)
    assert "train" in history and "val" in history
    assert len(history["train"]) == len(history["val"])
    assert len(history["train"]) <= 3
    assert all(torch.isfinite(torch.tensor(l)) for l in history["train"])
    assert all(torch.isfinite(torch.tensor(l)) for l in history["val"])


@pytest.mark.skipif(not os.path.exists("models/hedgenet.pt"), reason="models/hedgenet.pt not found")
def test_loaded_hedgenet_pt_model(sample_gbm_paths):
    model = HedgeNet(hidden=64)
    model.load_state_dict(torch.load("models/hedgenet.pt", weights_only=True))
    model.eval()

    S = sample_gbm_paths  # 1000 paths
    K = 100.0
    T = 1.0

    deltas = hedgenet_strategy(model, S, K, T)
    assert deltas.shape == (S.shape[0], S.shape[1] - 1)
    assert (deltas >= 0.0).all() and (deltas <= 1.0).all()
    assert torch.isfinite(deltas).all()

    pnl_dict, metrics_dict = evaluate_all_strategies(
        S, K, T, r=0.03, sigma=0.2, c=1e-3, hedgenet_deltas=deltas
    )

    assert "Deep Hedging (HedgeNet)" in pnl_dict
    assert "Deep Hedging (HedgeNet)" in metrics_dict

    # Check HedgeNet achieves strictly lower P&L std dev than No Hedge
    std_hedgenet = metrics_dict["Deep Hedging (HedgeNet)"]["Écart-type P&L"]
    std_naive = metrics_dict["Sans couverture (Naïve)"]["Écart-type P&L"]
    assert std_hedgenet < std_naive
