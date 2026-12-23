"""
Tests complémentaires (S5) - Meryem El Fdill, Testeuse / Intégration.

Ils couvrent les lignes que les tests existants n'exécutaient pas
(mesure faite avec pytest-cov) :
- src/hedge_net.py : l'arrêt anticipé (early stopping) de train_hedgenet_full()
- src/pricing.py   : l'erreur levée par conditional_value_at_risk() quand la queue est vide
"""

import pytest
import torch

import src.pricing as pricing
from src.hedge_net import HedgeNet, train_hedgenet_full

# Réglages très petits pour que les tests restent rapides
PETIT = dict(
    K=100.0,
    n_steps=5,
    paths_per_epoch=200,
    val_paths=200,
    batch_size=100,
    seed=0,
)


# ---------------------------------------------------------------------------
# 1) Arrêt anticipé (early stopping)
# ---------------------------------------------------------------------------

def test_early_stopping_se_declenche(capsys):
    """
    Avec un taux d'apprentissage nul, les poids ne bougent pas :
    la perte de validation reste identique d'une epoch à l'autre.
    Avec patience = 2, l'entraînement doit donc s'arrêter à l'epoch 3
    (epoch 1 = meilleur score, epochs 2 et 3 = pas de progrès).
    """
    model, history = train_hedgenet_full(max_epochs=10, patience=2, lr=0.0, **PETIT)

    assert len(history["val"]) == 3
    assert len(history["train"]) == 3
    assert "Arrêt anticipé à l'epoch 3" in capsys.readouterr().out


def test_early_stopping_garde_les_meilleurs_poids():
    """
    Après l'arrêt anticipé, le modèle renvoyé doit avoir les meilleurs poids.
    Avec lr = 0, ce sont les poids initiaux : on les recrée avec la même graine.
    """
    model, _ = train_hedgenet_full(max_epochs=10, patience=1, lr=0.0, **PETIT)

    torch.manual_seed(PETIT["seed"])
    reference = HedgeNet()

    for name, poids in reference.state_dict().items():
        assert torch.equal(model.state_dict()[name], poids), name


def test_pas_d_arret_si_patience_grande():
    """Si la patience dépasse le nombre d'epochs, toutes les epochs sont faites."""
    _, history = train_hedgenet_full(max_epochs=3, patience=100, **PETIT)

    assert len(history["val"]) == 3


# ---------------------------------------------------------------------------
# 2) CVaR : erreur quand aucun scénario n'est dans la queue
# ---------------------------------------------------------------------------

def test_cvar_erreur_si_queue_vide(monkeypatch):
    """
    On force la VaR à +infini : aucune perte ne peut la dépasser,
    la queue est vide et conditional_value_at_risk() doit lever une ValueError.
    """
    monkeypatch.setattr(pricing, "value_at_risk", lambda pnl, alpha=0.95: float("inf"))
    pnl = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])

    with pytest.raises(ValueError, match="aucun scénario dans la queue"):
        pricing.conditional_value_at_risk(pnl, alpha=0.95)
