"""
Tests d'intégration (S5, T19) - Meryem El Fdill, Testeuse / Intégration.

Ils rejouent, sans Odoo, la même chaîne que le bouton « Lancer la simulation »
(addons/cours_derives, méthode action_lancer_simulation) :
    simulate_gbm(seed=123) -> chargement de models/hedgenet.pt -> hedgenet_strategy
    -> evaluate_all_strategies

Ils vérifient que les morceaux du projet fonctionnent ensemble et que les résultats
sont ceux obtenus en S3 (jeu de test : 20 000 trajectoires, seed = 123, c = 0,001).
"""

from pathlib import Path

import pytest
import torch

from src.data import simulate_gbm
from src.hedge_net import HedgeNet, hedgenet_strategy
from src.pricing import evaluate_all_strategies

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "hedgenet.pt"

# Paramètres par défaut du formulaire Odoo
PARAMS = dict(S0=100.0, K=100.0, T=1.0, r=0.03, sigma=0.2, n_steps=30, c=0.001, n_paths=20_000)

HEDGENET = "Deep Hedging (HedgeNet)"
DELTA_BS = "Delta Black-Scholes"
NAIVE = "Sans couverture (Naïve)"


def charger_modele():
    """Charge le modèle comme le fait Odoo (_load_hedgenet_model)."""
    model = HedgeNet()
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    return model


@pytest.fixture(scope="module")
def resultats():
    """Rejoue une fois la chaîne complète du bouton Odoo avec les paramètres par défaut."""
    p = PARAMS
    S_test = simulate_gbm(
        S0=p["S0"], r=p["r"], sigma=p["sigma"], T=p["T"],
        n_steps=p["n_steps"], n_paths=p["n_paths"], seed=123,
    )
    model = charger_modele()
    with torch.no_grad():
        deltas = hedgenet_strategy(model, S_test, p["K"], p["T"])

    pnl_dict, metrics_dict = evaluate_all_strategies(
        S_test, K=p["K"], T=p["T"], r=p["r"], sigma=p["sigma"], c=p["c"],
        hedgenet_deltas=deltas,
    )
    return pnl_dict, metrics_dict, deltas


def test_modele_pt_present():
    """Le fichier du modèle entraîné existe bien dans le dépôt."""
    assert MODEL_PATH.exists(), f"Modèle introuvable : {MODEL_PATH}"


def test_chaine_complete_renvoie_les_3_strategies(resultats):
    """Le bouton doit produire les résultats des 3 stratégies."""
    pnl_dict, metrics_dict, _ = resultats
    for nom in (HEDGENET, DELTA_BS, NAIVE):
        assert nom in pnl_dict
        assert nom in metrics_dict


def test_deltas_hedgenet_valides(resultats):
    """Les deltas du réseau ont la bonne forme et restent entre 0 et 1."""
    _, _, deltas = resultats
    assert deltas.shape == (PARAMS["n_paths"], PARAMS["n_steps"])
    assert torch.all(deltas >= 0) and torch.all(deltas <= 1)
    assert not torch.isnan(deltas).any()


def test_resultats_identiques_a_s3(resultats):
    """
    Même modèle + mêmes trajectoires (seed = 123) => mêmes résultats qu'en S3.
    Écart-type du P&L : HedgeNet = 1,297 ; Delta BS = 1,420.
    """
    _, metrics_dict, _ = resultats
    assert metrics_dict[HEDGENET]["Écart-type P&L"] == pytest.approx(1.297, abs=0.01)
    assert metrics_dict[DELTA_BS]["Écart-type P&L"] == pytest.approx(1.420, abs=0.01)


def test_hedgenet_meilleur_que_black_scholes(resultats):
    """Le réseau doit réduire le risque par rapport au Delta BS et à l'absence de couverture."""
    _, metrics_dict, _ = resultats
    std_net = metrics_dict[HEDGENET]["Écart-type P&L"]
    assert std_net < metrics_dict[DELTA_BS]["Écart-type P&L"]
    assert std_net < metrics_dict[NAIVE]["Écart-type P&L"]


def test_chaine_avec_autres_parametres():
    """La chaîne fonctionne aussi avec d'autres paramètres saisis dans le formulaire."""
    S_test = simulate_gbm(S0=90.0, r=0.02, sigma=0.3, T=0.5, n_steps=20, n_paths=2_000, seed=123)
    model = charger_modele()
    with torch.no_grad():
        deltas = hedgenet_strategy(model, S_test, 95.0, 0.5)

    pnl_dict, metrics_dict = evaluate_all_strategies(
        S_test, K=95.0, T=0.5, r=0.02, sigma=0.3, c=0.005, hedgenet_deltas=deltas,
    )
    for nom in (HEDGENET, DELTA_BS, NAIVE):
        assert not torch.isnan(pnl_dict[nom]).any()
        assert metrics_dict[nom]["Écart-type P&L"] > 0
