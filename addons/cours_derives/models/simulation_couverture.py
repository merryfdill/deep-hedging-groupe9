# -*- coding: utf-8 -*-
import base64
import io
import os
import sys

import matplotlib
matplotlib.use("Agg")  # Rendu sans serveur graphique dans Docker
import matplotlib.pyplot as plt
import torch

from odoo import fields, models, _
from odoo.exceptions import UserError

# Rendre le package src/ importable dans le conteneur Odoo
for root_candidate in ["/mnt/project", "/mnt"]:
    src_dir = os.path.join(root_candidate, "src")
    if os.path.isdir(src_dir) and root_candidate not in sys.path:
        sys.path.insert(0, root_candidate)

from src.data import simulate_gbm
from src.hedge_net import HedgeNet, hedgenet_strategy
from src.pricing import bs_call_price, evaluate_all_strategies


class SimulationCouverture(models.Model):
    _name = "cours.simulation.couverture"
    _description = "Simulation de couverture (Deep Hedging)"

    name = fields.Char(
        string="Nom de la simulation",
        required=True,
    )

    method = fields.Selection(
        [("delta", "Classique Delta"), ("ia", "IA (HedgeNet)")],
        string="Méthode de couverture",
        required=True,
        default="ia",
    )

    # Paramètres de marché (noms conservés pour compatibilité avec T12/T13)
    S0 = fields.Float(string="Prix initial (S0)", default=100.0)
    K = fields.Float(string="Strike (K)", default=100.0)
    T = fields.Float(string="Maturité (ans)", default=1.0)
    r = fields.Float(string="Taux sans risque (r)", default=0.03)
    sigma = fields.Float(string="Volatilité (sigma)", default=0.2)
    n_steps = fields.Integer(string="Nombre de pas (n)", default=30)

    transaction_cost = fields.Float(
        string="Coût de transaction (c)",
        digits=(16, 5),
        default=0.001,
    )

    n_trajectories = fields.Integer(
        string="Nombre de trajectoires",
        default=20000,
    )

    # Résultats de la méthode sélectionnée (T17)
    prime_bs = fields.Float(
        string="Prime Black-Scholes",
        digits=(16, 4),
        readonly=True,
    )
    pnl_mean = fields.Float(
        string="Moyenne du P&L",
        digits=(16, 4),
        readonly=True,
    )
    pnl_std = fields.Float(
        string="Écart-type du P&L",
        digits=(16, 4),
        readonly=True,
    )
    var_95 = fields.Float(
        string="VaR 95 % du P&L",
        digits=(16, 4),
        readonly=True,
    )
    cvar_95 = fields.Float(
        string="CVaR 95 % du P&L",
        digits=(16, 4),
        readonly=True,
    )
    mean_cost = fields.Float(
        string="Coût moyen par option",
        digits=(16, 4),
        readonly=True,
    )
    total_cost = fields.Float(
        string="Coût total de transaction",
        digits=(16, 2),
        readonly=True,
    )

    # Graphique comparatif des 3 stratégies dans Odoo (T18)
    chart_comparatif = fields.Binary(
        string="Comparaison des 3 stratégies",
        readonly=True,
    )

    def _load_hedgenet_model(self):
        """Charge le réseau entraîné HedgeNet depuis models/hedgenet.pt."""
        candidates = [
            "/mnt/models/hedgenet.pt",
            "/mnt/project/models/hedgenet.pt",
            os.path.abspath(
                os.path.join(os.path.dirname(__file__), "../../../models/hedgenet.pt")
            ),
        ]
        pt_path = next((p for p in candidates if os.path.exists(p)), None)
        if not pt_path:
            raise UserError(
                _(
                    "Fichier modèle 'models/hedgenet.pt' introuvable dans le conteneur. "
                    "Vérifiez les volumes montés dans docker-compose.yml."
                )
            )

        checkpoint = torch.load(pt_path, map_location="cpu")
        if isinstance(checkpoint, torch.nn.Module):
            model = checkpoint
        elif isinstance(checkpoint, dict):
            state_dict = checkpoint.get(
                "model_state_dict", checkpoint.get("state_dict", checkpoint)
            )
            model = HedgeNet()
            model.load_state_dict(state_dict)
        else:
            raise UserError(_("Format de checkpoint PyTorch non reconnu dans hedgenet.pt."))

        model.eval()
        return model

    def _generate_comparison_chart(self, pnl_dict, metrics_dict):
        """Génère l'histogramme superposé des 3 stratégies encodé en base64 (T18)."""
        colors = {
            "Sans couverture (Naïve)": "#7f8c8d",
            "Delta Black-Scholes": "#e67e22",
            "Deep Hedging (HedgeNet)": "#2980b9",
        }

        fig, ax = plt.subplots(figsize=(9.5, 4.6))
        for label, pnl_tensor in pnl_dict.items():
            vals = pnl_tensor.detach().cpu().numpy()
            m = metrics_dict[label]
            q5 = m["Quantile 5%"]
            std_val = m["Écart-type P&L"]
            var_val = m["VaR 95%"]
            cost_val = m["Coût transaction moyen"]

            ax.hist(
                vals,
                bins=80,
                density=True,
                alpha=0.45,
                color=colors.get(label, "#2ecc71"),
                label=f"{label} | std={std_val:.2f}, VaR95={var_val:.2f}, coût={cost_val:.3f}",
            )
            ax.axvline(
                q5,
                color=colors.get(label, "#2ecc71"),
                linestyle="--",
                linewidth=1.3,
            )

        ax.axvline(0.0, color="black", linestyle=":", linewidth=1.0)
        ax.set_title(
            f"Distribution du P&L final ({self.n_trajectories} trajectoires, c = {self.transaction_cost})"
        )
        ax.set_xlabel("P&L final (prime Black-Scholes incluse)")
        ax.set_ylabel("Densité")
        ax.legend(fontsize=8.5, loc="upper left")
        ax.grid(True, alpha=0.25)
        plt.tight_layout()

        buffer = io.BytesIO()
        plt.savefig(buffer, format="png", dpi=150)
        plt.close(fig)
        return base64.b64encode(buffer.getvalue())

    def action_lancer_simulation(self):
        """Bouton Odoo (T17 + T18) : simulation GBM, inférence HedgeNet .pt et graphique."""
        self.ensure_one()

        if self.S0 <= 0 or self.K <= 0:
            raise UserError(_("Le prix initial et le strike doivent être positifs."))
        if self.T <= 0 or self.sigma <= 0:
            raise UserError(_("La maturité et la volatilité doivent être positives."))
        if self.transaction_cost < 0:
            raise UserError(_("Le coût de transaction ne peut pas être négatif."))
        if self.n_trajectories <= 0 or self.n_steps <= 0:
            raise UserError(
                _("Le nombre de trajectoires et le nombre de pas doivent être positifs.")
            )

        # 1. Simulation des trajectoires de test (Moteur Aymane - src/data.py)
        S_test = simulate_gbm(
            S0=self.S0,
            r=self.r,
            sigma=self.sigma,
            T=self.T,
            n_steps=self.n_steps,
            n_paths=self.n_trajectories,
            seed=123,
        )

        # 2. Inférence avec le réseau entraîné de Meryem (models/hedgenet.pt)
        model = self._load_hedgenet_model()
        with torch.no_grad():
            hedgenet_deltas = hedgenet_strategy(model, S_test, self.K, self.T)

        # 3. Évaluation des 3 stratégies (Moteur Aymane & Marouane - src/pricing.py)
        pnl_dict, metrics_dict = evaluate_all_strategies(
            S_test,
            K=self.K,
            T=self.T,
            r=self.r,
            sigma=self.sigma,
            c=self.transaction_cost,
            hedgenet_deltas=hedgenet_deltas,
        )

        # Sélection des métriques principales selon le choix de l'utilisateur
        selected_key = (
            "Deep Hedging (HedgeNet)"
            if self.method == "ia"
            else "Delta Black-Scholes"
        )
        chosen = metrics_dict[selected_key]

        # 4. Stockage en base PostgreSQL + image binaire du graphique comparatif
        self.write({
            "prime_bs": bs_call_price(self.S0, self.K, self.T, self.r, self.sigma),
            "pnl_mean": chosen["Moyenne P&L"],
            "pnl_std": chosen["Écart-type P&L"],
            "var_95": chosen["VaR 95%"],
            "cvar_95": chosen["CVaR 95%"],
            "mean_cost": chosen["Coût transaction moyen"],
            "total_cost": chosen["Coût transaction total"],
            "chart_comparatif": self._generate_comparison_chart(pnl_dict, metrics_dict),
        })

        return {
            "type": "ir.actions.client",
            "tag": "display_notification",
            "params": {
                "title": _("Simulation terminée"),
                "message": _(
                    "Inférence exécutée (%s) sur %s trajectoires."
                ) % (selected_key, self.n_trajectories),
                "type": "success",
                "sticky": False,
                "next": {"type": "ir.actions.client", "tag": "soft_reload"},
            },
        }