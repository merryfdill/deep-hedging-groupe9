
from odoo import fields, models, _
from odoo.exceptions import UserError


class SimulationCouverture(models.Model):
    _name = "cours.simulation.couverture"
    _description = "Simulation de couverture (Deep Hedging)"

    name = fields.Char(
        string="Nom de la simulation",
        required=True
    )

    method = fields.Selection(
        [("delta", "Classique Delta"), ("ia", "IA")],
        string="Méthode de couverture",
        required=True,
        default="delta"
    )

    # Paramètres de marché
    S0 = fields.Float(string="Prix initial", default=100.0)
    K = fields.Float(string="Strike", default=100.0)
    T = fields.Float(string="Maturité (ans)", default=1.0)
    sigma = fields.Float(string="Volatilité", default=0.2)

    transaction_cost = fields.Float(
        string="Coût de transaction",
        default=0.001
    )

    n_trajectories = fields.Integer(
        string="Nombre de trajectoires",
        default=20000
    )

    # Résultats de simulation
    pnl_mean = fields.Float(
        string="Moyenne du P&L",
        readonly=True
    )

    pnl_std = fields.Float(
        string="Écart-type du P&L",
        readonly=True
    )

    var_95 = fields.Float(
        string="VaR 95 % du P&L",
        readonly=True
    )

    # Bouton de lancement de la simulation
    def action_lancer_simulation(self):
        self.ensure_one()

        if self.S0 <= 0 or self.K <= 0:
            raise UserError(
                _("Le prix initial et le strike doivent être positifs.")
            )

        if self.T <= 0 or self.sigma <= 0:
            raise UserError(
                _("La maturité et la volatilité doivent être positives.")
            )

        if self.transaction_cost < 0:
            raise UserError(
                _("Le coût de transaction ne peut pas être négatif.")
            )

        if self.n_trajectories <= 0:
            raise UserError(
                _("Le nombre de trajectoires doit être positif.")
            )

        # L'intégration du moteur Python sera réalisée en S5.
        return {
            "type": "ir.actions.client",
            "tag": "display_notification",
            "params": {
                "title": _("Simulation"),
                "message": _(
                    "Paramètres validés. "
                    "Le moteur de simulation sera intégré en S5."
                ),
                "type": "info",
                "sticky": False,
            },
        }
