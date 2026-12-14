# Tests d'intégration IA → Odoo (S5, T19)

Responsable : Meryem El Fdill (Testeuse / Intégration)

## 1. Tests automatiques (sans Odoo)

Fichier : `tests/test_integration_s5.py`. Il rejoue la chaîne du bouton
« Lancer la simulation » : simulation GBM (seed = 123) → chargement de `models/hedgenet.pt`
→ deltas du réseau → évaluation des 3 stratégies.

| Test | Vérifie | Résultat |
|---|---|---|
| `test_modele_pt_present` | `models/hedgenet.pt` est présent | |
| `test_chaine_complete_renvoie_les_3_strategies` | Les 3 stratégies sont évaluées | |
| `test_deltas_hedgenet_valides` | Deltas de forme (20 000, 30), entre 0 et 1, sans NaN | |
| `test_resultats_identiques_a_s3` | Mêmes résultats qu'en S3 (écart-type 1,297 / 1,420) | |
| `test_hedgenet_meilleur_que_black_scholes` | HedgeNet réduit le risque | |
| `test_chaine_avec_autres_parametres` | La chaîne marche avec d'autres paramètres | |

## 2. Tests dans Odoo (Docker)

### 2.1 Cas nominal : paramètres par défaut

Paramètres : S0 = 100, K = 100, T = 1, r = 0,03, σ = 0,2, n = 30, c = 0,001, 20 000 trajectoires.

| Champ | Attendu (méthode IA) | Obtenu dans Odoo | Attendu (méthode Delta) | Obtenu dans Odoo |
|---|---|---|---|---|
| Prime Black-Scholes | 9,4134 | | 9,4134 | |
| Moyenne du P&L | 1,2415 | | 1,2992 | |
| Écart-type du P&L | 1,2972 | | 1,4201 | |
| VaR 95 % | 0,9037 | | 1,0846 | |
| CVaR 95 % | 1,7028 | | 1,8334 | |
| Coût moyen | 0,2170 | | 0,2282 | |
| Graphique comparatif affiché | Oui | | Oui | |

Les valeurs attendues viennent du notebook `notebooks/04_entrainement_hedgenet.ipynb`
(même modèle, mêmes trajectoires : seed = 123). Un écart de quelques millièmes est acceptable.

### 2.2 Cas d'erreur : le bouton doit refuser les paramètres invalides

| Cas | Saisie | Message attendu | Obtenu |
|---|---|---|---|
| Prix négatif | S0 = 0 | « Le prix initial et le strike doivent être positifs. » | |
| Volatilité nulle | σ = 0 | « La maturité et la volatilité doivent être positives. » | |
| Coût négatif | c = −0,01 | « Le coût de transaction ne peut pas être négatif. » | |
| Aucune trajectoire | 0 trajectoire | « Le nombre de trajectoires et le nombre de pas doivent être positifs. » | |
| Modèle absent | `hedgenet.pt` renommé | « Fichier modèle 'models/hedgenet.pt' introuvable… » | |

## 3. Problèmes trouvés

| # | Problème | Gravité | Responsable | Statut |
|---|---|---|---|---|
| 1 | | | | |
