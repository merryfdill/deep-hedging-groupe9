# Analyse des performances de HedgeNet

**Projet 9 – Deep Hedging | Sara LAMRAIDI | S6–S7**

## Objectif et méthodologie

L’objectif est de comparer la stratégie apprise par HedgeNet à la couverture Delta Black-Scholes en présence de coûts de transaction. Le réseau préentraîné minimise la variance du P&L et produit une position de couverture comprise entre 0 et 1. Ses entrées sont le logarithme de S/K, le temps restant et le Delta précédent.

Les deux stratégies sont évaluées sur les mêmes 20 000 trajectoires de test simulées selon un mouvement brownien géométrique. Les paramètres sont S₀ = K = 100, r = 3 %, σ = 20 %, T = 1 an et 30 pas temporels. Le modèle a été entraîné avec c = 0,001.

## Comparaison du Delta appris et du Delta Black-Scholes

![Comparaison des Delta](../../images/week_5/delta_hedgenet_vs_bs.png)

*Figure 1 — Comparaison pour trois temps restants : 1, 0,5 et 0,1 an, avec un Delta précédent fixé à 0,5.*

Les deux stratégies présentent une évolution globalement similaire : le Delta tend vers zéro lorsque le sous-jacent est très inférieur au strike et vers un lorsqu’il est très supérieur. Près de l’échéance, la transition du Delta appris est plus progressive autour du strike. Ce comportement est compatible avec un apprentissage en présence de coûts de transaction, sans établir à lui seul un lien causal.

## Influence du Delta précédent

![Influence du Delta précédent](../../images/week_5/effet_delta_precedent.png)

*Figure 2 — Positions précédentes de 0, 0,5 et 1, pour un temps restant de 0,5 an.*

Contrairement à Black-Scholes, HedgeNet tient compte de la position déjà détenue. Les courbes montrent que la nouvelle position dépend de cette information, notamment dans la zone intermédiaire. Cette dépendance peut contribuer à limiter l’amplitude des rééquilibrages et les frais associés.

## Sensibilité aux coûts de transaction

Les positions de couverture sont calculées une seule fois, puis évaluées pour c = 0, 0,001, 0,005 et 0,01, sans réentraînement.

![Sensibilité aux coûts](../../images/week_5/sensibilite_couts_hedgenet.png)

*Figure 3 — Évolution de l’écart-type du P&L et des frais moyens.*

| c | Stratégie | Moyenne P&L | Écart-type | VaR 95 % | CVaR 95 % | Frais moyens |
|---:|---|---:|---:|---:|---:|---:|
| 0,0 | Delta Black-Scholes | 1,5274 | 1,4082 | 0,8227 | 1,5427 | 0,0000 |
| 0,0 | HedgeNet | 1,4585 | 1,2867 | 0,6408 | 1,4142 | 0,0000 |
| 0,001 | Delta Black-Scholes | 1,2992 | 1,4201 | 1,0846 | 1,8334 | 0,2282 |
| 0,001 | HedgeNet | 1,2415 | 1,2972 | 0,9037 | 1,7028 | 0,2170 |
| 0,005 | Delta Black-Scholes | 0,3865 | 1,4915 | 2,1797 | 3,0441 | 1,1410 |
| 0,005 | HedgeNet | 0,3734 | 1,3602 | 2,0016 | 2,8770 | 1,0852 |
| 0,01 | Delta Black-Scholes | -0,7545 | 1,6275 | 3,6130 | 4,6265 | 2,2819 |
| 0,01 | HedgeNet | -0,7118 | 1,4801 | 3,3898 | 4,3795 | 2,1703 |

*Tableau 1 — Indicateurs sur le jeu de test (source : [CSV S5](../week_5/tableau_comparatif_couts.csv)).*

L’écart-type augmente avec les coûts pour les deux stratégies, mais reste inférieur pour HedgeNet dans tous les scénarios étudiés. La réduction de l’écart-type est comprise entre environ 8,6 % et 9,1 %. Les frais moyens augmentent proportionnellement au coefficient c puisque les positions restent fixes ; HedgeNet réduit ces frais de 4,89 % pour les coûts positifs.

Pour c = 0,001, la VaR à 95 % diminue de 16,67 % et la CVaR de 7,12 %. Le P&L moyen de HedgeNet (1,2415) est néanmoins inférieur à celui de Black-Scholes (1,2992). Pour c = 0,01, les deux stratégies présentent un P&L moyen négatif. L’objectif est donc la maîtrise du risque, et non la maximisation du profit moyen.

## Limites et conclusion

Les résultats sont obtenus sur des trajectoires simulées et ne garantissent pas une supériorité sur les marchés réels. Le modèle est entraîné pour un coût fixe : l’expérience mesure sa robustesse et non son optimalité pour chaque coût. Un entraînement intégrant plusieurs niveaux de coûts pourrait constituer une perspective d’amélioration.

Dans les conditions étudiées, HedgeNet offre un compromis intéressant entre dispersion du P&L et frais de transaction, avec une réduction de l’écart-type d’environ 9 %.
