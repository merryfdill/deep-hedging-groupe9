# Modèles entraînés

## hedgenet.pt

Poids du réseau HedgeNet (MLP 2 couches cachées de 64 neurones, sortie Sigmoid),
entraîné pour minimiser la variance du P&L de couverture d'un Call vendu.

### Paramètres d'entraînement (S3)
- Marché simulé : GBM, S0 = 100, K = 100, r = 0,03, σ = 0,2, T = 1 an, 30 dates de rééquilibrage
- Coût de transaction : c = 0,001
- 60 epochs, 20 000 nouvelles trajectoires par epoch, lots de 2 000
- Validation : 10 000 trajectoires fixes (seed = 7), arrêt anticipé (patience = 8)
- Optimiseur : Adam, taux d'apprentissage 1e-3

### Résultats sur le jeu de test (20 000 trajectoires, seed = 123)

| Stratégie | Écart-type P&L | VaR 95 % | CVaR 95 % | Coût moyen |
|---|---|---|---|---|
| Naïve (sans couverture) | 14,47 | 30,80 | 43,26 | 0,000 |
| Delta Black-Scholes | 1,42 | 1,08 | 1,83 | 0,228 |
| **HedgeNet** | **1,30** | **0,90** | **1,70** | **0,217** |

### Charger le modèle
```python
import torch
from src.hedge_net import HedgeNet

model = HedgeNet()
model.load_state_dict(torch.load("models/hedgenet.pt", map_location="cpu"))
model.eval()
```
