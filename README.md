# deep-hedging-groupe9

Projet intégrateur - Deep Hedging - Finance des Marchés et ERP.

## Organisation et planification

![Diagramme de Gantt](docs/gantt.png)

Source modifiable : [docs/gantt.xlsx](docs/gantt.xlsx)

**Règle des commits :** chaque message commence par `[Prénom]`, par exemple `[Sara] Ajout du modèle cours.simulation.couverture`.

## Lancement de la démo Odoo 17 (PyTorch intégré)

Le `Dockerfile` installe automatiquement **PyTorch (CPU)** et **Matplotlib** dans l'image Odoo. Aucune installation manuelle dans le conteneur n'est nécessaire.

### Prérequis
- Docker Desktop démarré (moteur Linux actif).

### 1. Construire et démarrer les conteneurs
```bash
docker compose up -d --build