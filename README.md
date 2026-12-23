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
```
*(La première construction peut prendre quelques minutes le temps de télécharger PyTorch CPU.)*

### 2. Initialiser la base de données et installer le module `cours_derives` (1re fois uniquement)
```bash
docker compose exec odoo odoo --db_host=db --db_port=5432 -r odoo -w odoo -i cours_derives -d odoo_db --stop-after-init
docker compose restart odoo
```
*Les options `--db_host=db --db_port=5432 -r odoo -w odoo` sont nécessaires avec `docker compose exec` pour éviter une erreur de connexion locale PostgreSQL.*

Pour une simple mise à jour après modification du module, remplacer `-i` par `-u` (et ne pas utiliser `docker compose down -v` pour conserver la base `odoo_db`).

### 3. Tester la simulation dans l'interface web
- **URL :** `http://localhost:8069`
- **Base :** `odoo_db`
- **Identifiants par défaut :** `admin` / `admin`
- **Menu :** **Derives → Simulations de couverture → Nouveau**
- Choisir **IA (HedgeNet)** ou **Classique Delta**, puis cliquer sur **Lancer la simulation**.

## Vérification des dépendances dans le conteneur
```bash
docker compose exec odoo python3 -c "import torch, matplotlib; print('OK:', torch.__version__, matplotlib.__version__)"
docker compose exec odoo ls -la /mnt/models/hedgenet.pt
```
*(Sous Git Bash sur Windows, préfixer la seconde commande par `MSYS_NO_PATHCONV=1` si le chemin `/mnt/...` est converti.)*

## Tests automatisés (hors Odoo)
```bash
python -m pytest tests/ -v
```
