# TP CNN - Classification de pièces (AlexNet)

Ce projet implémente un pipeline complet de classification d'images de pièces de monnaie avec un CNN inspiré d'AlexNet, puis génère une soumission Kaggle.

## Objectif
Concevoir un modèle de classification multi-classes robuste, depuis le chargement des données jusqu'à l'évaluation, avec une implémentation claire et reproductible.

## Structure du projet
- `data/`: images et CSV (`train.csv`, `test.csv`)
- `src/`: code source (dataset, modèle, entraînement, prédiction)
- `outputs/checkpoints/`: checkpoints et mapping des labels
- `outputs/logs/`: historique d'entraînement et courbes
- `outputs/submissions/`: fichier de soumission Kaggle

## Pipeline implémenté
1. Inspection des données (extensions, tailles, corruption)
2. Construction du dataset PyTorch
3. Split train/validation stratifié
4. Modèle AlexNet adapté à 315 classes
5. Entraînement avec sauvegarde du meilleur checkpoint
6. Prédiction test + génération de `submission.csv`

## Données et nettoyage
Le chargement des images est robuste:
- recherche flexible des fichiers image par identifiant (`Id`)
- vérification d'intégrité image avant usage
- exclusion des images illisibles/missing lors de la création des samples

## Modèle
Le modèle est défini dans `src/model_alexnet.py`.
Il conserve la structure AlexNet (5 blocs convolutionnels + classifieur fully connected), avec ajout de BatchNorm pour stabiliser l'apprentissage.

## Hyperparamètres (configuration actuelle)
Définis dans `src/config.py`:
- image size: 224
- batch size: 64
- num workers: 6
- epochs: 80
- learning rate: 5e-4
- weight decay: 1e-4
- val ratio: 0.2
- seed: 42

## Installation
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Exécution locale
### Inspection des données
```bash
python src/inspect_data.py
```

### Entraînement
```bash
python src/train.py
```
Sorties:
- `outputs/checkpoints/best_alexnet.pt`
- `outputs/checkpoints/label_mapping.json`
- `outputs/logs/train_history.csv`
- `outputs/logs/training_curves.png`

### Prédiction / soumission
```bash
python src/predict.py
```
Sortie:
- `outputs/submissions/submission.csv`

## Exécution Docker (serveur)
```bash
cd /tp_pieces_old/docker
docker compose up -d
docker compose exec -T trainer python -u /workspace/code/src/train.py
docker compose exec -T trainer python -u /workspace/code/src/predict.py
```
