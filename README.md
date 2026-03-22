# TP CNN - Classification de pièces
- chargement des images à partir de `train.csv` / `test.csv`
- modèle **AlexNet** adapté au nombre de classes
- entraînement avec split train/validation
- génération d'un fichier `submission.csv`

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Inspection rapide des données

```bash
python src/inspect_data.py
```

## Entraînement

```bash
python src/train.py
```

Sorties:
- checkpoint: `outputs/checkpoints/best_alexnet.pt`
- mapping labels: `outputs/checkpoints/label_mapping.json`

## Prédiction / soumission

```bash
python src/predict.py
```

Sortie:
- `outputs/submissions/submission.csv`
