# Projet MLOps – Prédire le niveau de revenu : du modèle au pipeline d'inférence automatisé

Master SIAD (Parcours DS) – Université de Lille, Fasest – 2026-2027
Réalisé par : Abakar ABDELKERIM, Al Moubarak OYEDEKPO
Enseignant : M. Corentin VASSEUR

## Objectif

Prédire si une personne gagne plus de 50 000 dollars par an (>50K) à partir de
caractéristiques socio-démographiques et professionnelles, puis automatiser
l'application du modèle à de nouvelles données.

## Données

- `data/donnees_brutes/revenus.csv` : données d'origine (cours de Scoring, extraction anonymisée), 48 842 personnes.
- `data/prediction/nouvelle_data.csv` : 9 681 nouvelles personnes, sans revenu, utilisées pour la prédiction.

## Structure du projet

```
Rapport_MLOps_G1_ABDELKERIM_OYEDEKPO.docx   rapport du projet
requirements.txt                            bibliothèques Python
data/
    donnees_brutes/       données d'origine (jamais modifiées)
    donnees_nettoyees/    data_cleaned.csv (données nettoyées et recodées)
    modelisation/         data_modeling.csv (6 variables retenues + revenu)
    prediction/           nouvelles données et fichiers de prédictions
jobs/
    nettoyage.py          règles de nettoyage et de recodage communes aux jobs
    preparation.py        job 1 : données brutes -> données nettoyées -> données de modélisation
    entrainement.py       job 2 : entraînement, évaluation et sauvegarde du modèle
    prediction.py         job 3 : prédiction sur un nouveau fichier
notebooks/
    01_exploration.ipynb      exploration et qualité des données
    02_preprocessing.ipynb    nettoyage, recodage, sélection des variables
    03_modelisation.ipynb     entraînement, comparaison et choix du modèle
    04_automation.ipynb       pipeline de prédiction automatisé
    utils/io.py               fonctions d'enregistrement des figures et tableaux
outputs/
    images/         graphiques et tableaux par étape
    tables/         synthèse des prédictions et métriques d'entraînement
    modeles/        modèle final enregistré (rf_optimized.joblib, Random Forest optimisée)
    exports_pdf/    export PDF de chaque notebook
```

## Installation

Python 3.14 et les bibliothèques listées dans `requirements.txt` :

```
pip install -r requirements.txt
```

## Exécution des jobs

Les jobs se lancent depuis la racine du projet, dans l'ordre :

```
python jobs/preparation.py
python jobs/entrainement.py
python jobs/prediction.py
```

| Job | Lit | Produit |
|---|---|---|
| `preparation.py` | `data/donnees_brutes/revenus.csv` | `data/donnees_nettoyees/data_cleaned.csv`, `data/modelisation/data_modeling.csv` |
| `entrainement.py` | `data/modelisation/data_modeling.csv` | `outputs/modeles/rf_optimized.joblib`, `outputs/tables/metriques_entrainement.csv` |
| `prediction.py` | `data/prediction/nouvelle_data.csv` + le modèle | `data/prediction/prediction_automated/newpredictions.csv`, `outputs/tables/prediction_summary.csv` |

Une fois le modèle entraîné, le job de prédiction peut être relancé seul sur un autre fichier,
sans modifier le code :

```
python jobs/prediction.py --entree mon_fichier.csv --sortie mes_predictions.csv
```

Les options de chaque job sont affichées avec `-h`, par exemple `python jobs/prediction.py -h`.

Résultats attendus : le modèle obtient un rappel de 0,856 et un F1-score de 0,656 sur la classe >50K
(ROC-AUC 0,890), et classe 3 941 des 9 681 nouvelles personnes (40,7 %) au-delà de 50K.

## Exécution des notebooks

Lancer les notebooks dans l'ordre 01 → 02 → 03 → 04, depuis le dossier `notebooks/`.
Ils présentent la démarche (exploration, choix des variables, comparaison des modèles) ;
les jobs reprennent uniquement les étapes retenues.
