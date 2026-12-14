"""Job de préparation : données brutes -> données nettoyées -> données de modélisation.

Lancement depuis la racine du projet :
    python jobs/preparation.py
"""
import argparse
from pathlib import Path

import pandas as pd

from nettoyage import FEATURES_MODEL, TARGET, clean_data

RACINE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Nettoyage et préparation des données")
    parser.add_argument("--entree", default=RACINE / "data/donnees_brutes/revenus.csv")
    parser.add_argument("--sortie_nettoyee", default=RACINE / "data/donnees_nettoyees/data_cleaned.csv")
    parser.add_argument("--sortie_modele", default=RACINE / "data/modelisation/data_modeling.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.entree)
    print("Données brutes lues :", df.shape)

    df = df.drop(columns=["fnlwgt"])
    df = clean_data(df)

    sortie_nettoyee = Path(args.sortie_nettoyee)
    sortie_nettoyee.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie_nettoyee, index=False)
    print("Données nettoyées enregistrées :", sortie_nettoyee, df.shape)

    df_model = df[FEATURES_MODEL + [TARGET]]
    sortie_modele = Path(args.sortie_modele)
    sortie_modele.parent.mkdir(parents=True, exist_ok=True)
    df_model.to_csv(sortie_modele, index=False)
    print("Données de modélisation enregistrées :", sortie_modele, df_model.shape)
    print(df_model[TARGET].value_counts().to_string())


if __name__ == "__main__":
    main()
