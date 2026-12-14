"""Job de prédiction : applique le modèle enregistré à un nouveau fichier.

Lancement depuis la racine du projet :
    python jobs/prediction.py
    python jobs/prediction.py --entree autre_fichier.csv --sortie resultats.csv
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

from nettoyage import FEATURES_MODEL, clean_data

RACINE = Path(__file__).resolve().parents[1]

AGE_MIN, AGE_MAX = 17, 90


def main():
    parser = argparse.ArgumentParser(description="Prédiction du revenu (>50K) sur de nouvelles données")
    parser.add_argument("--entree", default=RACINE / "data/prediction/nouvelle_data.csv")
    parser.add_argument("--modele", default=RACINE / "outputs/modeles/rf_optimized.joblib")
    parser.add_argument("--sortie", default=RACINE / "data/prediction/prediction_automated/newpredictions.csv")
    args = parser.parse_args()

    df_new_raw = pd.read_csv(args.entree, sep=";")
    print("Données lues :", df_new_raw.shape)

    ages = df_new_raw["age"]
    nb_invalide = (ages.isna() | (ages < 0)).sum()
    nb_hors_plage = ((ages >= 0) & ((ages < AGE_MIN) | (ages > AGE_MAX))).sum()
    print(f"Âges invalides : {nb_invalide} - âges hors plage [{AGE_MIN}-{AGE_MAX}] : {nb_hors_plage}")

    df_new_clean = clean_data(df_new_raw)
    X_new = df_new_clean[FEATURES_MODEL]

    rf_model = joblib.load(args.modele)
    df_new_clean["income_predicted"] = rf_model.predict(X_new)
    df_new_clean["proba_>50K"] = rf_model.predict_proba(X_new)[:, 1]

    sortie = Path(args.sortie)
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df_new_clean.to_csv(sortie, index=False)
    print("Prédictions enregistrées :", sortie)

    synthese = df_new_clean.groupby("income_predicted").agg(
        effectif=("proba_>50K", "size"), proba_moyenne=("proba_>50K", "mean")).reset_index()
    synthese["part_%"] = (synthese["effectif"] / len(df_new_clean) * 100).round(2)
    synthese["proba_moyenne"] = synthese["proba_moyenne"].round(3)
    print(synthese.to_string(index=False))

    chemin_synthese = RACINE / "outputs/tables/prediction_summary.csv"
    chemin_synthese.parent.mkdir(parents=True, exist_ok=True)
    synthese.to_csv(chemin_synthese, index=False)


if __name__ == "__main__":
    main()
