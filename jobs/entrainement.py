"""Job d'entraînement : entraîne la Random Forest retenue, l'évalue et l'enregistre.

Lancement depuis la racine du projet :
    python jobs/entrainement.py
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from nettoyage import FEATURES_MODEL, TARGET

RACINE = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Entraînement du modèle final")
    parser.add_argument("--entree", default=RACINE / "data/modelisation/data_modeling.csv")
    parser.add_argument("--modele", default=RACINE / "outputs/modeles/rf_optimized.joblib")
    parser.add_argument("--metriques", default=RACINE / "outputs/tables/metriques_entrainement.csv")
    args = parser.parse_args()

    df_model = pd.read_csv(args.entree)
    print("Données lues :", df_model.shape)

    X = df_model[FEATURES_MODEL]
    y = df_model[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print("Train :", X_train.shape, "- Test :", X_test.shape)

    preprocess = ColumnTransformer(
        transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), FEATURES_MODEL)],
        remainder="drop"
    )
    rf_optimized = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", RandomForestClassifier(n_estimators=300, max_depth=15, min_samples_leaf=20,
                                         class_weight="balanced", random_state=42, n_jobs=-1))
    ])
    rf_optimized.fit(X_train, y_train)

    y_pred = rf_optimized.predict(X_test)
    y_proba = rf_optimized.predict_proba(X_test)[:, 1]
    metriques = pd.DataFrame({
        "accuracy": [accuracy_score(y_test, y_pred)],
        "precision": [precision_score(y_test, y_pred, pos_label=">50K")],
        "recall": [recall_score(y_test, y_pred, pos_label=">50K")],
        "f1": [f1_score(y_test, y_pred, pos_label=">50K")],
        "roc_auc": [roc_auc_score((y_test == ">50K").astype(int), y_proba)]
    }).round(3)
    print(metriques.to_string(index=False))
    print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
    print(confusion_matrix(y_test, y_pred, labels=["<=50K", ">50K"]))

    chemin_metriques = Path(args.metriques)
    chemin_metriques.parent.mkdir(parents=True, exist_ok=True)
    metriques.to_csv(chemin_metriques, index=False)

    chemin_modele = Path(args.modele)
    chemin_modele.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf_optimized, chemin_modele)
    print("Modèle enregistré :", chemin_modele)


if __name__ == "__main__":
    main()
