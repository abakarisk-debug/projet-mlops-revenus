"""Sauvegarde des figures et des tableaux produits par les notebooks.

Les chemins sont calculés à partir de l'emplacement de ce fichier,
ils restent donc valables quel que soit le dossier d'exécution.
"""
from pathlib import Path

import matplotlib.pyplot as plt

BASE_OUTPUT = Path(__file__).resolve().parents[2] / "outputs"
FIGURES = BASE_OUTPUT / "images"
TABLES = BASE_OUTPUT / "tables"


def save_figure(name, fig=None, dpi=300):
    """Enregistre la figure courante (ou `fig`) dans outputs/images/<name>."""
    path = FIGURES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    (fig or plt.gcf()).savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def save_table(df, name):
    """Enregistre un DataFrame en CSV dans outputs/tables/<name>."""
    path = TABLES / name
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path
