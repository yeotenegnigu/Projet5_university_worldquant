
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from data import wrangle

def predict_bankruptcy_prob(
    model_path: str | Path,
    data_path: str | Path,
) -> pd.Series:
    """Prédit les probabilités de faillite pour un fichier de jeu de données.

    Paramètres
    ----------
    model_path
        Chemin vers un pipeline scikit-learn entraîné et sauvegardé avec pickle.
    data_path
        Chemin vers un fichier de données compatible avec ``wrangle``.

    Retourne
    --------
    pd.Series
        Probabilités prédites pour la classe 1 (faillite), indexées par identifiant de ligne.
    """
    model_path = Path(model_path)
    data_path = Path(data_path)

    with model_path.open("rb") as f:
        model = pickle.load(f)

    df = wrangle(data_path)
    feat_cols = [c for c in df.columns if c.startswith("feat_")]
    X = df[feat_cols]

    proba = model.predict_proba(X)[:, 1]
    return pd.Series(proba, index=df.index)

if __name__ == "__main__":
    model_path = Path("models/poland_gradient_boosting.pkl")
    data_path = Path("data/poland-bankruptcy-data-2009.json.gz")

    probs = predict_bankruptcy_prob(model_path, data_path)
    print(probs.head())
