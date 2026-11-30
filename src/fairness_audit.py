"""Audit d'équité du modèle d'employabilité avec Fairlearn.

Module autonome (n'importe aucun code de l'application) : il mesure, pour chaque
attribut sensible, si le modèle sélectionne et se trompe de la même façon d'un
sous-groupe à l'autre (genre, âge, santé mentale, accessibilité, pays d'origine).
"""
from __future__ import annotations

import pandas as pd

SENSITIVE_COLUMNS = ["Gender", "Age", "MentalHealth", "Accessibility"]
COUNTRY_COLUMN = "Country"
COUNTRY_GROUP_COLUMN = "Country_group"
OTHER_LABEL = "Other"
FOUR_FIFTHS_THRESHOLD = 0.8  # règle des 4/5 (« disparate impact »)
MIN_GROUP_SIZE = 30          # en dessous, les taux par groupe sont peu fiables


def group_country(series: pd.Series, top_n: int = 5, other: str = OTHER_LABEL) -> pd.Series:
    """Regroupe les pays en `top_n` pays les plus fréquents + une modalité « Other »."""
    if top_n < 1:
        raise ValueError("top_n doit être >= 1")
    top = series.value_counts().nlargest(top_n).index
    return series.where(series.isin(top), other)


def build_sensitive_frame(df: pd.DataFrame, top_n_countries: int = 5) -> pd.DataFrame:
    """Construit le tableau des attributs sensibles (pays d'origine regroupé)."""
    missing = [c for c in SENSITIVE_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Colonnes sensibles absentes : {missing}")
    out = df[SENSITIVE_COLUMNS].astype(str).copy()
    if COUNTRY_COLUMN in df.columns:
        out[COUNTRY_GROUP_COLUMN] = group_country(df[COUNTRY_COLUMN].astype(str), top_n_countries)
    return out


def compute_group_metrics(y_true, y_pred, sensitive: pd.DataFrame) -> pd.DataFrame:
    """Métriques par sous-groupe (Fairlearn MetricFrame).

    Retourne un tableau long : attribut, groupe, n, taux réel, taux de sélection,
    accuracy, TPR (rappel) et FPR.
    """
    from fairlearn.metrics import (MetricFrame, count, false_positive_rate,
                                   selection_rate, true_positive_rate)
    from sklearn.metrics import accuracy_score

    y_true = pd.Series(list(y_true)).reset_index(drop=True)
    y_pred = pd.Series(list(y_pred)).reset_index(drop=True)
    if len(y_true) != len(y_pred) or len(y_true) != len(sensitive):
        raise ValueError("y_true, y_pred et sensitive doivent avoir la même longueur")

    metrics = {"n": count, "selection_rate": selection_rate, "accuracy": accuracy_score,
               "tpr": true_positive_rate, "fpr": false_positive_rate}
    rows = []
    for attr in sensitive.columns:
        mf = MetricFrame(metrics=metrics, y_true=y_true, y_pred=y_pred,
                         sensitive_features=sensitive[attr].reset_index(drop=True))
        label_rate = y_true.groupby(sensitive[attr].reset_index(drop=True)).mean()
        for group, vals in mf.by_group.iterrows():
            rows.append({"attribut": attr, "groupe": group, "n": int(vals["n"]),
                         "taux_reel": float(label_rate[group]),
                         "taux_selection": float(vals["selection_rate"]),
                         "accuracy": float(vals["accuracy"]),
                         "tpr": float(vals["tpr"]), "fpr": float(vals["fpr"])})
    return pd.DataFrame(rows)
