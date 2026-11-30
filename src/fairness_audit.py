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
