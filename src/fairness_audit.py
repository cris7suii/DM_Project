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


def summarize_disparities(y_true, y_pred, sensitive: pd.DataFrame,
                          threshold: float = FOUR_FIFTHS_THRESHOLD,
                          min_group_size: int = MIN_GROUP_SIZE) -> pd.DataFrame:
    """Synthèse des écarts d'équité par attribut sensible.

    - demographic_parity_difference / ratio : écart et rapport des taux de sélection ;
    - equalized_odds_difference : plus grand écart de TPR ou de FPR entre groupes ;
    - label_rate_gap : écart des taux d'emploi *réels*, pour distinguer ce qui vient
      des données de ce qui est introduit par le modèle ;
    - fails_four_fifths : True si demographic_parity_ratio < seuil (0,8) ;
    - small_groups : True si un groupe compte moins de `min_group_size` individus.
    """
    from fairlearn.metrics import (demographic_parity_difference, demographic_parity_ratio,
                                   equalized_odds_difference)

    y_true = pd.Series(list(y_true)).reset_index(drop=True)
    y_pred = pd.Series(list(y_pred)).reset_index(drop=True)
    rows = []
    for attr in sensitive.columns:
        sf = sensitive[attr].reset_index(drop=True)
        sizes = sf.value_counts()
        if sf.nunique() < 2:
            continue
        label_rates = y_true.groupby(sf).mean()
        dp_ratio = demographic_parity_ratio(y_true, y_pred, sensitive_features=sf)
        rows.append({
            "attribut": attr,
            "n_groupes": int(sf.nunique()),
            "taille_min_groupe": int(sizes.min()),
            "demographic_parity_difference": float(demographic_parity_difference(y_true, y_pred, sensitive_features=sf)),
            "demographic_parity_ratio": float(dp_ratio),
            "equalized_odds_difference": float(equalized_odds_difference(y_true, y_pred, sensitive_features=sf)),
            "label_rate_gap": float(label_rates.max() - label_rates.min()),
            "fails_four_fifths": bool(dp_ratio < threshold),
            "small_groups": bool(sizes.min() < min_group_size),
        })
    return pd.DataFrame(rows)


def prepare_dataframe(raw: pd.DataFrame) -> pd.DataFrame:
    """Nettoyage minimal identique au notebook 01 (index, doublons, cohérence expérience)."""
    df = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")], errors="ignore").copy()
    if "HaveWorkedWith" in df.columns:
        df["HaveWorkedWith"] = df["HaveWorkedWith"].fillna("")
    if {"YearsCode", "YearsCodePro"} <= set(df.columns):
        df["YearsCodePro"] = df[["YearsCode", "YearsCodePro"]].min(axis=1)
    return df.drop_duplicates().reset_index(drop=True)


def run_audit(model, df: pd.DataFrame, target: str = "Employed", test_size: float = 0.2,
              random_state: int = 42, top_n_countries: int = 5):
    """Audit complet sur le jeu de test (même découpage stratifié que le notebook 03)."""
    from sklearn.model_selection import train_test_split

    X = df.drop(columns=[target])
    y = df[target]
    _, X_te, _, y_te = train_test_split(X, y, test_size=test_size, stratify=y, random_state=random_state)
    y_pred = model.predict(X_te)
    sensitive = build_sensitive_frame(X_te, top_n_countries)
    return (compute_group_metrics(y_te, y_pred, sensitive),
            summarize_disparities(y_te, y_pred, sensitive))


def main(argv: list[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    import joblib

    root = Path(__file__).resolve().parents[1]
    sys_path = str(root / "src")
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import features  # noqa: F401  (nécessaire pour désérialiser le pipeline)

    p = argparse.ArgumentParser(description="Audit d'équité Fairlearn du modèle champion")
    p.add_argument("--data", default=str(root / "data" / "raw" / "stackoverflow_full.csv"))
    p.add_argument("--model", default=str(root / "models" / "best_model.pkl"))
    p.add_argument("--out", default=str(root / "models"))
    args = p.parse_args(argv)
    if not Path(args.data).exists():
        print(f"Données introuvables : {args.data} (voir README, section 2).")
        return 1
    df = prepare_dataframe(pd.read_csv(args.data))
    by_group, summary = run_audit(joblib.load(args.model), df)
    out = Path(args.out)
    by_group.to_csv(out / "fairness_fairlearn_groups.csv", index=False)
    summary.to_csv(out / "fairness_fairlearn_summary.csv", index=False)
    print(summary.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
