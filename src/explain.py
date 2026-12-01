"""Explicabilité SHAP des classifieurs du projet (valeurs de Shapley additives).

Pour chaque modèle (Pipeline « prep » + « clf »), les contributions SHAP sont calculées dans l'espace
des variables transformées (multi-hot des technologies, numériques standardisées, one-hot…).

Propriété d'additivité vérifiée par les tests :  base + Σ_j φ_j  =  sortie du modèle
(marge de décision pour les modèles linéaires et XGBoost, probabilité pour Random Forest / arbre).

SHAP est une dépendance facultative : sans elle, ``shap_available()`` renvoie False et l'application
affiche un message au lieu de planter.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from candidate import KEY_TECHS

try:  # dépendance facultative
    import shap
except ImportError:  # pragma: no cover - dépend de l'environnement
    shap = None


def shap_available() -> bool:
    return shap is not None


def _dense(X: Any) -> np.ndarray:
    return np.asarray(X.toarray() if hasattr(X, "toarray") else X, dtype=float)


def clean_feature_name(name: str) -> str:
    """'tech__Node.js' -> 'tech:Node.js' ; 'num__YearsCode' -> 'YearsCode' ; 'cat__Age_<35' -> 'Age_<35'."""
    for prefix, repl in (("tech__", "tech:"), ("cat__", ""), ("num__", ""), ("salary__", ""),
                         ("cat_ord__", ""), ("cat_bin__", ""), ("cat_nom__", "")):
        if name.startswith(prefix):
            return repl + name[len(prefix):]
    return name


def is_key_tech_feature(name: str) -> bool:
    return name.startswith("tech__") and name[len("tech__"):] in KEY_TECHS


def _model_kind(clf: Any) -> str:
    cls = type(clf).__name__
    if cls in ("XGBClassifier", "GradientBoostingClassifier"):
        return "tree_margin"
    if cls in ("RandomForestClassifier", "DecisionTreeClassifier"):
        return "tree_proba"
    if cls in ("LinearSVC", "LogisticRegression"):
        return "linear"
    return "kernel"


def _model_output(clf: Any, Xt: np.ndarray, kind: str) -> np.ndarray:
    """Sortie du modèle dans l'espace où SHAP est additif."""
    if kind == "tree_margin" and type(clf).__name__ == "XGBClassifier":
        return np.asarray(clf.predict(Xt, output_margin=True), dtype=float)
    if kind in ("tree_margin", "linear"):
        return np.asarray(clf.decision_function(Xt), dtype=float)
    if kind == "tree_proba":
        return np.asarray(clf.predict_proba(Xt)[:, 1], dtype=float)
    f = clf.decision_function if hasattr(clf, "decision_function") else (lambda a: clf.predict_proba(a)[:, 1])
    return np.asarray(f(Xt), dtype=float)


def explain_pipeline(pipe: Any, background_df: pd.DataFrame, rows_df: pd.DataFrame,
                     max_background: int = 100, kernel_samples: int = 150) -> dict[str, Any]:
    """Calcule les valeurs SHAP des lignes ``rows_df`` pour un Pipeline scikit-learn.

    Retourne un dictionnaire : values (n_lignes × n_variables), base, output, names, data, kind.
    """
    if shap is None:
        raise RuntimeError("Le paquet « shap » n'est pas installé (pip install shap).")

    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    names = list(prep.get_feature_names_out())
    X_bg = _dense(prep.transform(background_df.head(max_background)))
    X = _dense(prep.transform(rows_df))
    kind = _model_kind(clf)

    if kind == "linear":
        explainer = shap.LinearExplainer(clf, X_bg)
        values, base = explainer.shap_values(X), explainer.expected_value
    elif kind in ("tree_margin", "tree_proba"):
        explainer = shap.TreeExplainer(clf)
        values, base = explainer.shap_values(X), explainer.expected_value
    else:  # AdaBoost, KNN, Naive Bayes… : approximation modèle-agnostique (plus lente)
        f = (lambda a: _model_output(clf, a, "kernel"))
        explainer = shap.KernelExplainer(f, shap.kmeans(X_bg, min(10, len(X_bg))))
        values, base = explainer.shap_values(X, nsamples=kernel_samples, silent=True), explainer.expected_value

    values = np.asarray(values)
    if values.ndim == 3:                       # Random Forest / arbre : (n, variables, classes) -> classe « employé »
        values = values[:, :, 1]
        base = np.ravel(base)[1]
    base = float(np.ravel(base)[-1]) if np.ndim(base) else float(base)

    return {"values": values, "base": base, "output": _model_output(clf, X, kind),
            "names": names, "data": X, "kind": kind}


def top_contributions(expl: dict[str, Any], row: int = 0, k: int = 10) -> pd.DataFrame:
    """Les k variables qui pèsent le plus dans la décision du candidat ``row`` (signe : + vers « employé »)."""
    phi = expl["values"][row]
    order = np.argsort(-np.abs(phi))[:k]
    return pd.DataFrame({
        "Variable": [clean_feature_name(expl["names"][i]) for i in order],
        "Valeur": [float(expl["data"][row, i]) for i in order],
        "SHAP": [float(phi[i]) for i in order],
        "Technologie clé": [is_key_tech_feature(expl["names"][i]) for i in order],
    })


def global_importance(expl: dict[str, Any], k: int | None = None) -> pd.DataFrame:
    """Importance globale = moyenne des |SHAP| sur l'ensemble des lignes expliquées."""
    imp = np.abs(expl["values"]).mean(axis=0)
    df = pd.DataFrame({
        "Variable": [clean_feature_name(n) for n in expl["names"]],
        "Importance (|SHAP| moyen)": imp,
        "Technologie clé": [is_key_tech_feature(n) for n in expl["names"]],
    }).sort_values("Importance (|SHAP| moyen)", ascending=False).reset_index(drop=True)
    return df if k is None else df.head(k)


def key_tech_share(expl: dict[str, Any]) -> float:
    """Part de l'importance SHAP totale portée par les 10 technologies clés de la règle déterministe."""
    imp = np.abs(expl["values"]).mean(axis=0)
    total = float(imp.sum())
    if total <= 0:
        return 0.0
    mask = np.array([is_key_tech_feature(n) for n in expl["names"]])
    return float(imp[mask].sum() / total)
