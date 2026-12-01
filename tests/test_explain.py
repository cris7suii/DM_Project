"""Tests d'explicabilité SHAP : additivité, cohérence avec la règle déterministe, robustesse."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import explain  # noqa: E402
import simulation_v2  # noqa: E402

KEY_TECHS = ["Microsoft SQL Server", "npm", "jQuery", "TypeScript", "MongoDB",
             "SQLite", "Bash/Shell", "Node.js", "C#", "Java"]


@pytest.fixture(scope="module")
def split():
    """Échantillon synthétique (règle exacte), indépendant de data/processed/ (non versionné)."""
    mp = pytest.MonkeyPatch()
    mp.setattr(simulation_v2, "_find_real_dataset", lambda: None)
    simulation_v2._get_working_sample.clear()
    simulation_v2._fit_simulation_models.clear()
    out = simulation_v2._fit_simulation_models(use_full=True)
    yield out
    mp.undo()


@pytest.fixture
def employed_candidate() -> pd.DataFrame:
    """5 technologies clés (>= 3) -> Employed = 1."""
    return pd.DataFrame([{
        "Age": "<35", "Accessibility": "No", "EdLevel": "Master", "Employment": 1,
        "Gender": "Man", "MentalHealth": "No", "MainBranch": "Dev",
        "YearsCode": 10, "YearsCodePro": 7, "Country": "France", "PreviousSalary": 80000.0,
        "HaveWorkedWith": "Node.js;TypeScript;Bash/Shell;Microsoft SQL Server;Java;Git", "ComputerSkills": 6,
    }])


needs_shap = pytest.mark.skipif(not explain.shap_available(), reason="shap non installé")


def test_clean_feature_name_and_key_tech_detection():
    assert explain.clean_feature_name("tech__Node.js") == "tech:Node.js"
    assert explain.clean_feature_name("num__YearsCode") == "YearsCode"
    assert explain.clean_feature_name("cat__Age_<35") == "Age_<35"
    assert explain.is_key_tech_feature("tech__Node.js")
    assert not explain.is_key_tech_feature("tech__Python")
    assert not explain.is_key_tech_feature("num__YearsCode")


def test_graceful_without_shap(monkeypatch, split, employed_candidate):
    monkeypatch.setattr(explain, "shap", None)
    assert explain.shap_available() is False
    fitted, X_tr, *_ = split
    with pytest.raises(RuntimeError, match="shap"):
        explain.explain_pipeline(fitted["svc"], X_tr, employed_candidate)


@needs_shap
@pytest.mark.parametrize("model_key", ["svc", "xgb", "rf", "tree"])
def test_shap_additivity(split, employed_candidate, model_key):
    """base + somme des contributions = sortie du modèle (propriété fondamentale de SHAP)."""
    fitted, X_tr, *_ = split
    if model_key not in fitted:
        pytest.skip(f"{model_key} indisponible")
    expl = explain.explain_pipeline(fitted[model_key], X_tr, employed_candidate)
    reconstructed = expl["base"] + expl["values"].sum(axis=1)
    np.testing.assert_allclose(reconstructed, expl["output"], atol=1e-4)
    assert expl["values"].shape == (1, len(expl["names"]))


@needs_shap
def test_linear_explanation_matches_decision_function(split, employed_candidate):
    """Pour le SVC, la sortie expliquée est exactement decision_function et la décision est « Employé »."""
    fitted, X_tr, *_ = split
    expl = explain.explain_pipeline(fitted["svc"], X_tr, employed_candidate)
    assert float(expl["output"][0]) == pytest.approx(float(fitted["svc"].decision_function(employed_candidate)[0]), abs=1e-6)
    assert float(expl["output"][0]) > 0


@needs_shap
def test_key_technologies_dominate_global_importance(split):
    """SHAP doit retrouver la règle déterministe : les 10 technologies clés portent l'essentiel de l'importance."""
    fitted, X_tr, _, X_te, _ = split
    uniform_share = len(KEY_TECHS) / len(explain.explain_pipeline(fitted["svc"], X_tr, X_te.head(5))["names"])
    for model_key in ("svc", "xgb"):
        if model_key not in fitted:
            continue
        expl = explain.explain_pipeline(fitted[model_key], X_tr, X_te.head(80))
        share = explain.key_tech_share(expl)
        assert share > max(0.3, 1.5 * uniform_share), f"{model_key} : part des clés trop faible ({share:.2f})"
        top10 = explain.global_importance(expl, 10)
        assert int(top10["Technologie clé"].sum()) >= 3, "au moins 3 technologies clés dans le top 10 SHAP"


@needs_shap
def test_top_contributions_sorted_and_structured(split, employed_candidate):
    fitted, X_tr, *_ = split
    expl = explain.explain_pipeline(fitted["svc"], X_tr, employed_candidate)
    top = explain.top_contributions(expl, 0, 8)
    assert list(top.columns) == ["Variable", "Valeur", "SHAP", "Technologie clé"]
    assert len(top) == 8
    assert top["SHAP"].abs().is_monotonic_decreasing


@needs_shap
def test_present_key_technologies_push_towards_employed(split, employed_candidate):
    """Pour le SVC, la somme des contributions des technologies clés présentes est positive."""
    fitted, X_tr, *_ = split
    expl = explain.explain_pipeline(fitted["svc"], X_tr, employed_candidate)
    present = [i for i, n in enumerate(expl["names"])
               if explain.is_key_tech_feature(n) and expl["data"][0, i] > 0]
    assert len(present) >= 3
    assert expl["values"][0, present].sum() > 0
