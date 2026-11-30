"""Tests de l'audit d'équité (données synthétiques, sans dépendance au dataset Kaggle)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
pytest.importorskip("fairlearn")

import fairness_audit as fa  # noqa: E402


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Gender": rng.choice(["Man", "Woman"], n), "Age": rng.choice(["<35", ">35"], n),
        "MentalHealth": rng.choice(["Yes", "No"], n), "Accessibility": rng.choice(["Yes", "No"], n),
        "Country": rng.choice(list("ABCDEFGH"), n)})


def test_group_country_keeps_top_n_and_other():
    s = pd.Series(["A"] * 5 + ["B"] * 3 + ["C"] * 1 + ["D"])
    out = fa.group_country(s, top_n=2)
    assert set(out) == {"A", "B", "Other"}


def test_group_country_rejects_bad_top_n():
    with pytest.raises(ValueError):
        fa.group_country(pd.Series(["A"]), top_n=0)


def test_build_sensitive_frame_adds_country_group():
    out = fa.build_sensitive_frame(_frame(), top_n_countries=3)
    assert fa.COUNTRY_GROUP_COLUMN in out.columns and out[fa.COUNTRY_GROUP_COLUMN].nunique() <= 4


def test_build_sensitive_frame_missing_column():
    with pytest.raises(KeyError):
        fa.build_sensitive_frame(_frame().drop(columns=["Gender"]))


def test_perfect_model_has_equal_rates_to_labels():
    df = _frame(); y = pd.Series(np.random.default_rng(1).integers(0, 2, len(df)))
    sens = fa.build_sensitive_frame(df)
    g = fa.compute_group_metrics(y, y, sens)
    assert np.allclose(g["taux_reel"], g["taux_selection"]) and (g["accuracy"] == 1).all()
    assert g.groupby("attribut")["n"].sum().eq(len(df)).all()


def test_biased_model_fails_four_fifths_rule():
    df = _frame(2000); y = pd.Series(np.random.default_rng(2).integers(0, 2, len(df)))
    pred = np.where(df["Gender"] == "Man", 1, 0)  # sélectionne uniquement les hommes
    summ = fa.summarize_disparities(y, pred, fa.build_sensitive_frame(df)).set_index("attribut")
    assert summ.loc["Gender", "fails_four_fifths"] and summ.loc["Gender", "demographic_parity_ratio"] == 0
    assert not summ.loc["Age", "fails_four_fifths"]


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        fa.compute_group_metrics([0, 1], [0], fa.build_sensitive_frame(_frame(2)))


def test_small_groups_flagged():
    df = _frame(100); df.loc[:1, "Gender"] = "NonBinary"
    y = pd.Series(np.random.default_rng(3).integers(0, 2, len(df)))
    summ = fa.summarize_disparities(y, y, fa.build_sensitive_frame(df)).set_index("attribut")
    assert summ.loc["Gender", "small_groups"]


def test_prepare_dataframe_cleans():
    raw = pd.DataFrame({"Unnamed: 0": [0, 1, 2], "YearsCode": [5, 5, 5], "YearsCodePro": [9, 9, 2],
                        "HaveWorkedWith": [None, None, "x"], "Employed": [0, 0, 1]})
    out = fa.prepare_dataframe(raw)
    assert "Unnamed: 0" not in out.columns and (out["YearsCodePro"] <= out["YearsCode"]).all() and len(out) == 2
