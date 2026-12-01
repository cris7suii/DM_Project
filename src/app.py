"""Application Streamlit — Démonstrateur Didactique d'Employabilité des Candidats.

Lancer depuis la racine du projet :  streamlit run src/app.py
Prérequis : avoir exécuté les notebooks 01 -> 03 (génère models/best_model.pkl, results.csv, ...).
"""
import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "src"))          # nécessaire pour désérialiser split_techs / _log1p
import features  # noqa: E402,F401
from artifacts import ArtifactLoadError, load_model_and_meta, load_result_csv  # noqa: E402
from candidate import decision_margin_text, deterministic_rule_summary, validate_candidate  # noqa: E402
from explain import (  # noqa: E402
    explain_pipeline, global_importance, key_tech_share, shap_available, top_contributions,
)
from simulation import build_html  # noqa: E402
from simulation_v2 import PERSONAS, _fit_simulation_models, render_simulation  # noqa: E402
from theme import (  # noqa: E402
    badge, ethical_card, hero, inject_theme, metric_cards,
    page_header, pipeline, result_card, warning_card,
)

KEY_TECHS = [
    "Microsoft SQL Server", "npm", "jQuery", "TypeScript", "MongoDB",
    "SQLite", "Bash/Shell", "Node.js", "C#", "Java"
]

st.set_page_config(
    page_title="EmployML · Classification & Analyse d'Employabilité",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_theme()


@st.cache_resource
def load_artifacts():
    return load_model_and_meta(ROOT / "models")


@st.cache_data
def load_csv(name):
    return load_result_csv(ROOT / "models", name)


@st.cache_data
def load_json(name):
    path = ROOT / "models" / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


try:
    model, meta = load_artifacts()
except ArtifactLoadError as exc:
    st.error(f"⚠️ Impossible de charger les artefacts du modèle : {exc}")
    st.info("Exécutez les notebooks 01 → 02 → 03 dans un environnement compatible, puis relancez l'application.")
    st.stop()

tabs = st.tabs([
    "🏠 Accueil",
    "🔮 Inférence & Prédiction",
    "📊 Benchmarking & Performance",
    "🎛️ Tuning & Optimisation",
    "🔎 Analyse d'Ablations",
    "⚖️ Équité & IA Responsable",
    "🧠 Explicabilité SHAP",
    "🧪 Laboratoire de Simulation",
    "🛠️ Encodage & Imputation",
    "ℹ️ Architecture & À propos"
])

# ------------------------------------------------------------------ 🏠 Accueil
with tabs[0]:
    left, right = st.columns([3, 2], gap="large")
    with left:
        hero(
            eyebrow="Projet Académique · Data Mining & Machine Learning",
            line1="Prédire l'employabilité",
            line2="à partir du profil des candidats.",
            copy="Plateforme d'exploration et d'audit algorithmique appliquée au jeu de données "
                 "Kaggle « 70k+ Job Applicants Data » (73 462 profils). Analyse comparative de modèles "
                 "de Machine Learning classique et mise en lumière des biais déterministes sous-jacents."
        )
    with right:
        warning_card(
            title="Découverte Majeure : Règle Déterministe Cachée",
            text="L'audit approfondi (notebook 03) révèle que la cible « Employed » est une fonction logique "
                 "exacte : un candidat est classé 1 si et seulement s'il maîtrise au moins 3 technologies "
                 "clés parmi 10. Les performances parfaites proviennent de cette règle et non d'une véritable mesure d'employabilité."
        )

    st.write("")
    res_home = load_csv("results.csv")
    n_models = len(res_home) if res_home is not None else 6
    metric_cards([
        {"icon": "🏆", "value": meta.get("champion", "Linear SVC"), "label": "Modèle Champion", "hint": "Sélectionné sur F1-macro (3 plis)", "tone": "violet"},
        {"icon": "🗄️", "value": f'{meta.get("n_train", 58766):,}'.replace(",", " "), "label": "Candidats en Entraînement", "hint": "Split stratifié 80/20", "tone": "indigo"},
        {"icon": "👥", "value": f'{meta.get("target_rate", 0.536):.1%}', "label": "Taux d'Emploi Cible", "hint": "Classe majoritaire (Employed)", "tone": "green"},
        {"icon": "🧠", "value": str(n_models), "label": "Algorithmes Évalués", "hint": "ML classique scikit-learn", "tone": "cyan"},
    ])
    
    st.write("")
    pipeline([
        ("Nettoyage & EDA", "Gestion des valeurs manquantes, doublons et corrections d'incohérences"),
        ("Prétraitement", "Pipelines scikit-learn : encodage One-Hot, scaling et multi-hot 40 techs"),
        ("Optimisation", "GridSearchCV avec 3 plis stratifiés sur sous-échantillon représentatif"),
        ("Évaluation & Éthique", "Ablations multivariées, audit d'équité et explicabilité des décisions"),
    ])

# ------------------------------------------------------------------ 🔮 Prédiction
with tabs[1]:
    page_header(
        eyebrow="Inférence en Temps Réel",
        title="Simulateur de Profil & Prédiction du Candidat",
        description="Configurez les caractéristiques d'un profil pour observer la prédiction générée par le modèle champion."
    )
    
    form_col, res_col = st.columns([3, 2], gap="large")
    
    with form_col:
        with st.form("profil_candidat"):
            st.markdown("##### 👤 1. Identité & Profil Démographique")
            col_id1, col_id2, col_id3 = st.columns(3)
            age = col_id1.selectbox("Tranche d'âge", ["<35", ">35"], help="Âge du candidat")
            gender = col_id2.selectbox("Genre", ["Man", "Woman", "NonBinary"], help="Genre déclaré")
            country = col_id3.selectbox(
                "Pays de résidence",
                meta["countries"],
                index=meta["countries"].index("Germany") if "Germany" in meta["countries"] else 0,
                help="Pays du candidat (les pays rares sont regroupés)"
            )

            st.markdown("##### 🎓 2. Formation & Expérience Professionnelle")
            col_exp1, col_exp2, col_exp3 = st.columns(3)
            edlevel = col_exp1.selectbox("Niveau d'études", ["Undergraduate", "Master", "PhD", "NoHigherEd", "Other"])
            mainbranch = col_exp2.selectbox("Type d'activité", ["Dev", "NotDev"], help="Développeur professionnel ou profil transverse")
            employment = col_exp3.selectbox("Statut Employment déclaratif", [1, 0], help="Indicateur d'emploi brut du questionnaire")

            col_sal1, col_sal2, col_sal3 = st.columns(3)
            years_code = col_sal1.number_input("Années de pratique du code", 0, 50, 10)
            years_pro = col_sal2.number_input("Années d'expérience professionnelle", 0, 50, 5)
            salary = col_sal3.number_input("Dernier salaire annuel (USD)", 1000, 500000, 65000, step=2500)

            st.markdown("##### 💻 3. Stack Technique & Compétences Clés")
            techs = st.multiselect(
                "Technologies maîtrisées (parmi les 40 les plus fréquentes)",
                meta["technologies"],
                default=["Python", "Git", "TypeScript"],
                help="Sélectionnez les technologies du candidat. Certaines font partie de la liste clé."
            )
            others = st.number_input("Nombre d'autres technologies maîtrisées (hors liste)", 0, 100, 3)

            st.markdown("##### 🛡️ 4. Facteurs d'Inclusion & Diversité")
            col_eq1, col_eq2 = st.columns(2)
            mental = col_eq1.selectbox("Santé mentale (déclaration)", ["No", "Yes"], help="Variable sensible présente dans le dataset")
            access = col_eq2.selectbox("Accessibilité / Handicap", ["No", "Yes"], help="Besoin d'aménagements d'accessibilité")

            st.write("")
            submit = st.form_submit_button("✨ Calculer la Prédiction & Diagnostiquer")

    with res_col:
        if submit:
            validation_errors = validate_candidate(years_code, years_pro, float(salary), techs)
            if validation_errors:
                for error in validation_errors:
                    st.error(error)
                st.stop()

            effective_years_pro = years_pro
            total_skills = len(techs) + int(others)
            
            row = pd.DataFrame([{
                "Age": age,
                "Accessibility": access,
                "EdLevel": edlevel,
                "Employment": employment,
                "Gender": gender,
                "MentalHealth": mental,
                "MainBranch": mainbranch,
                "YearsCode": years_code,
                "YearsCodePro": effective_years_pro,
                "Country": country,
                "PreviousSalary": float(salary),
                "HaveWorkedWith": ";".join(techs),
                "ComputerSkills": total_skills,
            }])
            
            pred = int(model.predict(row)[0])
            clf = model.named_steps["clf"]
            
            proba = None
            score_text = ""
            if hasattr(clf, "predict_proba"):
                proba = float(model.predict_proba(row)[0, 1])
                score_text = f"Probabilité estimée : <strong>{proba:.1%}</strong>"
            elif hasattr(model, "decision_function"):
                dist = float(model.decision_function(row)[0])
                score_text = decision_margin_text(dist)

            rule_summary = deterministic_rule_summary(techs)
            key_techs_present = rule_summary["key_techs"]
            result_card(pred, score_text, proba, key_techs_found=key_techs_present)

            st.markdown("##### Profil analysé")
            summary_cols = st.columns(3)
            summary_cols[0].metric("Expérience", f"{years_code} ans", f"{effective_years_pro} ans pro")
            summary_cols[1].metric("Technologies déclarées", len(techs) + int(others), f"{rule_summary['count']}/10 clés")
            summary_cols[2].metric("Règle du jeu de données", "Atteinte" if rule_summary["rule_met"] else "Non atteinte", "seuil : 3 technologies clés")

            # Export pédagogique du diagnostic reproduit par le modèle.
            audit_report = {
                "system": "EmployML Data Mining Governance Platform",
                "model_champion": meta.get("champion", "Linear SVC"),
                "candidate_profile": {
                    "age": age, "gender": gender, "country": country,
                    "education": edlevel, "branch": mainbranch,
                    "years_coding": years_code, "years_pro": effective_years_pro,
                    "previous_salary_usd": float(salary),
                    "technologies": techs, "other_skills": int(others),
                    "mental_health_declaration": mental, "accessibility": access
                },
                "audit_verdict": {
                    "classification": pred,
                    "label": "Employed (1)" if pred == 1 else "Not Employed (0)",
                    "hyperplane_distance": round(float(model.decision_function(row)[0]), 4) if hasattr(model, "decision_function") else None,
                    "calibrated_probability": round(proba, 4) if proba is not None else None,
                    "score_notice": "Linear SVC margin; not a calibrated probability" if proba is None else None,
                    "key_techs_detected": key_techs_present,
                    "key_techs_count": len(key_techs_present),
                    "deterministic_rule_met": len(key_techs_present) >= 3
                },
                "usage_notice": "Sortie académique : la cible est déterministe à partir de technologies déclarées. Ne pas utiliser pour une décision RH."
            }

            st.download_button(
                label="📥 Exporter le diagnostic pédagogique du candidat (JSON)",
                data=json.dumps(audit_report, indent=2, ensure_ascii=False),
                file_name=f"audit_candidat_{country.lower()}_{pred}.json",
                mime="application/json"
            )

            st.caption(
                "ℹ️ **Note académique** : Cette prédiction reflète la reproduction d'une règle synthétique "
                "sur les technologies déclarées et ne saurait constituer une évaluation humaine de compétence."
            )
        else:
            st.info(
                "👈 Ajustez les paramètres du candidat dans le formulaire de gauche, "
                "puis cliquez sur **« ✨ Calculer la Prédiction & Diagnostiquer »**."
            )

# ------------------------------------------------------------------ 📊 Performance
with tabs[2]:
    page_header(
        eyebrow="Benchmarking des Algorithmes",
        title="Comparaison Multi-Modèles sur le Jeu de Test",
        description="Résultats comparés des architectures de classification (dont AdaBoost et XGBoost) évaluées sur des données jamais vues lors de l'entraînement."
    )
    
    res = load_csv("results.csv")
    if res is not None:
        champ_row = res.sort_values(by="F1 macro", ascending=False).iloc[0]
        base_row = res[res["Modèle"].str.contains("Zero-R", case=False, na=False)]
        base_f1 = base_row["F1 macro"].values[0] if not base_row.empty else 0.3490
        gain_f1 = (champ_row["F1 macro"] - base_f1) * 100
        
        col_m1, col_m2, col_m3 = st.columns(3)
        col_m1.metric("Modèle Champion", champ_row["Modèle"], f"F1: {champ_row['F1 macro']:.4f}")
        col_m2.metric("Baseline (Zero-R)", f"{base_f1:.4f}", "Seuil d'utilité")
        col_m3.metric("Gain Absolu vs Baseline", f"+{gain_f1:.1f} pts", "F1-score")

        st.write("")
        t_col, c_col = st.columns([3, 2], gap="large")
        with t_col:
            st.markdown("##### Tableau des Performances (Test Set)")
            st.dataframe(res.round(4), width="stretch", hide_index=True)
            st.caption("Critère officiel de sélection : **F1-macro en validation croisée 3 plis** (pour éviter tout surapprentissage du test set).")
        with c_col:
            st.markdown("##### Comparatif F1-macro vs Accuracy")
            chart_data = res.set_index("Modèle")[["F1 macro", "Accuracy"]]
            st.bar_chart(chart_data, color=["#6366F1", "#06B6D4"])

        if res["F1 macro"].max() > 0.99:
            st.write("")
            warning_card(
                title="Performance Parfaite (≈ 100 %) : Explication de la Fuite Déterministe",
                text="Les modèles linéaires (Linear SVC) et arborescents retrouvent exactement la partition "
                     "logique induite par les colonnes de technologies. Ce résultat illustre un biais fréquent "
                     "dans les jeux de données synthétiques Kaggle."
            )

    st.write("")
    diag_col, prof_col = st.columns(2, gap="large")
    with diag_col:
        diag = load_csv("diagnostic.csv")
        if diag is not None:
            st.markdown("##### 🎯 Diagnostic de la Règle : Nombre de Clés vs % Employé")
            st.dataframe(diag, width="stretch", hide_index=True)
            st.caption("Bascule nette : dès 3 technologies clés maîtrisées, le taux d'emploi passe instantanément à 100 %.")
            
    with prof_col:
        prof = load_csv("profile_only_results.csv")
        if prof is not None:
            st.markdown("##### 📉 Performance Réelle : Profil Seul (Sans Technologies)")
            st.dataframe(prof.round(4), width="stretch", hide_index=True)
            st.caption("Sans les technologies, tous les algorithmes s'effondrent à ≈ 57 % (niveau du hasard biaisé de la baseline Zero-R à 53.6 %).")

# ------------------------------------------------------------------ 🎛️ Tuning
with tabs[3]:
    page_header(
        eyebrow="Optimisation des Hyperparamètres",
        title="Tuning des Modèles (AdaBoost, XGBoost…)",
        description="Recherche en grille (GridSearchCV, 3 plis stratifiés, score F1-macro) menée dans le notebook 03."
    )
    tun = load_csv("tuning_results.csv")
    best_p = load_json("best_params.json") or {}
    if tun is None:
        st.info("Fichier `models/tuning_results.csv` introuvable : exécutez la dernière version du notebook 03 "
                "(AdaBoost, XGBoost…) pour le générer.")
    else:
        names = sorted(tun["Modèle"].unique(), key=lambda m: (m not in ("AdaBoost", "XGBoost"), m))
        choice = st.selectbox("Modèle à examiner :", names, index=0)
        sub = tun[tun["Modèle"] == choice].sort_values("F1-macro CV", ascending=False).reset_index(drop=True)
        metric_cards([
            {"icon": "🔢", "value": str(len(sub)), "label": "Combinaisons testées", "hint": "Grille complète", "tone": "indigo"},
            {"icon": "🏆", "value": f'{sub["F1-macro CV"].max():.4f}', "label": "Meilleur F1-macro (CV)", "hint": "Combinaison retenue", "tone": "green"},
            {"icon": "📉", "value": f'{sub["F1-macro CV"].min():.4f}', "label": "Pire F1-macro (CV)", "hint": "Sensibilité au réglage", "tone": "cyan"},
        ])
        st.write("")
        if choice in best_p:
            st.success("Meilleurs hyperparamètres : " + ", ".join(
                f"**{k.replace('clf__', '').replace('estimator__', 'souche_')}** = {v}" for k, v in best_p[choice].items()))
        t_col, c_col = st.columns([3, 2], gap="large")
        with t_col:
            st.dataframe(sub[["Rang", "Paramètres", "F1-macro CV"]].round(4), width="stretch", hide_index=True)
        with c_col:
            st.caption("10 meilleures combinaisons")
            st.bar_chart(sub.head(10).set_index("Paramètres")["F1-macro CV"], color=["#6366F1"])
        st.markdown("##### Meilleur score de validation croisée par modèle")
        st.bar_chart(tun.groupby("Modèle")["F1-macro CV"].max().sort_values(), color=["#06B6D4"])
        st.caption("Le réglage se fait sur un sous-échantillon de 20 000 lignes ; le meilleur jeu d'hyperparamètres est "
                   "ensuite ré-entraîné sur tout le train. Les onglets 🧪 Simulation → AdaBoost / XGBoost permettent de "
                   "rejouer un mini-réglage en direct.")

# ------------------------------------------------------------------ 🔎 Ablations
with tabs[4]:
    page_header(
        eyebrow="Analyse d'Importance & Robustesse",
        title="Étude d'Ablations : D'où Vient la Performance ?",
        description="Mesure de l'impact causé par le retrait progressif de sous-ensembles de caractéristiques sur le score F1-macro."
    )
    
    ab = load_csv("ablation.csv")
    if ab is not None:
        t_col, c_col = st.columns([3, 2], gap="large")
        with t_col:
            st.markdown("##### Scénarios d'Ablation Testés")
            st.dataframe(ab.round(4), width="stretch", hide_index=True)
            st.caption("Le retrait de `HaveWorkedWith` provoque une chute immédiate de plus de 42 points de F1-macro.")
        with c_col:
            st.markdown("##### Chute de Performance par Scénario")
            st.bar_chart(ab.set_index("Scénario")[["F1 macro"]], color=["#8B5CF6"])
            
        st.write("")
        st.markdown(
            "> **Enseignement méthodologique** : L'expérience d'ablation prouve que ni les diplômes, "
            "ni le salaire, ni l'expérience professionnelle n'expliquent la cible. Tout le pouvoir "
            "prédictif est concentré dans les chaînes textuelles de technologies."
        )

# ------------------------------------------------------------------ ⚖️ Équité
with tabs[5]:
    page_header(
        eyebrow="Éthique & Audit Algorithmique",
        title="Audit d'Équité par Attribut Sensible",
        description="Évaluation de la parité démographique et de l'égalité des chances sur le genre, l'âge, la santé mentale et le handicap."
    )
    
    ethical_card(
        title="Corrélation n'est pas Qualification",
        text="Les disparités observées entre sous-groupes démographiques découlent des déséquilibres "
             "de représentation dans les technologies déclarées. Un modèle d'aide au recrutement basé sur "
             "ces données reproduirait et amplifierait ces disparités de manière injustifiée."
    )
    
    fair = load_csv("fairness.csv")
    if fair is not None:
        st.markdown("##### Métriques d'Équité Détaillées par Sous-Groupe")
        st.dataframe(fair.round(3), width="stretch", hide_index=True)
        st.caption("`taux prédit` = taux de sélection positive ; `TPR` = True Positive Rate (Rappel) ; `FPR` = False Positive Rate.")
        attribute = st.selectbox("Comparer les taux par attribut", sorted(fair["attribut"].dropna().unique()), key="fairness_attribute")
        subgroup = fair[fair["attribut"] == attribute].copy()
        subgroup = subgroup.set_index("level_1")
        st.bar_chart(subgroup[["taux réel", "taux prédit"]], color=["#06B6D4", "#8B5CF6"])
        st.caption(
            f"Effectifs disponibles : {int(subgroup['n'].sum()):,}. Les écarts de taux décrivent l'étiquette et sa reproduction ; "
            "ils ne démontrent pas qu'un système de recrutement serait équitable."
        )

# ------------------------------------------------------------------ 🧠 Explicabilité SHAP
def _persona_row(p: dict) -> pd.DataFrame:
    return pd.DataFrame([{
        "Age": p["Age"], "Accessibility": p["Accessibility"], "EdLevel": p["EdLevel"],
        "Employment": p["Employment"], "Gender": p["Gender"], "MentalHealth": p["MentalHealth"],
        "MainBranch": p["MainBranch"], "YearsCode": int(p["YearsCode"]), "YearsCodePro": int(p["YearsCodePro"]),
        "Country": p["Country"], "PreviousSalary": float(p["PreviousSalary"]),
        "HaveWorkedWith": ";".join(p["techs"]), "ComputerSkills": len(p["techs"]) + int(p["n_other"]),
    }])


def _bar_chart_figure(labels, values, colors, xlabel):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6), facecolor="#0f172a")
    ax.set_facecolor("#0b1329")
    ax.barh(range(len(values)), values[::-1], color=colors[::-1], alpha=0.92)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels[::-1], color="#cbd5e1", fontsize=8)
    ax.axvline(0, color="white", lw=0.6, alpha=0.5)
    ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=8)
    ax.tick_params(colors="#94a3b8", labelsize=8)
    ax.spines[:].set_color("#334155")
    fig.tight_layout(pad=0.4)
    return fig


with tabs[6]:
    page_header(
        eyebrow="Explicabilité (XAI) · Valeurs de Shapley",
        title="Explicabilité SHAP des Décisions",
        description="Contribution de chaque variable à la décision d'un candidat (SHAP) et importance globale du modèle."
    )
    if not shap_available():
        st.warning("Le paquet `shap` n'est pas installé : `pip install shap` (il figure dans requirements.txt).")
    else:
        model_options = {
            "Linear SVC (champion de la simulation)": "svc",
            "XGBoost": "xgb",
            "Random Forest": "rf",
            "Arbre de décision": "tree",
        }
        col_s1, col_s2 = st.columns(2, gap="large")
        model_label = col_s1.selectbox("Modèle à expliquer :", list(model_options), key="shap_model")
        persona_label = col_s2.selectbox("Profil candidat :", list(PERSONAS), key="shap_persona")
        st.caption("Les modèles sont ceux de l'onglet Simulation (échantillon de travail). "
                   "L'explication est calculée à la demande pour garder l'application réactive.")

        if st.button("▶ Calculer l'explication SHAP", key="shap_run"):
            with st.spinner("Calcul des valeurs de Shapley…"):
                fitted_sim, X_tr_sim, _, X_te_sim, _ = _fit_simulation_models(True)
                pipe_sim = fitted_sim.get(model_options[model_label])
                if pipe_sim is None:
                    st.session_state["shap_result"] = {"error": "Ce modèle n'est pas disponible dans cet environnement."}
                else:
                    cand = _persona_row(PERSONAS[persona_label])
                    st.session_state["shap_result"] = {
                        "key": (model_label, persona_label),
                        "local": explain_pipeline(pipe_sim, X_tr_sim, cand),
                        "global": explain_pipeline(pipe_sim, X_tr_sim, X_te_sim.head(120)),
                    }

        result = st.session_state.get("shap_result")
        if result and "error" in result:
            st.error(result["error"])
        elif result and result.get("key") == (model_label, persona_label):
            local, glob = result["local"], result["global"]
            out = float(local["output"][0])
            share = key_tech_share(glob)
            metric_cards([
                {"icon": "🎯", "value": "Employé (1)" if out > (0.5 if local["kind"] == "tree_proba" else 0) else "Non employé (0)",
                 "label": "Décision du modèle", "hint": "Sortie : %+.3f" % out, "tone": "violet"},
                {"icon": "⚖️", "value": "%+.3f" % local["base"], "label": "Valeur de base", "hint": "Sortie moyenne (référence)", "tone": "indigo"},
                {"icon": "🔑", "value": f"{share:.0%}", "label": "Poids SHAP des 10 clés", "hint": "Part de l'importance globale", "tone": "green"},
            ])
            st.write("")
            col_l, col_g = st.columns(2, gap="large")
            with col_l:
                st.markdown("##### Pourquoi cette décision ? (contributions du candidat)")
                top = top_contributions(local, 0, 12)
                st.pyplot(_bar_chart_figure(
                    top["Variable"].tolist(), top["SHAP"].tolist(),
                    ["#10b981" if v > 0 else "#f97316" for v in top["SHAP"]],
                    "Contribution SHAP (vert : vers « employé »)"))
                st.dataframe(top.round(4), width="stretch", hide_index=True)
            with col_g:
                st.markdown("##### Importance globale (|SHAP| moyen)")
                imp = global_importance(glob, 12)
                st.pyplot(_bar_chart_figure(
                    imp["Variable"].tolist(), imp["Importance (|SHAP| moyen)"].tolist(),
                    ["#6366F1" if k else "#94a3b8" for k in imp["Technologie clé"]],
                    "Importance moyenne (indigo : technologie clé)"))
            st.markdown(
                f"> **Lecture** : base + somme des contributions = sortie du modèle. Les technologies clés de la règle "
                f"déterministe portent **{share:.0%}** de l'importance globale : SHAP confirme que le modèle retrouve "
                f"la règle « ≥ 3 technologies clés » et non une mesure d'employabilité réelle."
            )
        else:
            st.info("Choisissez un modèle et un profil, puis cliquez sur **« Calculer l'explication SHAP »**.")

# ------------------------------------------------------------------ 🧪 Simulation
with tabs[7]:
    render_simulation()

# ------------------------------------------------------------------ 🛠️ Encodage & Imputation
with tabs[8]:
    page_header(
        eyebrow="Architecture Méthodologique & Anti-Fuite",
        title="Pipeline Renforcé d'Encodage et d'Imputation",
        description="Comparaison rigoureuse entre le préprocesseur initial et l'architecture optimisée conforme aux exigences académiques."
    )

    pipeline([
        ("Nettoyage & Typage", "Suppression des index parasites, typage strict et gestion des listes semi-structurées."),
        ("Imputation Adaptative", "Médiane / KNN et capture explicite du signal informatif par MissingIndicator (MNAR)."),
        ("Encodage Hiérarchique", "OrdinalEncoder sur EdLevel/Age, binaire compact (drop='if_binary') et OHE infrequent sur Country."),
        ("Normalisation Robuste", "Transformation log1p et RobustScaler (médiane & IQR) insensibles aux salaires extrêmes."),
        ("Multi-Hot Sécurisé", "Vectorisation des technologies avec inclusion garantie des 10 technologies clés déterministes.")
    ])

    st.write("")
    sample_for_audit = pd.DataFrame([
        {"Age": "<35", "Accessibility": "No", "EdLevel": "Master", "Employment": 1,
         "Gender": "Man", "MentalHealth": "No", "MainBranch": "Dev",
         "YearsCode": 10, "YearsCodePro": 7, "Country": "France", "PreviousSalary": 75000.0,
         "HaveWorkedWith": "Python;Node.js;TypeScript;Bash/Shell;SQL;Git", "ComputerSkills": 6},
        {"Age": ">35", "Accessibility": "Yes", "EdLevel": "PhD", "Employment": 0,
         "Gender": "Woman", "MentalHealth": "Yes", "MainBranch": "NotDev",
         "YearsCode": 20, "YearsCodePro": 15, "Country": "Germany", "PreviousSalary": 150000.0,
         "HaveWorkedWith": "Java;C#;MongoDB;SQLite;npm", "ComputerSkills": 5},
        {"Age": None, "Accessibility": None, "EdLevel": None, "Employment": None,
         "Gender": None, "MentalHealth": None, "MainBranch": None,
         "YearsCode": None, "YearsCodePro": None, "Country": None, "PreviousSalary": None,
         "HaveWorkedWith": None, "ComputerSkills": None}
    ])

    col_audit1, col_audit2 = st.columns([3, 2], gap="large")
    with col_audit1:
        st.markdown("##### 📊 Matrice Comparative : Baseline vs Pipeline Renforcé")
        cmp_df = features.compare_preprocessing_strategies(sample_for_audit)
        st.dataframe(cmp_df, width="stretch", hide_index=True)

    with col_audit2:
        warning_card(
            title="Pourquoi Renforcer l'Encodage et l'Imputation ?",
            text="1. **Préservation de l'Ordre** : 'EdLevel' possède une hiérarchie intrinsèque (PhD > Master > Undergraduate). L'encodage One-Hot classique détruit cette monotonie et gonfle la dimension.\n\n"
                 "2. **Valeurs Manquantes Informatives (MNAR)** : Dans les enquêtes socioprofessionnelles, ne pas renseigner son salaire ou sa santé mentale porte un signal prédictif capturé par `MissingIndicator`.\n\n"
                 "3. **Robustesse aux Valeurs Extrêmes** : `RobustScaler` (médiane & IQR) empêche les salaires très élevés de fausser l'hyperplan SVM par rapport à `StandardScaler`."
        )

    st.write("")
    st.markdown("##### 🔬 Simulateur Interactif des Stratégies de Prétraitement")
    st.caption("Ajustez les hyperparamètres de prétraitement pour observer en direct l'impact sur la matrice des caractéristiques générées :")

    c_p1, c_p2, c_p3 = st.columns(3)
    p_impute = c_p1.selectbox("Stratégie d'Imputation Numérique", ["median", "mean", "knn", "iterative"], index=0)
    p_ordinal = c_p2.checkbox("Activer Encodage Ordinal (EdLevel, Age)", value=True)
    p_indicator = c_p3.checkbox("Ajouter Indicateurs MissingIndicator", value=True)

    c_s1, c_s2 = st.columns(2)
    p_scaler = c_s1.selectbox("Méthode de Mise à l'Échelle", ["robust", "standard", "minmax"], index=0)
    p_guarantee = c_s2.checkbox("Garantir l'Inclusion des 10 Technologies Clés", value=True)

    test_prep = features.build_reinforced_preprocessor(
        top_k_techs=40,
        impute_num_strategy=p_impute,
        add_missing_indicator=p_indicator,
        use_ordinal=p_ordinal,
        scaler_type=p_scaler,
        guarantee_key_techs=p_guarantee
    )
    audit_res = features.inspect_preprocessor(test_prep, sample_for_audit)

    metric_cards([
        {"icon": "📐", "value": str(audit_res["n_output_features"]), "label": "Variables Générées", "hint": "Taille du vecteur transformé", "tone": "indigo"},
        {"icon": "⚡", "value": f"{audit_res['sparsity_pct']} %", "label": "Sparsité Matrice", "hint": "Taux d'éléments nuls", "tone": "emerald"},
        {"icon": "🌿", "value": str(len(audit_res["branch_counts"])), "label": "Branches Actives", "hint": "Sous-pipelines", "tone": "violet"},
        {"icon": "🔑", "value": "10 / 10", "label": "Technologies Clés", "hint": "Garanties dans vocabulaire", "tone": "amber"}
    ])

    with st.expander("🔍 Voir les variables générées par ce pipeline configuré"):
        st.write(audit_res["total_features_list"])

# ------------------------------------------------------------------ ℹ️ À propos
with tabs[9]:
    page_header(
        eyebrow="Ressources & Gouvernance",
        title="À Propos du Projet EmployML",
        description="Fiche technique, architecture logicielle et protocole expérimental."
    )
    
    st.markdown(
        badge("Python 3.11", "champion") + " " +
        badge("scikit-learn 1.5+", "champion") + " " +
        badge("pandas 2.2+", "ok") + " " +
        badge("SciPy 1.11+", "ok") + " " +
        badge("Streamlit 1.50+", "champion") + " " +
        badge("Kaggle 70k+", "ok"),
        unsafe_allow_html=True
    )
    st.write("")
    
    col_about1, col_about2 = st.columns(2, gap="large")
    with col_about1:
        st.markdown("##### 🛠️ Stack Technologique & Contraintes")
        st.markdown(
            "- **Machine Learning Classique** : Implémenté exclusivement avec Scikit-Learn (aucun Deep Learning, respect strict du cahier des charges).\n"
            "- **Préprocesseur Robuste** : `ColumnTransformer` hermétique ré-ajusté à chaque pli de validation croisée.\n"
            "- **Reproductibilité** : Fixation stricte de toutes les graines pseudo-aléatoires (`random_state=42`).\n"
            "- **Tests Automatisés** : Suite complète de tests unitaires validant l'intégrité de la simulation et des artefacts."
        )
    with col_about2:
        st.markdown("##### 🎓 Objectifs Pédagogiques du Module")
        st.markdown(
            "- **Détection des Règles Déterministes** : Identification des artefacts synthétiques dans les jeux de données ouverts.\n"
            "- **Transparence & Interprétabilité** : Décomposition visuelle des hyperplans (SVC), sphéroïdes (KNN) et arbres (CART).\n"
            "- **Sensibilisation à l'IA Responsable** : Mesure rigoureuse des biais d'équité et de représentativité.\n"
            "- **Déploiement Cloud** : Prêt pour le déploiement continu via Render (`render.yaml`)."
        )
