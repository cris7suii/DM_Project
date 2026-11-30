# Audit d'équité avec Fairlearn

Module : `src/fairness_audit.py` · Tests : `tests/test_fairness_audit.py` · Bibliothèque : [Fairlearn](https://fairlearn.org)

## Objectif
Vérifier que le modèle d'employabilité ne traite pas différemment les sous-groupes définis par le **genre**, l'**âge**, la **santé mentale**, l'**accessibilité** et l'**origine** (le pays, regroupé en 5 pays les plus fréquents + « Other », sert de proxy d'origine ; le jeu de données ne contient pas d'origine ethnique).

## Métriques (par sous-groupe)
| Métrique | Sens |
|---|---|
| Taux de sélection | Part de candidats prédits « employés » |
| Taux réel | Part de candidats réellement « employés » dans le groupe |
| Accuracy, TPR (rappel), FPR | Qualité des prédictions par groupe |

## Indicateurs de disparité (par attribut)
- **Parité démographique** : différence et rapport des taux de sélection entre groupes.
- **Règle des 4/5** : un rapport < 0,8 signale un impact disproportionné (`fails_four_fifths`).
- **Égalité des chances (equalized odds)** : plus grand écart de TPR ou de FPR entre groupes.
- **Écart des taux réels (`label_rate_gap`)** : sépare ce qui vient des données (étiquette) de ce qui est introduit par le modèle. Si la parité démographique est égale à cet écart et que l'égalité des chances est nulle, le modèle ne fait que **reproduire** la disparité de l'étiquette.
- **Petits groupes (`small_groups`)** : groupe de moins de 30 individus, estimations peu fiables.

## Exécution
```bash
pip install -r requirements.txt
# données brutes dans data/raw/stackoverflow_full.csv (voir README, section 2)
python src/fairness_audit.py
```
Sorties : `models/fairness_fairlearn_groups.csv` (une ligne par groupe) et `models/fairness_fairlearn_summary.csv` (une ligne par attribut).

## Lecture et limites
- Un score parfait du modèle (cf. règle déterministe du rapport) implique que les taux prédits égalent les taux réels : tout écart observé vient de l'étiquette, pas d'un apprentissage biaisé.
- Une absence d'écart statistique ne prouve pas l'absence de discrimination ; les groupes minoritaires (NonBinary, Accessibility = Yes) ont de petits effectifs.
- Le pays n'est qu'un proxy imparfait de l'origine.
