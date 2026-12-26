# Prédiction de faillites : du JSON brut au modèle déployable

Ce projet construit une chaîne complète de machine learning qui estime la probabilité de faillite d’entreprises à partir de ratios financiers : préparation des données, modélisation sur classes déséquilibrées, comparaison de modèles, sauvegarde et prédiction par lot.

## Contenu du notebook

`Projet_5_Faillites_complet_FR.ipynb` regroupe quatre parties.

| Partie | Sujet | Notions principales |
|---|---|---|
| 1 | Préparation des données JSON | `json`, `gzip`, fonction `wrangle()`, ratio de déséquilibre |
| 2 | Classification déséquilibrée | `DummyClassifier`, régression logistique, précision, rappel, F1, ROC–AUC, PR–AUC, seuil |
| 3 | Forêt aléatoire | `class_weight="balanced"`, suréchantillonnage, validation croisée, `GridSearchCV`, importance des variables |
| 4 | Gradient Boosting | Comparaison de modèles, matrice de confusion, `pickle`, script `predictor.py` |

## Données

Placez quatre fichiers `.json` ou `.json.gz` dans le dossier `data/` : deux pour la Pologne et deux pour Taïwan.

| Pays | Variables | Identifiant | Clé des enregistrements |
|---|---|---|---|
| Pologne | `feat_1` à `feat_64` | `company_id` | `data` |
| Taïwan | `feat_1` à `feat_95` | `id` | `observations` |

- Le nom de chaque fichier doit contenir `poland` ou `taiwan`.
- Pour chaque pays, le fichier sans cible contient `features` dans son nom. L’autre fichier contient la cible `bankrupt` (0 = non, 1 = oui).
- Les parties 2 à 4 utilisent `data/poland-bankruptcy-data-2009.json.gz`.

## Installation

Le notebook a été préparé avec Python 3.13 (d’après ses métadonnées).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install jupyter pandas numpy matplotlib scikit-learn imbalanced-learn ipywidgets
```

## Exécution

```bash
jupyter notebook Projet_5_Faillites_complet_FR.ipynb
```

Exécutez les cellules dans l’ordre depuis le dossier qui contient `data/`. La fonction `wrangle()`, définie dans la partie 1, est réutilisée ensuite. Les recherches sur grille des parties 3 et 4 sont les étapes les plus coûteuses en calcul.

## Fichiers générés

```text
.
├── Projet_5_Faillites_complet_FR.ipynb
├── data/                                  # à fournir
├── models/
│   └── poland_gradient_boosting.pkl       # généré en partie 4
├── data.py                                # généré en partie 4
└── predictor.py                           # généré en partie 4
```

La cellule qui génère `data.py` écrase tout fichier existant portant ce nom.

## Prédiction par lot

Après l’exécution de la partie 4 :

```bash
python predictor.py
```

Ou depuis un autre programme Python :

```python
from predictor import predict_bankruptcy_prob

probabilites = predict_bankruptcy_prob(
    "models/poland_gradient_boosting.pkl",
    "data/poland-bankruptcy-data-2009.json.gz",
)
print(probabilites.head())
```

La série renvoyée est indexée par le numéro de ligne, et non par `company_id`. Le modèle polonais attend les 64 variables de la Pologne et ne s’applique pas aux données de Taïwan.

Ne chargez que des fichiers `.pkl` de confiance : `pickle` peut exécuter du code arbitraire.

## Évaluation

Les faillites étant rares, l’exactitude seule est trompeuse. Le projet privilégie le **rappel** (part des faillites détectées), complété par la précision, la ROC–AUC et la PR–AUC. Le seuil de décision se règle selon le coût d’une faillite manquée par rapport à celui d’une fausse alerte.

## Limites connues

- En partie 4, `GridSearchCV` porte sur des données déjà suréchantillonnées. Des copies d’une même entreprise peuvent se trouver dans les plis d’entraînement et de validation, ce qui gonfle `best_score_` et peut fausser le choix des hyperparamètres. La correction consiste à placer `RandomOverSampler` dans un `Pipeline` d’`imblearn`.
- La partie 2 supprime les lignes incomplètes, alors que les parties 3 et 4 imputent la médiane. Leurs résultats ne sont donc pas directement comparables.
- Le tableau final de la partie 4 ne reprend pas la régression logistique de référence.
- Le choix du modèle et du seuil à partir de l’ensemble de test donne une estimation optimiste. Un ensemble de validation séparé est préférable.
