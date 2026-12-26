# Projet 2 — Prédiction des prix des appartements à Buenos Aires

Notebook Jupyter complet (en français) de régression appliquée à l'immobilier de Buenos Aires : du nettoyage des données brutes jusqu'à la sélection du meilleur modèle, en passant par la régression linéaire et la régularisation (Ridge et Lasso).

> **Question de recherche :** peut-on prédire avec précision le prix d'un appartement à Buenos Aires à partir de sa taille, de sa localisation et de son quartier ?

Ce dépôt contient la **traduction française** du notebook original. Seules les cellules de texte (markdown) ont été traduites : le code, ses commentaires et les noms de variables sont restés **strictement identiques** à la version anglaise.

## Contenu du notebook

| Partie | Thème | Notions abordées |
|--------|-------|------------------|
| **Leçon 1** | Chargement, nettoyage et ingénierie des variables | `glob`, `pd.concat`, filtrage `.loc[]` / `.query()`, valeurs aberrantes par quantiles, valeurs manquantes (`missingno`), multicolinéarité, fuite de données, fonction maîtresse `clean_files()` avec `.pipe()`, encodage one-hot (`category_encoders`), `train_test_split` |
| **Leçon 2** | Régression linéaire | Modèle de référence (baseline par la moyenne), `LinearRegression`, MAE / RMSE / R², surapprentissage et sous-apprentissage, graphique prédit vs. réel, analyse des résidus |
| **Leçon 3** | Régularisation | `StandardScaler`, `Pipeline`, Ridge (L2), Lasso (L1), compromis biais-variance, `RidgeCV` / `LassoCV`, interprétation des coefficients |
| **Leçon 4** | Sélection de modèle | Fonction de métriques DRY, tableau comparatif unifié, écart de généralisation, hétéroscédasticité, parcimonie de Lasso, recommandation finale |

## Structure du dépôt

```
.
├── Project_2_Buenos_Aires_Complet_FR.ipynb   # Notebook traduit en français
├── README.md
└── data/                                     # À créer : fichiers CSV (non fournis, voir ci-dessous)
    ├── buenos-aires-real-estate-1.csv
    ├── buenos-aires-real-estate-2.csv
    └── ...
```

## Données

Les fichiers CSV **ne sont pas inclus** dans ce dépôt. Le notebook attend cinq fichiers (un par année d'annonces, 16 colonnes chacun) nommés selon le motif :

```
./data/buenos-aires-real-estate-*.csv
```

Placez-les dans un dossier `data/` à côté du notebook. Le chargement utilise `glob`, donc tout fichier respectant ce motif sera pris en compte automatiquement.

## Prérequis et installation

- Python 3.9 ou supérieur
- **scikit-learn ≥ 1.4** (le notebook utilise `root_mean_squared_error`, absent des versions plus anciennes)
- Jupyter Notebook ou JupyterLab

```bash
# Cloner le dépôt
git clone https://github.com/<votre-utilisateur>/<nom-du-depot>.git
cd <nom-du-depot>

# (Recommandé) créer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# Installer les dépendances
pip install pandas numpy matplotlib seaborn scikit-learn category_encoders missingno jupyter
```

La première cellule de code du notebook exécute aussi `%pip install` pour `category_encoders`, `missingno`, `seaborn` et `scikit-learn`.

## Utilisation

```bash
jupyter notebook Project_2_Buenos_Aires_Complet_FR.ipynb
```

Exécutez les cellules **de haut en bas** : les fonctions de nettoyage définies dans la Leçon 1 (`merged_files`, `filter_df`, `outliers_df`, `modify_cols`, `clean_files`) sont réutilisées dans les Leçons 2, 3 et 4. Un fichier `wrangle.py` séparé n'est pas nécessaire.

## Remarques

- **Reproductibilité :** toutes les séparations entraînement/test utilisent `test_size=0.2` et `random_state=42`, afin que les modèles soient comparés sur des données identiques.
- **Vidéos :** quelques cellules affichent des vidéos Vimeo via `IPython.display.VimeoVideo` ; elles nécessitent une connexion Internet.
- **QCM :** le notebook renvoie à des QCM (« Il est maintenant temps de répondre au QCM … ») qui font partie du support de cours d'origine et ne sont pas inclus ici.
- **Terminologie :** *overfitting* → surapprentissage, *underfitting* → sous-apprentissage, *data leakage* → fuite de données, *outliers* → valeurs aberrantes, *baseline* → modèle de référence, *residuals* → résidus, *cross-validation* → validation croisée.

## Auteur

Yeo Tenegnigui — Master Data Science, INPHB-IDSI (Côte d'Ivoire)
GitHub : [@yeotenegnigu](https://github.com/yeotenegnigu)
