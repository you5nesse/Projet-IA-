# AgriSmart AI

Projet académique de **Smart City Environment** consacré à la surveillance des conditions agricoles et à l'aide à la décision pour l'irrigation.

Le projet combine :

- le nettoyage et l'analyse de mesures issues de capteurs ;
- la prédiction de l'état d'arrosage ;
- la prévision du volume d'eau consommé ;
- le regroupement des observations environnementales ;
- un tableau de bord interactif Streamlit.

> Les prédictions sont des outils d'aide à la décision. Elles ne remplacent pas les contrôles terrain ni une validation agronomique.

## Fonctionnalités

### Tableau de bord AgriSmart AI

L'application principale affiche :

- les indicateurs clés des capteurs ;
- l'évolution de la température, de l'humidité et de l'humidité du sol ;
- la répartition des états d'arrosage ;
- l'historique des mesures ;
- l'analyse du volume d'eau ;
- un simulateur interactif de prédiction ;
- une ambiance météo qui change selon les valeurs saisies.

L'application est disponible dans `projet_ai-main/app3.py`.

### Classification

La classification vise à prédire `WateringStatus` :

- `0` : irrigation désactivée ;
- `1` : irrigation activée.

Les variables principales sont la température, l'humidité de l'air, l'humidité du sol, la pression et l'heure. Les modèles comparés incluent la régression logistique, l'arbre de décision et la forêt aléatoire.

Les scripts et notebooks se trouvent dans `projet_ai-main/classification(watringstatut)/`.

### Régression

La régression vise à estimer `totalLitres`, c'est-à-dire le volume d'eau consommé.

Les modèles comparés sont notamment :

- la régression linéaire ;
- l'arbre de décision ;
- la forêt aléatoire ;
- le Gradient Boosting.

Les sources et résultats sont placés respectivement dans :

- `projet_ai-main/regression(Water Consumption)/`
- `projet_ai-main/regression_results(Water Consumption)/`

### Clustering

Le clustering regroupe les observations selon leurs caractéristiques environnementales, sans utiliser `WateringStatus`.

Les variables utilisées sont :

- `temp` ;
- `hum` ;
- `moistureLevel` ;
- `pres`.

Le projet teste K-Means et, de façon facultative, DBSCAN. La méthode Elbow, le Silhouette Score et une projection PCA permettent d'étudier les résultats.

Les scripts sont disponibles dans `projet_ai-main/Clustring/`.

## Structure du dépôt

```text
projet_ai/
├── dataset/
│   ├── export_2023-12-31-23-00_to_2026-11-14-22-59.csv
│   ├── dataset_cleaned.csv
│   ├── classification_data.csv
│   ├── clustering_data.csv
│   ├── clustering_results.csv
│   ├── feature_engineered.csv
│   └── feature_engineered.parquet
├── projet_ai-main/
│   ├── app3.py                       # Application Streamlit principale
│   ├── assets/                       # Images météo
│   ├── Data_Cleaning_corrige.py      # Nettoyage des données
│   ├── representation_data.py        # Exploration et visualisations
│   ├── classification(watringstatut)/ # Classification supervisée
│   ├── Clustring/                    # Application et script de clustering
│   ├── classification_results(watringstatut)/ # Modèle de classification
│   ├── regression(Water Consumption)/       # Régression supervisée
│   └── regression_results(Water Consumption)/ # Modèle et résultats de régression
└── README.md
```

## Jeux de données

Les principaux jeux de données sont présents dans `dataset/` :

| Fichier | Rôle |
|---|---|
| `export_*.csv` | Export brut des mesures |
| `dataset_cleaned.csv` | Dataset nettoyé |
| `classification_data.csv` | Données préparées pour la classification |
| `clustering_data.csv` | Variables utilisées pour le clustering |
| `clustering_results.csv` | Résultats du clustering |
| `feature_engineered.csv` | Dataset enrichi |
| `feature_engineered.parquet` | Version Parquet du dataset enrichi |

Plusieurs fichiers volumineux peuvent être suivis via Git LFS. Sur une installation neuve, installer Git LFS puis récupérer les contenus avec :

```powershell
git lfs install
git lfs pull
```

## Installation

Prérequis :

- Python 3.10 ou supérieur ;
- pip ;
- Git LFS pour les fichiers volumineux.

Depuis la racine du dépôt, créer et activer un environnement virtuel sous Windows :

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Installer les dépendances principales :

```powershell
python -m pip install --upgrade pip
python -m pip install pandas numpy matplotlib seaborn plotly scikit-learn streamlit joblib
```

## Lancer le tableau de bord

Depuis la racine du dépôt :

```powershell
streamlit run .\projet_ai-main\app3.py
```

Puis ouvrir l'adresse indiquée par Streamlit, généralement `http://localhost:8501`.

Le tableau de bord recherche automatiquement les données dans `dataset/` ou à proximité de `app3.py`. Les modèles sauvegardés sont chargés depuis les dossiers `classification_results(watringstatut)/` et `regression_results(Water Consumption)/`.

## Exécuter les analyses

### Régression

Depuis la racine du dépôt :

```powershell
python ".\projet_ai-main\regression(Water Consumption)\regression(1).py" --data ".\dataset\dataset_cleaned.csv"
```

Le script entraîne plusieurs modèles, compare leurs métriques et sauvegarde le meilleur modèle ainsi que les graphiques dans `projet_ai-main/regression_results(Water Consumption)/`.

### Classification

Ouvrir le notebook `projet_ai-main/classification(watringstatut)/04_Classification.ipynb` dans Jupyter ou VS Code. Vérifier que `DATA_PATH` pointe vers `classification_data.csv`, puis exécuter les cellules dans l'ordre.

Le notebook sauvegarde le meilleur pipeline dans `classification_results(watringstatut)/best_classification_model.joblib`.

### Clustering

L'application interactive peut être lancée avec :

```powershell
streamlit run .\projet_ai-main\Clustring\app_clustering.py
```

Cette page permet d'importer un fichier CSV contenant `temp`, `hum`, `moistureLevel` et `pres`. Une fois ces données chargées, elle calcule les indicateurs Elbow et Silhouette, entraîne K-Means et affiche les clusters par PCA.

## Pipeline de données

1. Chargement du fichier CSV brut.
2. Inspection des colonnes, des types et des valeurs manquantes.
3. Suppression des doublons.
4. Conversion des mesures en valeurs numériques.
5. Élimination ou traitement des valeurs invalides.
6. Création des variables dérivées utiles aux modèles.
7. Séparation entre entraînement et test pour les tâches supervisées.
8. Prétraitement par imputation médiane et normalisation lorsque nécessaire.
9. Entraînement, comparaison et sauvegarde des meilleurs modèles.
10. Visualisation des résultats dans Streamlit ou les graphiques générés.

## Technologies

- Python ;
- Pandas et NumPy ;
- Scikit-learn ;
- Matplotlib et Seaborn ;
- Plotly ;
- Streamlit ;
- Joblib ;
- Jupyter Notebooks ;
- Git LFS.

## Modèles disponibles

Les artefacts suivants peuvent être utilisés par les applications :

- `projet_ai-main/classification_results(watringstatut)/best_classification_model.joblib`
- `projet_ai-main/regression_results(Water Consumption)/best_regression_model.joblib`

Le modèle de clustering n'est pas actuellement intégré de manière permanente au tableau de bord principal.

## Limites et précautions

- Les données peuvent contenir des codes de panne ou des valeurs aberrantes.
- Une séparation aléatoire peut surestimer les performances lorsque les observations sont très proches dans le temps.
- Les résultats doivent être testés sur des données plus récentes avant toute utilisation réelle.
- Le tableau de bord contient aussi des simulations pédagogiques si un modèle sauvegardé est absent ou incompatible.
- La pression du simulateur doit être cohérente avec les plages utilisées lors de l'entraînement.

## Contributions

Pour contribuer :

1. Créer une branche dédiée.
2. Ajouter ou modifier les scripts/notebooks concernés.
3. Vérifier que les commandes documentées fonctionnent sur les jeux de données disponibles.
4. Ne pas enregistrer de données sensibles ou personnelles.
5. Ouvrir une pull request avec une description concise des changements.
