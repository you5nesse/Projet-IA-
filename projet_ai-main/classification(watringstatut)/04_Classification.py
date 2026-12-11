# %% [markdown]
# # 04 – Classification : Prédiction de l'état d'irrigation
#
# **Projet : Smart City Environment – AI-Based Smart Irrigation**
#
# Objectif : entraîner et comparer des modèles capables de prédire `WateringStatus` à partir des mesures des capteurs.
#
# - `0` : irrigation désactivée
# - `1` : irrigation activée
#
# **Modifications de cette version :**
# - les variables `month`, `day_of_week` et `is_weekend` ne sont plus utilisées ;
# - les valeurs d'erreur des capteurs (`temp = 182.64`, `hum = 100`, `pres = -125.1`, ...) sont retirées avant l'entraînement ;
# - le chemin du fichier est relatif (le projet fonctionne sur n'importe quelle machine).

# %% [markdown]
# ## 1. Importer les bibliothèques

# %%
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

print("Bibliothèques importées avec succès !")

# %% [markdown]
# ## 2. Charger le dataset
#
# Place `classification_data.csv` dans le même dossier que ce notebook, ou modifie `DATA_PATH`.
#
# `SAMPLE_FRAC` permet d'accélérer l'entraînement (le fichier contient plus de 1,5 million de lignes). Mets `None` pour utiliser toutes les données.

# %%
DATA_PATH = "classification_data.csv"

SAMPLE_FRAC = None   # ex. 0.25 pour utiliser 25 % des données

df = pd.read_csv(DATA_PATH)

print("Dataset chargé avec succès !")
print("Dimensions :", df.shape)
print(df.head())

# %% [markdown]
# ## 3. Explorer les données

# %%
print("Colonnes :")
print(df.columns.tolist())

print("\nInformations générales :")
df.info()

print("\nValeurs manquantes :")
print(df.isnull().sum().to_frame("Valeurs manquantes"))

# %%
if "WateringStatus" not in df.columns:
    raise ValueError("La colonne 'WateringStatus' est absente du fichier.")

print("Distribution de la cible (valeurs incluses) :")
print(df["WateringStatus"].value_counts(dropna=False))

plt.figure(figsize=(6, 4))
sns.countplot(data=df, x="WateringStatus")
plt.title("Distribution de WateringStatus")
plt.xlabel("État d'irrigation")
plt.ylabel("Nombre d'observations")
plt.show()

# %% [markdown]
# ## 4. Préparer la cible et nettoyer les données
#
# **Cible :** on conserve uniquement les lignes dont `WateringStatus` vaut 0 ou 1. Toute autre valeur (par exemple `251`) est mise à l'écart.
#
# **Nettoyage des capteurs :** le fichier contient des valeurs d'erreur qui se répètent exactement (`temp = 182.64`, `hum = 100`, `pres = -125.1`) et des valeurs impossibles pour `moistureLevel`. Ce sont des pannes de capteur, pas des mesures. Si on les garde, le modèle apprend ces codes d'erreur au lieu de la vraie relation entre le climat et l'irrigation.

# %%
df_model = df[df["WateringStatus"].isin([0, 1])].copy()

print("Dimensions après sélection des classes 0 et 1 :", df_model.shape)
print(df_model["WateringStatus"].value_counts())

# %%
CLEAN_SENSOR_ERRORS = True

if CLEAN_SENSOR_ERRORS:
    valid = (
        df_model["temp"].between(5, 60)
        & df_model["hum"].between(1, 99.9)           # 100 % = code d'erreur
        & df_model["pres"].between(900, 1100)         # -125.1 = code d'erreur
        & df_model["moistureLevel"].between(0, 1024)  # plage du capteur analogique
    )
    print(f"Lignes retirées (pannes capteurs) : {(~valid).sum()} sur {len(df_model)} ({(~valid).mean():.1%})")
    df_model = df_model[valid].copy()

print("Dimensions après nettoyage :", df_model.shape)
print(df_model["WateringStatus"].value_counts())

if SAMPLE_FRAC:
    df_model = df_model.groupby("WateringStatus", group_keys=False).sample(
        frac=SAMPLE_FRAC, random_state=42
    )
    print("Dimensions après échantillonnage :", df_model.shape)

# %% [markdown]
# ## 5. Choisir les variables explicatives
#
# On utilise les mesures des capteurs et l'heure. Les variables `month`, `day_of_week` et `is_weekend` sont **supprimées** : la quasi-totalité des irrigations du fichier se situe en juillet, donc le mois faisait apprendre au modèle la période de collecte plutôt qu'une règle d'irrigation.

# %%
candidate_features = [
    "temp", "hum", "moistureLevel", "pres",
    "hour", "hour_sin", "hour_cos"
]

feature_columns = [col for col in candidate_features if col in df_model.columns]

if not feature_columns:
    raise ValueError(
        "Aucune variable attendue n'a été trouvée. Vérifie les colonnes du fichier "
        "et adapte candidate_features."
    )

X = df_model[feature_columns].copy()
y = df_model["WateringStatus"].astype(int)

X = X.apply(pd.to_numeric, errors="coerce")

print("Variables utilisées :", feature_columns)
print("Dimensions de X :", X.shape)
print("Dimensions de y :", y.shape)
print(X.head())

# %% [markdown]
# ## 6. Diviser les données en Train et Test
#
# `stratify=y` conserve la proportion des deux classes dans les deux ensembles.
#
# Les lignes ne contiennent pas de colonne de date : une séparation chronologique n'est donc pas possible ici. Les mesures proches dans le temps se ressemblent, donc les scores du test peuvent être un peu optimistes.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("X_train :", X_train.shape)
print("X_test  :", X_test.shape)
print("\nRépartition des classes dans y_train :")
print(y_train.value_counts(normalize=True))
print("\nRépartition des classes dans y_test :")
print(y_test.value_counts(normalize=True))

# %% [markdown]
# ## 7. Construire les pipelines de prétraitement
#
# - Les valeurs manquantes sont remplacées par la médiane, calculée uniquement sur les données d'entraînement.
# - La normalisation est appliquée à la régression logistique.
# - Les arbres de décision et Random Forest n'ont pas besoin de normalisation.

# %%
linear_preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

tree_preprocessor = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

# %% [markdown]
# ## 8. Entraîner les modèles
#
# `class_weight="balanced"` aide les modèles à tenir compte du déséquilibre entre les classes. Le Random Forest est limité (`max_depth`, `min_samples_leaf`) pour éviter qu'il mémorise les données et pour garder un fichier `.joblib` de taille raisonnable.

# %%
models = {
    "Logistic Regression": Pipeline(steps=[
        ("preprocessing", linear_preprocessor),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ]),
    "Decision Tree": Pipeline(steps=[
        ("preprocessing", tree_preprocessor),
        ("model", DecisionTreeClassifier(
            class_weight="balanced", random_state=42,
            max_depth=10, min_samples_leaf=20
        ))
    ]),
    "Random Forest": Pipeline(steps=[
        ("preprocessing", tree_preprocessor),
        ("model", RandomForestClassifier(
            n_estimators=100, max_depth=12, min_samples_leaf=20,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])
}

for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"{name} : entraînement terminé")

# %% [markdown]
# ## 9. Évaluer et comparer les modèles
#
# L'accuracy seule est trompeuse quand une classe est beaucoup plus fréquente. On regarde aussi la précision, le rappel et le F1-score de la classe `1`.

# %%
results = []

for name, model in models.items():
    y_pred = model.predict(X_test)
    results.append({
        "Modèle": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1-score": f1_score(y_test, y_pred, zero_division=0)
    })

results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
print(results_df.round(4))

# %%
results_plot = results_df.set_index("Modèle")[["Accuracy", "Precision", "Recall", "F1-score"]]
results_plot.plot(kind="bar", figsize=(10, 5))
plt.title("Comparaison des modèles de classification")
plt.ylabel("Score")
plt.ylim(0, 1)
plt.xticks(rotation=15)
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 10. Examiner le meilleur modèle
#
# Le meilleur modèle est choisi selon le F1-score sur le jeu de test. Pour une évaluation finale plus rigoureuse, il faudrait une validation croisée ou un jeu de validation séparé.

# %%
best_model_name = results_df.iloc[0]["Modèle"]
best_model = models[best_model_name]
y_pred_best = best_model.predict(X_test)

print("Meilleur modèle selon le F1-score :", best_model_name)
print("\nRapport de classification :")
print(classification_report(y_test, y_pred_best, zero_division=0))

# %%
cm = confusion_matrix(y_test, y_pred_best, labels=[0, 1])
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Irrigation OFF (0)", "Irrigation ON (1)"]
)
disp.plot(cmap="Blues", values_format="d")
plt.title(f"Matrice de confusion – {best_model_name}")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Importance des variables
#
# Permet de vérifier qu'aucune variable ne domine de façon suspecte (signe possible de fuite d'information).

# %%
final_estimator = best_model.named_steps["model"]

if hasattr(final_estimator, "feature_importances_"):
    importances = pd.Series(final_estimator.feature_importances_, index=feature_columns)
elif hasattr(final_estimator, "coef_"):
    importances = pd.Series(np.abs(final_estimator.coef_[0]), index=feature_columns)
else:
    importances = None

if importances is not None:
    importances = importances.sort_values()
    importances.plot(kind="barh", figsize=(7, 4))
    plt.title(f"Importance des variables – {best_model_name}")
    plt.tight_layout()
    plt.show()
    print(importances.sort_values(ascending=False).round(3))

# %% [markdown]
# ## 11. Conclusion à compléter
#
# 1. Quel modèle a obtenu le meilleur F1-score ?
# 2. Est-ce que le modèle détecte correctement la classe `1` (irrigation activée) ?
# 3. Quel est son rappel pour la classe `1` ?
# 4. Quelles erreurs observe-t-on dans la matrice de confusion ?
# 5. Les résultats sont-ils suffisants pour envisager une utilisation réelle ?
#
# > Ce modèle est un prototype académique. Avant toute utilisation réelle, il faut vérifier la signification des capteurs et tester le modèle sur des données plus récentes.

# %% [markdown]
# ## 12. Sauvegarder le meilleur modèle
#
# Le pipeline complet (prétraitement + modèle) est enregistré. **L'application doit fournir exactement les colonnes de `feature_columns`**, dans ce nom.

# %%
import joblib
from pathlib import Path

output_dir = Path("results")
output_dir.mkdir(exist_ok=True)

model_path = output_dir / "best_classification_model.joblib"
joblib.dump(best_model, model_path)

print("Modèle sauvegardé dans :", model_path)
print("Variables attendues par l'application :", feature_columns)
