"""05 – Clustering | Smart City Environment
Profils environnementaux et irrigation intelligente.
Conversion du notebook 05_Clustering.ipynb en script Python.
Adaptez INPUT_CSV si nécessaire avant exécution.
"""


# # 05 – Clustering
# ## Smart City Environment – Profils environnementaux et irrigation intelligente
# 
# **Objectif :** utiliser une méthode de Machine Learning non supervisée pour regrouper les observations des capteurs selon leurs ressemblances.
# 
# Ce notebook utilise le fichier `clustering_data.csv` préparé dans le notebook Feature Engineering. Il n'utilise pas `WateringStatus` comme variable d'entrée : le clustering doit former les groupes sans connaître la classe d'irrigation.
# 
# **Algorithmes étudiés :**
# - K-Means : regrouper les observations en K clusters.
# - DBSCAN (facultatif) : détecter des groupes denses et des observations isolées.
# 
# Les groupes obtenus sont des profils statistiques. Leur interprétation environnementale devra être vérifiée à partir des valeurs des capteurs.


# ## 1. Importer les bibliothèques et charger les données
# 
# Adapte le chemin `INPUT_CSV` si nécessaire.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

INPUT_CSV = Path(r"C:\Users\pc\Desktop\projet IA\projet IA\dataset\clustering_data.csv")

if not INPUT_CSV.exists():
    raise FileNotFoundError(
        f"Fichier introuvable : {INPUT_CSV.resolve()}\n"
        "Vérifie le chemin du fichier clustering_data.csv."
    )

df = pd.read_csv(INPUT_CSV)
print("Dimensions :", df.shape)
print(df.head())


# ## 2. Vérifier les variables
# 
# Le fichier de préparation doit contenir les mesures environnementales choisies dans Feature Engineering. On vérifie leur présence, les types et les valeurs manquantes.


features = ["temp", "hum", "moistureLevel", "pres"]

missing_cols = [col for col in features if col not in df.columns]
if missing_cols:
    raise ValueError(f"Colonnes absentes du fichier : {missing_cols}")

X = df[features].copy()

# Convertir en numérique si certaines colonnes ont été importées comme texte
for col in features:
    X[col] = pd.to_numeric(X[col], errors="coerce")

print("Valeurs manquantes :")
print(X.isna().sum().to_frame("missing_count"))

print("\nStatistiques descriptives :")
print(X.describe())


# ## 3. Prétraitement
# 
# K-Means est sensible à l'échelle des variables. On remplace les valeurs manquantes par la médiane, puis on standardise chaque variable.
# 
# Le pipeline regroupe ces opérations pour qu'elles soient appliquées de façon cohérente.


preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

X_scaled = preprocessor.fit_transform(X)

print("Matrice préparée :", X_scaled.shape)


# ## 4. Déterminer le nombre de clusters – Méthode Elbow
# 
# On teste plusieurs valeurs de K. Comme le dataset peut contenir plus d'un million de lignes, le calcul de sélection est réalisé sur un échantillon représentatif pour réduire le temps d'exécution.
# 
# Le graphique Elbow aide à repérer un K où la diminution de l'inertie commence à ralentir.


# Échantillon pour accélérer l'analyse de K
RANDOM_STATE = 42
MAX_SAMPLE = 20000

rng = np.random.default_rng(RANDOM_STATE)
sample_size = min(MAX_SAMPLE, X_scaled.shape[0])
sample_idx = rng.choice(X_scaled.shape[0], size=sample_size, replace=False)
X_sample = X_scaled[sample_idx]

k_values = range(2, 10)
inertias = []

for k in k_values:
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    km.fit(X_sample)
    inertias.append(km.inertia_)

plt.figure(figsize=(8, 5))
plt.plot(list(k_values), inertias, marker="o")
plt.title("Méthode Elbow – choix de K")
plt.xlabel("Nombre de clusters (K)")
plt.ylabel("Inertie")
plt.xticks(list(k_values))
plt.grid(True)
plt.show()


# ## 5. Évaluer les clusters – Silhouette Score
# 
# Le Silhouette Score mesure à quel point les observations sont proches de leur propre cluster et éloignées des autres. Une valeur plus élevée indique généralement une meilleure séparation, mais le choix final doit aussi être interprétable.
# 
# Le score est calculé sur un sous-échantillon car il est coûteux sur un très grand dataset.


silhouette_results = []
silhouette_sample_size = min(5000, len(X_sample))
silhouette_idx = np.random.default_rng(RANDOM_STATE).choice(
    len(X_sample), size=silhouette_sample_size, replace=False
)
X_silhouette = X_sample[silhouette_idx]

for k in range(2, 9):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
    labels = km.fit_predict(X_sample)
    labels_sample = labels[silhouette_idx]

    if len(np.unique(labels_sample)) > 1:
        score = silhouette_score(X_silhouette, labels_sample)
    else:
        print(f"Silhouette Score ignoré pour K={k} : un seul cluster dans l'échantillon.")
        score = np.nan

    silhouette_results.append({"K": k, "Silhouette Score": score})

silhouette_df = pd.DataFrame(silhouette_results)
print(silhouette_df.sort_values("Silhouette Score", ascending=False))

plt.figure(figsize=(8, 5))
sns.lineplot(data=silhouette_df, x="K", y="Silhouette Score", marker="o")
plt.title("Silhouette Score selon K")
plt.xlabel("Nombre de clusters (K)")
plt.ylabel("Silhouette Score")
plt.grid(True)
plt.show()


# ## 6. Entraîner le modèle K-Means final
# 
# Après avoir examiné les graphiques Elbow et Silhouette, choisissez la valeur de K. La valeur ci-dessous est un exemple à ajuster selon vos résultats.
# 
# Pour un dataset volumineux, K-Means est entraîné sur un échantillon, puis le modèle attribue un cluster à chaque ligne du dataset. Cette stratégie limite le temps de calcul ; dans le rapport, indiquez que le modèle a été ajusté sur un échantillon.


# À ajuster selon les résultats de l'Elbow et du Silhouette Score
BEST_K = 3

final_kmeans = KMeans(
    n_clusters=BEST_K,
    random_state=RANDOM_STATE,
    n_init=10
)

final_kmeans.fit(X_sample)

# Affecter un cluster à toutes les observations
cluster_labels = final_kmeans.predict(X_scaled)

df_clustered = df.copy()
df_clustered["Cluster"] = cluster_labels

print("Répartition des clusters :")
print(df_clustered["Cluster"].value_counts().sort_index())


# ## 7. Visualiser les clusters avec PCA
# 
# PCA réduit les quatre variables à deux composantes pour représenter les groupes sur un graphique. Les axes PCA ne sont pas des variables physiques directement interprétables.
# 
# La visualisation est faite sur un échantillon pour préserver la lisibilité.


plot_n = min(10000, X_scaled.shape[0])
plot_idx = rng.choice(X_scaled.shape[0], size=plot_n, replace=False)

X_plot = X_scaled[plot_idx]
labels_plot = cluster_labels[plot_idx]

pca = PCA(n_components=2, random_state=RANDOM_STATE)
X_pca = pca.fit_transform(X_plot)

pca_df = pd.DataFrame({
    "PC1": X_pca[:, 0],
    "PC2": X_pca[:, 1],
    "Cluster": labels_plot.astype(str)
})

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=pca_df,
    x="PC1",
    y="PC2",
    hue="Cluster",
    alpha=0.6,
    s=18
)
plt.title("Visualisation des clusters (PCA)")
plt.xlabel("Composante principale 1")
plt.ylabel("Composante principale 2")
plt.legend(title="Cluster")
plt.show()

print("Variance expliquée par les deux composantes :",
      round(pca.explained_variance_ratio_.sum() * 100, 2), "%")


# ## 8. Interpréter les profils environnementaux
# 
# Pour comprendre chaque cluster, on calcule la moyenne et la médiane des variables d'origine (unités non standardisées). On peut ensuite décrire les profils : plus chaud, plus humide, sol plus sec, etc., en fonction des valeurs réelles et de la documentation des capteurs.


df_profile = df_clustered.copy()

# Résumé des variables d'origine par cluster
cluster_profile = df_profile.groupby("Cluster")[features].agg(
    ["count", "mean", "median", "std"]
)

print(cluster_profile)

# Moyennes par cluster pour un graphique comparatif
cluster_means = df_profile.groupby("Cluster")[features].mean()
print(cluster_means)

cluster_means.plot(kind="bar", figsize=(10, 6))
plt.title("Moyenne des variables par cluster")
plt.xlabel("Cluster")
plt.ylabel("Valeur moyenne (unités originales)")
plt.xticks(rotation=0)
plt.legend(title="Variables")
plt.tight_layout()
plt.show()


# ## 9. (Facultatif) DBSCAN sur un échantillon
# 
# DBSCAN peut identifier les observations isolées (label `-1`) sans imposer le nombre de clusters. Il est sensible aux paramètres `eps` et `min_samples` ainsi qu'à la mise à l'échelle.
# 
# Pour éviter un calcul trop long, cette cellule s'exécute sur un échantillon seulement. Ajustez `eps` après expérimentation ; une seule valeur ne convient pas à tous les datasets.


from sklearn.cluster import DBSCAN

DBSCAN_SAMPLE_SIZE = min(5000, X_scaled.shape[0])
db_idx = rng.choice(X_scaled.shape[0], size=DBSCAN_SAMPLE_SIZE, replace=False)
X_db = X_scaled[db_idx]

dbscan = DBSCAN(eps=0.8, min_samples=10)
db_labels = dbscan.fit_predict(X_db)

print("Distribution des labels DBSCAN (échantillon) :")
print(pd.Series(db_labels).value_counts().sort_index())

n_clusters_db = len(set(db_labels)) - (1 if -1 in db_labels else 0)
n_noise_db = int(np.sum(db_labels == -1))

print("Clusters détectés (hors bruit) :", n_clusters_db)
print("Observations considérées comme bruit :", n_noise_db)


# ## 10. Exporter les résultats
# 
# Le fichier exporté contient les colonnes originales et la nouvelle colonne `Cluster`. Il peut être utilisé pour les analyses et le dashboard. Le label du cluster est une catégorie découverte par le modèle, pas une classe réelle validée.


OUTPUT_DIR = Path("../dataset")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "clustering_results.csv"
df_clustered.to_csv(OUTPUT_FILE, index=False)

print("Résultats sauvegardés :", OUTPUT_FILE.resolve())


# ## 11. Conclusion à rédiger dans le rapport
# 
# À compléter après l'exécution :
# 
# - Nombre de clusters retenu : **K = ...**
# - Justification : méthode Elbow, Silhouette Score et interprétation métier.
# - Taille de chaque cluster : ...
# - Profil de chaque cluster selon température, humidité, humidité du sol et pression.
# - Limites : clustering non supervisé, choix des paramètres, qualité des capteurs et interprétation à valider.
# 
# **Étape suivante :** comparer les profils découverts avec les comportements d'irrigation, uniquement pour l'analyse après clustering (ne pas utiliser `WateringStatus` pour entraîner K-Means).
