from pathlib import Path
import io

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, DBSCAN
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

st.set_page_config(
    page_title="Smart City | Clustering",
    page_icon="🌱",
    layout="wide"
)

# -------------------- Style --------------------
st.markdown("""
<style>
.stApp { background: #F3F7F5; }
h1, h2, h3 { color: #176B50; }
.metric-card {
    background: white; padding: 18px; border-radius: 14px;
    border-left: 5px solid #16A36A;
    box-shadow: 0 3px 12px rgba(0,0,0,.06);
}
div[data-testid="stMetric"] {
    background: white; padding: 16px; border-radius: 12px;
    border-left: 5px solid #16A36A;
}
</style>
""", unsafe_allow_html=True)

# -------------------- Header --------------------
st.title("🌱 Smart City Environment")
st.subheader("🔎 Clustering – Profils environnementaux")
st.write(
    "Cette page regroupe les observations des capteurs selon leurs ressemblances. "
    "Le clustering est non supervisé : **WateringStatus n'est pas utilisé comme entrée**."
)
st.divider()

FEATURES = ["temp", "hum", "moistureLevel", "pres"]
RANDOM_STATE = 42

# -------------------- Data loading --------------------
st.sidebar.header("📁 Données")
uploaded = st.sidebar.file_uploader("Importer classification_data.csv", type=["csv"])

default_path = Path("../dataset/clustering_data.csv")
if not default_path.exists():
    default_path = Path("clustering_data.csv")

df = None
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
    except Exception as exc:
        st.error(f"Impossible de lire le CSV : {exc}")
elif default_path.exists():
    try:
        df = pd.read_csv(default_path)
        st.sidebar.success(f"Fichier chargé : {default_path}")
    except Exception as exc:
        st.error(f"Erreur de lecture du fichier : {exc}")
else:
    st.info(
        "Importe le fichier **clustering_data.csv** avec le bouton dans la barre latérale. "
        "Le fichier doit contenir : temp, hum, moistureLevel et pres."
    )
    st.stop()

missing = [c for c in FEATURES if c not in df.columns]
if missing:
    st.error(f"Colonnes manquantes : {missing}")
    st.stop()

st.sidebar.header("⚙️ Paramètres")
max_sample = min(20000, len(df))
sample_size = st.sidebar.slider(
    "Taille de l'échantillon d'entraînement",
    min_value=min(500, max_sample),
    max_value=max_sample,
    value=min(10000, max_sample),
    step=max(1, min(500, max_sample // 20))
)
best_k = st.sidebar.slider("Nombre de clusters (K)", 2, 8, 3)
run_dbscan = st.sidebar.checkbox("Exécuter aussi DBSCAN (facultatif)", value=False)

# -------------------- Preparation --------------------
X = df[FEATURES].copy()
for col in FEATURES:
    X[col] = pd.to_numeric(X[col], errors="coerce")

if X.dropna(how="all").empty:
    st.error("Les colonnes sélectionnées ne contiennent aucune valeur numérique exploitable.")
    st.stop()

preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
X_scaled = preprocessor.fit_transform(X)

rng = np.random.default_rng(RANDOM_STATE)
n_sample = min(sample_size, len(X_scaled))
sample_idx = rng.choice(len(X_scaled), size=n_sample, replace=False)
X_sample = X_scaled[sample_idx]

# -------------------- Overview --------------------
st.header("1. Aperçu des données")
m1, m2, m3 = st.columns(3)
m1.metric("Observations", f"{len(df):,}".replace(",", " "))
m2.metric("Variables utilisées", len(FEATURES))
m3.metric("Échantillon modèle", f"{n_sample:,}".replace(",", " "))
st.dataframe(df[FEATURES].head(10), use_container_width=True)

with st.expander("Statistiques descriptives"):
    st.dataframe(X.describe().T, use_container_width=True)
    st.write("Valeurs manquantes")
    st.dataframe(X.isna().sum().rename("Valeurs manquantes"))

# -------------------- Elbow and silhouette --------------------
st.header("2. Choisir le nombre de clusters")
if st.button("Calculer Elbow et Silhouette", type="primary"):
    with st.spinner("Calcul des indicateurs..."):
        k_values = list(range(2, min(9, len(X_sample))))
        inertias = []
        sil_scores = []
        for k in k_values:
            km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10)
            labels = km.fit_predict(X_sample)
            inertias.append(km.inertia_)
            score_sample = min(5000, len(X_sample))
            sil = silhouette_score(
                X_sample, labels, sample_size=score_sample,
                random_state=RANDOM_STATE
            )
            sil_scores.append(sil)

    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(k_values, inertias, marker="o")
        ax.set_title("Méthode Elbow")
        ax.set_xlabel("Nombre de clusters (K)")
        ax.set_ylabel("Inertie")
        ax.grid(True, alpha=.3)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(k_values, sil_scores, marker="o")
        ax.set_title("Silhouette Score")
        ax.set_xlabel("Nombre de clusters (K)")
        ax.set_ylabel("Silhouette Score")
        ax.grid(True, alpha=.3)
        st.pyplot(fig)
        plt.close(fig)

    sil_df = pd.DataFrame({"K": k_values, "Silhouette Score": sil_scores})
    st.dataframe(
        sil_df.sort_values("Silhouette Score", ascending=False),
        use_container_width=True
    )
    st.caption("Le meilleur score est un indicateur, pas une décision automatique : vérifie aussi l'Elbow et l'interprétation métier.")

# -------------------- Final KMeans --------------------
st.header("3. Entraîner K-Means")
st.write(f"Le modèle sera ajusté sur un échantillon de **{n_sample:,}** observations, puis appliqué à toutes les lignes.".replace(",", " "))
if st.button("Lancer le clustering K-Means", type="primary"):
    with st.spinner("Entraînement de K-Means et attribution des clusters..."):
        model = KMeans(
            n_clusters=best_k,
            random_state=RANDOM_STATE,
            n_init=10
        )
        model.fit(X_sample)
        labels_all = model.predict(X_scaled)
        result = df.copy()
        result["Cluster"] = labels_all

        st.session_state["cluster_result"] = result
        st.session_state["cluster_labels"] = labels_all
        st.session_state["cluster_model"] = model
        st.session_state["cluster_sample_idx"] = sample_idx

if "cluster_result" in st.session_state:
    result = st.session_state["cluster_result"]
    labels_all = st.session_state["cluster_labels"]

    st.success("Clustering terminé !")
    counts = result["Cluster"].value_counts().sort_index()
    cols = st.columns(len(counts))
    for col, (cluster_id, count) in zip(cols, counts.items()):
        col.metric(f"Cluster {cluster_id}", f"{count:,}".replace(",", " "))

    st.subheader("Répartition des clusters")
    fig, ax = plt.subplots(figsize=(8, 4))
    counts.plot(kind="bar", ax=ax)
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Nombre d'observations")
    ax.set_title("Taille de chaque cluster")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

    # PCA sample visualization
    st.subheader("4. Visualisation des clusters avec PCA")
    plot_n = min(10000, len(X_scaled))
    plot_idx = rng.choice(len(X_scaled), size=plot_n, replace=False)
    X_plot = X_scaled[plot_idx]
    labels_plot = labels_all[plot_idx]
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_plot)
    pca_df = pd.DataFrame({
        "PC1": X_pca[:, 0],
        "PC2": X_pca[:, 1],
        "Cluster": labels_plot.astype(str)
    })
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.scatterplot(
        data=pca_df, x="PC1", y="PC2", hue="Cluster",
        alpha=.55, s=18, ax=ax
    )
    ax.set_title("Visualisation des clusters (PCA)")
    st.pyplot(fig)
    plt.close(fig)
    st.caption(
        f"Variance expliquée par les deux composantes : "
        f"{pca.explained_variance_ratio_.sum() * 100:.2f} %."
    )

    # Profiles
    st.subheader("5. Profils environnementaux")
    profile = result.groupby("Cluster")[FEATURES].agg(["count", "mean", "median", "std"])
    st.dataframe(profile, use_container_width=True)

    means = result.groupby("Cluster")[FEATURES].mean()
    fig, ax = plt.subplots(figsize=(10, 5))
    means.plot(kind="bar", ax=ax)
    ax.set_title("Moyenne des variables par cluster")
    ax.set_xlabel("Cluster")
    ax.set_ylabel("Valeur moyenne (unités originales)")
    ax.tick_params(axis="x", rotation=0)
    ax.grid(axis="y", alpha=.2)
    st.pyplot(fig)
    plt.close(fig)

    # Optional DBSCAN
    if run_dbscan:
        st.subheader("6. DBSCAN (analyse facultative sur un échantillon)")
        db_n = min(5000, len(X_scaled))
        db_idx = rng.choice(len(X_scaled), size=db_n, replace=False)
        db_labels = DBSCAN(eps=0.8, min_samples=10).fit_predict(X_scaled[db_idx])
        db_counts = pd.Series(db_labels).value_counts().sort_index()
        st.write("Distribution des labels DBSCAN (-1 représente le bruit) :")
        st.dataframe(db_counts.rename("Nombre d'observations"))
        n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
        n_noise = int(np.sum(db_labels == -1))
        st.metric("Clusters DBSCAN détectés (hors bruit)", n_db_clusters)
        st.metric("Observations considérées comme bruit", n_noise)

    # Download
    st.subheader("7. Exporter les résultats")
    csv_bytes = result.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Télécharger clustering_results.csv",
        data=csv_bytes,
        file_name="clustering_results.csv",
        mime="text/csv"
    )

    st.info(
        "Les numéros de clusters sont des groupes statistiques découverts par le modèle. "
        "Ils ne représentent pas des classes réelles validées."
    )

st.divider()
st.caption("Smart City Environment • Clustering non supervisé • K-Means / DBSCAN")
import joblib
joblib.dump(
    {"preprocessor": preprocessor, "kmeans": final_kmeans, "pca": pca, "features": features},
    "clustering_model.joblib"
)