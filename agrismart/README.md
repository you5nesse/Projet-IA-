# AgriSmart AI — Dashboard de supervision et d'aide à l'irrigation

Dashboard Streamlit alimenté par **un dataset historique** et **des endpoints temps réel** (MQTT et/ou API REST).

## Lancer

```bash
pip install -r requirements.txt
python scripts/make_sample_data.py      # seulement si vous n'avez pas encore de dataset
streamlit run app.py
```

## Où placer vos fichiers

| Élément | Emplacement |
|---|---|
| Dataset | `data/dataset_cleaned.csv` (ou `data/feature_engineered.csv`, ou variable `AGRISMART_DATA`) |
| Modèle de classification | `models/classification/best_classification_model.joblib` |
| Modèle de régression | `models/regression/best_regression_model.joblib` |
| Clustering (optionnel) | `models/clustering/clustering_model.joblib` |
| Logo / images météo | `assets/` |

Les anciens emplacements (`classification_results(watringstatut)/…`, `regression_results(Water Consumption)/…`) restent reconnus.
Les modèles de l'ancienne application sont aussi recherchés dans `../projet_ai-main/`.
Les pointeurs Git LFS non téléchargés sont ignorés. Sans autre dataset exploitable, l'application utilise
`data/sample_dataset.csv` et l'indique clairement.

## Endpoints temps réel

Copiez `.streamlit/secrets.toml.example` en `.streamlit/secrets.toml` :

```toml
[mqtt]                      # flux poussé par le broker
host = "broker.example.com"
port = 1883
topic = "irrData"

[api]                       # flux interrogé toutes les `interval` secondes
latest_url = "http://localhost:8000/latest"
token = ""                  # optionnel (Authorization: Bearer)
interval = 5
```

Les deux sources peuvent être actives en même temps ; la mesure la plus récente fait foi.
Messages acceptés : JSON plat ou imbriqué (`soilData.humidity`, `ambiantData.temperature`, `WateringStatus`…).
Sans matériel : `python scripts/mock_endpoint.py` simule une API sur `http://localhost:8000/latest`.

L'API REST est interrogée au chargement du contexte et périodiquement sur la page **Temps réel**.
Si aucune donnée n'arrive depuis 5 minutes, cette page repasse sur la dernière mesure du dataset et émet une alerte.

## Architecture

```
app.py                  point d'entrée : navigation, filtre de période, en-tête
core/                   logique métier, sans interface
  config.py             chemins, palette, seuils d'alerte, secrets
  data.py               chargement, nettoyage, filtre, ré-échantillonnage, qualité
  aggregation.py        agrégation jour / semaine
  alerts.py             règles d'alerte (sol sec, gel, chaleur, données périmées…)
  weather.py            condition météo + images
  models.py             chargement et prédiction ML, détection de fuite de données
  mqtt_client.py        client MQTT (thread, historique en mémoire)
  live.py               fusion MQTT + API REST en un seul flux
  context.py            contexte partagé par les pages
ui/                     style.css, thème, composants HTML, graphiques Plotly
views/                  une page = un fichier : overview, live, sensors, weather, water, ai, system
scripts/                make_sample_data.py, mock_endpoint.py
tests/                  pytest (26 tests)
```

Pour ajouter une page : créer `views/ma_page.py` avec `render(ctx)`, puis l'ajouter dans `pages` de `app.py`.

## Tests

```bash
python -m pytest -q
```
