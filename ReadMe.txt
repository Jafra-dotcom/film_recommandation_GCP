BigQuery (Cloud)
     ↓ (notebooks/02_bigquery_ingestion.ipynb)
data/raw/ (fichiers locaux)
     ↓ (notebooks/03_preprocessing.ipynb + src/processing.py)
data/processed/ + artifacts/encoders.pkl
     ↓ (notebooks/04_train_model.ipynb)
models/model.pkl ← CERVEAU
     ↓ (src/main.py + src/predictions.py)
API FastAPI (localhost:8081)
     ↓ (scripts/deploy.sh + github/workflows/ci-cd.yml)
Cloud Run (https://votre-api.a.run.app)


movie-recommendation-system/
├── src/                    # Code source de l'API
│   ├── main.py            # Serveur FastAPI principal
│   ├── predictions.py     # Logique de recommandation KNN
│   └── processing.py      # Prétraitement des données
├── notebooks/             # Analyse et expérimentation
│   ├── 01_EDA.ipynb      # Exploration des données
│   ├── 02_ingestion.ipynb # Téléchargement BigQuery
│   ├── 03_preprocessing.ipynb # Prétraitement
│   └── 04_training.ipynb # Entraînement du modèle
├── models/                # Modèles entraînés
│   └── model.pkl         # Modèle KNN sauvegardé
├── data/                  # Jeux de données
│   ├── raw/              # Données brutes
│   └── processed/        # Données transformées
├── tests/                 # Tests automatisés
├── scripts/               # Scripts d'automatisation
├── api/                   # Configuration Docker
├── .github/workflows/     # CI/CD GitHub Actions
└── requirements.txt       # Dépendances Python