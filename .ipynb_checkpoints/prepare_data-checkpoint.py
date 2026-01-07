#!/usr/bin/env python3
"""
Script pour préparer les données comme dans les notebooks
Exécutez ceci une fois avant de lancer l'API
"""
import os
import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors
from google.cloud import bigquery

print("=== Préparation des données depuis BigQuery ===")

# 1. Charger depuis BigQuery (comme dans le notebook 02)
print("1. Chargement depuis BigQuery...")
client = bigquery.Client()

query_ratings = """
SELECT *
FROM `master-ai-cloud.MoviePlatform.ratings`
LIMIT 200000
"""

query_movies = """
SELECT *
FROM `master-ai-cloud.MoviePlatform.movies`
LIMIT 200000
"""

df_ratings = client.query(query_ratings).to_dataframe()
df_movies = client.query(query_movies).to_dataframe()

# Sauvegarder les données brutes
os.makedirs("data/raw", exist_ok=True)
df_ratings.to_parquet("data/raw/ratings_raw.parquet", index=False)
df_movies.to_parquet("data/raw/movies_raw.parquet", index=False)

print(f"✅ Données brutes sauvegardées: {len(df_ratings)} évaluations")

# 2. Prétraitement (comme dans le notebook 03)
print("2. Prétraitement des données...")
user_enc = LabelEncoder()
movie_enc = LabelEncoder()

df_ratings["user_enc"] = user_enc.fit_transform(df_ratings["userId"])
df_ratings["movie_enc"] = movie_enc.fit_transform(df_ratings["movieId"])

# Sauvegarder les encodeurs
os.makedirs("artifacts", exist_ok=True)
with open("artifacts/encoders.pkl", "wb") as f:
    pickle.dump({"user_encoder": user_enc, "movie_encoder": movie_enc}, f)

os.makedirs("data/processed", exist_ok=True)
df_ratings.to_parquet("data/processed/ratings_processed.parquet", index=False)

print(f"✅ Données prétraitées: {df_ratings['user_enc'].nunique()} utilisateurs uniques")

# 3. Entraîner le modèle KNN (comme dans le notebook 04)
print("3. Entraînement du modèle KNN...")
X = csr_matrix(
    (df_ratings["rating"], (df_ratings["user_enc"], df_ratings["movie_enc"]))
)

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_neighbors=20
)
model.fit(X)

# 4. Sauvegarder le modèle complet
os.makedirs("models", exist_ok=True)
with open("models/model.pkl", "wb") as f:
    pickle.dump({
        "model": model,
        "user_movie_matrix": X,
        "df": df_ratings,
        "movies_info": df_movies
    }, f)

print("✅ Modèle KNN sauvegardé dans models/model.pkl")
print("=== Préparation terminée ===")
