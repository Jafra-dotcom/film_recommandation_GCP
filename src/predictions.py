"""
Module de prédictions - version corrigée et simplifiée
"""

import pandas as pd
import numpy as np
from fastapi import APIRouter, Depends
from typing import List, Dict

router = APIRouter()

# Variable globale pour stocker les données du modèle
# Sera initialisée par main.py
_model_data = None

def init_model_data(model_data: Dict):
    """Initialiser les données du modèle globalement"""
    global _model_data
    _model_data = model_data

def get_movie_info(movie_id: int, movies_df: pd.DataFrame) -> Dict:
    """Récupérer les informations d'un film"""
    movie_info = movies_df[movies_df['movieId'] == movie_id]
    if not movie_info.empty:
        return {
            "title": movie_info.iloc[0]['title'],
            "genres": movie_info.iloc[0].get('genres', 'Unknown')
        }
    return {"title": f'Movie {movie_id}', "genres": 'Unknown'}

def recommend_movies(user_id: int, n: int = 5) -> List[Dict]:
    """Fonction principale de recommandation"""
    if _model_data is None:
        raise ValueError("Modèle non initialisé")
    
    df = _model_data["df"]
    model = _model_data["model"]
    X = _model_data["user_movie_matrix"]
    
    # Charger les films
    movies = pd.read_parquet('data/raw/movies_raw.parquet')
    
    # Cold start ou recommandation personnalisée
    if user_id not in df['userId'].values:
        top_movies = df.groupby("movieId")["rating"].mean().nlargest(n).index.tolist()
    else:
        user_enc = df[df['userId'] == user_id]['user_enc'].iloc[0]
        _, indices = model.kneighbors(X[user_enc], n_neighbors=6)
        
        neighbor_movies = df[df['user_enc'].isin(indices.flatten()[1:])]
        watched = df[df['userId'] == user_id]['movieId'].tolist()
        
        top_movies = (
            neighbor_movies[~neighbor_movies['movieId'].isin(watched)]
            .groupby('movieId')['rating'].mean()
            .nlargest(n).index.tolist()
        )
    
    # Formater les résultats
    return [
        {
            "id": int(movie_id),
            **get_movie_info(movie_id, movies)
        }
        for movie_id in top_movies
    ]

# Endpoints de l'API
@router.get("/recommend/{user_id}")
def get_recommendations(user_id: int, n: int = 5):
    """Endpoint pour obtenir des recommandations"""
    try:
        recommendations = recommend_movies(user_id, n)
        return {
            "user_id": user_id,
            "recommendations": recommendations,
            "count": len(recommendations)
        }
    except Exception as e:
        return {"error": str(e)}

@router.get("/test")
def test_endpoint():
    """Endpoint de test"""
    return {"message": "Predictions module is working"}
