from fastapi import APIRouter
import pandas as pd
import numpy as np
from .predictions import _model_data

router = APIRouter()

@router.get("/evaluate")
def evaluate_metrics(k: int = 5, sample: int = 50):
    """Endpoint pour évaluer les métriques"""
    if _model_data is None:
        return {"error": "Modèle non initialisé"}
    
    df = _model_data["df"]
    
    # Échantillonner des utilisateurs
    user_ids = df['userId'].unique()
    if len(user_ids) > sample:
        user_ids = np.random.choice(user_ids, size=sample, replace=False)
    
    precisions = []
    recalls = []
    
    for user_id in user_ids:
        # Simulation simple
        user_ratings = df[df['userId'] == user_id]
        if len(user_ratings) < 3:
            continue
            
        # Films pertinents (notes ≥ 4)
        relevant = user_ratings[user_ratings['rating'] >= 4]['movieId'].tolist()
        
        if not relevant:
            continue
            
        # Recommandations simulées (top films populaires)
        top_movies = df.groupby('movieId')['rating'].mean().nlargest(k*2).index.tolist()
        
        # Calcul des métriques
        recommended_k = top_movies[:k]
        hits = len(set(recommended_k) & set(relevant))
        
        precision = hits / k if k > 0 else 0
        recall = hits / len(relevant) if relevant else 0
        
        precisions.append(precision)
        recalls.append(recall)
    
    if not precisions:
        return {"error": "Pas assez de données pour l'évaluation"}
    
    return {
        "k": k,
        "precision_mean": round(float(np.mean(precisions)), 4),
        "recall_mean": round(float(np.mean(recalls)), 4),
        "users_evaluated": len(precisions),
        "note": "Métriques approximatives - utilisez evaluate_model.py pour une évaluation complète"
    }
