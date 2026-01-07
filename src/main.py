from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware  # <-- AJOUTEZ CELLE-CI
import pickle
import pandas as pd
import numpy as np

# Charger le modèle
print("📦 Chargement du modèle...")
with open('models/model.pkl', 'rb') as f:
    model_data = pickle.load(f)

df = model_data["df"]
model = model_data["model"]
X = model_data["user_movie_matrix"]

print(f"✅ Modèle chargé: {len(df)} évaluations")

# Créer l'application AVEC CORS
app = FastAPI(title="Movie Recommendation API")

# ========== CONFIGURATION CORS ==========
# AJOUTEZ CES LIGNES
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Autorise toutes les origines (pour le développement)
    allow_credentials=True,
    allow_methods=["*"],  # Autorise toutes les méthodes
    allow_headers=["*"],  # Autorise tous les headers
)
# =======================================

@app.get("/")
def root():
    return {"message": "Movie Recommendation API"}

@app.get("/health")
def health():
    return {"status": "healthy"}

def recommend_movies(user_id: int, n: int = 5):
    """Fonction de recommandation"""
    movies = pd.read_parquet('data/raw/movies_raw.parquet')
    
    if user_id not in df['userId'].values:
        top = df.groupby("movieId")["rating"].mean().nlargest(n).index.tolist()
    else:
        user_enc = df[df['userId'] == user_id]['user_enc'].iloc[0]
        _, indices = model.kneighbors(X[user_enc], n_neighbors=6)
        
        neighbor_movies = df[df['user_enc'].isin(indices.flatten()[1:])]
        watched = df[df['userId'] == user_id]['movieId'].tolist()
        
        top = (
            neighbor_movies[~neighbor_movies['movieId'].isin(watched)]
            .groupby('movieId')['rating'].mean()
            .nlargest(n).index.tolist()
        )
    
    # Format des résultats
    results = []
    for mid in top:
        movie_info = movies[movies['movieId'] == mid]
        if not movie_info.empty:
            results.append({
                "id": int(mid),
                "title": movie_info.iloc[0]['title'],
                "genres": movie_info.iloc[0].get('genres', 'Unknown')
            })
        else:
            results.append({
                "id": int(mid),
                "title": f'Movie {mid}',
                "genres": 'Unknown'
            })
    
    return results

@app.get("/recommend/{user_id}")
def get_recommendations(user_id: int, n: int = 5):
    """Endpoint de recommandations"""
    recommendations = recommend_movies(user_id, n)
    return {
        "user_id": user_id,
        "count": len(recommendations),
        "recommendations": recommendations
    }

@app.get("/metrics/simple")
def simple_metrics():
    """Métriques SIMPLES du dataset"""
    return {
        "dataset_stats": {
            "total_ratings": len(df),
            "unique_users": df["userId"].nunique(),
            "unique_movies": df["movieId"].nunique(),
            "avg_rating": float(df["rating"].mean()),
            "rating_std": float(df["rating"].std())
        },
        "rating_distribution": {
            str(rating): int(count) 
            for rating, count in df["rating"].value_counts().sort_index().items()
        }
    }

@app.get("/metrics/evaluate")
def evaluate_metrics(k: int = 5, sample: int = 30):
    """
    Évaluation du modèle avec Precision@K et Recall@K
    - k: nombre de recommandations à évaluer
    - sample: nombre d'utilisateurs à échantillonner
    """
    # Échantillonner des utilisateurs
    user_ids = df['userId'].unique()
    if len(user_ids) > sample:
        user_ids = np.random.choice(user_ids, size=sample, replace=False)
    
    precisions = []
    recalls = []
    evaluated_users = 0
    
    for user_id in user_ids:
        user_data = df[df['userId'] == user_id]
        
        # Films pertinents (notes ≥ 4)
        relevant_movies = user_data[user_data['rating'] >= 4]['movieId'].tolist()
        
        if len(relevant_movies) < 1:
            continue
        
        try:
            # Générer des recommandations
            recommendations = recommend_movies(user_id, n=k*2)
            recommended_ids = [movie["id"] for movie in recommendations]
            
            # Prendre les top-K recommandations
            recommended_k = recommended_ids[:k]
            
            # Calculer les métriques
            hits = len(set(recommended_k) & set(relevant_movies))
            
            precision = hits / k if k > 0 else 0
            recall = hits / len(relevant_movies) if relevant_movies else 0
            
            precisions.append(precision)
            recalls.append(recall)
            evaluated_users += 1
            
        except Exception:
            continue
    
    if evaluated_users == 0:
        return {"error": "Pas assez de données pour l'évaluation"}
    
    return {
        "evaluation": {
            "k": k,
            "sample_size": sample,
            "users_evaluated": evaluated_users,
            "precision_at_k": round(float(np.mean(precisions)), 4),
            "recall_at_k": round(float(np.mean(recalls)), 4),
            "precision_std": round(float(np.std(precisions)), 4),
            "recall_std": round(float(np.std(recalls)), 4)
        },
        "interpretation": {
            "good_precision": "> 0.3",
            "good_recall": "> 0.2",
            "note": f"Basé sur {evaluated_users} utilisateurs"
        }
    }

@app.get("/metrics/coverage")
def coverage_metric(k: int = 10, sample: int = 50):
    """Calcul de la couverture (% de films pouvant être recommandés)"""
    all_movies = set(df['movieId'].unique())
    recommended_movies = set()
    
    # Échantillonner des utilisateurs
    user_ids = df['userId'].unique()
    if len(user_ids) > sample:
        user_ids = np.random.choice(user_ids, size=sample, replace=False)
    
    for user_id in user_ids:
        try:
            recommendations = recommend_movies(user_id, n=k)
            for movie in recommendations:
                recommended_movies.add(movie["id"])
        except Exception:
            continue
    
    coverage = len(recommended_movies) / len(all_movies) if all_movies else 0
    
    return {
        "coverage": {
            "k": k,
            "sample_users": len(user_ids),
            "unique_movies_total": len(all_movies),
            "unique_movies_recommended": len(recommended_movies),
            "coverage_percentage": round(coverage * 100, 2),
            "coverage_score": round(coverage, 4)
        }
    }

@app.get("/stats")
def detailed_stats():
    """Statistiques détaillées du système"""
    # Top films
    top_movies = (
        df.groupby('movieId')['rating']
        .agg(['mean', 'count'])
        .rename(columns={'mean': 'avg_rating', 'count': 'num_ratings'})
        .sort_values('num_ratings', ascending=False)
        .head(10)
    )
    
    # Top utilisateurs
    top_users = df['userId'].value_counts().head(5).to_dict()
    
    return {
        "summary": {
            "total_ratings": len(df),
            "total_users": df['userId'].nunique(),
            "total_movies": df['movieId'].nunique(),
            "avg_ratings_per_user": round(len(df) / df['userId'].nunique(), 1),
            "sparsity": round(1 - (len(df) / (df['userId'].nunique() * df['movieId'].nunique())), 4)
        },
        "top_movies": top_movies.to_dict('index'),
        "most_active_users": top_users,
        "rating_stats": {
            "mean": float(df['rating'].mean()),
            "median": float(df['rating'].median()),
            "std": float(df['rating'].std()),
            "min": float(df['rating'].min()),
            "max": float(df['rating'].max())
        }
    }

if __name__ == "__main__":
    import uvicorn
    print("\n🚀 API avec CORS disponible sur http://0.0.0.0:8081")
    print("🌍 Interface web: http://localhost:8000/interface.html")
    print("📊 Endpoints des métriques:")
    print("  GET /metrics/simple     - Statistiques du dataset")
    print("  GET /metrics/evaluate   - Évaluation Precision@K et Recall@K")
    print("  GET /metrics/coverage   - Couverture des recommandations")
    print("  GET /stats              - Statistiques détaillées")
    print("  GET /recommend/{user_id} - Recommandations personnalisées")
    print("\n🔍 Test CORS: curl -H 'Origin: http://localhost:8000' http://localhost:8081/")
    uvicorn.run(app, host="0.0.0.0", port=8081)
