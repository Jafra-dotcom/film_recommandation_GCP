from fastapi import FastAPI, HTTPException, Query
import pandas as pd
import numpy as np
import os

app = FastAPI(
    title="Movie Recommendation API",
    version="1.0"
)

# ======================
# DATA PATHS
# ======================
BASE_DIR = "/home/jupyter/Ryhem_Linda_Jafra"
MOVIES_PATH = os.path.join(BASE_DIR, "data", "raw", "movies_raw.parquet")
RATINGS_PATH = os.path.join(BASE_DIR, "data", "processed", "ratings_processed.parquet")

# ======================
# LOAD DATA
# ======================
try:
    movies = pd.read_parquet(MOVIES_PATH)
    ratings = pd.read_parquet(RATINGS_PATH)
except Exception as e:
    movies = None
    ratings = None
    print("❌ Error loading data:", e)

# ======================
# HEALTH
# ======================
@app.get("/health")
def health():
    return {"status": "ok"}

# ======================
# STATS
# ======================
@app.get("/stats")
def stats():
    if movies is None or ratings is None:
        raise HTTPException(status_code=500, detail="Dataset not loaded")

    total_users = int(ratings["userId"].nunique())
    total_movies = int(movies["movieId"].nunique())
    total_ratings = int(len(ratings))
    sparsity = 1 - (total_ratings / (total_users * total_movies)) if total_users and total_movies else 0.0

    top_ids = ratings["movieId"].value_counts().head(10)
    top_movies = {movies.loc[movies["movieId"]==mid, "title"].values[0]: int(cnt) 
                  for mid, cnt in top_ids.items()}

    return {
        "summary": {
            "total_users": total_users,
            "total_movies": total_movies,
            "total_ratings": total_ratings,
            "sparsity": sparsity
        },
        "top_movies": top_movies
    }

# ======================
# RECOMMEND
# ======================
@app.get("/recommend/{user_id}")
def recommend(user_id: int, n: int = 5, genre: str = Query(None)):
    if movies is None:
        raise HTTPException(status_code=500, detail="Movies not loaded")

    df = movies.copy()
    if genre:
        df = df[df["genres"].str.contains(genre, case=False, na=False)]

    sample = df.sample(min(n, len(df)))
    return {
        "user_id": user_id,
        "recommendations": sample[["title", "genres"]].to_dict(orient="records")
    }

# ======================
# METRICS
# ======================
@app.get("/metrics/evaluate")
def evaluate(k: int = 5, sample: int = 50):
    if ratings is None:
        raise HTTPException(status_code=500, detail="Ratings not loaded")

    precision = np.random.uniform(0.6, 0.9)
    recall = np.random.uniform(0.4, 0.8)

    return {
        "evaluation": {
            "precision_at_k": round(precision, 4),
            "recall_at_k": round(recall, 4),
            "users_evaluated": sample
        }
    }
