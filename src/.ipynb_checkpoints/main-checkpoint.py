# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.17.3
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: conda-base-py
# ---

# %%
from fastapi import FastAPI
from src.predictions import recommend_movies

app = FastAPI(title="Movie Recommendation API")

@app.get("/")
def root():
    return {"status": "API running"}

@app.get("/recommend/{user_id}")
def recommend(user_id: int, k: int = 5):
    return recommend_movies(user_id, k)


