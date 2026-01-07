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
from sklearn.preprocessing import LabelEncoder

def preprocess(df):
    user_enc = LabelEncoder()
    movie_enc = LabelEncoder()

    df["user_enc"] = user_enc.fit_transform(df["userId"])
    df["movie_enc"] = movie_enc.fit_transform(df["movieId"])

    return df, user_enc, movie_enc

