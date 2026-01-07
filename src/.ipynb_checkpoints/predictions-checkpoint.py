def recommend_movies(user_id: int, model_data, n_recommendations=5):
    model = model_data["model"]
    X = model_data["user_movie_matrix"]
    df = model_data["df"]

    # Cold start
    if user_id not in df["user_enc"].values:
        top_movies = (
            df.groupby("movieId")["rating"]
            .mean()
            .sort_values(ascending=False)
            .head(n_recommendations)
            .index
            .tolist()
        )
        return format_movies(top_movies)

    distances, indices = model.kneighbors(
        X[user_id],
        n_neighbors=6
    )

    neighbor_users = indices.flatten()[1:]

    neighbor_ratings = df[df["user_enc"].isin(neighbor_users)]

    recommended_movie_ids = (
        neighbor_ratings
        .groupby("movieId")["rating"]
        .mean()
        .sort_values(ascending=False)
        .head(n_recommendations)
        .index
        .tolist()
    )

    return format_movies(recommended_movie_ids)
