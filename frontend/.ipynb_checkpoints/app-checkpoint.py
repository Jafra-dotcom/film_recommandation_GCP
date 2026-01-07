import streamlit as st
import requests
import pandas as pd
import numpy as np
import plotly.express as px
from typing import Dict, Any
from PIL import Image
from io import BytesIO

# ======================
# CONFIG
# ======================
API_URL = "http://localhost:8081"
TIMEOUT = 5

st.set_page_config(
    page_title="🎬 Movie Recommender Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🎬 Movie Recommender System — Dashboard")


# ======================
# UTILITAIRES
# ======================
def api_get(endpoint: str, params: Dict[str, Any] = None) -> Dict[str, Any]:
    try:
        response = requests.get(f"{API_URL}{endpoint}", params=params, timeout=TIMEOUT)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        st.error(f"❌ Erreur API : {e}")
        return {}

@st.cache_data(show_spinner=False)
def check_api_health() -> bool:
    try:
        r = requests.get(f"{API_URL}/health", timeout=2)
        return r.status_code == 200
    except:
        return False

@st.cache_data(show_spinner=False)
def get_stats() -> Dict[str, Any]:
    return api_get("/stats")

# ======================
# API STATUS
# ======================
if not check_api_health():
    st.error("🔴 API indisponible")
    st.stop()
else:
    st.success("🟢 API opérationnelle")

# ======================
# SIDEBAR — Paramètres Utilisateur
# ======================
st.sidebar.header("⚙️ Paramètres utilisateur")
st.sidebar.code(API_URL)

user_id = st.sidebar.number_input("User ID", min_value=1, step=1)
n_reco = st.sidebar.slider("Nombre de recommandations", 1, 20, 5)
genre_filter = st.sidebar.text_input("Filtrer par genre (optionnel)")

# ======================
# TABS
# ======================
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Recommandations",
    "📊 Évaluation du modèle",
    "📈 Statistiques globales",
    "📊 Visualisation avancée"
])

# ----------------------
# TAB 1 — Recommandations
# ----------------------
with tab1:
    st.subheader("🎯 Recommandations personnalisées")
    if st.button("🔮 Générer les recommandations"):
        with st.spinner("Calcul en cours..."):
            data = api_get(f"/recommend/{user_id}", params={"n": n_reco, "genre": genre_filter})
        movies = data.get("recommendations", [])
        if not movies:
            st.warning("Aucune recommandation disponible.")
        else:
            df = pd.DataFrame(movies)
            st.success(f"{len(df)} films recommandés")
            st.dataframe(df, use_container_width=True)

            

# ----------------------
# TAB 2 — Évaluation du modèle
# ----------------------
with tab2:
    st.subheader("📊 Évaluation du modèle")
    col1, col2 = st.columns(2)
    k = col1.slider("K (Precision@K / Recall@K)", 1, 20, 5)
    sample = col2.slider("Utilisateurs évalués", 10, 200, 50)

    if st.button("📈 Lancer l’évaluation"):
        with st.spinner("Évaluation en cours..."):
            data = api_get("/metrics/evaluate", params={"k": k, "sample": sample})
        eval_data = data.get("evaluation")
        if eval_data:
            col1.metric("🎯 Precision@K", round(eval_data["precision_at_k"], 4))
            col2.metric("📥 Recall@K", round(eval_data["recall_at_k"], 4))
            
            # Animation : évolution Precision vs Recall
            fig = px.scatter(
                x=[0, eval_data["precision_at_k"]],
                y=[0, eval_data["recall_at_k"]],
                labels={"x": "Precision", "y": "Recall"},
                title="Evolution Precision vs Recall"
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("Aucune métrique retournée par l’API.")

# ----------------------
# TAB 3 — Statistiques globales
# ----------------------
with tab3:
    st.subheader("📈 Statistiques globales")
    stats = get_stats()
    if stats:
        summary = stats.get("summary", {})
        col1, col2, col3 = st.columns(3)
        col1.metric("👥 Utilisateurs", summary.get("total_users", 0))
        col2.metric("🎞️ Films", summary.get("total_movies", 0))
        col3.metric("⭐ Notes", summary.get("total_ratings", 0))

        st.markdown("### 🧮 Sparsité du dataset")
        sparsity = summary.get("sparsity", 0.0)
        st.progress(min(max(sparsity, 0.0), 1.0))
        st.markdown(f"Sparsité : {sparsity:.2%}")

# ----------------------
# TAB 4 — Visualisation avancée
# ----------------------
with tab4:
    st.subheader("📊 Visualisation interactive")

    if stats:
        top_movies = pd.DataFrame.from_dict(stats.get("top_movies", {}), orient="index", columns=["Nombre de ratings"])
        top_movies.reset_index(inplace=True)
        top_movies.rename(columns={"index": "Titre"}, inplace=True)

        # Bar chart interactif
        fig1 = px.bar(top_movies, x="Titre", y="Nombre de ratings", color="Nombre de ratings",
                      title="Top 10 films les plus populaires", text="Nombre de ratings")
        st.plotly_chart(fig1, use_container_width=True)

        # Heatmap Sparsité par utilisateur vs film simulée
        heat_data = np.random.rand(20, 20)
        fig2 = px.imshow(heat_data, color_continuous_scale="Viridis", title="Heatmap simulée Ratings")
        st.plotly_chart(fig2, use_container_width=True)

        # Histogramme des genres simulé
        genres = ["Action", "Comedy", "Drama", "Horror", "Romance"]
        counts = np.random.randint(10, 50, len(genres))
        df_genres = pd.DataFrame({"Genre": genres, "Count": counts})
        fig3 = px.pie(df_genres, names="Genre", values="Count", title="Distribution des genres")
        st.plotly_chart(fig3, use_container_width=True)
