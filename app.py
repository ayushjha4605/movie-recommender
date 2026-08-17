import streamlit as st
import pickle, pandas as pd, numpy as np
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬", layout="wide")

# --- css ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
    .stApp { background: linear-gradient(135deg, #0a0a23, #1a1a3e, #0d0d2b); }
    .main-title {
        font-family: 'Inter', sans-serif; font-size: 2.8rem; font-weight: 700;
        background: linear-gradient(90deg, #ff6b6b, #7b2ff7);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        text-align: center; margin-bottom: 0.3rem;
    }
    .subtitle {
        font-family: 'Inter', sans-serif; font-size: 1rem; color: #a0a0c0;
        text-align: center; margin-bottom: 1.5rem;
    }
    .movie-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px; padding: 1rem 1.2rem; margin-bottom: 0.8rem;
        transition: all 0.2s;
    }
    .movie-card:hover {
        background: rgba(123,47,247,0.1); border-color: rgba(123,47,247,0.3);
    }
    .movie-title {
        font-family: 'Inter', sans-serif; font-size: 1.1rem; font-weight: 600;
        color: #e0e0ff;
    }
    .movie-genre { font-size: 0.8rem; color: #7b2ff7; margin-top: 0.3rem; }
    .movie-rating { font-size: 0.85rem; color: #ffd700; margin-top: 0.2rem; }
    .result-header {
        font-family: 'Inter', sans-serif; font-size: 1.3rem; font-weight: 600;
        color: #00d2ff; margin: 1.5rem 0 1rem 0;
    }
    .stat-card {
        background: rgba(255,255,255,0.05); border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px; padding: 1rem; text-align: center;
    }
    .stat-value { font-size: 1.3rem; font-weight: 700; color: #ff6b6b; }
    .stat-label { font-size: 0.8rem; color: #a0a0c0; margin-top: 0.2rem; }
    div.stButton > button {
        background: linear-gradient(90deg, #7b2ff7, #ff6b6b); color: white;
        border: none; border-radius: 12px; padding: 0.7rem 2rem;
        font-weight: 600; font-size: 1rem; width: 100%; transition: all 0.3s;
    }
    div.stButton > button:hover {
        transform: translateY(-2px); box-shadow: 0 8px 25px rgba(123,47,247,0.4);
    }
    footer { display: none; } #MainMenu { display: none; }
</style>
""", unsafe_allow_html=True)

# --- load data ---
with open('movies.pkl', 'rb') as f:
    movies = pickle.load(f)
with open('item_sim.pkl', 'rb') as f:
    item_sim = pickle.load(f)

movie_list = movies['title'].values

def recommend(title, n=10):
    movie_id = movies[movies['title'] == title]['movieId'].values[0]
    if movie_id not in item_sim.columns:
        return pd.DataFrame()
    sims = item_sim[movie_id].sort_values(ascending=False)[1:n+1]
    rec_ids = sims.index.tolist()
    return movies[movies['movieId'].isin(rec_ids)][['title', 'genres', 'avg_rating']].sort_values('avg_rating', ascending=False)

# --- ui ---
st.markdown('<p class="main-title">Movie Recommender</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Collaborative Filtering &mdash; Cosine Similarity</p>', unsafe_allow_html=True)

col1, col2 = st.columns([1, 2])

with col1:
    selected = st.selectbox('Pick a movie you liked', movie_list)
    num_rec = st.slider('How many recommendations?', 5, 20, 10)

    if st.button('Get Recommendations'):
        with st.spinner('Finding similar movies...'):
            recs = recommend(selected, num_rec)

            if len(recs) > 0:
                sc1, sc2, sc3 = st.columns(3)
                with sc1:
                    st.markdown(f'<div class="stat-card"><div class="stat-value">{len(recs)}</div><div class="stat-label">Recommendations</div></div>', unsafe_allow_html=True)
                with sc2:
                    avg = recs['avg_rating'].mean()
                    st.markdown(f'<div class="stat-card"><div class="stat-value">{avg:.1f}</div><div class="stat-label">Avg Rating</div></div>', unsafe_allow_html=True)
                with sc3:
                    st.markdown('<div class="stat-card"><div class="stat-value">Cosine</div><div class="stat-label">Similarity</div></div>', unsafe_allow_html=True)

with col2:
    if 'recs' in dir() and len(recs) > 0:
        st.markdown(f'<div class="result-header">Because you liked "{selected}"</div>', unsafe_allow_html=True)
        for _, row in recs.iterrows():
            stars = '★' * int(row['avg_rating'] / 2) + '☆' * (5 - int(row['avg_rating'] / 2))
            st.markdown(f'''
            <div class="movie-card">
                <div class="movie-title">{row['title']}</div>
                <div class="movie-genre">{row['genres'].replace('|', ' · ')}</div>
                <div class="movie-rating">{stars} {row['avg_rating']:.1f}</div>
            </div>
            ''', unsafe_allow_html=True)
    else:
        st.info('Pick a movie and click Get Recommendations')