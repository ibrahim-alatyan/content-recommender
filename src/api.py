import pickle              # to load our saved model
import numpy as np         # math
import pandas as pd        # tables (for movie titles)
from fastapi import FastAPI  # the web framework

# Create the API application
app = FastAPI(title="Content Recommender API")

# Load the trained model ONCE when the server starts (not on every request)
with open("data/cf_model.pkl", "rb") as f:   # "rb" = read binary
    model = pickle.load(f)

# Load movie titles so we can return readable names, not just IDs
movies_df = pd.read_csv("data/movies.csv")
movie_titles = dict(zip(movies_df["movieId"], movies_df["title"]))  # movieId -> title


@app.get("/")           # the home page of our API
def home():
    return {"message": "Recommender API is running"}


@app.get("/health")     # a "is it alive?" check (used in production monitoring)
def health():
    return {"status": "ok"}


@app.get("/recommend/{user_id}")   # the main endpoint: /recommend/5
def recommend(user_id: int, k: int = 10):
    # Pull the pieces we saved
    user_to_index = model["user_to_index"]
    index_to_movie = model["index_to_movie"]
    user_factors = model["user_factors"]
    movie_factors = model["movie_factors"]
    seen_by_user = model["seen_by_user"]

    # If we've never seen this user, say so clearly
    if user_id not in user_to_index:
        return {"error": f"Unknown user_id: {user_id}"}

    # Predict a rating for every movie for this user
    u_idx = user_to_index[user_id]
    predicted = user_factors[u_idx] @ movie_factors   # @ = matrix multiply

    # Sort movies from highest predicted rating to lowest
    best_indices = np.argsort(predicted)[::-1]

    seen = seen_by_user.get(user_id, set())   # movies this user already watched

    # Collect top-k movies the user hasn't seen
    recommendations = []
    for idx in best_indices:
        movie_id = int(index_to_movie[idx])
        if movie_id not in seen:
            recommendations.append(movie_id)
        if len(recommendations) == k:
            break

    # Turn movie IDs into readable titles
    titles = [movie_titles.get(mid, "Unknown") for mid in recommendations]
    return {
        "user_id": user_id,
        "recommendations": [
            {"movie_id": mid, "title": title}
            for mid, title in zip(recommendations, titles)
        ],
    }