import pandas as pd  # tables
import numpy as np   # math
from content_based import build_similarity            # reuse our similarity builder
from evaluation import train_test_split_by_time       # reuse our time split
from metrics import recall_at_k, ndcg_at_k            # reuse our metrics


def recommend_for_user(user_id, train, similarity, movie_id_to_index, index_to_movie_id, k=10):
    # Movies this user LIKED in the past (rating >= 4)
    user_ratings = train[(train["userId"] == user_id) & (train["rating"] >= 4)]
    liked_movie_ids = list(user_ratings["movieId"])  # the ids of movies they liked

    if len(liked_movie_ids) == 0:   # if user liked nothing, we can't recommend
        return []

    # Add up similarity scores from every liked movie
    scores = np.zeros(similarity.shape[0])  # one score slot per movie, start at 0
    for movie_id in liked_movie_ids:
        if movie_id in movie_id_to_index:          # make sure the movie exists in our map
            idx = movie_id_to_index[movie_id]      # find its row number
            scores += similarity[idx]              # add its similarity to all other movies

    # Don't recommend movies the user already saw
    seen = set(train[train["userId"] == user_id]["movieId"])

    # Sort all movies by total score, highest first
    best_indices = np.argsort(scores)[::-1]   # indices from highest score to lowest

    recommendations = []
    for idx in best_indices:
        movie_id = index_to_movie_id[idx]     # convert row number back to a movieId
        if movie_id not in seen:              # skip already-seen movies
            recommendations.append(movie_id)
        if len(recommendations) == k:         # stop once we have k
            break

    return recommendations


def evaluate_content(train, test, movies, k=10):
    similarity, movies = build_similarity(movies)   # build similarity once

    # Maps to convert between movieId and row position
    movie_id_to_index = {mid: i for i, mid in enumerate(movies["movieId"])}
    index_to_movie_id = {i: mid for i, mid in enumerate(movies["movieId"])}

    recalls, ndcgs = [], []

    for user_id, user_data in test.groupby("userId"):
        relevant = list(user_data["movieId"])   # what they really watched
        recommended = recommend_for_user(       # what we recommend for THIS user
            user_id, train, similarity, movie_id_to_index, index_to_movie_id, k
        )
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))

    return sum(recalls) / len(recalls), sum(ndcgs) / len(ndcgs)


if __name__ == "__main__":
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")
    train, test = train_test_split_by_time(ratings)

    recall, ndcg = evaluate_content(train, test, movies, k=10)

    print("Content-based model results:")
    print(f"Recall@10: {recall:.4f}")
    print(f"NDCG@10:   {ndcg:.4f}")
    print("\nCompare to popularity baseline: Recall@10 = 0.0163")