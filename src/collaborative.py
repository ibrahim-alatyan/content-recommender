import pandas as pd  # tables
import numpy as np   # math
from scipy.sparse import csr_matrix             # efficient storage for a mostly-empty table
from sklearn.decomposition import TruncatedSVD  # finds hidden taste patterns


def build_cf_model(train, n_factors=50):
    # Give each user and movie a row/column position (0,1,2...)
    user_ids = train["userId"].unique()          # list of all users
    movie_ids = train["movieId"].unique()        # list of all movies

    user_to_index = {u: i for i, u in enumerate(user_ids)}    # userId -> row number
    movie_to_index = {m: i for i, m in enumerate(movie_ids)}  # movieId -> column number
    index_to_movie = {i: m for m, i in movie_to_index.items()} # column number -> movieId

    # Build the big user x movie ratings table (sparse = stores only filled cells)
    rows = train["userId"].map(user_to_index)    # row position of each rating
    cols = train["movieId"].map(movie_to_index)  # column position of each rating
    values = train["rating"]                     # the rating value
    matrix = csr_matrix((values, (rows, cols)), shape=(len(user_ids), len(movie_ids)))

    # SVD learns hidden patterns and lets us rebuild predicted ratings
    svd = TruncatedSVD(n_components=n_factors, random_state=42)
    user_factors = svd.fit_transform(matrix)     # each user as a short pattern-vector
    movie_factors = svd.components_               # each movie as a short pattern-vector

    return user_factors, movie_factors, user_to_index, index_to_movie, matrix


def recommend_cf(user_id, user_factors, movie_factors, user_to_index, index_to_movie, seen, k=10):
    if user_id not in user_to_index:   # unknown user -> can't recommend
        return []

    u_idx = user_to_index[user_id]                       # the user's row number
    predicted_ratings = user_factors[u_idx] @ movie_factors  # predict rating for every movie

    best_indices = np.argsort(predicted_ratings)[::-1]   # movies sorted high -> low

    recommendations = []
    for idx in best_indices:
        movie_id = index_to_movie[idx]
        if movie_id not in seen:        # skip movies the user already saw
            recommendations.append(movie_id)
        if len(recommendations) == k:
            break
    return recommendations


if __name__ == "__main__":
    from evaluation import train_test_split_by_time
    from metrics import recall_at_k, ndcg_at_k

    ratings = pd.read_csv("data/ratings.csv")
    train, test = train_test_split_by_time(ratings)

    # Build the model once
    user_factors, movie_factors, user_to_index, index_to_movie, matrix = build_cf_model(train)

    recalls, ndcgs = [], []
    for user_id, user_data in test.groupby("userId"):
        relevant = list(user_data["movieId"])
        seen = set(train[train["userId"] == user_id]["movieId"])  # movies already watched
        recommended = recommend_cf(
            user_id, user_factors, movie_factors, user_to_index, index_to_movie, seen, k=10
        )
        recalls.append(recall_at_k(recommended, relevant, 10))
        ndcgs.append(ndcg_at_k(recommended, relevant, 10))

    print("Collaborative Filtering results:")
    print(f"Recall@10: {sum(recalls)/len(recalls):.4f}")
    print(f"NDCG@10:   {sum(ndcgs)/len(ndcgs):.4f}")
    print("\nBaselines:  Popularity = 0.0163  |  Content = 0.0047")