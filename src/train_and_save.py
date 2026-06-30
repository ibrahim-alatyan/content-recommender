import pandas as pd      # tables
import pickle            # saves Python objects to a file
from collaborative import build_cf_model            # reuse our CF builder
from evaluation import train_test_split_by_time     # reuse our split


def main():
    ratings = pd.read_csv("data/ratings.csv")        # load data
    train, test = train_test_split_by_time(ratings)  # split (we train on train)

    # Train the collaborative filtering model
    user_factors, movie_factors, user_to_index, index_to_movie, matrix = build_cf_model(train)

    # Also store, for each user, the movies they already saw (to skip later)
    seen_by_user = train.groupby("userId")["movieId"].apply(set).to_dict()

    # Bundle everything the API will need into one dictionary
    model = {
        "user_factors": user_factors,
        "movie_factors": movie_factors,
        "user_to_index": user_to_index,
        "index_to_movie": index_to_movie,
        "seen_by_user": seen_by_user,
    }

    # Save the bundle to a file
    with open("data/cf_model.pkl", "wb") as f:   # "wb" = write in binary
        pickle.dump(model, f)

    print("Model trained and saved to data/cf_model.pkl")


if __name__ == "__main__":
    main()