import pandas as pd

def get_popular_items(ratings, top_n=10):
    item_stats = ratings.groupby("movieId").agg(
        avg_rating=("rating", "mean"),
        num_ratings=("rating", "count")
    )

    popular = item_stats[item_stats["num_ratings"] >= 50]

    popular = popular.sort_values("avg_rating", ascending=False)

    return popular.head(top_n)

if __name__ == "__main__":
    ratings = pd.read_csv("data/ratings.csv")
    movies = pd.read_csv("data/movies.csv")

    top_items = get_popular_items(ratings, top_n=10)

    result = top_items.merge(movies , on="movieId")

    print("Top 10 most popular movies:")
    print(result[["title","avg_rating","num_ratings"]])
