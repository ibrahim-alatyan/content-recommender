import pandas as pd

ratings = pd.read_csv("data/ratings.csv")
movies = pd.read_csv("data/movies.csv")

print("Ratings shape:", ratings.shape)
print("Movies shape:", movies.shape)
print()
print("First 5 ratings:")
print(ratings.head())
print()
print("First 5 movies:")
print(movies.head())
print()
print("Number of users:", ratings["userId"].nunique())
print("Number of movies rated:", ratings["movieId"].nunique())