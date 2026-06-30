import pandas as pd  # tables
from sklearn.feature_extraction.text import TfidfVectorizer  # turns text into numbers
from sklearn.metrics.pairwise import cosine_similarity        # measures closeness between vectors

def build_similarity(movies):  # build a movie-to-movie similarity table
    # Genres look like "Action|Comedy|Drama" — replace "|" with a space so each genre is a word
    movies = movies.copy()  # work on a copy, don't change the original table
    movies["genres"] = movies["genres"].str.replace("|", " ", regex=False)

    # TF-IDF turns the genre text of each movie into a vector of numbers
    tfidf = TfidfVectorizer()                       # create the tool
    tfidf_matrix = tfidf.fit_transform(movies["genres"])  # learn + transform all movies at once

    # Cosine similarity compares every movie vector with every other movie vector
    similarity = cosine_similarity(tfidf_matrix)    # result: a big square table of closeness

    return similarity, movies


if __name__ == "__main__":
    movies = pd.read_csv("data/movies.csv")          # load movies
    similarity, movies = build_similarity(movies)    # build the similarity table

    print("Similarity matrix shape:", similarity.shape)  # should be (num_movies, num_movies)

    # Quick check: find movies most similar to movie at row 0 (Toy Story)
    movie_index = 0
    scores = list(enumerate(similarity[movie_index]))   # (index, similarity) for every movie
    scores = sorted(scores, key=lambda x: x[1], reverse=True)  # sort by similarity, highest first

    print(f"\nMovies similar to: {movies.iloc[movie_index]['title']}")
    for index, score in scores[1:6]:   # skip [0] (itself), show next 5
        print(f"  {movies.iloc[index]['title']}  (score: {score:.3f})")