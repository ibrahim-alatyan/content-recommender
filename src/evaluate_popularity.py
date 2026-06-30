import pandas as pd
from popularity_model import get_popular_items
from evaluation import train_test_split_by_time
from metrics import recall_at_k , ndcg_at_k


def evaluate_popularity(train, test, k=10):
    # measure the popularity model on all users
    # Build ONE recommendation list from the training data (same for everyone)
    popular_items = get_popular_items(train, top_n=k)   # top-k popular movies
    recommended = list(popular_items.index)             # get their movieIds as a list

    recalls = []  # will collect each user's recall
    ndcgs = []    # will collect each user's ndcg

    # Go through each user in the TEST set
    for user_id, user_data in test.groupby("userId"):
        # The movies this user actually watched in the future (the answers)
        relevant = list(user_data["movieId"])

        # Compare our recommendations against what they really watched
        recalls.append(recall_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))

    # Average across all users
    avg_recall = sum(recalls) / len(recalls)
    avg_ndcg = sum(ndcgs) / len(ndcgs)

    return avg_recall, avg_ndcg


if __name__ == "__main__":
    ratings = pd.read_csv("data/ratings.csv")          # load data
    train, test = train_test_split_by_time(ratings)    # split into past/future

    recall, ndcg = evaluate_popularity(train, test, k=10)  # run the evaluation

    print("Popularity model results:")
    print(f"Recall@10: {recall:.4f}")   # show 4 decimals
    print(f"NDCG@10:   {ndcg:.4f}")