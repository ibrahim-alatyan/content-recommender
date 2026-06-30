import numpy as np  # for math


def recall_at_k(recommended, relevant, k=10):  # measure how many relevant items we caught
    # Take only the top-k recommended items
    recommended_k = recommended[:k]

    # Count how many of our recommendations are actually relevant (user really watched)
    hits = len(set(recommended_k) & set(relevant))

    # Avoid dividing by zero if the user has no relevant items
    if len(relevant) == 0:
        return 0.0

    # Recall = (correct hits) / (total items the user actually watched)
    return hits / len(relevant)


def dcg_at_k(recommended, relevant, k=10):  # Discounted Cumulative Gain: rewards correct items near the top
    recommended_k = recommended[:k]  # take only the top-k recommendations

    dcg = 0.0  # start the score at zero
    # Go through each recommendation with its position (i starts at 0)
    for i, item in enumerate(recommended_k):
        if item in relevant:  # if this recommendation is actually relevant
            # Add points, but discounted by position: lower positions give fewer points
            dcg += 1.0 / np.log2(i + 2)  # i+2 because log2(1)=0; this avoids dividing by zero
    return dcg


def ndcg_at_k(recommended, relevant, k=10):  # Normalized DCG: scales the score between 0 and 1
    # The score our recommendations actually got
    actual_dcg = dcg_at_k(recommended, relevant, k)

    # The best possible score: if all relevant items were ranked perfectly at the top
    ideal_recommended = list(relevant)            # pretend we recommended the relevant items
    ideal_dcg = dcg_at_k(ideal_recommended, relevant, k)

    if ideal_dcg == 0:  # avoid dividing by zero
        return 0.0

    # Normalize: our score divided by the perfect score
    return actual_dcg / ideal_dcg


if __name__ == "__main__":
    recommended = [1, 2, 3, 4, 5]   # what we recommended
    relevant = [3, 5, 9]            # what the user actually watched

    print("Recall@5:", recall_at_k(recommended, relevant, k=5))
    print("NDCG@5:", ndcg_at_k(recommended, relevant, k=5))