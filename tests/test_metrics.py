import sys
import os

# Let the tests find our code in the src folder
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from metrics import recall_at_k, ndcg_at_k   # import the functions we want to test


def test_recall_perfect():
    # If every recommendation is relevant, recall should be 1.0
    recommended = [1, 2, 3]
    relevant = [1, 2, 3]
    assert recall_at_k(recommended, relevant, k=3) == 1.0


def test_recall_half():
    # 1 of 2 relevant items caught -> recall = 0.5
    recommended = [1, 9, 9, 9]
    relevant = [1, 2]
    assert recall_at_k(recommended, relevant, k=4) == 0.5


def test_recall_empty_relevant():
    # If the user has no relevant items, recall should be 0.0 (no crash)
    assert recall_at_k([1, 2, 3], [], k=3) == 0.0


def test_ndcg_perfect_order():
    # Perfect ranking -> ndcg should be 1.0
    recommended = [1, 2, 3]
    relevant = [1, 2, 3]
    assert ndcg_at_k(recommended, relevant, k=3) == 1.0


def test_ndcg_between_zero_and_one():
    # NDCG must always stay within [0, 1]
    recommended = [9, 8, 1, 7, 2]
    relevant = [1, 2]
    score = ndcg_at_k(recommended, relevant, k=5)
    assert 0.0 <= score <= 1.0