import pandas as pd  # for handling tables


def train_test_split_by_time(ratings, test_size=0.2):  # split each user's history by time
    # Sort all ratings by time, so older interactions come first
    ratings = ratings.sort_values("timestamp")

    train_list = []  # will hold the "past" rows (for training)
    test_list = []   # will hold the "future" rows (for testing)

    # Go through each user separately
    for user_id, user_data in ratings.groupby("userId"):
        n = len(user_data)              # how many ratings this user has
        n_test = int(n * test_size)     # how many go to test (last 20%)

        if n_test == 0:                 # skip users with too few ratings to test
            train_list.append(user_data)
            continue

        # The earliest ratings go to train, the latest go to test
        train_list.append(user_data.iloc[:-n_test])  # all rows except last n_test
        test_list.append(user_data.iloc[-n_test:])   # the last n_test rows

    # Combine all users rows back into two tables
    train = pd.concat(train_list)
    test = pd.concat(test_list)

    return train, test


if __name__ == "__main__":  # run only if this file is run directly
    ratings = pd.read_csv("data/ratings.csv")  # load data

    train, test = train_test_split_by_time(ratings)  # split it

    print("Total ratings:", len(ratings))   # show sizes to confirm the split
    print("Train ratings:", len(train))
    print("Test ratings:", len(test))