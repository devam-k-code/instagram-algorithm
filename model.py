import numpy as np

from sim import TOPICS, sigmoid


def like_rate(index, liked, shape):
    """Likes per view for each group, pulled toward the average when there are few views."""
    views, likes = np.zeros(shape), np.zeros(shape)
    np.add.at(views, index, 1)
    np.add.at(likes, index, liked)
    return (likes + 5 * liked.mean()) / (views + 5)


class LikeModel:
    """Logistic regression on what the app can actually see."""

    def fit(self, posts, views, users):
        user, post, liked, _ = views
        # rates come from the first half and training from the second,
        # otherwise a like would help predict itself
        half = len(user) // 2
        u, p, y = user[:half], post[:half], liked[:half]
        self.topic_rate = like_rate((u, posts.topic[p]), y, (users, len(TOPICS)))
        self.author_rate = like_rate(posts.author[p], y, users)

        x = self.features(posts, user[half:], post[half:])
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        x = self.prepare(x)
        y = liked[half:]
        self.weights = np.zeros(x.shape[1])
        for _ in range(500):
            self.weights -= 0.5 * x.T @ (sigmoid(x @ self.weights) - y) / len(y)
        return self

    def features(self, posts, user, post):
        return np.column_stack([
            self.topic_rate[user, posts.topic[post]],
            self.author_rate[posts.author[post]],
            posts.age[post],
        ])

    def prepare(self, x):
        return np.column_stack([np.ones(len(x)), (x - self.mean) / self.std])

    def predict(self, posts, user, post):
        """Chance that this user likes each of these posts."""
        user = np.full(len(post), user)
        return sigmoid(self.prepare(self.features(posts, user, post)) @ self.weights)
