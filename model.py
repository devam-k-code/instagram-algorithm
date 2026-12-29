import numpy as np

from sim import TOPICS, sigmoid


def like_rate(index, liked, shape):
    """Likes per view for each group, pulled toward the average when there are few views."""
    views, likes = np.zeros(shape), np.zeros(shape)
    np.add.at(views, index, 1)
    np.add.at(likes, index, liked)
    return (likes + 5 * np.mean(liked)) / (views + 5)


class Model:
    """Logistic regression on what the app can actually see."""

    def fit(self, posts, user, post, labels, users):
        if np.ndim(user) != 1 or np.ndim(post) != 1 or np.ndim(labels) != 1:
            raise ValueError("user, post and labels must be one-dimensional")
        if not len(user) == len(post) == len(labels):
            raise ValueError("user, post and labels must have the same length")
        if len(user) < 2:
            raise ValueError("fit requires at least two training views")
        if np.min(user) < 0:
            raise ValueError("user IDs must be non-negative")
        if np.min(post) < 0:
            raise ValueError("post IDs must be non-negative")
        if np.max(user) >= users:
            raise ValueError("user IDs must be less than users")
        if np.max(post) >= len(posts.author):
            raise ValueError("post IDs must be less than the post count")
        if not np.isin(labels, [0, 1]).all():
            raise ValueError("labels must be 0 or 1")

        # rates come from the first half and training from the second,
        # otherwise an interaction would help predict itself
        half = len(user) // 2
        u, p, y = user[:half], post[:half], labels[:half]
        self.topic_rate = like_rate((u, posts.topic[p]), y, (users, len(TOPICS)))
        self.author_rate = like_rate(posts.author[p], y, users)

        x = self.features(posts, user[half:], post[half:])
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std == 0] = 1
        x = self.prepare(x)
        y = labels[half:]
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
        """Chance of the interaction for each post."""
        if np.ndim(post) > 1:
            raise ValueError("post must be one-dimensional")
        if np.any(np.asarray(user) < 0):
            raise ValueError("user IDs must be non-negative")
        if np.any(np.asarray(post) < 0):
            raise ValueError("post IDs must be non-negative")
        if np.any(np.asarray(user) >= len(self.topic_rate)):
            raise ValueError("user IDs must be less than users")
        if np.any(np.asarray(post) >= len(posts.author)):
            raise ValueError("post IDs must be less than the post count")
        user = np.full(len(post), user)
        return sigmoid(self.prepare(self.features(posts, user, post)) @ self.weights)
