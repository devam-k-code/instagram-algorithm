import numpy as np

from sim import TOPICS, sigmoid


def like_rate(index, liked, shape):
    # likes / views for each group. the 5 pulls groups with few views toward the average,
    # so one like out of one view does not count as 100%
    views, likes = np.zeros(shape), np.zeros(shape)
    np.add.at(views, index, 1)
    np.add.at(likes, index, liked)
    return (likes + 5 * np.mean(liked)) / (views + 5)


class Model:
    # logistic regression, using only what a real app could see

    def fit(self, posts, user, post, labels, users):
        # rates come from the first half and training from the second,
        # otherwise an interaction would help predict itself
        half = len(user) // 2
        u, p, y = user[:half], post[:half], labels[:half]
        self.topic_rate = like_rate((u, posts.topic[p]), y, (users, len(TOPICS)))
        self.author_rate = like_rate(posts.author[p], y, users)

        x = self.features(posts, user[half:], post[half:])
        self.mean, self.std = x.mean(axis=0), x.std(axis=0)
        self.std[self.std == 0] = 1   # all the same age, would divide by 0
        x = self.prepare(x)
        y = labels[half:]
        self.weights = np.zeros(x.shape[1])
        # gradient descent: move the weights a bit toward fewer mistakes, 500 times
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
        user = np.full(len(post), user)
        return sigmoid(self.prepare(self.features(posts, user, post)) @ self.weights)
