# fake users and posts. the model never sees interests or quality,
# only the simulator and the scoring in feed.py do
from dataclasses import dataclass

import numpy as np

DEFAULT_USERS = 200
TOPICS = ["food", "travel", "fitness", "memes", "music", "fashion", "gaming", "pets"]


@dataclass
class World:
    interests: np.ndarray  # users x topics, each row adds up to 1
    quality: np.ndarray    # how good each user's posts are
    follows: np.ndarray    # users x users, True if row follows column


@dataclass
class Posts:
    author: np.ndarray
    topic: np.ndarray
    age: np.ndarray  # hours


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def make_world(rng, users=DEFAULT_USERS, follows=30):
    interests = rng.dirichlet(np.full(len(TOPICS), 0.4), size=users)
    quality = rng.normal(size=users)
    following = np.zeros((users, users), dtype=bool)
    if follows == 0:
        return World(interests, quality, following)

    for user in range(users):
        # people mostly follow accounts that share their interests
        chance = np.exp(3 * interests @ interests[user])
        chance[user] = 0   # can't follow yourself
        picked = rng.choice(users, follows, replace=False, p=chance / chance.sum())
        following[user, picked] = True
    return World(interests, quality, following)


def make_posts(world, rng, per_user=5):
    author = np.repeat(np.arange(len(world.quality)), per_user)
    topic = np.array([rng.choice(len(TOPICS), p=world.interests[a]) for a in author], dtype=int)
    return Posts(author, topic, rng.uniform(0, 48, size=len(author)))


def like_chance(world, posts, user, post):
    interest = world.interests[user, posts.topic[post]]
    return sigmoid(-3 + 4 * interest + 0.7 * world.quality[posts.author[post]] - 0.02 * posts.age[post])


def simulate_views(world, posts, rng, n=40000):
    # random users see random posts from accounts they follow
    user, post = np.nonzero(world.follows[:, posts.author])
    pick = rng.integers(len(user), size=n)
    user, post = user[pick], post[pick]
    chance = like_chance(world, posts, user, post)
    liked = rng.random(n) < chance
    commented = rng.random(n) < 0.2 * chance   # people comment a lot less
    return user, post, liked, commented
