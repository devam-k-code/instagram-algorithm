"""Fake users and posts. Interests and quality are hidden: only the simulator
and the scoring in feed.py's compare() may look at them, never the model."""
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
    x = np.asarray(x, dtype=float)
    return np.exp(-np.logaddexp(0, -x))


def make_world(rng, users=DEFAULT_USERS, follows=30):
    if follows < 0 or follows >= users:
        raise ValueError("follows must be nonnegative and less than users")

    interests = rng.dirichlet(np.full(len(TOPICS), 0.4), size=users)
    quality = rng.normal(size=users)
    # people mostly follow accounts that share their interests
    score = 3 * interests @ interests.T + rng.gumbel(size=(users, users))
    np.fill_diagonal(score, -np.inf)
    following = np.zeros((users, users), dtype=bool)
    top = np.argsort(-score, axis=1)[:, :follows]
    np.put_along_axis(following, top, True, axis=1)
    return World(interests, quality, following)


def make_posts(world, rng, per_user=5):
    author = np.repeat(np.arange(len(world.quality)), per_user)
    topic = np.array([rng.choice(len(TOPICS), p=world.interests[a]) for a in author], dtype=int)
    return Posts(author, topic, rng.uniform(0, 48, size=len(author)))


def like_chance(world, posts, user, post):
    interest = world.interests[user, posts.topic[post]]
    return sigmoid(-3 + 4 * interest + 0.7 * world.quality[posts.author[post]] - 0.02 * posts.age[post])


def simulate_views(world, posts, rng, n=40000):
    """Random users see random posts from accounts they follow."""
    user, post = np.nonzero(world.follows[:, posts.author])
    if len(user) == 0:
        raise ValueError("no followed posts available to simulate views")
    pick = rng.integers(len(user), size=n)
    user, post = user[pick], post[pick]
    chance = like_chance(world, posts, user, post)
    liked = rng.random(n) < chance
    comment_chance = 0.2 * chance
    commented = rng.random(n) < comment_chance
    return user, post, liked, commented
