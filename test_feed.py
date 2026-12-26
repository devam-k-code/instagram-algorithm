import numpy as np
import pytest

from feed import compare, rank, setup
from model import like_rate


@pytest.fixture(scope="module")
def app():
    return setup(seed=1)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_ranked_feed_beats_newest_and_random(seed):
    world, posts, model, rng = setup(seed)
    result = compare(world, posts, model, rng)
    assert result["ranked"] > 1.2 * result["newest"]
    assert result["ranked"] > 1.2 * result["random"]


def test_best_feed_is_not_beaten(app):
    world, posts, model, rng = app
    result = compare(world, posts, model, rng)
    assert result["best"] >= max(result.values())


def test_feed_is_sorted_and_only_from_followed_accounts(app):
    world, posts, model, _ = app
    for user in range(20):
        feed, chance = rank(world, posts, model, user)
        assert len(set(feed)) == 10
        assert np.bincount(posts.author[feed]).max() <= 2
        assert world.follows[user, posts.author[feed]].all()
        assert (np.diff(chance) <= 0).all()
        assert ((chance > 0) & (chance < 1)).all()


def test_nobody_follows_themselves(app):
    assert not app[0].follows.diagonal().any()


def test_same_seed_gives_same_feed(app):
    world, posts, model, _ = setup(seed=1)
    assert (rank(world, posts, model, 0)[0] == rank(*app[:3], 0)[0]).all()


def test_like_rate_pulls_small_groups_to_the_average():
    group = np.array([0] * 100 + [1])
    liked = np.array([True] * 50 + [False] * 50 + [True])
    rate = like_rate(group, liked, 3)
    average = liked.mean()
    assert rate[0] == pytest.approx(0.5, abs=0.01)
    assert average < rate[1] < 0.65  # one like out of one view is not a 100% rate
    assert rate[2] == pytest.approx(average)  # never seen
