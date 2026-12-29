import numpy as np
import pytest

from feed import WEIGHTS, calibration, candidates, compare, rank, setup
from model import Model, like_rate
from sim import Posts, World, like_chance, make_posts, make_world, simulate_views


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


def test_like_chance_depends_on_interest_quality_and_age():
    world = World(
        interests=np.array([[0.2, 0.8], [0.5, 0.5], [0.5, 0.5]]),
        quality=np.array([0.0, 0.0, 1.0]),
        follows=np.zeros((3, 3), dtype=bool),
    )
    posts = Posts(
        author=np.array([1, 1, 2, 1]),
        topic=np.array([0, 1, 0, 0]),
        age=np.array([1, 1, 1, 24]),
    )
    base, more_interest, better_author, older = like_chance(world, posts, 0, np.arange(4))
    assert more_interest > base
    assert better_author > base
    assert older < base


def test_single_user_follows_nobody(recwarn):
    world = make_world(np.random.default_rng(1), users=1, follows=0)
    assert world.follows.tolist() == [[False]]
    assert not recwarn


def test_simulate_views_only_shows_followed_authors():
    rng = np.random.default_rng(1)
    world = make_world(rng, users=10, follows=3)
    posts = make_posts(world, rng)
    user, post, _, _ = simulate_views(world, posts, rng, n=100)
    assert len(user) == len(post) == 100
    assert world.follows[user, posts.author[post]].all()


def test_compare_with_fewer_candidates_than_feed_size(app):
    _, _, model, _ = app
    rng = np.random.default_rng(1)
    world = make_world(rng, users=3, follows=1)
    posts = make_posts(world, rng, per_user=2)
    result = compare(world, posts, model, rng, size=10)
    assert result["random"] == pytest.approx(result["best"])


def test_compare_matches_ranked_length_after_author_cap(app):
    _, _, model, _ = app
    world = make_world(np.random.default_rng(1), users=2, follows=1)
    posts = Posts(author=np.ones(5, dtype=int), topic=np.zeros(5, dtype=int),
                  age=np.array([1, 2, 12, 24, 48]))
    chance = like_chance(world, posts, 0, np.arange(5))
    sample = np.random.default_rng(1).choice(5, 2, replace=False)
    result = compare(world, posts, model, np.random.default_rng(1))
    assert result["best"] == pytest.approx(chance[:2].mean())
    assert result["best"] >= result["ranked"]
    assert result["newest"] == pytest.approx(chance[:2].mean())
    assert result["random"] == pytest.approx(chance[sample].mean())


def test_compare_skips_users_without_candidates(app):
    _, _, model, _ = app
    rng = np.random.default_rng(1)
    world = make_world(rng, users=3, follows=1)
    posts = Posts(author=np.array([0]), topic=np.array([0]), age=np.array([2]))
    expected = np.mean([like_chance(world, posts, user, 0) for user in (1, 2)])
    result = compare(world, posts, model, rng)
    for name in ("best", "ranked", "newest", "random"):
        assert result[name] == pytest.approx(expected)


def test_feed_is_sorted_and_includes_suggestions_as_candidates(app):
    world, posts, model, _ = app
    for user in range(20):
        post = candidates(world, posts, user)
        followed = np.flatnonzero(world.follows[user, posts.author])
        assert set(followed) <= set(post)
        assert len(post) == len(set(post)) == len(followed) + 30
        assert user not in posts.author[post]

        feed, chance = rank(world, posts, model, user)
        assert len(set(feed)) == 10
        assert np.bincount(posts.author[feed]).max() <= 2
        assert set(feed) <= set(post)
        assert (np.diff(chance) <= 0).all()
        assert ((chance > 0) & (chance < 1)).all()


def test_rank_combines_like_and_comment_predictions(app):
    world, posts, model, _ = app
    likes, comments = model
    post = candidates(world, posts, 0)
    liked = likes.predict(posts, 0, post)
    commented = comments.predict(posts, 0, post)
    assert 0 < commented.mean() < liked.mean()
    expected = WEIGHTS[0] * liked + WEIGHTS[1] * commented
    feed, scores = rank(world, posts, model, 0, size=2)
    top = np.argsort(-expected)[:2]
    np.testing.assert_array_equal(feed, post[top])
    np.testing.assert_allclose(scores, expected[top])


def test_calibration_groups_by_predicted_like_chance(app, monkeypatch):
    world, posts, model, _ = app
    users = len(world.quality)
    monkeypatch.setattr("feed.candidates", lambda world, posts, user: np.arange(4))
    monkeypatch.setattr(model[0], "predict", lambda *args: np.array([0, 0.2, 0.75, 1]))
    monkeypatch.setattr("feed.like_chance", lambda *args: np.array([0.8, 0.4, 0.1, 0.3]))
    result = calibration(world, posts, model, bins=4)
    np.testing.assert_allclose(result, [(2 * users, 0.1, 0.6), (2 * users, 0.875, 0.2)])

    result = calibration(world, posts, model, bins=1)
    np.testing.assert_allclose(result, [(4 * users, 0.4875, 0.4)])


def test_comments_are_rarer_than_likes(app):
    world, posts, _, _ = app
    _, _, liked, commented = simulate_views(world, posts, np.random.default_rng(1))
    assert commented.shape == liked.shape
    assert 0 < commented.mean() < liked.mean()


def test_nobody_follows_themselves(app):
    assert not app[0].follows.diagonal().any()


def test_same_seed_gives_same_feed(app):
    world, posts, model, _ = setup(seed=1)
    assert (rank(world, posts, model, 0)[0] == rank(*app[:3], 0)[0]).all()


def test_second_half_labels_do_not_affect_topic_or_author_rates():
    posts = Posts(author=np.array([1, 2]), topic=np.array([0, 1]), age=np.array([2, 5]))
    user = np.zeros(4, dtype=int)
    post = np.array([0, 1, 0, 1])
    liked = np.array([True, False, False, False])
    changed = liked.copy()
    changed[len(liked) // 2:] = True

    first = Model().fit(posts, user, post, liked, users=3)
    second = Model().fit(posts, user, post, changed, users=3)
    np.testing.assert_array_equal(first.topic_rate, second.topic_rate)
    np.testing.assert_array_equal(first.author_rate, second.author_rate)


def test_predictions_are_finite_when_posts_have_the_same_age():
    posts = Posts(author=np.array([1, 2]), topic=np.array([0, 1]), age=np.array([5, 5]))
    user = np.zeros(4, dtype=int)
    post = np.array([0, 1, 0, 1])
    liked = np.array([True, False, True, False])
    model = Model().fit(posts, user, post, liked, users=3)
    assert np.isfinite(model.predict(posts, 0, np.arange(2))).all()


def test_like_rate_pulls_small_groups_to_the_average():
    group = np.array([0] * 100 + [1])
    liked = np.array([True] * 50 + [False] * 50 + [True])
    rate = like_rate(group, liked, 3)
    average = liked.mean()
    assert rate[0] == pytest.approx(0.5, abs=0.01)
    assert average < rate[1] < 0.65  # one like out of one view is not a 100% rate
    assert rate[2] == pytest.approx(average)  # never seen
