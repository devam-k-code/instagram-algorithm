import numpy as np
import pytest

from feed import WEIGHTS, calibration, candidates, compare, main, rank, setup
from model import Model, like_rate
from sim import Posts, World, like_chance, make_posts, make_world, sigmoid, simulate_views


@pytest.fixture(scope="module")
def app():
    return setup(seed=1)


def test_setup_trains_on_old_posts_and_returns_fresh_posts(monkeypatch):
    old, fresh = object(), object()
    batches = iter([old, fresh])
    trained = []

    def views(world, posts, rng):
        assert posts is old
        return [0], [0], [True], [False]

    def fit(self, posts, user, post, labels, users):
        trained.append(posts)
        return self

    monkeypatch.setattr("feed.make_posts", lambda world, rng: next(batches))
    monkeypatch.setattr("feed.simulate_views", views)
    monkeypatch.setattr(Model, "fit", fit)

    _, posts, _, _ = setup()
    assert trained == [old, old]
    assert posts is fresh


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


def test_sigmoid_extreme_inputs():
    with np.errstate(over="raise"):
        probs = sigmoid(np.array([-1000, 1000]))
    np.testing.assert_array_equal(probs, [0.0, 1.0])


@pytest.mark.parametrize("follows", [-1, 3, 4])
def test_make_world_rejects_invalid_follows(follows):
    with pytest.raises(ValueError, match="follows"):
        make_world(np.random.default_rng(1), users=3, follows=follows)


def test_simulate_views_only_shows_followed_authors():
    rng = np.random.default_rng(1)
    world = make_world(rng, users=10, follows=3)
    posts = make_posts(world, rng)
    user, post, _, _ = simulate_views(world, posts, rng, n=100)
    assert len(user) == len(post) == 100
    assert world.follows[user, posts.author[post]].all()


def test_simulate_views_rejects_no_followed_posts():
    rng = np.random.default_rng(1)
    world = make_world(rng, users=3, follows=0)
    posts = make_posts(world, rng)
    with pytest.raises(ValueError, match="no followed posts"):
        simulate_views(world, posts, rng)


@pytest.mark.parametrize("follows", [0, 2])
def test_make_world_follow_limits(follows):
    world = make_world(np.random.default_rng(1), users=3, follows=follows)
    assert (world.follows.sum(axis=1) == follows).all()
    assert not world.follows.diagonal().any()


def test_rank_and_calibration_with_empty_posts(app):
    world, _, model, rng = app
    posts = make_posts(world, rng, per_user=0)
    assert np.issubdtype(posts.topic.dtype, np.integer)
    feed, scores = rank(world, posts, model, 0)
    assert len(feed) == len(scores) == 0
    assert calibration(world, posts, model) == []


@pytest.mark.parametrize("size", [0, -1])
def test_rank_rejects_nonpositive_size(app, size):
    world, posts, model, _ = app
    with pytest.raises(ValueError, match="size must be positive"):
        rank(world, posts, model, 0, size=size)


@pytest.mark.parametrize("size", [0, -1])
def test_compare_rejects_nonpositive_size(app, size):
    world, posts, model, rng = app
    with pytest.raises(ValueError, match="size must be positive"):
        compare(world, posts, model, rng, size=size)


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


@pytest.mark.parametrize("order", [[0, 3, 1, 4, 2], [4, 2, 0, 1, 3]])
def test_compare_newest_uses_youngest_eligible_posts(app, monkeypatch, order):
    _, _, model, _ = app
    rng = np.random.default_rng(1)
    world = make_world(rng, users=2, follows=1)
    posts = Posts(author=np.array([0, 1, 1, 1, 1])[order], topic=np.zeros(5, dtype=int),
                  age=np.array([0, 1, 2, 12, 24])[order])
    chance = np.array([0.1, 0.2, 0.6, 0.9, 0.8])[order]
    monkeypatch.setattr("feed.like_chance", lambda world, posts, user, post: chance[post])

    result = compare(world, posts, model, rng, size=2)
    assert result["newest"] == pytest.approx(((0.2 + 0.6) / 2 + 0.1) / 2)


def test_compare_skips_users_without_candidates(app):
    _, _, model, _ = app
    rng = np.random.default_rng(1)
    world = make_world(rng, users=3, follows=1)
    posts = Posts(author=np.array([0]), topic=np.array([0]), age=np.array([2]))
    expected = np.mean([like_chance(world, posts, user, 0) for user in (1, 2)])
    result = compare(world, posts, model, rng)
    for name in ("best", "ranked", "newest", "random"):
        assert result[name] == pytest.approx(expected)


def test_compare_without_candidates(app):
    world, _, model, rng = app
    posts = make_posts(world, rng, per_user=0)
    result = compare(world, posts, model, rng)
    assert result == {"best": 0, "ranked": 0, "newest": 0, "random": 0}


@pytest.mark.parametrize("follows", [1, 2])
def test_candidates_include_each_eligible_post_once_with_few_suggestions(follows):
    rng = np.random.default_rng(1)
    world = make_world(rng, users=3, follows=follows)
    posts = make_posts(world, rng, per_user=2)
    post = candidates(world, posts, 0)
    assert sorted(post) == np.flatnonzero(posts.author != 0).tolist()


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


def test_calibration_bin_boundaries(app, monkeypatch):
    world, posts, model, _ = app
    users = len(world.quality)
    monkeypatch.setattr("feed.candidates", lambda world, posts, user: np.arange(3))
    monkeypatch.setattr(model[0], "predict", lambda *args: np.array([0, 0.5, 1]))
    monkeypatch.setattr("feed.like_chance", lambda *args: np.array([0.8, 0.2, 0.4]))
    result = calibration(world, posts, model, bins=2)
    np.testing.assert_allclose(result, [(users, 0, 0.8), (2 * users, 0.75, 0.3)])


@pytest.mark.parametrize("bins", [0, -1])
def test_calibration_rejects_nonpositive_bins(app, bins):
    world, posts, model, _ = app
    with pytest.raises(ValueError, match="bins must be positive"):
        calibration(world, posts, model, bins=bins)


def test_negative_seed(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["feed.py", "--seed", "-1"])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--seed must be non-negative" in capsys.readouterr().err


@pytest.mark.parametrize("user", [-1, 200])
def test_invalid_user_before_setup(user, monkeypatch, capsys):
    def fail_setup(seed):
        pytest.fail("setup called for an invalid user")

    monkeypatch.setattr("feed.setup", fail_setup)
    monkeypatch.setattr("sys.argv", ["feed.py", "--user", str(user)])
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
    assert "--user must be between 0 and 199" in capsys.readouterr().err


def test_printed_suggestions(app, monkeypatch, capsys):
    world, posts, _, _ = app
    post = candidates(world, posts, 0)
    followed = world.follows[0, posts.author[post]]
    pair = [post[followed][0], post[~followed][0]]
    monkeypatch.setattr("sys.argv", ["feed.py"])
    monkeypatch.setattr("feed.setup", lambda seed: app)
    monkeypatch.setattr("feed.rank", lambda *args: (pair, [0.5, 0.4]))
    monkeypatch.setattr("feed.compare", lambda *args: {})
    main()
    lines = [line for line in capsys.readouterr().out.splitlines() if "by user" in line]
    assert "score 0.500" in lines[0]
    assert "suggested" not in lines[0]
    assert "suggested" in lines[1]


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


@pytest.mark.parametrize("views", [0, 1])
def test_fit_rejects_too_few_views(views):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    user = np.zeros(views, dtype=int)
    post = np.zeros(views, dtype=int)
    liked = np.zeros(views, dtype=bool)
    with pytest.raises(ValueError, match="at least two training views"):
        Model().fit(posts, user, post, liked, users=2)


@pytest.mark.parametrize("user, post, labels", [
    ([[0], [1]], [0, 0], [1, 0]),
    ([0, 1], [[0], [0]], [1, 0]),
    ([0, 1], [0, 0], [[1], [0]]),
])
def test_fit_rejects_column_vectors(user, post, labels):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    with pytest.raises(ValueError, match="one-dimensional"):
        Model().fit(posts, np.array(user), np.array(post), np.array(labels), users=2)


@pytest.mark.parametrize("n_user, n_post, n_labels", [(2, 3, 3), (3, 2, 3), (3, 3, 2)])
def test_fit_rejects_mismatched_lengths(n_user, n_post, n_labels):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    user = np.zeros(n_user, dtype=int)
    post = np.zeros(n_post, dtype=int)
    labels = np.zeros(n_labels, dtype=bool)
    with pytest.raises(ValueError, match="same length"):
        Model().fit(posts, user, post, labels, users=2)


@pytest.mark.parametrize("user, post, field", [
    ([-1, 0], [0, 0], "user"),
    ([0, -1], [0, 0], "user"),
    ([0, 0], [-1, 0], "post"),
    ([0, 0], [0, -1], "post"),
    ([2, 0], [0, 0], "user"),
    ([0, 2], [0, 0], "user"),
    ([0, 0], [1, 0], "post"),
    ([0, 0], [0, 1], "post"),
    ([3, 0], [0, 0], "user"),
    ([0, 0], [0, 2], "post"),
])
def test_fit_rejects_out_of_range_ids(user, post, field):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    liked = np.array([True, False])
    with pytest.raises(ValueError, match=field):
        Model().fit(posts, np.array(user), np.array(post), liked, users=2)


@pytest.mark.parametrize("labels", [[-1, 0], [0, 2], [0.5, 1], [1, np.nan]])
def test_fit_rejects_nonbinary_labels(labels):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    user = np.zeros(2, dtype=int)
    post = np.zeros(2, dtype=int)
    with pytest.raises(ValueError, match="labels"):
        Model().fit(posts, user, post, np.array(labels), users=2)


@pytest.mark.parametrize("dtype", [bool, int, float])
def test_fit_accepts_binary_labels(dtype):
    posts = Posts(author=np.array([1]), topic=np.array([0]), age=np.array([2]))
    user = np.zeros(2, dtype=int)
    post = np.zeros(2, dtype=int)
    labels = np.array([0, 1], dtype=dtype)
    model = Model().fit(posts, user, post, labels, users=2)
    assert np.isfinite(model.weights).all()


def test_fit_predicts_the_same_with_list_and_array_labels():
    posts = Posts(author=np.array([1, 2]), topic=np.array([0, 1]), age=np.array([2, 5]))
    user = np.zeros(4, dtype=int)
    post = np.array([0, 1, 0, 1])
    labels = [1, 0, 1, 0]

    first = Model().fit(posts, user, post, labels, users=3)
    second = Model().fit(posts, user, post, np.array(labels), users=3)
    np.testing.assert_array_equal(first.predict(posts, 0, post), second.predict(posts, 0, post))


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


@pytest.mark.parametrize("user, post, field", [
    (-1, [0, 1], "user"),
    (0, [0, -1], "post"),
])
def test_predict_rejects_negative_ids(app, user, post, field):
    _, posts, model, _ = app
    with pytest.raises(ValueError, match=field):
        model[0].predict(posts, user, np.array(post))


@pytest.mark.parametrize("post", [[[0, 1]], [[0], [1]]])
def test_predict_rejects_multidimensional_posts(app, post):
    _, posts, model, _ = app
    with pytest.raises(ValueError, match="post must be one-dimensional"):
        model[0].predict(posts, 0, np.array(post))


def test_predict_user_id_bounds(app):
    _, posts, model, _ = app
    users = len(model[0].topic_rate)
    post = np.array([0])
    assert np.isfinite(model[0].predict(posts, users - 1, post)[0])
    with pytest.raises(ValueError, match="user"):
        model[0].predict(posts, users, post)


def test_predict_post_id_bounds(app):
    _, posts, model, _ = app
    count = len(posts.author)
    assert np.isfinite(model[0].predict(posts, 0, np.array([count - 1]))[0])
    with pytest.raises(ValueError, match="post"):
        model[0].predict(posts, 0, np.array([0, count]))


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
