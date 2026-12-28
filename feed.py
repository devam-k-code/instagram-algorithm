import argparse

import numpy as np

from model import Model
from sim import DEFAULT_USERS, TOPICS, like_chance, make_posts, make_world, simulate_views

WEIGHTS = (0.4, 0.6)  # likes, comments


def setup(seed=0):
    rng = np.random.default_rng(seed)
    world = make_world(rng)
    old_posts = make_posts(world, rng)
    user, post, liked, commented = simulate_views(world, old_posts, rng)
    users = len(world.quality)
    likes = Model().fit(old_posts, user, post, liked, users)
    comments = Model().fit(old_posts, user, post, commented, users)
    # rank posts the model has never seen
    return world, make_posts(world, rng), (likes, comments), rng


def candidates(world, posts, user):
    followed = world.follows[user, posts.author]
    other = posts.author != user
    pool = np.flatnonzero(other & ~followed)
    # Keep the same suggestions for each ordering in compare().
    rng = np.random.default_rng(user)
    suggested = rng.choice(pool, min(30, len(pool)), replace=False)
    return np.concatenate((np.flatnonzero(other & followed), suggested))


def rank(world, posts, model, user, size=10):
    if size <= 0:
        raise ValueError("size must be positive")
    post = candidates(world, posts, user)
    likes, comments = model
    score = (WEIGHTS[0] * likes.predict(posts, user, post)
             + WEIGHTS[1] * comments.predict(posts, user, post))
    order = []
    counts = {}
    for i in np.argsort(-score):
        if len(order) >= size:
            break
        author = posts.author[post[i]]
        count = counts.get(author, 0)
        if count < 2:
            order.append(i)
            counts[author] = count + 1
    return post[order], score[order]


def compare(world, posts, model, rng, size=10):
    """Average real like chance of the top posts, for each way of ordering them."""
    if size <= 0:
        raise ValueError("size must be positive")
    totals = {"best": 0, "ranked": 0, "newest": 0, "random": 0}
    count = 0
    for user in range(len(world.quality)):
        post = candidates(world, posts, user)
        if len(post) == 0:
            continue
        count += 1
        ranked, _ = rank(world, posts, model, user, size)
        n = len(ranked)
        feeds = {
            "best": post[np.argsort(-like_chance(world, posts, user, post))[:n]],
            "ranked": ranked,
            "newest": post[np.argsort(posts.age[post])[:n]],
            "random": rng.choice(post, n, replace=False),
        }
        for name, feed in feeds.items():
            totals[name] += like_chance(world, posts, user, feed).mean()
    if count:
        for name in totals:
            totals[name] /= count
    return totals


def calibration(world, posts, model, bins=10):
    """Count, mean prediction and mean real like chance for each nonempty bucket."""
    if bins <= 0:
        raise ValueError("bins must be positive")
    likes, _ = model
    count = np.zeros(bins, dtype=int)
    predicted = np.zeros(bins)
    real = np.zeros(bins)
    for user in range(len(world.quality)):
        post = candidates(world, posts, user)
        chance = likes.predict(posts, user, post)
        bucket = np.minimum((chance * bins).astype(int), bins - 1)
        np.add.at(count, bucket, 1)
        np.add.at(predicted, bucket, chance)
        np.add.at(real, bucket, like_chance(world, posts, user, post))
    return [(n, predicted[i] / n, real[i] / n) for i, n in enumerate(count) if n]


def main():
    parser = argparse.ArgumentParser(description="Show one simulated user's feed")
    parser.add_argument("--user", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if not 0 <= args.user < DEFAULT_USERS:
        parser.error(f"--user must be between 0 and {DEFAULT_USERS - 1}")

    world, posts, model, rng = setup(args.seed)
    likes = np.argsort(-world.interests[args.user])[:3]
    print(f"user {args.user} is into {', '.join(TOPICS[t] for t in likes)}\n")
    for i, (post, score) in enumerate(zip(*rank(world, posts, model, args.user)), 1):
        author = posts.author[post]
        label = "" if world.follows[args.user, author] else "  suggested"
        print(f"{i:2}. {TOPICS[posts.topic[post]]:8} by user{author:<4} "
              f"{posts.age[post]:3.0f}h ago  score {score:.3f}{label}")

    print("\nchance of a like per post, all users:")
    for name, value in compare(world, posts, model, rng).items():
        print(f"  {name}  {value:.1%}")


if __name__ == "__main__":
    main()
