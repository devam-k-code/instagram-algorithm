import argparse

import numpy as np

from model import LikeModel
from sim import TOPICS, like_chance, make_posts, make_world, simulate_views


def setup(seed=0):
    rng = np.random.default_rng(seed)
    world = make_world(rng)
    old_posts = make_posts(world, rng)
    views = simulate_views(world, old_posts, rng)
    model = LikeModel().fit(old_posts, views, len(world.quality))
    # rank posts the model has never seen
    return world, make_posts(world, rng), model, rng


def candidates(world, posts, user):
    followed = world.follows[user, posts.author]
    other = posts.author != user
    pool = np.flatnonzero(other & ~followed)
    # Keep the same suggestions for each ordering in compare().
    rng = np.random.default_rng(user)
    suggested = rng.choice(pool, min(30, len(pool)), replace=False)
    return np.concatenate((np.flatnonzero(other & followed), suggested))


def rank(world, posts, model, user, size=10):
    post = candidates(world, posts, user)
    chance = model.predict(posts, user, post)
    order = []
    counts = {}
    for i in np.argsort(-chance):
        if len(order) >= size:
            break
        author = posts.author[post[i]]
        count = counts.get(author, 0)
        if count < 2:
            order.append(i)
            counts[author] = count + 1
    return post[order], chance[order]


def compare(world, posts, model, rng, size=10):
    """Average real like chance of the top posts, for each way of ordering them."""
    totals = {"best": 0, "ranked": 0, "newest": 0, "random": 0}
    users = len(world.quality)
    for user in range(users):
        post = candidates(world, posts, user)
        feeds = {
            "best": post[np.argsort(-like_chance(world, posts, user, post))[:size]],
            "ranked": rank(world, posts, model, user, size)[0],
            "newest": post[np.argsort(posts.age[post])[:size]],
            "random": rng.choice(post, size, replace=False),
        }
        for name, feed in feeds.items():
            totals[name] += like_chance(world, posts, user, feed).mean() / users
    return totals


def main():
    parser = argparse.ArgumentParser(description="Show one simulated user's feed")
    parser.add_argument("--user", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    world, posts, model, rng = setup(args.seed)
    if not 0 <= args.user < len(world.quality):
        parser.error(f"--user must be between 0 and {len(world.quality) - 1}")

    likes = np.argsort(-world.interests[args.user])[:3]
    print(f"user {args.user} is into {', '.join(TOPICS[t] for t in likes)}\n")
    for i, (post, chance) in enumerate(zip(*rank(world, posts, model, args.user)), 1):
        author = posts.author[post]
        label = "" if world.follows[args.user, author] else "  suggested"
        print(f"{i:2}. {TOPICS[posts.topic[post]]:8} by user{author:<4} "
              f"{posts.age[post]:3.0f}h ago  {chance:4.0%} like{label}")

    print("\nchance of a like per post, all users:")
    for name, value in compare(world, posts, model, rng).items():
        print(f"  {name}  {value:.1%}")


if __name__ == "__main__":
    main()
