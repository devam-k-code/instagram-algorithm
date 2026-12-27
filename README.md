# instagram-algorithm

A small version of how an Instagram-style feed gets ranked. It's based on what Instagram has said publicly about ranking: guess how likely you are to interact with each post, then sort by that.

This isn't Instagram's real code, and it isn't connected to Instagram. All the users, posts, likes and comments are simulated.

## Run it

```
pip install -r requirements.txt
python feed.py --user 7
python -m pytest
```

## How it works

1. `sim.py` makes 200 fake users with hidden interests. On each view, the chance of a comment is one fifth of the chance of a like.
2. `model.py` uses separate logistic regression models to predict likes and comments. Each uses your past interaction rate for the topic, the author's overall interaction rate and the age of the post. Neither sees the hidden interests.
3. `feed.py` takes new posts from accounts you follow and adds up to 30 random posts from accounts you don't follow as suggestions. It leaves out your own posts.
4. It scores each post using 40% of the predicted chance of a like plus 60% of the predicted chance of a comment. It starts with the highest score and picks up to 10 posts by default. For variety, it skips an author once two of their posts are in the feed.

## Does it work?

Average chance of a like on the top 10 posts, with the default seed:

| feed | chance of a like |
| --- | --- |
| ranked | 24.9% |
| newest first | 10.6% |
| random | 7.5% |

This only shows it works on simulated users. Real people are a lot messier.
