# instagram-algorithm

A small version of how an Instagram-style feed gets ranked. It's based on what Instagram has said publicly about ranking: guess how likely you are to interact with each post, then sort by that.

This isn't Instagram's real code, and it isn't connected to Instagram. All the users, posts and likes are simulated.

## Run it

```
pip install -r requirements.txt
python feed.py --user 7
python -m pytest
```

## How it works

1. `sim.py` makes 200 fake users with hidden interests, who follow each other, post, and like things.
2. `model.py` looks at past likes and learns to predict new ones with logistic regression. It uses how often you like the topic, how often people like that account, and how old the post is. It never sees the hidden interests.
3. `feed.py` takes new posts from accounts you follow and puts the most likely likes first.

## Does it work?

Average chance of a like on the top 10 posts, with the default seed:

| feed | chance of a like |
| --- | --- |
| ranked | 24.9% |
| newest first | 10.6% |
| random | 7.5% |

This only shows it works on simulated users. Real people are a lot messier.
