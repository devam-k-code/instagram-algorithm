# instagram-algorithm

This is a learning project.

This code is a small version of how an Instagram-style feed decides what to show you. It's based on what Instagram has said publicly: guess how likely you are to interact with each post, then put the most likely ones first.

It isn't Instagram's real code and it isn't connected to Instagram. All the users, posts, likes and comments are simulated.

## Results

Average chance of a like on the top 10 posts, over 200 simulated users:

| Feed | Chance of a like |
| --- | --- |
| Best possible | 31.7% |
| Ranked | 24.9% |
| Newest first | 11.1% |
| Random | 7.4% |

## What I found

The ranked feed gets more than twice as many likes as newest first. It doesn't reach the best possible feed, because the model has to guess what someone likes from their past likes. The best possible feed gets to look at the real answer.

The model is also a bit too sure of itself on the posts it likes the most. When it says there's about a 74% chance of a like, the real chance is about 67%. That only comes from 14 posts though. For most posts its guess is very close.

This only shows that it works on simulated users. Real people are a lot messier.

## How it works

- `sim.py` makes 200 fake users with hidden interests. They mostly follow accounts like them, and they like and comment on posts
- `model.py` learns from past likes and comments with logistic regression. It uses how often you like that topic, how often people like that account, and how old the post is. It never sees the hidden interests
- `feed.py` builds the feed:
  - takes new posts from accounts you follow, plus up to 30 suggested ones from accounts you don't
  - scores them as 40% chance of a like + 60% chance of a comment
  - shows the 10 best, with at most 2 from the same account

## Running it

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Mac/Linux
pip install -r requirements.txt
```

Show one user's feed and the results:

```
python feed.py --user 7
```

Run the tests:

```
python -m pytest
```
