# Movie Recommender

Recommends one movie at a time, based on what people with similar taste also liked.

**Status:** phase 2 of 5. The quiz and personalised recommendations work on the
command line. Letterboxd uploads and a web app come next.

## Setup

Requires Python 3.11 or newer.

```bash
python3 -m venv venv
source venv/bin/activate
pip install -e '.[dev]'
```

On a Mac, do not name the environment `.venv` if the project is in a folder synced
by iCloud, such as Desktop. macOS marks its files as hidden, Python then ignores
the link to this project, and you get `No module named 'recommender'`.

Download `ml-latest-small.zip` from
[grouplens.org/datasets/movielens](https://grouplens.org/datasets/movielens/) and
unzip it into `data/`, so that `data/ml-latest-small/ratings.csv` exists. Then:

```bash
python -m recommender.load_data     # build data/movies.db
python -m recommender.similarity    # train the model
python -m recommender.quiz          # get a recommendation
```

Other commands:

```bash
python -m recommender.recommend --genre Comedy   # show the popularity baseline
python -m recommender.evaluate                   # compare the models
pytest                                           # run the tests
```

## Results

Tested on 122 users kept out of training. Each one takes a simulated quiz with 3
answers, five times, and we check whether other movies they liked are recommended.

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity baseline | 0.411 | 0.751 | 0.275 | 1.2% |
| Item-item | 0.438 | 0.821 | 0.336 | 26.0% |

- **Hit@10** is how often at least one of the top 10 is a movie the user liked.
  **NDCG@10** also rewards ranking those movies higher. **Coverage** is the share of
  movies that ever get recommended.
- The gains in Hit@10 (+0.070 ± 0.044) and NDCG@10 (+0.061 ± 0.029) are clear at 95%
  confidence. The gain in Hit@1 (+0.026 ± 0.081) is too small to be sure of.
- Within a single genre the gains are smaller, and often within the margin of error.
- A movie a user never rated counts as a miss, even if they would have loved it, so
  these numbers understate both models. They also favor well-known movies.

![Hit@10 against the number of quiz answers](docs/hit_rate_by_answers.png)

More answers help, but slowly: 79% with one answer, 82% with three, 84% with five.

## How the recommendations work

1. **Similarity.** Subtract each user's average rating, then compute the cosine
   similarity between every pair of movies. Multiply by `n / (n + 100)`, where `n` is
   the number of people who rated both, so a few shared raters prove little. Keep each
   movie's 100 nearest neighbors.
2. **Score.** Add up a candidate's similarity to the liked movies, with a bonus for
   being connected to several of them, and subtract a quarter of its similarity to the
   disliked ones.
3. **Reason.** The liked movies that contributed most become "because you liked X".
4. **Fallback.** With no likes, or fewer than 5 candidates, use the baseline.

Quiz questions are movies that many people have rated and that split opinion, skipping
any too similar to one already asked.

The settings were chosen by cross-validation on the training users. Subtracting
dislikes at full weight made results worse, which is why they count for a quarter.

## How the baseline works

A plain average would rank a movie with one 5-star rating above everything else.
Instead, each movie starts with 50 imaginary ratings at the overall average, and
its real ratings gradually outweigh them:

```
score = (sum of ratings + 50 * overall average) / (number of ratings + 50)
```

Movies with fewer than 20 ratings are left out. The baseline ignores personal
taste, so it is the score the later models have to beat.

## Data and license

The datasets are not included in this repository. MovieLens may not be used
commercially without permission; see the `README.txt` in the download for the full
terms. This project is not endorsed by the University of Minnesota or GroupLens.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History
> and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4:
> 19:1–19:19. https://doi.org/10.1145/2827872
