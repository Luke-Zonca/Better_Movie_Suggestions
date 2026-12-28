# One Movie

Too much to watch, no idea what to pick? Rate 3 movies you have seen and get **one**
recommendation, with the reason why.

It learns from 32 million ratings: people who liked the same movies as you also liked
this one.

| Answer a few questions | Get one movie, and why |
|---|---|
| ![A quiz question](docs/screenshots/2-quiz.jpg) | ![A recommendation](docs/screenshots/3-pick.jpg) |

- Pick a genre, or say what mood you are in if you are not sure.
- Already seen the recommendation? Say whether you liked it, and the next one improves.
- On Letterboxd? Upload your export and skip the questions. It is never saved.
- Changed your mind? Go back a step, or turn a pick down and get another.
- Knows movie series: no jumping ahead, and no sequels to one you disliked.
- Can remember your ratings for next time, in your own browser, if you ask it to.

## Results

Tested on 2,000 people the models had never seen. Each one gives 3 answers, and we
check whether other movies they liked get recommended.

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity baseline | 0.397 | 0.778 | 0.304 | 0.1% |
| Item-item | 0.492 | 0.841 | 0.373 | 8.4% |
| **ALS (used in the app)** | **0.501** | **0.865** | **0.388** | 5.6% |

With a random half of their ratings revealed instead, like a Letterboxd upload:

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity baseline | 0.293 | 0.722 | 0.234 | 0.2% |
| Item-item | 0.519 | 0.860 | 0.376 | 8.7% |
| **ALS (used in the app)** | **0.557** | **0.893** | **0.444** | 7.7% |

**Hit@1** is how often the top pick is a movie that person liked. **Hit@10** is how
often at least one of the top 10 is. **NDCG@10** also rewards ranking those movies
higher. **Coverage** is the share of movies that ever get recommended. The two tables
leave different movies to find, so do not compare one with the other.

Every gain over the baseline is larger than its 95% margin of error. ALS also beats
item-item on every metric except Hit@1 after the quiz, where they tie (+0.009 ± 0.012).

![Hit@10 against the number of quiz answers](docs/hit_rate_by_answers.png)

One answer already helps. Each further answer adds less, so 3 is a fair trade between
accuracy and effort.

### What these numbers do not show

- A movie someone never rated counts as a miss, even if they would have loved it. So
  these tests understate every model, and they favor well-known movies.
- Simulated users only get asked about movies they have rated. Real users will answer
  "haven't seen it" more often.
- This is a test on past ratings. No real users have tried the app yet.
- Recommendations lean towards famous movies and sequels to ones you liked.
- The ratings end in October 2023. The only newer movies it can suggest are about 50
  sequels to movies you liked, and these tests cannot measure those.

On the small development dataset (122 test users) the models are closer together, and
the item-item model is used there:

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage |
|---|---|---|---|---|
| Popularity baseline | 0.408 | 0.772 | 0.291 | 1.2% |
| Item-item | 0.436 | 0.821 | 0.336 | 26.0% |
| ALS | 0.425 | 0.833 | 0.326 | 27.3% |

## Setup

Requires Python 3.11 or newer, and about 3 GB of disk space for the full dataset.

```bash
python3 -m venv venv.nosync
source venv.nosync/bin/activate
pip install -e '.[dev]'
```

The `.nosync` ending matters if the project is in a folder synced by iCloud, such as
the Desktop on a Mac. Without it, iCloud can move the installed packages off the disk,
and Python hangs while they download again.

Download the data from
[grouplens.org/datasets/movielens](https://grouplens.org/datasets/movielens/):

| Dataset | Unzip so that this file exists | Use |
|---|---|---|
| MovieLens 32M | `data/large.nosync/ml-32m/ratings.csv` | The real app |
| `ml-latest-small` | `data/ml-latest-small/ratings.csv` | Quick development |

Then build the database, train both models and start the app. This takes a few minutes:

```bash
python -m recommender.load_data --dataset 32m
python -m recommender.similarity --dataset 32m
python -m recommender.als --dataset 32m
python -m recommender.series --dataset 32m  # needs the internet
streamlit run app.py --server.address localhost
```

For the small dataset, leave out `--dataset 32m` and the `als` step. The app uses the
largest dataset that is ready.

The `--server.address localhost` part keeps the app private to your computer. Without it,
others on your network can open it too.

Other commands:

```bash
python -m recommender.quiz --dataset 32m                                      # command line
python -m recommender.quiz --dataset 32m --letterboxd tests/sample_export     # made-up upload
python -m recommender.evaluate --dataset 32m                                  # quiz results
python -m recommender.evaluate --dataset 32m --upload                         # upload results
pytest
```

## Putting it online

The full database is 1.5 GB, but the live app only needs an 18 MB bundle without the
individual ratings:

```bash
python -m recommender.bundle --dataset 32m
```

Upload `data/app-bundle.zip` somewhere the server can download it, and give the server
these settings. On Streamlit Community Cloud they go under "Secrets":

```toml
APP_BUNDLE_URL = "https://..."
APP_BUNDLE_SHA256 = "..."  # printed by the command above
FEEDBACK_DATABASE = "postgresql://..."  # optional, turns on the questionnaire
FEEDBACK_URL = "https://..."  # optional, a link to a survey elsewhere
```

When a new bundle is ready, change both bundle settings and reboot the app.

The bundle comes from MovieLens, so its license applies to the bundle too. See
[docs/pilot.md](docs/pilot.md) for the pilot plan.

## How it works

```
MovieLens CSVs -> SQLite -> train models -> quiz or upload -> one recommendation
```

| File | Job |
|---|---|
| `load_data.py` | CSV to SQLite, in one transaction |
| `datasets.py` | Paths and settings for each dataset |
| `similarity.py` | Trains the item-item model |
| `als.py` | Trains the ALS model, and scores new users |
| `recommend.py` | Baseline, scoring, filtering and reasons |
| `bundle.py` | Packs the files the live app needs, and downloads them |
| `quiz.py` | Picks questions and runs a session |
| `series.py` | Finds out which movies form a series, and what comes next |
| `memory.py` | What a returning visitor's browser keeps |
| `feedback.py` | Saves questionnaire answers |
| `letterboxd.py` | Reads exports and matches titles |
| `evaluate.py` | Tests the models on held-out users |
| `app.py` | The web interface, with no logic of its own |

**Popularity baseline.** A plain average would rank a movie with one 5-star rating
first. Instead, each movie starts with many imaginary average ratings, which its real
ratings gradually outweigh. Every model has to beat this.

**Item-item.** Subtract each user's average rating, then compare every pair of movies:
do the same people like both? Matches based on few shared raters count for less. A
movie's score is its similarity to the ones you liked, minus a quarter of its similarity
to the ones you did not. Subtracting dislikes in full made results worse.

**ALS (matrix factorization).** Gives every movie 32 numbers that capture who likes it.
A new user's own 32 numbers are solved from their answers in about a millisecond, with
no retraining. The score splits exactly into a part per liked movie, which gives the
"because you liked X" reason.

**"It was OK"** counts as a quarter of a like. On 2,000 validation users this did better
than ignoring those answers or counting them in full. The results above were measured
with only "liked" and "didn't like".

**Moods.** People who are not sure of a genre are asked what sounds good tonight. Each
mood is a group of genres, and limits the quiz and the pick just as a genre does. Two
other ideas were tested and dropped, because neither improved results: asking about
movies from more varied genres, and leaning towards the genres of liked movies.

**Series** come from [Wikidata](https://www.wikidata.org), which is free for any use.
If someone dislikes more movies in a series than they like, the rest of it is left out.
If the model's pick skips ahead, the next one they have not seen is suggested instead.
Every other pick can be a sequel that came out after our ratings end. On 2,000
validation users this made no measurable difference to the first pick (0.476 to 0.481).
Two pushier versions made picks worse and were dropped: always moving to the next movie
(0.439), and regularly suggesting older sequels.

**Branching out.** After five picks in one genre, every other pick comes from outside
it, and says so. Five is a judgment, not a tested number.

**Remembering people** needs no account. If they ask for it, their ratings are kept in
their own browser and nowhere else. So it works on one device only, and Safari may erase
it after a week without a visit. Uploaded Letterboxd files are never included.

**Quiz questions** are movies many people have rated and disagree about, skipping any
too similar to one already asked.

**Fair testing.** Test users are removed from the database before anything is trained.
Settings were chosen on separate users, never on the test users.

**Letterboxd matching.** Titles are normalized ("Matrix, The" becomes "thematrix"), then
matched with a year at most one apart. Films not found are listed. A rating counts as a
like if it is at or above that person's own average. This has been tested with a made-up
export, but not yet with a real one.

## Data and license

The datasets are not included here. **MovieLens may not be used commercially without
permission** from the GroupLens Research Project; see the `README.txt` in each download.
A commercial version of this app would need that permission or another source of ratings.
This project is not endorsed by the University of Minnesota or GroupLens.

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History
> and Context. ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4:
> 19:1–19:19. https://doi.org/10.1145/2827872
