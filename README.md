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
- Shows the poster, who is in it, and where to stream it (needs a free API key).

## Results

Tested on 2,000 people the models had never seen. Each one gives 3 answers, and we
check whether other movies they liked get recommended.

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage | Same first pick |
|---|---|---|---|---|---|
| Popularity baseline | 0.395 | 0.794 | 0.309 | 0.1% | 94.7% |
| Item-item | **0.487** | 0.849 | 0.374 | 8.0% | 16.2% |
| **ALS (used in the app)** | 0.484 | **0.854** | **0.375** | 7.6% | **13.5%** |

With a random half of their ratings revealed instead, like a Letterboxd upload:

| Model | Hit@1 | Hit@10 | NDCG@10 | Coverage | Same first pick |
|---|---|---|---|---|---|
| Popularity baseline | 0.293 | 0.722 | 0.234 | 0.2% | 74.3% |
| Item-item | 0.519 | 0.860 | 0.376 | 6.6% | 12.2% |
| **ALS (used in the app)** | **0.541** | **0.888** | **0.435** | 6.9% | **6.8%** |

**Hit@1** is how often the top pick is a movie that person liked. **Hit@10** is how
often at least one of the top 10 is. **NDCG@10** also rewards ranking those movies
higher. **Coverage** is the share of movies that ever get recommended. **Same first
pick** is how often the most common first pick comes up, so lower means more variety.
The two tables leave different movies to find, so do not compare one with the other.

Every gain over the baseline is larger than its 95% margin of error. After the quiz, ALS
and item-item tie on accuracy. After an upload, ALS wins on all three measures.

ALS would score a little higher after the quiz without the variety settings described
below (Hit@1 0.501, Hit@10 0.865), but then 25.4% of people get the same first pick
instead of 13.5%. The first testers complained about exactly that.

![Hit@10 against the number of quiz answers](docs/hit_rate_by_answers.png)

One answer already helps. Each further answer adds less, so 3 is a fair trade between
accuracy and effort.

### What these numbers do not show

- A movie someone never rated counts as a miss, even if they would have loved it. So
  these tests understate every model, and they favor well-known movies.
- Simulated users only get asked about movies they have rated. Real users will answer
  "haven't seen it" more often.
- This is a test on past ratings, not on real users of the app.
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
python -m recommender.series --dataset 32m   # needs the internet
python -m recommender.credits --dataset 32m  # needs the internet, and can take an hour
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

The full database is 1.5 GB, but the live app only needs a 23 MB bundle without the
individual ratings:

```bash
python -m recommender.bundle --dataset 32m
```

Upload `data/app-bundle.zip` somewhere the server can download it, and give the server
these settings. On Streamlit Community Cloud they go under "Secrets":

```toml
APP_BUNDLE_URL = "https://..."
APP_BUNDLE_SHA256 = "..."  # printed by the command above
APP_DATABASE = "postgresql://..."  # optional, for the questionnaire and shared ratings
STREAMING_API_KEY = "..."  # optional, turns on posters, plots and streaming services
STREAMING_COUNTRY = "us"  # optional, two letters
FEEDBACK_URL = "https://..."  # optional, a link to a survey elsewhere
```

`FEEDBACK_DATABASE`, the older name for `APP_DATABASE`, still works.

The streaming key is free from
[Movie of the Night](https://developers.movieofthenight.com/), for 1,000 lookups a month.
Each lookup is saved in the database, so a movie is not looked up twice in a week. When
the lookups run out, the app shows links to search JustWatch and YouTube instead.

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
| `database.py` | Connects to the online database, or a local file |
| `feedback.py` | Saves questionnaire answers |
| `sharing.py` | Saves and deletes the ratings people choose to share |
| `credits.py` | Finds out who directed each movie and who is in it |
| `details.py` | Looks up posters, plots and streaming services |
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

**Variety.** The first testers got very similar picks. Three changes fixed most of that,
chosen on 2,000 validation users: a person's answers pull 8 times harder than an answer
does in training, famous movies get less credit, and the quiz picks from 10 good
questions at a time instead of 5. The most common first pick dropped from 21% of people
to 11%, while the picks people had seen were liked just as often (73%). The first two
fade out as someone rates more movies, because long profiles already get varied picks.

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
their own browser. So it works on one device only, and Safari may erase
it after a week without a visit. Uploaded Letterboxd files are never included.

**Sharing ratings** is a separate choice, off unless someone switches it on. Their ratings
are then saved under a random code, for training future models, and switching it off
deletes them. Nothing is trained on them yet.

**Posters, plots and streaming services** come from the Streaming Availability API. Its
terms allow this use but not training a model on the data, so it is only ever shown. The
studios own the posters. Directors and actors come from Wikidata.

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
