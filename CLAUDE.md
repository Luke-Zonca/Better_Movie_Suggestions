# Movie Recommender

Recommends one movie at a time. The user either uploads their Letterboxd export or answers a few quick questions. Recommendations come from what people with similar taste also liked.

Owner: Luke, CS student (data science minor). Portfolio project, so explain design choices as you go and keep the code readable.

## User flow

1. User picks a genre (or "anything").
2. Optional: user uploads their Letterboxd export. If they do, use it as the starting taste profile and skip or shorten step 3.
3. Quiz: show movies in that genre one at a time. Answers: **liked / didn't like / haven't seen**.
   - "Haven't seen" gives no signal. Replace it with another movie.
   - Stop once there are 3 rated movies with at least 1 like. Cap at 10 movies shown; if the cap is hit with no likes, fall back to the popularity baseline.
4. Recommend one movie, with a short reason ("because you liked X and Y").
5. Ask: **have you seen it?**
   - **No:** done. That is the recommendation.
   - **Yes:** ask if they liked it, add the answer to the profile, recommend again.
6. Never show the same movie twice in a session, and never recommend one in the uploaded export's watched list.

## Data

| Source | Use | Notes |
|---|---|---|
| MovieLens `ml-latest-small` | Development | About 100k ratings; fast to iterate on |
| MovieLens 32M | Final model | 32M ratings, collected Oct 2023, so newer films are missing |
| Hugging Face `titouann/letterboxd-10m-movies-ratings-2025` | Phase 5, optional | About 10.4M ratings from 6,519 popular users. Inspect schema and license BEFORE using |
| User's Letterboxd export | Taste profile at runtime | `ratings.csv`, `watched.csv`. Verify the column names against a real export |

Rules:
- Do not scrape Letterboxd. Its terms prohibit it.
- Never commit datasets, the database, trained models or anyone's export. Put `data/` and `models/` in `.gitignore`.
- The README tells people to download MovieLens from grouplens.org. Read its README for license and citation terms.
- Do not store uploaded exports permanently.

## Stack

- Python, pandas, scipy sparse matrices, scikit-learn; `implicit` for matrix factorization
- SQLite to start (one file, no server). Keep SQL standard so Postgres is an easy swap
- Streamlit for the interface
- pytest

## SQL schema (starting point)

```sql
CREATE TABLE movies (
    movie_id INTEGER PRIMARY KEY,
    title    TEXT NOT NULL,
    year     INTEGER,
    imdb_id  TEXT,
    tmdb_id  INTEGER
);
CREATE TABLE genres (
    genre_id INTEGER PRIMARY KEY,
    name     TEXT UNIQUE NOT NULL
);
CREATE TABLE movie_genres (
    movie_id INTEGER REFERENCES movies(movie_id),
    genre_id INTEGER REFERENCES genres(genre_id),
    PRIMARY KEY (movie_id, genre_id)
);
CREATE TABLE ratings (
    user_id  INTEGER NOT NULL,
    movie_id INTEGER NOT NULL REFERENCES movies(movie_id),
    rating   REAL NOT NULL,          -- 0.5 to 5.0
    PRIMARY KEY (user_id, movie_id)
);
CREATE INDEX idx_ratings_movie ON ratings(movie_id);
```

Bulk load inside a transaction and create the index after loading. Use SQL for filtering, genre lookups and popularity stats. Load ratings into a sparse matrix for training; do not compute similarities in SQL.

## Recommendation method

**The "triangulation" idea:** find movies liked by the same people who liked the user's 3 movies.

1. **Baseline:** most popular well-rated movies in the genre. Everything must beat this.
2. **Item-item collaborative filtering (build first):**
   - Subtract each user's mean rating, then compute cosine similarity between movies.
   - Shrink similarities based on few shared raters: `sim * n / (n + k)`.
   - Store the top ~100 neighbors per movie.
   - Score a candidate as the sum of its similarity to liked movies minus its similarity to disliked ones.
   - Slightly favor candidates connected to several liked movies over those connected to just one.
   - This also gives the "because you liked X" reason for free.
3. **Matrix factorization (compare):** ALS with `implicit`. Fold in new users from their answers without retraining. Keep it only if it wins on the metrics below.

Filter by genre after scoring. Require a minimum number of ratings so obscure films don't win by chance. If too few candidates remain in the genre, fall back to the baseline.

**Choosing quiz movies:** pick ones that are well known (likely seen), divisive (high rating variance, so the answer is informative), and not too similar to those already asked.

**Letterboxd ratings:** compare each rating to that user's own average, not a fixed cutoff. For users with too few ratings, treat 3.5+ as liked. Weight the chosen genre's films more heavily.

**Matching titles:** normalize title and match with year (allow +/- 1). MovieLens writes titles like "Matrix, The (1999)", so handle moved articles. Report the match rate and list unmatched films.

## Evaluation

Simulate the real quiz: for held-out users, reveal only 3 rated movies, then check whether their other liked movies get recommended.

- Split by **user**, so test users are never in training
- Metrics: Hit@1, Hit@10, NDCG@10, and catalog coverage (does it only suggest blockbusters?)
- Report baseline vs item-item vs ALS in one README table
- Also plot Hit@10 against 1, 2, 3, 4 and 5 answers, to show how many questions are worth asking

## Structure

```
src/recommender/
  load_data.py    # CSV -> SQLite
  similarity.py   # train item-item model
  recommend.py    # scoring and filtering
  quiz.py         # question selection and session loop
  letterboxd.py   # parse and match exports
  evaluate.py
app.py            # Streamlit
tests/
```

Keep the quiz and recommendation logic independent of Streamlit so it can be tested.

## Build order

Finish and test each phase before starting the next.

1. Load `ml-latest-small` into SQLite; popularity baseline
2. Item-item model, command-line quiz with the full loop, evaluation
3. Letterboxd export upload and title matching
4. Streamlit app; scale to 32M; ALS comparison
5. Optional: Hugging Face Letterboxd data, TMDB posters, deployment

## Start here

Do phase 1 only. Explain the schema and loader, show a few sample SQL queries, then stop for review.
