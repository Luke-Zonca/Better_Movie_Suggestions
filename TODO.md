# To do

Most important first. Numbers are the original ones, so they do not follow the order.

- [ ] **Start the pilot.** Watch 3 to 5 people use the app first. Steps in `docs/pilot.md`.
- [ ] **Turn on posters and streaming.** Create a free key at
      [Movie of the Night](https://developers.movieofthenight.com/) and add it to the
      app's Secrets as `STREAMING_API_KEY`. Without it, people see the cast and links to
      JustWatch and YouTube.
- [ ] **Learn from shared ratings.** People can now share them, but nothing is trained on
      them yet. Wait for a few hundred people with 5 or more ratings each, then add them
      to MovieLens and keep the new model only if it wins on held-out users.
- [ ] **2. More up-to-date movies.** Partly done: the app suggests about 50 newer movies
      as sequels to ones people liked. Newer movies that are not sequels need newer
      ratings. The Hugging Face Letterboxd set (December 2025) is labelled for
      non-commercial use, but it says the data belongs to Letterboxd and does not say how
      it was collected. Not used: Letterboxd prohibits scraping, and the person who
      uploaded it may not have the right to license it.
- [ ] **Check in the pilot:** the mood groups, and branching out after 5 picks. Both are
      our own judgment.
- [ ] **Accounts.** To remember people across devices, and to keep their shared ratings
      with them. Best done with a real app, because it means storing personal data.

## Done

- [x] **More variety.** The most common first pick went from 21% of people to 11%.
- [x] **Lower rating minimum.** From 100 ratings to 50, which adds 3,843 movies.
- [x] **Posters, cast and where to stream.** Built; needs the key above.
- [x] **Collect ratings people choose to share.** They can delete them again.
- [x] **1. Questionnaire at the end.** Built in, anonymous, and saving answers to Neon.
- [x] **5. Back button.** Goes back any number of steps, and answers can be changed.
- [x] **11. "I don't want to watch that."** Gives another pick and never suggests that
      movie again. It does not change their taste, since they have not seen it.
- [x] **3. Remember each user.** Kept in their own browser, only if they ask.
- [x] **4. Follow up next visit.** Asks how last time's movie was, if they are remembered.
- [x] **7. Recognize series.** The rest of a disliked series is left out.
- [x] **8. Next in the series.** Suggests the next one they have not seen.
- [x] **9. Branch out to other genres.** After 5 picks, every other pick is from outside.
- [x] **6. Middle answer.** "It was OK" counts as a quarter of a like.
- [x] **10. Movies in several genres.** Already worked.
- [x] **12. Work out what they are in the mood for.** Mood question for unsure people.
