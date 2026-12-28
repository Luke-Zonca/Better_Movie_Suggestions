# To do

Most important first. Numbers are the original ones, so they do not follow the order.

- [ ] **Before the pilot: turn on the questionnaire.** Needs a free database, which only
      Luke can create. Two steps in `docs/pilot.md`.
- [ ] **2. More up-to-date movies.** Partly done: the app suggests about 50 newer movies
      as sequels to ones people liked. Newer movies that are not sequels need newer
      ratings. The Hugging Face Letterboxd set (December 2025) is labelled for
      non-commercial use, but it says the data belongs to Letterboxd and does not say how
      it was collected. Not used: Letterboxd prohibits scraping, and the person who
      uploaded it may not have the right to license it.
- [ ] **Check in the pilot:** the mood groups, and branching out after 5 picks. Both are
      our own judgment.
- [ ] **Remember people across devices.** Only worth it if pilot users ask, because it
      needs accounts and storing personal data.

## Done

- [x] **1. Questionnaire at the end.** Built in and anonymous. Off until set up.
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
