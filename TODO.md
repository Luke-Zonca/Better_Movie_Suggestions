# To do

- [ ] **1. Questionnaire at the end.** Ask for feedback after someone gets their movie.
      The questions are drafted in `docs/pilot.md`.
- [ ] **2. More up-to-date movies.** Our data ends in October 2023. Find a newer source
      whose license allows our use. No scraping Letterboxd.
- [ ] **3. Remember each user.** Save what they liked and did not like, so picks improve
      the more they use it. Needs a way to recognize a returning user, an online
      database, and a clear notice about what is saved. Uploaded Letterboxd files
      are still never stored.
- [ ] **4. Follow up next visit.** If they accepted a movie last time, ask whether they
      watched it and how they liked it. Needs 3 first.
- [ ] **5. Back button.** Go back to the previous movie, and change the answer given to it.
- [x] **6. Middle answer.** "It was OK" counts as a quarter of a like. Tested: stronger
      likes made no difference, and stronger dislikes made picks worse.
- [ ] **7. Recognize series.** If someone did not like one movie in a series, do not
      recommend the rest of it. Our data does not say which movies belong together, so
      this needs a source for that (TMDB has "collections"; check its terms).
- [ ] **8. Next in the series.** If someone likes a series, work out which ones they have
      seen and recommend the next one in order. Uses the same series data as 7. Knowing
      where they are works best with 3, or a Letterboxd upload.
- [ ] **9. Branch out to other genres.** If someone picked a genre and keeps asking for
      more, start including other genres they would probably like, and say so. Decide
      after how many picks. Also replaces the "No more suggestions" dead end.
- [x] **10. Movies in several genres.** Already works: a movie shows up under every genre
      it has.
- [ ] **11. "I don't want to watch that."** Let people turn down a pick they have not seen
      and get another one. This is not the same as disliking it, so decide how much it
      should count, if at all. Remembering it between visits needs 3.
- [ ] **12. Work out what they are in the mood for.** People choose "Anything" because
      they are not sure what they want. Use the quiz questions to find the genre they
      are actually looking for, and lean the pick towards it.
