# Pilot plan

**Question to answer:** do people watch the movie we pick, and would they use this again?

**Who:** 20 to 30 people who watch a movie most weeks. Include some who are not close
friends, because friends are kind. Include a few Letterboxd users.

**How long:** two weeks.

## Steps

1. **Watch 3 to 5 people use it first**, in person or on a call. Say nothing while they
   do. Fix whatever confuses them before inviting anyone else.
2. **Send the link** with this message:
   > I built a site that picks one movie for you. Next time you can't decide what to
   > watch, try it: LINK. It takes a minute, and there is a short survey at the end.
3. **After a week**, ask each person to open the site again. If they turned on "Remember
   my ratings", it asks how the movie was. Ask the others yourself.
4. **After two weeks**, compare the answers with the targets below.

## Survey (shown after someone accepts a pick)

1. Had you heard of this movie before? (yes / no)
2. How likely are you to watch it this week? (1 to 5)
3. Did the reason we gave make sense? (yes / no)
4. Was anything confusing or annoying? (open)

It is built into the app and anonymous. It only appears once there is somewhere to save
the answers, because the free hosting wipes its disk:

1. Create a free database at [neon.com](https://neon.com) and copy its connection string.
2. In Streamlit, open the app's settings, then "Secrets", and add
   `FEEDBACK_DATABASE = "postgresql://..."`. Never commit this address: it holds a password.

The table is created by itself. To read the answers, run this in Neon's SQL editor:

```sql
SELECT question, answer, COUNT(*) AS people
FROM feedback
GROUP BY question, answer
ORDER BY question, people DESC;
```

## Targets, set before starting

| Measure | Promising | Rethink |
|---|---|---|
| Watched the pick within a week | 30% or more | under 10% |
| Used it a second time without being asked | 25% or more | under 10% |
| Rated their likelihood of watching 4 or 5 | 50% or more | under 25% |

These are judgment calls, not industry figures. With 30 people the results are a rough
signal, not proof.

## Limits to tell people about

It is a non-commercial demo, and most movies after October 2023 are missing.
