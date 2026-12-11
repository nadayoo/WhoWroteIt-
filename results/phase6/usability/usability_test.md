# Phase 6 usability test (Nada)

Three people from outside the team (for example classmates), one at a time, 10 to 15 minutes each.
Run the app with `streamlit run app.py`. Don't help them, and don't explain the page before they start.

## Script (read this out)

> "This is a tool that looks at Python code and says whether its style is closer to human-written or
> AI-generated code. I'm testing the page, not you. Please think out loud while you use it.
> I'll give you three small tasks."

Start a timer for each task. Note the time and whether they finished it without help.

1. **Submit a file.** "Pick any example, or paste some Python code you have, and get a result."
2. **Explain the verdict.** "In your own words, why did the tool give this result?"
   (Completed = they mention at least one real piece of evidence, e.g. spacing around operators or a similar solution.)
3. **Find the caveat.** "Find the place where the tool warns you about its own limits."

Then ask:

- "What do you think *medium confidence* (or whichever band they saw) means?" Write down their exact words.
- "Does the page say who wrote the code?" (The right answer is no. If they say yes, that's a wording problem.)
- "On a scale of 1 to 5, how clear was the page?"
- "What confused you the most?"

## Results sheet

| Tester | Submit a file (done / time) | Explain the verdict (done / time) | Find the caveat (done / time) | Clarity (1–5) | What they think the band means | Main confusion |
|---|---|---|---|---|---|---|
| Tester 1 |  |  |  |  |  |  |
| Tester 2 |  |  |  |  |  |  |
| Tester 3 |  |  |  |  |  |  |

## Three most common problems and what changed

| # | Problem seen | How many testers | Change made in app.py |
|---|---|---|---|
| 1 |  |  |  |
| 2 |  |  |  |
| 3 |  |  |  |

## Read-aloud wording check

Read every sentence on the page out loud: the header, verdict card, band caption, explanation captions,
section titles, limits panel and error messages. No sentence may say or suggest that the tool knows who
wrote the code.

| Screen | Sentence that was a problem | Fixed to |
|---|---|---|
|  |  |  |

Already done in the code: verdicts say "Consistent with ...", inconclusive never shows a lean, every
verdict has a caveat right under it, and the limits panel is in the sidebar and under every result.
