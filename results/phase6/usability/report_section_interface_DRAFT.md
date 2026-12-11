# Interface and Usability (draft, Nada)

*Fill in the [brackets] after the usability test. Swap each [SCREENSHOT] for a real one.*

## Framework and layout

The interface is one Streamlit page (`app.py`, Streamlit [version]). Run it with `streamlit run app.py`.
It calls only one function, `analyze(code, problem_text, share)` from `src/pipeline.py`. It never calls
the detector, retrieval or the language model directly, so the page and the backend could be built separately.

The page has two areas. The **input area** has a text box, a `.py` upload, an optional problem statement,
a "try an example" list of 8 real test-set files (including a false alarm, a miss, an inconclusive file
and an unparsable file), and an opt-in box for sharing the file. The **result area** shows, in this order:
the verdict with its confidence band, the explanation, the strongest evidence features, supporting token
patterns, the most similar human and AI solutions side by side, the caveats, the limits panel, and the
technical details (raw score, threshold, time per step).

[SCREENSHOT: layout sketch and the empty page]
*Caption: The page asks for one thing, a Python file. Examples let a first-time user try it without code of their own.*

## How uncertainty is shown

- **Wording.** A verdict reads "Consistent with AI-generated code" or "Consistent with human-written code",
  never "written by AI". The page header says a result is never proof of who wrote the code.
- **Confidence band with its meaning.** The band (low, medium or high) appears inside the verdict card. Under it,
  the page says what the band means, using the Phase 5 test results: about 73%, 86% and 90% of results were
  correct in the low, medium and high bands.
- **Inconclusive is its own state.** Grey, titled "Inconclusive", with no lean toward human or AI, and a note
  that such files were right only about 55% of the time.
- **A caveat comes with every verdict.** The first caveat appears directly under the verdict card, and the
  full list has its own section.
- **The limits panel is always reachable.** It's in the sidebar and under every result. It says: Python only,
  three AI models only, competitive-programming code only, about 4 in 10 AI files missed, about 3 in 10 AI
  verdicts false alarms, and not proof of authorship.
- **Evidence IDs work on the page.** Every claim in the explanation carries tags such as F1 or H2. Hovering over
  a tag shows the evidence item, and clicking it jumps to that item.
- **Honest notices.** If the language model could not be used, a notice says the explanation comes from a fixed
  template and that the verdict and evidence are unaffected. A guessed problem says it was guessed, and similar
  solutions from a different problem are flagged.
- **Rejected input.** Rejected files get a plain-language message and a hint on how to fix them, never a traceback.

[SCREENSHOT: full result for a human file] *Caption: [what the user should take from it]*
[SCREENSHOT: full result for an AI file] *Caption: ...*
[SCREENSHOT: inconclusive state and limits panel] *Caption: When the tool cannot tell, it says so instead of guessing.*
[SCREENSHOT: similar solutions side by side, explanation with evidence IDs] *Caption: ...*
[SCREENSHOT: a validation message and the fallback notice] *Caption: ...*

## Usability test

Three people from outside the team each did three tasks without help: submit a file, say why the tool gave
its verdict, and find the caveat. We recorded completion, time, a 1–5 clarity rating, and what they thought
the confidence band meant.

| Tester | Submit a file | Explain the verdict | Find the caveat | Clarity (1 to 5) | Main confusion |
|---|---|---|---|---|---|
| Tester 1 | | | | | |
| Tester 2 | | | | | |
| Tester 3 | | | | | |

[Two or three sentences on what the results show.]

**Changes made after the test:** [1. ... 2. ... 3. ...]

**Wording check:** We read every sentence on the page aloud. [N] sentences were reworded so that none
suggests the tool knows who wrote the code: [examples].

[SCREENSHOT: usability results and the changes made]
