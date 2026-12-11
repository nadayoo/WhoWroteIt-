**What this tool can and cannot do**

- **Not proof of authorship.** The result says whether a file's style is *consistent with* AI-generated or human-written code. It never shows who wrote it.
- **Python only.** Other languages are rejected.
- **Three AI models only.** It was trained on code from Codestral, CodeLlama and Gemini Flash 1.5. Code from other AI tools (ChatGPT, Claude, Copilot, ...) was never seen and may be judged less reliably.
- **Competitive-programming code only.** Training files are short solutions to AtCoder-style problems. Other kinds of code (web apps, data science, homework with a template) may be judged less reliably.
- **It misses AI code.** About 4 in 10 AI-written test files were called human. Gemini code and code where an AI *fixed* an existing program are missed most often.
- **It raises false alarms.** About 3 in 10 of its "AI" verdicts on the test set were human-written files.
- **Tidy formatting is not proof.** Consistent spaces around operators and after commas are among the strongest signals, but many people format their code this way too.
- **The explanation is only as good as the evidence.** It is checked to say only what the evidence says. If the detector is wrong, a faithful explanation of a wrong verdict is still wrong.
- **Privacy.** Your code is not saved. The log keeps only a fingerprint (hash) of the file, the status and the timings, unless you tick the box to share the file with the team.
