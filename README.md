# WhoWroteIt?

**Detecting and explaining LLM-written code with evidence-grounded reasoning**

Data Mining CSE-476 · Computer and Communications Department, Faculty of Engineering, Alexandria University
Nada Wael (8837) · Nour Helal (8822) · Yassin Ashraf (8870)

🔗 **Live app:** https://whowroteit.streamlit.app/

---

## What it does

Paste a Python file and WhoWroteIt? tells you whether its style is **consistent with** human-written or
AI-generated code. It also shows how sure it is, the evidence behind the result, and the most similar human
and AI solutions to the same problem. A language model then writes a short explanation, and it may only use
that evidence: every claim cites an evidence ID (F1, H2, C1, ...). The explanation is checked automatically,
and if the check fails, a fixed template replaces it.

> **A result is never proof of authorship.** On the test set the detector misses about 4 in 10 AI files, and
> about 3 in 10 of its "AI" verdicts are false alarms. The interface shows this on every result.

**Inference flow for one file**

```
code → validate (size, language) → normalize → 91 style + AST features → XGBoost detector
     → calibrated confidence band → retrieve 3 human + 3 AI examples + problem statement
     → evidence-only LLM explanation → automatic checks (fallback template if they fail) → interface
```

## Results at a glance (test set, 1,009 files, split by problem)

| Part | Result |
|---|---|
| Detector (`feat_xgb`) | accuracy 0.78 · AUC 0.80 · F1 0.66 · AI precision ≈ 0.70 · AI recall ≈ 0.61 |
| Always-"human" baseline | accuracy 0.67 · F1 0 · AUC 0.50 |
| Calibration | expected calibration error 0.108 → 0.048 · Brier 0.169 → 0.155 |
| Confidence bands (accuracy) | low 0.73 · medium 0.86 · high 0.90 · inconclusive 0.55 |
| Problem finder (code-neighbour vote) | hit@1 0.54 · hit@5 0.74 |
| Retrieval alone as a detector | AUC ≈ 0.61 (vs 0.80 for the detector) |
| Leakage checks | 0 shared problem IDs · 0 shared code hashes across splits |
| Weak spots (AI recall) | Gemini ≈ 0.40 · AI "fix" scenarios ≈ 0.4 vs ≈ 0.94 from scratch |

The full tables are in `results/final/` (detector), `results/phase45/` (confidence, retrieval, explanation)
and `results/phase6/` (pipeline, interface, deployment).

---

## Quick start (run the app locally)

Needs Python 3.10 or newer.

```bash
git clone https://github.com/nadayoo/WhoWroteIt-.git
cd WhoWroteIt-
python -m venv .venv
# Windows: .venv\Scripts\activate      macOS/Linux: source .venv/bin/activate
pip install -r src/requirements.txt
```

**Set the language-model key.** Create a file called `.env` in the repo root. It's already in `.gitignore`,
so never commit it:

```
GEMINI_API_KEY=your-key-from-google-ai-studio
GEMINI_MODEL=gemini-3.1-flash-lite
```

**Run:**

```bash
streamlit run app.py
```

The app opens at http://localhost:8501. The first start takes longer because it loads the detector and the
search index, and downloads the `all-MiniLM-L6-v2` embedding model once.

Without a key, or without network, the app still works: the verdict, confidence and evidence are unchanged,
and the explanation comes from the fallback template with a visible notice. To rehearse the demo fully
offline, set `WWI_OFFLINE=1`. The 8 example files then show their stored results.

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | none | Key for the explanation model (in `.env` locally, in the host's secret settings when deployed) |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Model name. We used `gemini-3.1-flash-lite` |
| `GEMINI_TIMEOUT`, `GEMINI_TRIES`, `GEMINI_RPM` | 180 s, 5, 10 | Time limit, retries and rate limit for the LLM call |
| `WWI_DEPLOY` | unset | Set to `1` on the host so that prompts (which contain user code) are not logged |
| `WWI_RAG_DIR` | `data/rag_final` (set by the app) | Which retrieval index to use |
| `WWI_OFFLINE` | unset | `1` = demo mode with stored results only |

---

## Deployment

`[YASSIN: fill in this section]`

- **Host:** `[Streamlit Community Cloud / Hugging Face Spaces]`, plan `[free]`. Limits checked: `[memory, disk, sleep time]`
- **Setup files:** requirements.txt in the repo root (Python 3.12, scikit-learn pinned to 1.7.1, the version the saved models were trained with), .streamlit/config.toml, and deploy/ (secrets.example.toml, keyscan.py)
- **Secrets:** `GEMINI_API_KEY` and `WWI_DEPLOY=1` are set in the host's secret settings, not in the repo.
  The full git history was scanned for keys before the release tag.
- **Large files:** every tracked file is under 100 MB (the largest is about 20 MB), so models and indexes are all in git and no download script is needed. The raw download in data/external/ is git-ignored and not needed to run the app.
- **Cold start:** `[x] s` · **one analysis:** `[x] s` (measured from another device and network)

## Privacy

Submitted code is not saved. Each analysis adds one line to `logs/pipeline_log.jsonl` with the SHA-256 hash of
the code, the status and the timings. The code itself is saved (to `logs/shared/`) only if the user ticks the
"share this file" box. Both paths are git-ignored.

---

## Repository layout

```
app.py                      Streamlit interface (Phase 6). Calls only pipeline.analyze()
assets/limits.md            text of the limits panel shown on every result
src/
  pipeline.py               analyze(code, problem_text=None, share=False): the single entry point, never raises
  validate.py               validate_input(): size, encoding and language checks, warnings
  explain.py                explain(): evidence → prompt → Gemini → automatic checks → fallback template
  evidence.py               build_evidence(): verdict, calibrated band, top-5 features (XGBoost SHAP contributions), n-grams, caveats
  confidence.py             calibration (fitted on validation), bands and inconclusive zone
  retrieve.py               retrieve(): nearest human and AI examples + problem finder (FAISS, MiniLM)
  predict.py                load_and_predict(code) → P(AI)
  features.py               extract_features(): 35 stylometric + 56 AST features
  wwi_normalize.py          shared code normalization
  build_dataset.py          Phase 1 merge, dedup and split by problem_id
  train_models.py           Phase 3 training and tuning (validation only)
  build_rag.py, rag_prep.py retrieval corpus and indexes
  eval_retrieval.py, run_eval.py, analyze_ratings.py   Phase 5 evaluation
  phase6_checks.py          Phase 6 checks: final-corpus audit, same-file check, timing, LLM-off test
  make_demo_examples.py     builds data/demo/examples.json
prompts/explain_v1.txt      the evidence-only prompt
models/                     best.joblib (feat_xgb) + best_meta.json, calibration, confidence cut-offs, other models
data/
  raw/                      AIGCodeSet CSVs
  interim/                  cleaned AIGCodeSet, CodeNet subset, problems table
  processed_aig/            train / val / test split (by problem_id)
  features_aig/             feature files and n-gram matrices
  feature_dictionary.csv    plain-English meaning of all 91 features
  rag_aig/v2/               Phase 5 indexes (strict = train only, deploy = all splits)
  rag_final/                final all-splits index used by the app (built after evaluation)
  demo/examples.json        8 test files for the "try an example" list, with stored results
notebooks/                  data audits, CodeNet subsetting, evaluation notebooks
tests/test_pipeline.py      edge-case suite for validation and the pipeline
results/                    every table and plot, by phase (final/, phase3/, phase45/, phase6/)
```

## Reproducing the results

Run all of these from the repo root. Phase 5 results are frozen (`results/phase6/phase45_freeze.sha256`).
The final index is for the demo only and is never used to recompute an evaluation number.

```bash
python src/build_dataset.py               # Phase 1: merge, deduplicate, split by problem_id
python src/train_models.py                # Phase 3: train + tune on validation, save models/best.joblib
python src/predict.py --check             # reload the saved detector in a fresh session
python src/build_rag.py                   # Phase 4: audit + build strict and deploy indexes
python src/eval_retrieval.py --rebuild    # Phase 5: retrieval tests, problem finder, leakage re-check
python src/run_eval.py                    # Phase 5: explanation runs on the 120-sample evaluation set
pytest tests/test_pipeline.py -v          # Phase 6: edge cases (add -k validate for the fast subset)
python src/phase6_checks.py verify-freeze # Phase 6: check that the Phase 5 results are unchanged
python src/phase6_checks.py audit         # final-corpus audit (also: samecheck, timing, llmoff)
python src/make_demo_examples.py          # rebuild the example list for the interface
python src/phase6_e2e.py run              # Phase 6: 120 samples through analyze(), compared with Phase 5
python src/phase6_e2e.py demo             # Phase 6: the 8 demo files against their expected output
python make_final_tables.py               # final tables for the report
python deploy/keyscan.py                  # scan the git history for keys
```

## Limitations

- **Python only**, and only competitive-programming solutions (AtCoder-style problems from Project CodeNet).
- **Three AI models only:** Codestral, CodeLlama and Gemini Flash 1.5. Code from other tools may be judged less reliably.
- **It misses AI code**, especially Gemini and code where an AI fixed an existing program.
- **Formatting carries most of the signal.** Consistent spaces around operators and after commas point toward
  AI, but many people write that way too.
- **About 4% of files don't parse** as Python 3. They are still analyzed, but without syntax-tree features.
- **Faithful is not correct.** The explanation is checked against the evidence, but if the detector is wrong,
  a faithful explanation of a wrong verdict is still wrong.
- One split, one LLM and one prompt version; 120 evaluated and 30 hand-rated explanations, rated by the authors.

## Data and references

- **AIGCodeSet**: human and AI-generated Python code (Codestral, CodeLlama, Gemini Flash 1.5) with problem IDs and generation scenarios.
- **Project CodeNet** (IBM), Python800 benchmark: extra human code and problem statements.
- Tools: scikit-learn, XGBoost, sentence-transformers (`all-MiniLM-L6-v2`), FAISS, Google Gemini API, Streamlit.

Reports 1 to 4 (Phases 1 to 6) describe each step in detail.
