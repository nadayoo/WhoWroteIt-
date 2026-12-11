# WhoWroteIt?: Detecting and Explaining LLM-Written Code with Evidence-Grounded Reasoning

Data-mining course project (CSE-476, Faculty of Engineering, Alexandria University).
Team: Nada Wael (8837), Nour Ahmed (8822), Yassin Ashraf (8870).

WhoWroteIt? takes a Python file and answers two questions:

1. **Does it look human-written or LLM-written?** A classifier trained on labelled human and AI code, using style and syntax-tree (AST) features.
2. **Why?** A retrieval-augmented (RAG) explainer that gathers the strongest evidence, finds similar human and AI solutions to the same problem, and writes a short explanation that may only use that evidence.

> **Responsible use.** The verdict is an estimate, not proof of authorship. On the test set the detector misses about 4 in 10 AI files, and about 3 in 10 of its "AI" verdicts are false alarms. Do not use it to accuse anyone.

## Status

| Phase | What | State |
|---|---|---|
| 1 | Data cleaning, normalization, deduplication, merge, split by problem ID | Done |
| 2 | Features (91 numbers) and a short human-vs-AI analysis | Done |
| 3 | Detector training, tuning, evaluation, saved model | Done |
| 4+5 | Evidence builder, calibrated confidence, retrieval, evidence-only explanation, evaluation | In progress |
| 6 | Demo interface and final report | Planned |

## How it works

```
Input code -> validate -> normalize -> features -> detector score (verdict)
           -> evidence (top features, n-grams, caveats, confidence)
           -> retrieval (problem + nearest human and AI solutions)
           -> evidence-only LLM explanation -> automatic checks (fallback template if they fail)
           -> verdict, confidence, evidence, retrieved examples, explanation
```

Rules that keep the results honest:
- **Split by problem ID**, assigned once, so no problem appears in two splits (0 shared problem IDs and 0 shared code hashes).
- **Everything is fitted on train only.** Hyper-parameters and decision thresholds are chosen on validation. Test is scored once.
- **Retrieval has two modes.** Strict mode (train-only corpus) is used for anything that touches a detection number. Deploy-like mode (all splits, leave-one-out) is used for explanation quality; the query and its near-duplicates are always excluded.
- **Explanations are evidence-only.** Every claim must cite an evidence ID, and the verdict and confidence cannot be changed by the LLM.
- Seed 42 everywhere, LLM temperature 0, every LLM call logged and cached.

## Data

| Source | Role |
|---|---|
| AIGCodeSet (human code plus code from Codestral, CodeLlama and Gemini; scenarios: `from_scratch`, `fix_runtime_error`, `fix_wrong_answer`) | Labelled core for the detector and RAG |
| Project CodeNet, Python800 subset (800 problems) | Extra human code and problem statements |

Key numbers from Phase 1:
- AIGCodeSet: 7,583 raw rows -> 7,424 after cleaning -> **6,684** detector rows after Python 3, length and near-duplicate filters.
- Split: **4,670 train / 1,005 validation / 1,009 test** (about 70/15/15). Train has 3,108 human and 1,562 AI; class imbalance is handled with class weights.
- CodeNet extra human code: 23,993 rows (19,998 `train_extra`, 3,995 `rag_only`), not part of the detector rows. 800 problem statements in `problems.parquet`.
- AIGCodeSet and CodeNet overlap, so overlapping submissions were removed by ID and by code hash.

## Features

`extract_features()` in `src/features.py` returns **91 numbers** (35 stylometric, 56 AST) for any code string, so the demo computes exactly what training used. `data/feature_dictionary.csv` gives a plain-language meaning for each one.

- Stylometric: line lengths, blank lines, comments, indentation, spacing around operators and commas, identifier naming, habits such as main guards and f-strings.
- AST: node counts and shares of 45 node types, depth, nesting, cyclomatic complexity, function and class statistics, docstrings, type hints.
- `trailing_ws_line_ratio` may reflect how the datasets were produced rather than authorship, so it is **excluded from the main models** (90 features used; one ablation includes it).
- About 4% of files do not parse; their AST features are missing and the models handle that explicitly.

## Detector results (test set)

| Model | Accuracy | F1 | AUC |
|---|---|---|---|
| Always "human" (reference) | 0.665 | 0.000 | 0.500 |
| Length only | 0.464 | 0.528 | 0.646 |
| TF-IDF n-grams (LR / SVM) | 0.634 / 0.671 | 0.551 / 0.553 | 0.725 / 0.728 |
| Features + Random Forest | 0.778 | 0.667 | 0.803 |
| **Features + XGBoost (saved detector, `feat_xgb`)** | **0.784** | **0.655** | **0.802** |
| N-grams + features | 0.765 | 0.661 | 0.802 |
| Embeddings + LR | 0.736 | 0.648 | 0.811 |

`feat_xgb` was chosen on validation (mean of F1 and AUC); on test it reaches precision about 0.70 and AI recall about 0.61. The feature models and the n-gram models are close, so small gaps are within noise on a single fixed split.

**Known weak spots (AI recall on test, `feat_xgb`):** Gemini about 0.40 (CodeLlama 0.79, Codestral 0.70); `fix_runtime_error` and `fix_wrong_answer` about 0.40 against about 0.94 for `from_scratch`. Operator and comma spacing carry much of the signal, and an AI file with human-style spacing is often missed.

## Repository layout

```
data/
  processed_aig/            train / val / test parquet (Phase 1)       [not in git if large]
  features/                 features_{train,val,test}.parquet           (Phase 2)
  rag_aig/                  chunks, embeddings, FAISS index, config     (shared drive, see below)
  feature_dictionary.csv    plain-language meaning of each of the 91 features
src/
  wwi_normalize.py          shared normalization (code_raw -> code_norm)
  features.py               extract_features(), n-gram helpers
  wwi_models.py             model pipelines and model zoo
  train_models.py           trains and tunes all models, writes predictions and models
  predict.py                load_and_predict(code) -> P(AI)
  evaluate.py               test metrics, per-LLM / per-scenario breakdowns, ROC, leakage checks
  evidence.py               (Phase 4) build_evidence(code)
  retrieve.py               (Phase 4) retrieve(code, ...)
  explain.py                (Phase 4) explain(code, problem_text=None)
models/                     best.joblib, best_meta.json (+ other saved models)
prompts/                    versioned explanation prompts
results/                    predictions, tables, plots, phase3/ and phase45/
```

Some Phase 4+5 files are still being written; check the folder for the current state.

## Setup

```bash
git clone https://github.com/nadayoo/WhoWroteIt-.git
cd WhoWroteIt-
pip install -r requirements.txt
```

**Files not in git (over 100 MB):** the AIGCodeSet precomputed embeddings (about 265 MB) and the RAG index files live on the shared drive: `<ADD SHARED DRIVE LINK>`. Place them in `data/` as described there.

**API key:** the explanation step calls an LLM. Create a `.env` file in the project root with your key (see `.env.example` once added). `.env` is listed in `.gitignore`; never commit a key.

## Usage

```bash
# Train, tune on validation, save the best model (takes a few minutes; --quick for a smoke test)
python src/train_models.py
python src/train_models.py --only feat_xgb,feat_rf

# Predict P(AI) for one file
python src/predict.py < my_code.py

# Check that the saved model reloads and reproduces the saved validation predictions
python src/predict.py --check
```

In Python:

```python
import sys; sys.path.insert(0, "src")
from predict import load_and_predict
p, label = load_and_predict(code, return_label=True)   # P(AI), and 0/1 using the validation threshold
```

## Reports

1. Phase 1: Data preprocessing
2. Phase 2+3: Features, model training and evaluation
3. Phase 4+5: Evidence-grounded explanation (RAG) and evaluation
4. Phase 6: Demo and final report

## Limitations

- Python only, and only three LLMs (Codestral, CodeLlama, Gemini); results may not carry over to other models or languages.
- One fixed split and no repeated runs, so differences of a point or two between models are noise.
- The detector is moderate (AUC about 0.80). It is weakest on Gemini and on code the AI was asked to fix.
- Style features are one-directional evidence: for example, low operator spacing points toward human, but fully consistent spacing does not prove AI.

## Data and licences

The datasets (AIGCodeSet and IBM Project CodeNet) keep their own licences; check them before redistributing any data. Only small files are kept in this repository.
