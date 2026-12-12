"""Build data/demo/examples.json for the interface (Phase 6, Nada).

Picks test-split files from the Phase 5 evaluation run (results/phase45/eval_runs/evidence.jsonl) that cover
every kind of result the page must show: correct AI, correct human, a false alarm, a miss, an inconclusive
result and a file that does not parse. Only files of 24 lines or fewer are used (stored code is cut to 25).

Two modes:

    python src/make_demo_examples.py          # quick: uses the stored Phase 5 verdicts (no models needed)
    python src/make_demo_examples.py --live   # recommended: re-checks every candidate with the LIVE detector
                                              # and final corpus, so each label matches what the page shows

--live first scores candidates with the detector only (fast, no LLM), keeps the first file whose live result
fits each label, then runs the full analyze() once on each chosen file and stores that result. The stored
result is what the page shows offline. Needs the same setup as the app (models, data/rag_final, .env).
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "phase45" / "eval_runs" / "evidence.jsonl"
OUT = ROOT / "data" / "demo" / "examples.json"

# (label shown in the dropdown, rule on a row with fields outcome / confidence / llm_name / _parses)
WANTED = [
    ("AI-written file, detected (Codestral)", lambda r: r["outcome"] == "correct_ai" and r["confidence"] != "inconclusive" and r["llm_name"] == "codestral"),
    ("AI-written file, detected (CodeLlama)", lambda r: r["outcome"] == "correct_ai" and r["confidence"] != "inconclusive" and r["llm_name"] == "codellama"),
    ("Human-written file, detected", lambda r: r["outcome"] == "correct_human" and r["confidence"] == "high"),
    ("Human-written file, detected (medium confidence)", lambda r: r["outcome"] == "correct_human" and r["confidence"] == "medium"),
    ("Human file flagged as AI (false alarm)", lambda r: r["outcome"] == "false_alarm" and r["confidence"] != "inconclusive"),
    ("AI file missed (looks human to the detector)", lambda r: r["outcome"] == "miss" and r["confidence"] != "inconclusive"),
    ("Inconclusive result", lambda r: r["confidence"] == "inconclusive"),
    ("File that does not parse as Python 3", lambda r: not r["_parses"]),
]


def parses(code: str) -> bool:
    try:
        ast.parse(code)
        return True
    except (SyntaxError, ValueError):
        return False


def outcome(label: int, verdict: str) -> str:
    if int(label) == 1:
        return "correct_ai" if verdict == "ai" else "miss"
    return "false_alarm" if verdict == "ai" else "correct_human"


def stored_from_eval(r: dict) -> dict:
    """A Phase 5 evaluation row in the analyze() format (quick mode only)."""
    ev = r["evidence"]
    return {
        "status": "ok", "message": None, "hint": None, "reason": None,
        "warnings": list(r.get("retrieval_warnings") or []),
        "validation": {"ok": True, "warnings": [], "parses": r["_parses"], "language_guess": "Python"},
        "used_fallback": r.get("source") == "fallback", "timings": {},
        "verdict": r["verdict"], "confidence": r["confidence"],
        "evidence": ev, "retrieved": ev.get("retrieved", {}),
        "explanation": r["explanation"], "source": r.get("source"),
    }


def load_rows() -> list[dict]:
    rows = [json.loads(line) for line in RUN.open(encoding="utf-8")]
    for r in rows:
        code = r["evidence"]["submitted"]["code"]
        r["_code"] = code
        r["_parses"] = parses(code)
        r["_lines"] = len(code.splitlines())
    return [r for r in rows if 5 <= r["_lines"] <= 24]


def live_scorer():
    """Detector-only score with the same input cleaning as the app (no retrieval, no LLM)."""
    for p in (str(ROOT / "src"), str(ROOT)):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.environ.setdefault("WWI_RAG_DIR", str(ROOT / "data" / "rag_final"))
    from validate import validate_input
    from evidence import build_evidence

    def score(code: str) -> dict | None:
        v = validate_input(code)
        if not v.ok:
            return None
        det = build_evidence(v.code)["detector"]
        return {"verdict": det["verdict"], "confidence": det["confidence"]}
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", action="store_true", help="choose examples with the live detector (recommended)")
    args = ap.parse_args()

    rows = load_rows()
    score = live_scorer() if args.live else None
    live_cache: dict[str, dict | None] = {}
    used, examples = set(), []

    for label, rule in WANTED:
        want_parse = "does not parse" not in label          # only the unparsable example may fail to parse
        pick, pick_view = None, None
        for r in rows:
            if r["sample_id"] in used or (want_parse and not r["_parses"]):
                continue
            view = dict(r)
            if args.live:
                if r["sample_id"] not in live_cache:
                    live_cache[r["sample_id"]] = score(r["_code"])
                live = live_cache[r["sample_id"]]
                if live is None:
                    continue
                view.update(live, outcome=outcome(r["label"], live["verdict"]))
            if rule(view):
                pick, pick_view = r, view
                break
        if pick is None:
            print(f"  no file found for: {label}")
            continue
        used.add(pick["sample_id"])
        examples.append({
            "label": label, "sample_id": pick["sample_id"],
            "true_author": pick["llm_name"], "scenario": pick["scenario"],
            "expected": {"verdict": pick_view["verdict"], "confidence": pick_view["confidence"],
                         "outcome": pick_view["outcome"]},
            "code": pick["_code"],
            "stored_result": None if args.live else stored_from_eval(pick),
        })
        print(f"  {label:50s} {pick['sample_id']}  {pick_view['verdict']}/{pick_view['confidence']}")

    if args.live:                                        # full analyze() once per chosen file, stored for offline use
        from pipeline import analyze
        for ex in examples:
            print(f"  running analyze() on {ex['sample_id']} ...", flush=True)
            res = analyze(ex["code"])
            res.pop("timings", None)
            ex["stored_result"] = res
            got = (res.get("verdict"), res.get("confidence"))
            want = (ex["expected"]["verdict"], ex["expected"]["confidence"])
            if got != want:
                print(f"    WARNING: full run gave {got}, expected {want}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(examples)} examples -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
