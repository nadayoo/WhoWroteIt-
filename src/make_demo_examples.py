"""Build data/demo/examples.json for the interface (Phase 6, Nada).

Picks a few test-split files from the Phase 5 evaluation run (results/phase45/eval_runs/evidence.jsonl)
that cover every kind of result the page must show: correct AI, correct human, a false alarm, a miss,
an inconclusive result and a file that does not parse.

Each example stores the code and the STORED Phase 5 result in the analyze() format. The page runs the
live pipeline on the code; the stored result is only used as the offline fallback (no network / no LLM),
and it is always labelled as a stored result on screen.

Only files that are 24 lines or shorter are used, because the stored code is cut to 25 lines.

    python src/make_demo_examples.py
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "phase45" / "eval_runs" / "evidence.jsonl"
OUT = ROOT / "data" / "demo" / "examples.json"

# (label shown in the dropdown, rule that picks the row)
WANTED = [
    ("AI-written file, detected (Codestral)", lambda r: r["outcome"] == "correct_ai" and r["llm_name"] == "codestral"),
    ("AI-written file, detected (CodeLlama)", lambda r: r["outcome"] == "correct_ai" and r["llm_name"] == "codellama"),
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


def to_analyze_format(r: dict) -> dict:
    ev = r["evidence"]
    fallback = r.get("source") == "fallback"
    return {
        "status": "ok", "message": None, "hint": None, "reason": None,
        "warnings": list(r.get("retrieval_warnings") or []),
        "validation": {"ok": True, "warnings": [], "parses": r["_parses"], "language_guess": "Python"},
        "used_fallback": fallback,
        "timings": {},
        "verdict": r["verdict"], "confidence": r["confidence"],
        "evidence": ev, "retrieved": ev.get("retrieved", {}),
        "explanation": r["explanation"], "source": r.get("source"),
    }


def main():
    rows = [json.loads(line) for line in RUN.open(encoding="utf-8")]
    for r in rows:
        code = r["evidence"]["submitted"]["code"]
        r["_parses"] = parses(code)
        r["_lines"] = len(code.splitlines())
    used, examples = set(), []
    for label, rule in WANTED:
        want_parse = "does not parse" not in label      # only the unparsable example may fail to parse
        pick = next((r for r in rows if r["sample_id"] not in used and 5 <= r["_lines"] <= 24
                     and (r["_parses"] or not want_parse) and rule(r)), None)
        if pick is None:
            print(f"  no file found for: {label}")
            continue
        used.add(pick["sample_id"])
        examples.append({
            "label": label,
            "sample_id": pick["sample_id"],
            "true_author": pick["llm_name"],
            "scenario": pick["scenario"],
            "expected": {"verdict": pick["verdict"], "confidence": pick["confidence"], "outcome": pick["outcome"]},
            "code": pick["evidence"]["submitted"]["code"],
            "stored_result": to_analyze_format(pick),
        })
        print(f"  {label:50s} {pick['sample_id']}  {pick['verdict']}/{pick['confidence']}  ({pick['_lines']} lines)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(examples, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(examples)} examples -> {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
