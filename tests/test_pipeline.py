"""Edge-case suite for validation and the pipeline (Phase 6, Nour).

    pytest tests/test_pipeline.py -v              # full suite (screenshot this)
    pytest tests/test_pipeline.py -v -k validate  # fast: validation only, no model
    python tests/test_pipeline.py                 # writes results/phase6/edge_cases.csv for the report
"""
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from validate import validate_input, MAX_CHARS  # noqa: E402

GOOD = (
    "n = int(input())\n"
    "a = list(map(int, input().split()))\n"
    "best = 0\n"
    "for x in a:\n"
    "    if x > best:\n"
    "        best = x\n"
    "print(best)\n"
)


def _corpus_file():
    try:
        from phase6_checks import load_samples
        return load_samples(n=1, seed=3).iloc[0].code
    except Exception:
        return GOOD  # fallback if the data is not on this machine


# name, input, expected status, expected reason (None = accepted)
CASES = [
    ("01 empty", "", "rejected", "empty"),
    ("02 ten characters", "print(1+1)", "ok", None),
    ("03 30,000 characters", "x = 1\n" * 5000, "rejected", "too_long"),
    ("04 JavaScript",
     "const n = 5;\nfunction sq(x) {\n  return x * x;\n}\nconsole.log(sq(n));\n", "rejected", "not_python"),
    ("05 plain English",
     "This program reads two numbers and prints their sum. It was written for the homework.",
     "rejected", "not_code"),
    ("06 unparsable Python",
     "def f(x)\n    return x +\nprint f(3)\n", "ok", None),
    ("07 Windows line endings", GOOD.replace("\n", "\r\n"), "ok", None),
    ("08 tabs for indentation", GOOD.replace("    ", "\t"), "ok", None),
    ("09 non-ASCII text",
     "# حساب المجموع — somme\nname = 'Nour Ahmed ✓'\nprint(name, sum(range(10)))\n", "ok", None),
    ("10 only comments", "# just a comment\n# another comment\n", "rejected", "no_code"),
    ("11 file from the corpus", _corpus_file(), "ok", None),
    ("12 one very long line",
     "x = [" + ",".join(str(i) for i in range(2500)) + "]; print(sum(x))", "ok", None),
    # extra cases
    ("13 invalid UTF-8 bytes", b"print('hi')\n\xff\xfe\xfa", "rejected", "not_utf8"),
    ("14 None", None, "rejected", "empty"),
    ("15 binary with null bytes", "print(1)\x00\x00\x00", "rejected", "binary"),
    ("16 C++",
     "#include <iostream>\nint main() {\n  std::cout << 1;\n  return 0;\n}\n", "rejected", "not_python"),
]
IDS = [c[0] for c in CASES]


# ------------------------------------------------------------ fast layer
@pytest.mark.parametrize("name,inp,status,reason", CASES, ids=IDS)
def test_validate(name, inp, status, reason):
    v = validate_input(inp)
    assert v.ok == (status == "ok"), f"{name}: ok={v.ok} reason={v.reason}"
    if reason:
        assert v.reason == reason
        assert v.message and v.hint, "a rejected input needs a message and a hint"
    else:
        assert "\r" not in v.code
        assert not v.code.startswith("\t")
        assert len(v.code) <= MAX_CHARS


def test_validate_warnings():
    assert any("short" in w for w in validate_input("print(1+1)").warnings)
    assert any("parse" in w for w in validate_input("def f(x)\n    return x\n").warnings)
    assert any("long line" in w for w in validate_input(CASES[11][1]).warnings)


# ------------------------------------------------------------ full layer
@pytest.mark.parametrize("name,inp,status,reason", CASES, ids=IDS)
def test_pipeline_never_raises(name, inp, status, reason):
    from pipeline import analyze
    r = analyze(inp)  # must not raise
    assert r["status"] in ("ok", "rejected", "error")
    assert r["status"] != "error", f"{name}: pipeline error {r.get('error_detail')}"
    assert r["status"] == status, f"{name}: got {r['status']} ({r.get('reason')})"
    assert "timings" in r and "total" in r["timings"]
    if status == "rejected":
        assert r["message"] and r["hint"]


# ------------------------------------------------------------ table for the report
if __name__ == "__main__":
    import pandas as pd
    from pipeline import analyze
    rows = []
    for name, inp, status, reason in CASES:
        t0 = time.perf_counter()
        try:
            r = analyze(inp)
            crashed = False
        except Exception as e:  # should never happen
            r, crashed = {"status": "CRASH", "message": repr(e)}, True
        rows.append({
            "Case": name,
            "Expected": status,
            "Status": r.get("status"),
            "Reason": r.get("reason") or "",
            "Message shown to user": r.get("message") or "; ".join(r.get("warnings", []))[:160],
            "Crash": "yes" if crashed else "no",
            "Pass": "yes" if (r.get("status") == status and not crashed) else "NO",
            "Time (s)": round(time.perf_counter() - t0, 2),
        })
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "phase6"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "edge_cases.csv", index=False)
    pd.set_option("display.max_colwidth", 70)
    pd.set_option("display.width", 220)
    print(df.to_string(index=False))
    print(f"\nHandled without a crash: {(df.Crash == 'no').sum()} of {len(df)}   "
          f"Expected status: {(df.Pass == 'yes').sum()} of {len(df)}")
