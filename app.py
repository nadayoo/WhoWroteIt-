"""WhoWroteIt? web interface (Phase 6, Nada).

Run locally from the repo root:

    streamlit run app.py

The page calls ONE function, analyze(code, problem_text=None, share=False) from src/pipeline.py,
and never calls the detector, retrieval or the LLM directly (Phase 6 shared rule 2).

Offline fallback: if the pipeline cannot be loaded or returns an error, and the submitted code is one
of the example files in data/demo/examples.json, the page shows that file's stored Phase 5 result and
says so clearly. Set WWI_OFFLINE=1 to force this mode (for example to rehearse the demo without network).
"""
from __future__ import annotations

import csv
import html
import json
import math
import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

EXAMPLES_PATH = ROOT / "data" / "demo" / "examples.json"
LIMITS_PATH = ROOT / "assets" / "limits.md"
BANDS_PATH = ROOT / "results" / "phase45" / "confidence_bands_test.csv"
MAX_CHARS = 20_000

# ------------------------------------------------------------------ wording
# Read-aloud rule: no sentence may say or suggest that the system knows who wrote the code.
VERDICT_TEXT = {
    "ai": ("Consistent with AI-generated code",
           "The style of this file is closer to the AI-generated code the detector was trained on."),
    "human": ("Consistent with human-written code",
              "The style of this file is closer to the human-written code the detector was trained on."),
    "inconclusive": ("Inconclusive",
                     "The score is too close to the decision line to lean either way, so the tool does not give a verdict."),
}
BAND_NAME = {"low": "Low confidence", "medium": "Medium confidence", "high": "High confidence",
             "inconclusive": "No verdict"}
COLORS = {"ai": "#6d4fc2", "human": "#1f7a72", "inconclusive": "#6b7280"}
FALLBACK_BAND_ACC = {"low": 0.727, "medium": 0.857, "high": 0.896, "inconclusive": 0.550}
PROBLEM_FINDER_HIT1 = 0.54     # Phase 5: code-neighbour vote finds the right problem 54% of the time


# ------------------------------------------------------------------ loading
@st.cache_data
def load_examples() -> list[dict]:
    try:
        return json.loads(EXAMPLES_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


@st.cache_data
def load_limits() -> str:
    try:
        return LIMITS_PATH.read_text(encoding="utf-8")
    except Exception:
        return ("**Not proof of authorship.** Python only, three AI models only. About 4 in 10 AI files are "
                "missed and about 3 in 10 AI verdicts are false alarms.")


@st.cache_data
def load_band_accuracy() -> dict:
    """Accuracy of each confidence band on the test set (Phase 5), so the page can say what a band means."""
    try:
        with BANDS_PATH.open(encoding="utf-8") as f:
            return {r["band"]: float(r["accuracy"]) for r in csv.DictReader(f)
                    if r["band"] in FALLBACK_BAND_ACC}
    except Exception:
        return FALLBACK_BAND_ACC


@st.cache_resource(show_spinner="Loading the detector and the search index (first start only)...")
def load_backend():
    """Returns (analyze, None) or (None, reason). Preloads models and index so the first user does not wait."""
    if os.getenv("WWI_OFFLINE") == "1":
        return None, "offline mode is switched on (WWI_OFFLINE=1)"
    try:
        import pipeline
        try:
            pipeline._load_explain()          # warm-up: detector, n-gram model, index and embedder
        except Exception:
            pass                              # analyze() will report the problem as a structured error
        return pipeline.analyze, None
    except Exception as e:                    # missing package, missing data file, ...
        return None, f"{type(e).__name__}: {e}"


def stored_result_for(code) -> dict | None:
    """The stored Phase 5 result when the submitted code is one of the example files."""
    if isinstance(code, (bytes, bytearray)):
        try:
            code = bytes(code).decode("utf-8-sig")
        except UnicodeDecodeError:
            return None
    if not isinstance(code, str):
        return None
    key = code.replace("\r\n", "\n").strip()
    for ex in load_examples():
        if ex["code"].replace("\r\n", "\n").strip() == key:
            return ex["stored_result"]
    return None


def run_analysis(code, problem_text, share) -> tuple[dict, str | None]:
    """Returns (result, offline_note). offline_note is set when a stored result is shown."""
    analyze, why = load_backend()
    if analyze is not None:
        res = analyze(code, problem_text=problem_text or None, share=share)
        if res.get("status") != "error":
            return res, None
        why = res.get("message") or "the pipeline returned an error"
    stored = stored_result_for(code)
    if stored is not None:
        return stored, (f"The live system is not available ({why}). This is the stored result for this "
                        "example file from our evaluation, so it may differ slightly from a live run.")
    return {"status": "error",
            "message": "The analysis service is not available right now.",
            "hint": "Try again in a minute, or pick one of the example files, which have stored results.",
            "detail": why}, None


# ------------------------------------------------------------------ small helpers
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "missing"
    if isinstance(v, float):
        return f"{v:.3g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def readable_name(name: str) -> str:
    return name.replace("ast_frac_", "share of ").replace("_", " ")


def evidence_index(res: dict) -> dict[str, str]:
    """ID -> one-line description, used for the hover text of every citation in the explanation."""
    ev = res.get("evidence") or {}
    idx: dict[str, str] = {}
    det = ev.get("detector") or {}
    for f in ev.get("features") or []:
        idx[f["id"]] = (f"{f['name']} = {fmt(f.get('value'))} (human average {fmt(f.get('human_mean'))}, "
                        f"AI average {fmt(f.get('ai_mean'))}), points toward {f.get('points_toward')}. "
                        f"{f.get('meaning', '')}")
    for n in ev.get("ngrams") or []:
        idx[n["id"]] = f"Token pattern '{n['ngram']}', points toward {n.get('points_toward')}"
    for c in ev.get("caveats") or []:
        idx[c["id"]] = f"Caveat: {c['text']}"
    retrieved = res.get("retrieved") or ev.get("retrieved") or {}
    for side in ("human", "ai"):
        for r in retrieved.get(side) or []:
            who = "human" if side == "human" else f"AI ({r.get('llm_name')}, {r.get('scenario')})"
            same = "same problem" if r.get("same_problem") else "DIFFERENT problem"
            idx[r["id"]] = f"Similar {who} solution, similarity {fmt(r.get('similarity'))}, {same}"
    p = ev.get("problem") or {}
    if p:
        idx["P"] = f"Problem: {p.get('title') or p.get('problem_id') or 'unknown'} ({p.get('source', '')})"
    idx["S"] = "The submitted code"
    if det:
        idx["D"] = f"Detector score P(AI) = {fmt(det.get('p_ai'))}"
    return idx


def chips(ids, idx) -> str:
    """Citation chips: hover shows the evidence item, click jumps to it on the page."""
    out = []
    for i in ids or []:
        tip = esc(idx.get(i, "evidence item"))
        out.append(f'<a class="cite" href="#ev-{esc(i)}" title="{tip}">{esc(i)}</a>')
    return " ".join(out)


def anchor(i: str) -> None:
    st.markdown(f'<div id="ev-{esc(i)}" class="anchor"></div>', unsafe_allow_html=True)


CSS = """
<style>
.verdict-card {border-radius: 12px; padding: 18px 22px; color: white; margin-bottom: 8px;}
.verdict-card h2 {color: white; margin: 0 0 4px 0; font-size: 1.6rem;}
.verdict-card p {margin: 0; opacity: .92;}
.band {display:inline-block; background: rgba(255,255,255,.22); border-radius: 999px;
       padding: 2px 12px; font-weight: 600; margin-top: 10px;}
a.cite {display:inline-block; font-family: monospace; font-size: .8rem; font-weight: 700;
        background:#eef0f4; color:#334155 !important; border:1px solid #cbd2dc; border-radius:6px;
        padding:0 6px; margin:0 1px; text-decoration:none !important; cursor:help;}
a.cite:hover {background:#dfe4ec;}
.ev-table {width:100%; border-collapse: collapse; font-size: .92rem;}
.ev-table th {text-align:left; border-bottom: 2px solid #ddd; padding: 6px;}
.ev-table td {border-bottom: 1px solid #eee; padding: 6px; vertical-align: top;}
.toward-AI {color:#6d4fc2; font-weight:600;} .toward-human {color:#1f7a72; font-weight:600;}
.idtag {font-family: monospace; font-weight: 700;}
.anchor {position: relative; top: -70px;}
.small {font-size: .85rem; color: #6b7280;}
</style>
"""


# ------------------------------------------------------------------ result sections
def show_verdict(res: dict, band_acc: dict) -> None:
    conf = res.get("confidence") or (res.get("evidence") or {}).get("detector", {}).get("confidence")
    verdict = "inconclusive" if conf == "inconclusive" else res.get("verdict", "inconclusive")
    title, sub = VERDICT_TEXT.get(verdict, VERDICT_TEXT["inconclusive"])
    st.markdown(
        f'<div class="verdict-card" style="background:{COLORS.get(verdict, "#6b7280")}">'
        f"<h2>{esc(title)}</h2><p>{esc(sub)}</p>"
        f'<span class="band">{esc(BAND_NAME.get(conf, str(conf)))}</span></div>',
        unsafe_allow_html=True)
    acc = band_acc.get(conf)
    if acc is not None:
        if conf == "inconclusive":
            st.caption(f"What this means: on our test set, files this close to the line were classified correctly "
                       f"only about {acc:.0%} of the time, close to a coin flip, so no verdict is given.")
        else:
            st.caption(f"What \"{BAND_NAME[conf].lower()}\" means: on our test set, results in this band were "
                       f"correct about {acc:.0%} of the time. It is a measure of how often the tool is right, "
                       "not proof of who wrote the code.")
    # Honest-display rule: every verdict is shown together with at least one caveat.
    caveats = (res.get("evidence") or {}).get("caveats") or []
    if caveats:
        st.warning(f"**{caveats[0]['id']}** · {caveats[0]['text']}", icon="⚠️")


def show_messages(res: dict, offline_note: str | None) -> None:
    if offline_note:
        st.info(offline_note, icon="💾")
    if res.get("used_fallback"):
        st.info("**Simplified explanation.** The language model could not be reached or its answer failed our "
                "checks, so the explanation below was filled in from a fixed template. The verdict, confidence "
                "and evidence are not affected.", icon="ℹ️")
    seen = set()
    for w in res.get("warnings") or []:
        w = str(w)
        low = w.lower()
        if w in seen or low == "fallback template used" or low.startswith("llm not reachable"):
            continue                       # already covered by the notice above
        seen.add(w)
        st.caption(f"⚠ {w}")


def show_explanation(res: dict, idx: dict) -> None:
    exp = res.get("explanation") or {}
    st.subheader("Why the tool says this")
    st.caption("Every statement points to the evidence it comes from. Hover over a tag such as "
               "F1 or H2 to see the item, or click it to jump to it below.")
    if isinstance(exp, str):
        st.write(exp)
        return
    if exp.get("summary"):
        st.markdown(f"{esc(exp['summary'])} {chips(exp.get('summary_cites'), idx)}", unsafe_allow_html=True)
    points = exp.get("key_points") or []
    if points:
        st.markdown("<ul>" + "".join(f"<li>{esc(p.get('text', ''))} {chips(p.get('cites'), idx)}</li>"
                                     for p in points) + "</ul>", unsafe_allow_html=True)
    comp = exp.get("comparison") or {}
    if comp.get("text"):
        st.markdown(f"**Compared with similar solutions:** {esc(comp['text'])} {chips(comp.get('cites'), idx)}",
                    unsafe_allow_html=True)
    src = "a fixed template" if res.get("used_fallback") else "a language model, from the evidence only, then checked automatically"
    st.caption(f"This explanation was produced by {src}.")


def show_features(res: dict) -> None:
    ev = res.get("evidence") or {}
    feats = ev.get("features") or []
    st.subheader("Strongest evidence")
    if not feats:
        st.write("No feature evidence is available for this file.")
    else:
        st.caption("The five style measurements that pushed the detector's score the most, compared with the "
                   "average human and AI file in the training data.")
        rows = []
        for f in feats:
            t = f.get("points_toward", "")
            rows.append(
                f'<tr><td><div id="ev-{esc(f["id"])}" class="anchor"></div><span class="idtag">{esc(f["id"])}</span></td>'
                f"<td><b>{esc(readable_name(f['name']))}</b><br><span class='small'>{esc(f.get('meaning', ''))}</span></td>"
                f"<td>{esc(fmt(f.get('value')))}</td><td>{esc(fmt(f.get('human_mean')))}</td>"
                f"<td>{esc(fmt(f.get('ai_mean')))}</td><td class='toward-{esc(t)}'>{esc(t)}</td></tr>")
        st.markdown('<table class="ev-table"><tr><th>ID</th><th>What is measured</th><th>This file</th>'
                    "<th>Human average</th><th>AI average</th><th>Points toward</th></tr>"
                    + "".join(rows) + "</table>", unsafe_allow_html=True)

    ngrams = ev.get("ngrams") or []
    if ngrams:
        st.markdown("**Supporting token patterns** <span class='small'>(from a second model that looks at "
                    "sequences of code tokens; names, numbers and strings are replaced by ID, NUM, STR)</span>",
                    unsafe_allow_html=True)
        st.markdown(" &nbsp; ".join(
            f'<span id="ev-{esc(n["id"])}"><span class="idtag">{esc(n["id"])}</span> <code>{esc(n["ngram"])}</code> '
            f'→ <span class="toward-{esc(n.get("points_toward", ""))}">{esc(n.get("points_toward", ""))}</span></span>'
            for n in ngrams), unsafe_allow_html=True)


def show_examples(res: dict) -> None:
    ev = res.get("evidence") or {}
    retrieved = res.get("retrieved") or ev.get("retrieved") or {}
    st.subheader("Similar solutions from our collection")
    p = ev.get("problem") or {}
    if p.get("title") or p.get("problem_id"):
        anchor("P")
        how = ("given by you" if p.get("source") == "given" else
               f"guessed from similar code, which finds the right problem about {PROBLEM_FINDER_HIT1:.0%} of the time")
        st.markdown(f"<span class='idtag'>P</span> Problem: **{esc(p.get('title') or p.get('problem_id'))}** "
                    f"<span class='small'>({esc(how)})</span>", unsafe_allow_html=True)
        if p.get("excerpt"):
            with st.expander("Problem statement (excerpt)"):
                st.text(" ".join(p["excerpt"].split()))
    st.caption("The closest human and AI solutions, so you can compare the style yourself. "
               "Similarity is between 0 and 1; higher means more alike.")
    left, right = st.columns(2)
    for col, side, title in ((left, "human", "Human-written"), (right, "ai", "AI-generated")):
        with col:
            st.markdown(f"**{title}**")
            items = retrieved.get(side) or []
            if not items:
                st.write("No examples found.")
            for r in items:
                anchor(r["id"])
                who = "" if side == "human" else f" · {r.get('llm_name')} · {str(r.get('scenario', '')).replace('_', ' ')}"
                flag = "" if r.get("same_problem") else " · ⚠ different problem"
                st.markdown(f"<span class='idtag'>{esc(r['id'])}</span> similarity {fmt(r.get('similarity'))}"
                            f"<span class='small'>{esc(who)}{esc(flag)}</span>", unsafe_allow_html=True)
                code = r.get("code", "")
                lines = code.splitlines()
                st.code("\n".join(lines[:25]) + ("\n# ... (cut to 25 lines)" if len(lines) > 25 else ""),
                        language="python")


def show_caveats(res: dict) -> None:
    caveats = (res.get("evidence") or {}).get("caveats") or []
    st.subheader("Caveats")
    for c in caveats:
        anchor(c["id"])
        st.warning(f"**{c['id']}** · {c['text']}", icon="⚠️")
    exp = res.get("explanation") if isinstance(res.get("explanation"), dict) else {}
    shown = {x["text"] for x in caveats}
    extra = [c for c in (exp.get("caveats") or []) if c.get("text") not in shown]
    for c in extra:
        st.warning(c.get("text", ""), icon="⚠️")


def show_details(res: dict) -> None:
    det = (res.get("evidence") or {}).get("detector") or {}
    with st.expander("Technical details"):
        if det:
            st.write(f"Detector: `{det.get('model')}` · raw score P(AI) = {fmt(det.get('p_ai'))} · "
                     f"decision threshold {fmt(det.get('threshold'))}. The raw score is not a probability; "
                     "the confidence band above comes from a calibrated version of it.")
        t = res.get("timings") or {}
        if t:
            st.write("Time per step (seconds): " + ", ".join(f"{k} {v:.2f}" for k, v in t.items()))


def show_limits(where) -> None:
    where.markdown(load_limits())


def show_result(res: dict, offline_note: str | None) -> None:
    status = res.get("status")
    if status == "rejected":
        st.error(res.get("message") or "This input cannot be analyzed.", icon="🚫")
        if res.get("hint"):
            st.info(f"**How to fix it:** {res['hint']}")
        return
    if status != "ok":
        st.error(res.get("message") or "Something went wrong while analyzing the file.", icon="❗")
        st.info(res.get("hint") or "Try again, or pick one of the example files.")
        if res.get("detail"):
            st.caption(f"Technical detail: {res['detail']}")
        return
    idx = evidence_index(res)
    show_verdict(res, load_band_accuracy())
    show_messages(res, offline_note)
    st.divider()
    show_explanation(res, idx)
    st.divider()
    show_features(res)
    st.divider()
    show_examples(res)
    st.divider()
    show_caveats(res)
    with st.expander("Limits of this tool", expanded=False):
        show_limits(st)
    show_details(res)


# ------------------------------------------------------------------ page
def main() -> None:
    st.set_page_config(page_title="WhoWroteIt?", page_icon="🔎", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("### Limits of this tool")
        show_limits(st)
        st.caption("WhoWroteIt? · Data Mining CSE-476 · Alexandria University")

    st.title("WhoWroteIt?")
    st.markdown("Paste a **Python** file to see whether its style is closer to human-written or AI-generated "
                "code, how sure the tool is, and the evidence behind the result. "
                "**A result is never proof of who wrote the code.**")

    examples = load_examples()
    labels = ["(write or paste your own code)"] + [e["label"] for e in examples]

    def on_example():
        choice = st.session_state["example"]
        ex = next((e for e in examples if e["label"] == choice), None)
        st.session_state["code"] = ex["code"] if ex else ""
        st.session_state.pop("result", None)

    c1, c2 = st.columns([3, 2])
    with c1:
        st.selectbox("Try an example", labels, key="example", on_change=on_example,
                     help="Real files from our test set, including cases where the tool is wrong.")
        st.text_area("Python code", key="code", height=320,
                     placeholder="Paste your Python code here...", max_chars=None)
    with c2:
        upload = st.file_uploader("...or upload a .py file", type=["py", "txt"],
                                  help="If you upload a file, it is used instead of the text box.")
        problem = st.text_area("Problem statement (optional)", key="problem", height=120,
                               help="If the code solves a known problem, pasting its statement helps the tool "
                                    "find similar solutions. Otherwise the tool guesses the problem.")
        share = st.checkbox("Share this file with the project team to improve the tool", value=False,
                            help="Off by default. When off, your code is not saved.")

    code_in = upload.getvalue() if upload is not None else st.session_state.get("code", "")
    n = len(code_in) if code_in else 0
    st.caption(f"{n:,} / {MAX_CHARS:,} characters" + (" · using the uploaded file" if upload is not None else ""))

    if st.button("Analyze", type="primary", use_container_width=False):
        with st.spinner("Checking the input, measuring the code's style, searching similar solutions and "
                        "writing the explanation. This usually takes 5 to 25 seconds..."):
            st.session_state["result"] = run_analysis(code_in, problem, share)

    if "result" in st.session_state:
        st.divider()
        res, note = st.session_state["result"]
        show_result(res, note)


if __name__ == "__main__":
    main()
