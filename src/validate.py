"""Input validation for WhoWroteIt (Phase 6, Nour).

validate_input(code) -> ValidationResult
    ok        True if the pipeline should analyze the input
    code      the cleaned code (line endings and leading tabs normalized)
    warnings  list of plain-language warnings (input is still analyzed)
    reason    machine-readable reason when rejected
    message   plain-language message for the user when rejected
    hint      how to fix the input

Rules (from the Phase 6 plan):
    reject: empty, not valid UTF-8 text, over 20,000 characters,
            clearly not Python (another language or plain prose),
            no Python statements at all (only comments / blank)
    warn:   very short, does not parse, very long line, tabs converted
"""
from __future__ import annotations

import ast
import re
import textwrap
from dataclasses import dataclass, field, asdict

MAX_CHARS = 20_000          # longest dataset file is ~19,800 characters
MIN_CHARS_WARN = 30         # below this the evidence is very thin
LONG_LINE_WARN = 1_000      # one line longer than this is unusual
TAB_WIDTH = 4


@dataclass
class ValidationResult:
    ok: bool
    code: str = ""
    warnings: list = field(default_factory=list)
    reason: str | None = None
    message: str | None = None
    hint: str | None = None
    parses: bool | None = None
    language_guess: str | None = None

    def to_dict(self, include_code: bool = False) -> dict:
        d = asdict(self)
        if not include_code:
            d.pop("code", None)
        return d


# ---------------------------------------------------------------- signals
_OTHER_LANG = [
    (re.compile(r"^\s*(const|let|var)\s+[\w$]+\s*=", re.M), "JavaScript"),
    (re.compile(r"\bfunction\s*[\w$]*\s*\([^)]*\)\s*\{"), "JavaScript"),
    (re.compile(r"console\.log\s*\("), "JavaScript"),
    (re.compile(r"=>\s*[{(]"), "JavaScript"),
    (re.compile(r"^\s*#include\s*[<\"]", re.M), "C/C++"),
    (re.compile(r"\bstd::"), "C++"),
    (re.compile(r"\bint\s+main\s*\("), "C/C++"),
    (re.compile(r"\bpublic\s+(static\s+)?(void|class)\b"), "Java"),
    (re.compile(r"\bSystem\.out\.print"), "Java"),
    (re.compile(r"<\?php"), "PHP"),
    (re.compile(r"^\s*<(!DOCTYPE|html|head|body|div)\b", re.M | re.I), "HTML"),
    (re.compile(r"^\s*package\s+main\b", re.M), "Go"),
    (re.compile(r"\bfn\s+main\s*\(\s*\)"), "Rust"),
    (re.compile(r"\bSELECT\b.+\bFROM\b", re.I | re.S), "SQL"),
]

_PY = [
    re.compile(r"^\s*def\s+\w+\s*\(.*\)\s*(->.*)?:\s*(#.*)?$", re.M),
    re.compile(r"^\s*(import\s+\w+|from\s+[\w.]+\s+import\b)", re.M),
    re.compile(r"\bprint\b"),
    re.compile(r"\binput\s*\("),
    re.compile(r"^\s*(for|while|if|elif|else|try|except|with|class)\b.*:\s*(#.*)?$", re.M),
    re.compile(r"\brange\s*\("),
    re.compile(r"\bself\b"),
    re.compile(r"__name__"),
    re.compile(r"\b(True|False|None)\b"),
    re.compile(r"\b(len|int|str|list|dict|map|split)\s*\("),
]

_CODE_CHARS = set("=()[]{}:;<>+-*/%#.,_'\"")


def _guess_language(code: str) -> tuple[str | None, int, int]:
    """Return (other_language, other_score, python_score)."""
    lines = [l for l in code.split("\n") if l.strip()]
    n = max(len(lines), 1)
    hits: dict[str, int] = {}
    for rx, lang in _OTHER_LANG:
        if rx.search(code):
            hits[lang] = hits.get(lang, 0) + 1
    semicolon_ratio = sum(l.rstrip().endswith(";") for l in lines) / n
    brace_ratio = sum(l.strip() in ("{", "}", "};", "})", "});") for l in lines) / n
    other = sum(hits.values()) + (semicolon_ratio > 0.3) + (brace_ratio > 0.15)
    py = sum(bool(rx.search(code)) for rx in _PY)
    lang = max(hits, key=hits.get) if hits else ("C-like" if other else None)
    return lang, other, py


def _looks_like_prose(code: str) -> bool:
    text = code.strip()
    if not text:
        return False
    symbol_ratio = sum(c in _CODE_CHARS for c in text) / len(text)
    words = re.findall(r"[A-Za-zÀ-￿]{2,}", text)
    sentence_ends = len(re.findall(r"[a-z][.!?](\s|$)", text))
    return symbol_ratio < 0.06 and len(words) >= 5 and (sentence_ends >= 1 or symbol_ratio < 0.03)


def _has_statements(tree: ast.Module) -> bool:
    for node in tree.body:
        # a lone docstring / string constant is not code
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant) \
                and isinstance(node.value.value, str):
            continue
        return True
    return False


def _normalize(code: str) -> tuple[str, list[str]]:
    warnings = []
    if code.startswith("﻿"):
        code = code[1:]
    if "\r" in code:
        code = code.replace("\r\n", "\n").replace("\r", "\n")
        warnings.append("Windows or old Mac line endings were converted to standard line endings.")
    # Tabs are KEPT (style features were trained on raw code). They are converted only when
    # Python rejects the file because tabs and spaces are mixed (TabError).
    if "\t" in code:
        try:
            ast.parse(code)
        except TabError:
            code = re.sub(r"^[ \t]+", lambda m: m.group(0).expandtabs(TAB_WIDTH), code, flags=re.M)
            warnings.append(f"Mixed tabs and spaces were converted to {TAB_WIDTH} spaces so the file can be read.")
        except (SyntaxError, ValueError):
            pass
    return code, warnings


def _reject(reason, message, hint, **kw) -> ValidationResult:
    return ValidationResult(ok=False, reason=reason, message=message, hint=hint, **kw)


# ---------------------------------------------------------------- main
def validate_input(code) -> ValidationResult:
    # 1. type and encoding
    if code is None:
        return _reject("empty", "No code was submitted.", "Paste a Python file or upload a .py file.")
    if isinstance(code, (bytes, bytearray)):
        try:
            code = bytes(code).decode("utf-8-sig")
        except UnicodeDecodeError:
            return _reject("not_utf8", "The file is not readable text (it is not valid UTF-8).",
                           "Save the file as UTF-8 text (.py) and upload it again.")
    if not isinstance(code, str):
        return _reject("invalid_type", "The input is not text.", "Paste the code as text or upload a .py file.")
    try:
        code.encode("utf-8")
    except UnicodeEncodeError:
        return _reject("not_utf8", "The text contains characters that are not valid UTF-8.",
                       "Re-save the file as UTF-8 and try again.")
    if "\x00" in code:
        return _reject("binary", "This looks like a binary file, not source code.",
                       "Upload the .py source file, not a compiled or binary file.")

    # 2. normalize
    code, warnings = _normalize(code)

    # 3. empty / size
    if not code.strip():
        return _reject("empty", "The input is empty.", "Paste a Python file or upload a .py file.")
    if len(code) > MAX_CHARS:
        return _reject("too_long",
                       f"The file has {len(code):,} characters; the limit is {MAX_CHARS:,}.",
                       "Submit a single solution file. The system was built on files up to about 20,000 characters.")

    # 4. is it Python?
    try:
        tree = ast.parse(code)
        parses = True
    except (SyntaxError, ValueError, MemoryError, RecursionError):
        try:                                   # whole file indented (copied from inside a block)
            tree = ast.parse(textwrap.dedent(code))
            parses = True
        except (SyntaxError, ValueError, MemoryError, RecursionError):
            tree, parses = None, False

    lang, other_score, py_score = _guess_language(code)

    if parses:
        if not _has_statements(tree):
            return _reject("no_code", "The input contains only comments or text, with no Python statements.",
                           "Paste the full Python solution, not only its comments.", parses=True)
    else:
        if other_score >= 2 and other_score > py_score:
            return _reject("not_python",
                           f"This looks like {lang or 'another programming language'}, not Python.",
                           "The system only handles Python. Paste a Python (.py) file.",
                           parses=False, language_guess=lang)
        if py_score <= 1 and _looks_like_prose(code):
            return _reject("not_code", "This looks like plain text, not code.",
                           "Paste the Python source code you want to check.",
                           parses=False, language_guess="prose")
        warnings.append("The code does not parse as Python 3. It is still analyzed, but syntax-tree "
                        "features are missing, so the result is less reliable.")

    # 5. soft warnings
    if len(code.strip()) < MIN_CHARS_WARN:
        warnings.append("The file is very short, so there is very little evidence. Treat the result with extra caution.")
    longest = max((len(l) for l in code.split("\n")), default=0)
    if longest > LONG_LINE_WARN:
        warnings.append(f"The file has a very long line ({longest:,} characters). Results on unusual formatting are less reliable.")

    return ValidationResult(ok=True, code=code, warnings=warnings, parses=parses,
                            language_guess="Python")
