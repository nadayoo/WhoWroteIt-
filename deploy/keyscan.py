"""Scan the WHOLE git history for API keys.   Run: python deploy/keyscan.py"""
import re
import subprocess
import sys

PATTERNS = {
    "Google API key": re.compile(r"AIza[0-9A-Za-z_\-]{30,}"),
    "Google key (new format)": re.compile(r"AQ\.[A-Za-z0-9_\-]{20,}"),
    "OpenAI-style key": re.compile(r"sk-[A-Za-z0-9]{20,}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "KEY=value assignment": re.compile(r"(?i)(api[_-]?key|secret|token|password)[\"' ]*[:=][\"' ]*([A-Za-z0-9_\-\.]{24,})"),
}
PLACEHOLDER = re.compile(r"(?i)your|paste|example|placeholder|xxxx|here")

GREP_REGEX = (
    r"AIza[0-9A-Za-z_-]{30,}"
    r"|AQ\.[A-Za-z0-9_-]{20,}"
    r"|sk-[A-Za-z0-9]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{30,}"
    r"|(api[_-]?key|secret|token|password)[\"' ]*[:=][\"' ]*[A-Za-z0-9_.-]{24,}"
)


def git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def mask(s):
    return s[:6] + "..." + s[-3:] if len(s) > 12 else "***"


def main():
    commits = git("rev-list", "--all").split()
    print(f"scanning {len(commits)} commits ...")
    hits = []
    for c in commits:
        out = git("grep", "-I", "-n", "-E", GREP_REGEX, c, "--", ".")
        for line in out.splitlines():
            if PLACEHOLDER.search(line):
                continue
            for name, rx in PATTERNS.items():
                m = rx.search(line)
                if m:
                    hits.append((c[:8], name, line.split(":", 3)[1] if ":" in line else "?", mask(m.group(0))))
                    break
    env = git("log", "--all", "--oneline", "--", ".env", "*.env").strip()
    if env:
        hits.append(("-", ".env file was committed", env.splitlines()[0], ""))
    for h in sorted(set(hits)):
        print("  FOUND:", *h)
    print("RESULT:", "FAIL - rotate the key and clean the history" if hits else
          f"PASS - no keys found in {len(commits)} commits, .env never committed")
    sys.exit(1 if hits else 0)


if __name__ == "__main__":
    main()