import re
import json
from .helpers import _safe

_BROKEN_WORDS = [
    (r"COMPLIAN\s+CE",   "COMPLIANCE"),
    (r"INNOVATI\s+ON",   "INNOVATION"),
    (r"Ran\s+k",         "Rank"),
    (r"Mediu\s+m",       "Medium"),
    (r"PEDESTRI\s+AN",   "PEDESTRIAN"),
    (r"INTERSEC\s+TION", "INTERSECTION"),
    (r"INFRASTRU\s+CTURE", "INFRASTRUCTURE"),
]


def _scrub(text: str) -> str:
    """Strip all model-output artifacts before any markdown processing."""
    text = str(text or "")

    # ── LaTeX: unwrap nested constructs then remove bare wrappers ────────────
    for _ in range(4):                          # up to 4 levels of nesting
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    for _ in range(4):
        text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\{([^{}]{0,200})\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\b", "", text)

    # ── Inline LaTeX math ─────────────────────────────────────────────────────
    text = re.sub(r"\$\$[^$]*\$\$", "", text)
    text = re.sub(r"\$[^$\n]{0,120}\$", "", text)

    # ── "Final Answer" boilerplate the LLM sometimes appends ─────────────────
    text = re.sub(r"(?:^|\n+)[-#*\s]*Final Answer\b.*$",
                  "", text, flags=re.DOTALL | re.IGNORECASE)

    # ── De-bracket internal hedge markers so they don't leak into prose ──────
    # (Evidence markers like [PROBABLE]/[SPECULATIVE] are deliberately preserved.)
    text = re.sub(r"\[(no [^\[\]]*?visible in the provided imagery)\]", r"\1",
                  text, flags=re.I)
    text = re.sub(r"\[estimated\s*[—–-]\s*no speed data\]",
                  "(estimated, no speed data)", text, flags=re.I)

    # ── **#1. Heading** pattern: strip ** wrapping around a heading marker ────
    text = re.sub(r"\*{1,2}\s*(#{1,6})", r"\1", text)
    text = re.sub(r"(#{1,6}[^\n]*?)\*{1,2}\s*$",
                  lambda m: m.group(1).rstrip(), text, flags=re.M)

    # ── Bullet/asterisk collisions ────────────────────────────────────────────
    text = re.sub(r"(?m)^\s*\*+\s*([•\-])\s*", r"\1 ", text)
    text = re.sub(r"([•])\s*\*+\s*", r"\1 ", text)

    # ── Image / media artefacts ───────────────────────────────────────────────
    text = re.sub(r"<image[^>]*>", "", text, flags=re.I)
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)
    text = re.sub(r"mediaimage\S*", "", text, flags=re.I)

    # ── Stray asterisk runs — 3+ stars, but preserve ** bold markers ─────────
    text = re.sub(r"\*{3,}", "", text)
    text = re.sub(r"(?m)^(\s*[-*]\s+)\*\*((?:[A-D][\.\)]\s+)[^\n:]+:?)\s*$",
                  r"\1\2", text)
    text = re.sub(r"(?m)^(\s*)\*\*((?:[A-D][\.\)]\s+)[^\n:]+:?)\s*$",
                  r"\1\2", text)
    text = re.sub(r"(?m)(\w[:.]?)\s*\*\s*$", r"\1", text)
    text = re.sub(r"(?m)^\s*\*(?!\s|\*)(.)", r"\1", text)

    # ── Broken words from tokenizer splits ───────────────────────────────────
    for pattern, replacement in _BROKEN_WORDS:
        text = re.sub(pattern, replacement, text, flags=re.I)

    # ── Collapse 3+ blank lines ───────────────────────────────────────────────
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _clean_md(text: str) -> str:
    """Scrub artifacts, convert markdown to ReportLab XML-safe inline markup."""
    text = _scrub(str(text or ""))

    text = re.sub(r"(?as)(?<!\n)(#{1,6}\s+)", r"\n\1", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)

    BOLD_PH = "\x00BOLD\x00"
    bold_parts = []

    def _stash_bold(m):
        bold_parts.append(m.group(1))
        return BOLD_PH

    # Bold a leading "Label:" prefix at the start of a line (e.g.
    # "Tradeoffs: ...", "Emphasis: ..."). Anchored to string start so it
    # only catches structural labels, not every colon in a paragraph.
    # Requires a capitalized first letter (excludes "3:00" style times)
    # and whitespace/end-of-string after the colon (excludes URLs like
    # "http://").
    _leading_label_m = re.match(r"^([A-Z][A-Za-z0-9 /&'\-]{0,40}:)(\s|$)", text)
    if _leading_label_m:
        bold_parts.append(_leading_label_m.group(1))
        text = BOLD_PH + text[_leading_label_m.end(1):]

    text = re.sub(r"\*\*(.+?)\*\*", _stash_bold, text, flags=re.DOTALL)

    safe = _safe(text)

    for part in bold_parts:
        safe = safe.replace(BOLD_PH, "<b>" + _safe(part) + "</b>", 1)

    safe = re.sub(r"\*(.+?)\*", r"\1", safe)
    safe = re.sub(r"[*#`]+", "", safe)

    return safe.strip()


def _normalize_structural_breaks(text: str) -> str:
    """Insert missing line breaks before markdown structures."""
    text = str(text or "")

    text = re.sub(r"(?as)(?<!\n)(#{1,6}\s+)", r"\n\1", text)
    text = re.sub(r"(?as)(?<!\n)([\-*]\s+)", r"\n\1", text)
    text = re.sub(r"(?as)(?<!\n)([\u2022\u2023\u25e6\u2043]\s*)", r"\n\1", text)

    text = re.sub(r"(?<!^)(?<!\n)(?<!\d)(\d{1,2}[\.\)]\s+[A-Z][^:\n]{2,80}:)",
                  r"\n\1", text)

    text = re.sub(
        r"(?<!\n)(\s*(?:-|\u2022)?\s*(?:\*\*)?"
        r"(?:Track|Design dimension|What|Why designers skip this|Who benefits and who concedes|"
        r"Cost estimate|Standards check|Compliance)(?:\*\*)?:)",
        r"\n\1",
        text,
        flags=re.I,
    )
    return text


def _markdown_lines(text: str) -> list[tuple[str, str]]:
    """Scrub then parse into (kind, html_text) tuples."""
    text = _scrub(str(text or ""))
    text = _normalize_structural_breaks(text)
    rows = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            rows.append(("space", ""))
            continue
        if re.match(r"#{1,6}\s+", line):
            rows.append(("heading", _clean_md(re.sub(r"^#{1,6}\s+", "", line))))
        elif line.startswith(("- ", "* ")):
            rows.append(("bullet", _clean_md(line[2:].strip())))
        elif line[0] in "\u2022\u2023\u25e6\u2043":
            rows.append(("bullet", _clean_md(line[1:].strip())))
        elif line.startswith("> "):
            rows.append(("quote", _clean_md(line[2:].strip())))
        else:
            rows.append(("body", _clean_md(line)))
    return rows


def _split_consensus_segments(consensus_text: str) -> dict:
    """Split the Road Architect consensus blob into named subsections."""
    keys = [
        ("synthesis",       re.compile(r"synthesis", re.I)),
        ("hard_constraint", re.compile(r"hard constraint", re.I)),
        ("key_tradeoff",    re.compile(r"key trade.?off", re.I)),
        ("innovative",      re.compile(r"innovative option", re.I)),
        ("emerging",        re.compile(r"emerging mode", re.I)),
        ("recommendation",  re.compile(r"recommendation", re.I)),
        ("missing",         re.compile(r"what.?s missing|missing", re.I)),
    ]
    segs = {k: "" for k, _ in keys}
    segs["preamble"] = ""
    if not consensus_text or not consensus_text.strip():
        return segs
    current, buf = "preamble", []

    def _flush(target):
        if buf:
            segs[target] = ("\n".join(buf)).strip()

    for line in consensus_text.splitlines():
        hdr = re.match(r"^\s*#{1,4}\s+(.*\S)\s*$", line)
        if hdr:
            title = hdr.group(1)
            matched = None
            for k, pat in keys:
                if pat.search(title):
                    matched = k
                    break
            if matched:
                _flush(current)
                buf = []
                current = matched
                continue
        buf.append(line)
    _flush(current)
    return segs
