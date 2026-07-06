import re

_HEDGE_GUARD = re.compile(
    r"(?:\[no [^\[\]]*? in the provided imagery\]"
    r"|no marked crosswalks visible in this mid-block view)",
    re.I,
)

# After a curb-ramp/tactile/complete-absence/crosswalk match, the model
# sometimes already wrote a redundant tail immediately afterward (e.g.
# "in the provided imagery", "are present", "are absent"). Consume it so the
# hedge wrapper doesn't duplicate it.
_HEDGE_TRAILING_REDUNDANT = re.compile(
    r"^\s*(?:in the provided imagery|in either view|in this view|in the image"
    r"|(?:are|is)\s+(?:visible|present|absent))\b",
    re.I,
)

# Rules whose replacement requires consuming a redundant trailing phrase —
# applied via _apply_hedge_rule (finditer-based), not pattern.sub.
_HEDGE_WRAP_RULES = [
    # "complete absence of X" (with optional leading article/verb), e.g.
    # "There is a complete absence of tactile warning surfaces" -> clean hedge.
    (
        re.compile(
            r"(?:there (?:is|are)\s+)?(?:a\s+)?complete absence of\s+"
            r"([a-z][a-z \-]{0,40}?)(?=[\.\,;\n]|$)",
            re.I,
        ),
        lambda m: f"[no {m.group(1).strip()} visible in the provided imagery]",
    ),
    # "no curb ramps" / "absence of curb ramps"
    (
        re.compile(
            r"\b(?:no|absence of)\s+curb ramps?\b(?:\s+(?:are|is)\s+visible)?",
            re.I,
        ),
        "[no curb ramps visible in the provided imagery]",
    ),
    # "no tactile [warning] [surfaces/domes/paving]" / "absence of tactile ..."
    (
        re.compile(
            r"\b(?:no|absence of)\s+tactile(?:\s+warning)?"
            r"(?:\s+(?:surfaces?|domes?|paving))?\b"
            r"(?:\s+(?:are|is)\s+(?:visible|present))?",
            re.I,
        ),
        "[no tactile warning surfaces visible in the provided imagery]",
    ),
    # Crosswalk absence — mid-block views cannot establish corridor-wide absence.
    (
        re.compile(
            r"\b(absence of (marked )?crosswalks?|no (marked )?crosswalks?|"
            r"crosswalks? (are )?absent|missing crosswalks?)\b",
            re.I,
        ),
        "no marked crosswalks visible in this mid-block view",
    ),
]

# Simple substitution rules (no trailing-redundancy concern).
_ABSOLUTE_HEDGE_RULES = [
    # "completely inaccessible" / "effectively inaccessible"
    (
        re.compile(r"\b(?:completely|effectively) inaccessible\b", re.I),
        "potentially inaccessible based on visible imagery",
    ),
    # Speed estimates presented as findings rather than inferences
    (
        re.compile(
            r"\b(likely|estimated|probably|appear[s]? to be)\s+"
            r"(\d{2,3}[–\-]\d{2,3}|\d{2,3})\s*mph\s+or\s+higher\b",
            re.I,
        ),
        lambda m: f"[estimated — no speed data] {m.group(0).replace(' or higher', '')} (inference only; verify with speed study)",
    ),
    # P3 — "not clearly visible" X being re-stated as a confirmed deficiency.
    (
        re.compile(
            r"\bnot clearly visible\s+[a-z\s]{2,30}(?:deficiency|gap|violation|absent|missing)\b",
            re.I,
        ),
        "not clearly visible in this view (presence/absence requires field confirmation)",
    ),
    # "clearly shows" / "clearly indicates"
    (
        re.compile(r"\bclearly (?:shows?|indicates?|demonstrates?|confirms?)\b", re.I),
        "appears to show",
    ),
    # "confirmed [deficiency/gap/hazard]" without field audit
    (
        re.compile(
            r"\bconfirmed\s+(?:deficiency|gap|hazard|violation|non.compliance|absence)\b",
            re.I,
        ),
        "apparent deficiency (field verification required)",
    ),
]


def _hedge_protect(text: str, placeholders: list) -> str:
    def _stash(m):
        placeholders.append(m.group(0))
        return f"\x00HEDGE{len(placeholders) - 1}\x00"
    return _HEDGE_GUARD.sub(_stash, text)


def _hedge_restore(text: str, placeholders: list) -> str:
    for i, val in enumerate(placeholders):
        text = text.replace(f"\x00HEDGE{i}\x00", val)
    return text


def _apply_hedge_rule(text: str, pattern: re.Pattern, repl) -> str:
    out = []
    pos = 0
    for m in pattern.finditer(text):
        out.append(text[pos:m.start()])
        rest = text[m.end():]
        trimmed = _HEDGE_TRAILING_REDUNDANT.match(rest)
        consumed_end = m.end() + (trimmed.end() if trimmed else 0)
        out.append(repl(m) if callable(repl) else repl)
        pos = consumed_end
    out.append(text[pos:])
    return "".join(out)


def _hedge_vision_absolutes(vision_desc: str) -> str:
    if not vision_desc:
        return vision_desc

    placeholders: list = []
    result = _hedge_protect(vision_desc, placeholders)

    for pattern, repl in _HEDGE_WRAP_RULES:
        result = _apply_hedge_rule(result, pattern, repl)
        result = _hedge_protect(result, placeholders)

    for pattern, replacer in _ABSOLUTE_HEDGE_RULES:
        result = pattern.sub(replacer, result)
        result = _hedge_protect(result, placeholders)

    return _hedge_restore(result, placeholders)
