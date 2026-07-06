import re


_HITL_AUTHORITATIVE_RE = re.compile(
    r"\[HITL CORRECTION\s*—?\s*AUTHORITATIVE\]\s*.+?(?=\n\n|\[USER CORRECTION\]|\[OSM |\Z)",
    re.I | re.DOTALL,
)
_USER_CORRECTION_RE = re.compile(
    r"\[USER CORRECTION\]\s*.+?(?=\n\n|\[HITL |\Z)",
    re.I | re.DOTALL,
)
_RAW_HITL_LINE_RE = re.compile(
    r"(?m)^\s*(?:your calculation is wrong|total right-of-way width|lanes?\s+not\s+\d+).*$",
    re.I,
)
_HITL_NOISE_RE = re.compile(
    r"(={20,}|HITL CORRECTION|(?:VISION REVIEW\s*[—\-]?\s*conf\w*))",
    re.I,
)

# Strips the HITL terminal UI banners that get stored in vision_desc when the
# interrupt fires mid-pipeline. These are deterministic UI artifacts, not
# image-specific content, and must never reach the PDF renderer.
# Patterns covered:
#   • "======... VISION REVIEW — CONFIRM BEFORE PIPELINE CONTINUES ======..."
#   • Lines of ■ block characters (terminal box-drawing)
#   • "PART 1: HOLISTIC OBSERVATION" / "PART 2: STRUCTURED AUDIT" section dividers
#   • "──── ENVIRONMENT ────" style sub-dividers
#   • OSM AUTHORITATIVE OVERRIDE block (already handled by strip_hitl_correction_leaks
#     for tags, but the surrounding banner lines need stripping too)
_TERMINAL_BANNER_RE = re.compile(
    r"(?m)"
    r"^[ \t]*={10,}[ \t]*\n?"                          # === banner lines ===
    r"|^[ \t]*■{3,}.*\n?"                               # ■■■ block-char lines
    r"|^[ \t]*═{3,}.*\n?"                               # ═══ double-bar lines
    r"|^[ \t]*─{3,}.*\n?"                               # ─── thin-bar lines
    r"|^[ \t]*VISION REVIEW\s*[—\-]?\s*CONFIRM[^\n]*\n?"  # VISION REVIEW header
    r"|^[ \t]*PART\s+\d+:\s+[A-Z ]+\n?"                # PART 1: HOLISTIC OBSERVATION
    r"|^\s*\[OSM AUTHORITATIVE OVERRIDE[^\]]*\][^\n]*\n?"  # [OSM AUTHORITATIVE OVERRIDE...]
    r"|^\s*\[END OSM OVERRIDE[^\]]*\][^\n]*\n?"            # [END OSM OVERRIDE...]
    r"|^\s*⚠\s+OSM AUTHORITATIVE OVERRIDES[^\n]*\n?"      # ⚠ OSM AUTHORITATIVE OVERRIDES
    r"|^\s*\(Anything in the vision text[^\n]*\)\n?"       # trailing OSM note
    r"|^\s*If this is CORRECT[^\n]*\n?"                    # HITL prompt lines
    r"|^\s*To ADD a correction[^\n]*\n?"
    r"|^\s*To REPLACE entirely[^\n]*\n?"
    r"|^\s*Your input \(or Enter[^\n]*\n?"
    r"|^\s*e\.g\.\s+The road is[^\n]*\n?"                 # example correction line
)


def clean_persona_field(text: str) -> str:
    """Strip HITL / review metadata from persona narrative fields before rendering."""
    if not text:
        return text
    text = strip_hitl_correction_leaks(str(text))
    match = _HITL_NOISE_RE.search(text)
    if match:
        text = text[:match.start()].strip().rstrip(",(;")
    return text.strip()


_OSM_OVERRIDE_BLOCK_RE = re.compile(
    r"\n*\[OSM AUTHORITATIVE OVERRIDE.*?\[END OSM OVERRIDE[^\]]*\][^\n]*\n?",
    re.I | re.DOTALL,
)
_CROSS_SECTION_EXTRACTION_BLOCK_RE = re.compile(
    r"\n*\[CROSS-SECTION EXTRACTION.*?(?=\n\n\[OSM AUTHORITATIVE OVERRIDE|\Z)",
    re.I | re.DOTALL,
)


def strip_duplicate_raw_annotation_blocks(text: str) -> str:
    """Remove the raw [CROSS-SECTION EXTRACTION...] and [OSM AUTHORITATIVE
    OVERRIDE...] blocks baked into vision_desc by dual_vision.py:822 and
    dual_pipeline/vision_nodes.py:179. Callers that build their own cleaner
    OSM/cross-section context blocks from osm_context/cross_section (e.g.
    dual_personas/generation.py) must strip these raw duplicates first, or
    the same facts get sent twice per ideation call — this was P0-1's actual
    root cause, distinct from _TERMINAL_BANNER_RE which only strips the
    single-line headers, not the data between them.
    """
    if not text:
        return text
    text = _CROSS_SECTION_EXTRACTION_BLOCK_RE.sub("", text)
    text = _OSM_OVERRIDE_BLOCK_RE.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def strip_hitl_correction_leaks(text: str) -> str:
    """Remove HITL correction metadata and pipeline-internal annotation brackets
    from narrative fields before report rendering."""
    if not text:
        return text
    text = _HITL_AUTHORITATIVE_RE.sub("", text)
    text = _USER_CORRECTION_RE.sub("", text)
    text = _RAW_HITL_LINE_RE.sub("", text)
    # Remove inline lane-count reconciliation brackets produced by vision_nodes.
    # e.g. "[VISION STATED two LANES — OVERRIDDEN BY OSM: 4 lanes]"
    # These are pipeline-internal notes and must never appear in client output.
    text = re.sub(
        r"\[VISION STATED [^\]]+ OVERRIDDEN BY OSM:\s*([^\]]+)\]",
        r"\1",
        text,
        flags=re.I,
    )
    # Remove direction-conflict blocks injected when OSM oneway:yes contradicts
    # two-way markings in the vision description.
    text = re.sub(
        r"\n*\[DIRECTION CONFLICT[^\]]*\].*?\[END DIRECTION CONFLICT\]",
        "",
        text,
        flags=re.DOTALL | re.I,
    )
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _debracket_hedges(text: str) -> str:
    """Unwrap the internal bracketed hedge markers produced by dual_pipeline.hedges
    so they read as plain prose in the final report instead of leaking verbatim.

    Only the hedge phrasings emitted by ``_hedge_vision_absolutes`` are touched —
    evidence/confidence markers such as [PROBABLE], [SPECULATIVE], [UNVERIFIED] and
    pipeline tags are intentionally left intact.
    """
    if not text:
        return text
    # "[no curb ramps visible in the provided imagery]" → drop the square brackets.
    text = re.sub(
        r"\[(no [^\[\]]*?visible in the provided imagery)\]",
        r"\1",
        text,
        flags=re.I,
    )
    # "[estimated — no speed data]" → soften to a parenthetical aside.
    text = re.sub(
        r"\[estimated\s*[—–-]\s*no speed data\]",
        "(estimated, no speed data)",
        text,
        flags=re.I,
    )
    return text


def _scrub_vision_md(text: str) -> str:
    """Strip LaTeX artifacts, terminal UI banners, and Final Answer boilerplate
    from vision model output before it reaches the PDF renderer."""
    if not text:
        return text
    for _ in range(4):
        text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
        text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\{([^{}]{0,300})\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+\b", "", text)
    text = re.sub(r"\n*#{0,4}\s*Final Answer\b.*$", "", text,
                  flags=re.DOTALL | re.IGNORECASE)
    # Strip HITL terminal UI banners (=====, ■■■, VISION REVIEW headers, etc.)
    # that get embedded in vision_desc when the interrupt fires mid-pipeline.
    text = _TERMINAL_BANNER_RE.sub("", text)
    text = _debracket_hedges(text)
    text = strip_hitl_correction_leaks(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _sanitize_for_pdf(text: str) -> str:
    """
    Clean LLM output before it reaches the PDF renderer.
    Removes LaTeX artefacts, normalises markdown heading/bullet syntax,
    and strips constructs that render as raw punctuation in ReportLab.
    """
    if not text:
        return text

    # ── LaTeX artefacts ──────────────────────────────────────────────────────
    # \boxed{...}  →  inner content only
    text = re.sub(r"\\boxed\{([^}]*)\}", r"\1", text)
    # \text{...}  →  inner content
    text = re.sub(r"\\text\{([^}]*)\}", r"\1", text)
    # Any remaining LaTeX-style \word{...} wrapping
    text = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", text)
    # Bare \boxed or \text with no braces
    text = re.sub(r"\\(boxed|text|frac|sqrt|sum|int|left|right)\b", "", text)

    # ── Malformed heading markers ─────────────────────────────────────────────
    # "**#1. Foo**" or "**## Foo**" → "## Foo"
    text = re.sub(r"\*+\s*(#{1,6})\s*", r"\1 ", text)

    # ── Bullet/emphasis collisions ────────────────────────────────────────────
    # "*• Foo" or "* • Foo" → "• Foo"
    text = re.sub(r"\*+\s*•\s*", "• ", text)
    # "•*" or "• *text*:" — strip stray asterisks around bullets
    text = re.sub(r"•\s*\*+\s*", "• ", text)
    # "**• Foo**" → "• Foo"
    text = re.sub(r"\*{1,2}(•[^\*\n]+)\*{0,2}", r"\1", text)

    # ── Inline bold/italic markers left as raw asterisks ─────────────────────
    # "Track:*" or "dimension:*" → "Track:" (stray trailing asterisk)
    text = re.sub(r"(\w):?\s*\*+\s*\n", r"\1:\n", text)
    # "*• compliance" style where * opens but never closes on the same line
    text = re.sub(r"(?m)^\s*\*+\s*•", "•", text)

    # ── Horizontal rules ─────────────────────────────────────────────────────
    # "---#Final Answer" → "\n\n---\n\n# Final Answer"
    text = re.sub(r"---\s*#", "\n\n---\n\n#", text)
    # collapse multiple horizontal rules
    text = re.sub(r"(\n---\n){2,}", "\n\n---\n\n", text)

    # ── "Final Answer" boilerplate the LLM sometimes appends ─────────────────
    text = re.sub(r"\n+#{1,4}\s*Final Answer.*$", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"\n+\*{0,2}Final Answer\*{0,2}.*$", "", text, flags=re.DOTALL | re.IGNORECASE)

    # ── Trailing whitespace / excess blank lines ──────────────────────────────
    text = re.sub(r"[ \t]+$", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n{3,}", "\n\n", text)

    text = strip_hitl_correction_leaks(text)
    # Strip terminal UI banners that may have leaked into any LLM-generated field
    text = _TERMINAL_BANNER_RE.sub("", text)
    return text.strip()


def _normalize_cost_tier(raw: str) -> str:
    """Standardize cost tier labels — fixes 'Mediu m', 'low', 'HIGH', etc."""
    if not raw:
        return "Unknown"
    cleaned = re.sub(r"\s+", "", raw).strip().title()  # remove internal spaces, title-case
    mapping = {
        "Low": "Low", "Lo": "Low",
        "Medium": "Medium", "Med": "Medium", "Mediu": "Medium",
        "High": "High", "Hi": "High",
    }
    return mapping.get(cleaned, cleaned)


_BAD_SECTION_PATTERNS = ["intentionally left blank", "table of contents",
                          "list of figures", "list of tables", "index",
                          "preface", "acknowledg", "copyright", "title page"]
_LOW_SIGNAL_TEXT_PATTERNS = [
    "this page intentionally left blank",
    "table of contents",
    "see chapter",
    "see section",
    "refer to chapter",
    "for more information",
    "continued on",
    "continued from",
]

_LOW_SIGNAL_REGEXES = [
    re.compile(r"^\d{1,3}[-–]\d{1,3}\s", re.MULTILINE),   # "18-8 d.2 ..." page-num prefix
    re.compile(r"\.{4,}"),                                   # dot leaders "........"
    re.compile(r"^[A-Z]\.\d+\s+[A-Z]", re.MULTILINE),      # "C.2 SECTION HEADING" nav entries
    re.compile(r"\brailroad dynamic envelope\b", re.I),      # known irrelevant boilerplate
    # Mid-paragraph TOC / nav fragments (not anchored to line start)
    re.compile(r"\d{1,3}[-–]\d{1,3}\s+[a-zA-Z]"),          # "18-8 d.2" anywhere in text
    re.compile(r"transverse rumble strips", re.I),           # known nav/glossary fragment
    re.compile(r"\b(?:see section|see chapter|see page|continued on page)\b", re.I),
    re.compile(r"(?i)\b\d+\s+[-–]\s+\d+\s+[a-z]"),         # "18 - 8 d." spaced variants
]


def _is_low_signal(chunk):
    md = chunk.metadata or {}
    if md.get("chunk_level") == "L1":
        return True
    section = (md.get("section_title") or "").lower()
    if any(p in section for p in _BAD_SECTION_PATTERNS):
        return True
    text = chunk.page_content
    text_low = text.lower()[:300]
    if any(p in text_low for p in _LOW_SIGNAL_TEXT_PATTERNS):
        return True
    # Catch TOC / nav fragments by regex — search full text (not just first 400 chars)
    # because mid-paragraph fragments may start after an initial legitimate sentence
    if any(rx.search(text) for rx in _LOW_SIGNAL_REGEXES):
        return True
    # Very short chunks are rarely substantive
    return len(text.split()) < 25


def _sentence_specificity(s):
    return (len(re.findall(r"\d+", s)) * 2
            + len(re.findall(r"\b(mm|cm|in|ft|inch|%|mph|kph|psi)\b", s, re.I)) * 3
            + len(re.findall(r"\b(shall|must|require|minimum|maximum|at\s+least)\b",
                              s, re.I)) * 2)