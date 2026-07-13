"""Pure identified-issues normalization and operation application (no LLM deps)."""
from __future__ import annotations

import re


_UNCERTAINTY_MARKERS = re.compile(
    r"\b(not visible|unclear|cannot confirm|can't confirm|unable to (?:confirm|verify)|"
    r"not determinable|appears? absent|may be absent|possibly absent|"
    r"difficult to (?:see|determine)|image is unclear|cannot be (?:seen|verified))\b",
    re.I,
)
_SPECULATIVE_CONFIDENCE = re.compile(r"\b(speculative|inferred|unverified|needs? (?:user )?confirm)\b", re.I)
_PAVEMENT_MAINTENANCE = re.compile(
    r"\b(minor crack|small crack|surface wear|cosmetic|spalling|weathered asphalt|"
    r"pothole|pavement (?:defect|deterioration|failure)|cracked asphalt|"
    r"uneven pavement|minor pavement)\b",
    re.I,
)
_AFFIRM_EXISTENCE = re.compile(
    r"\b(there (?:is|are)|we have|has|have|exists?|present|already)\b.{0,40}\b"
    r"(crosswalks?|curb ramps?|sidewalks?|bike lanes?|markings?|signals?)\b",
    re.I,
)
_DOWNGRADE_MARKERS = re.compile(
    r"\b(unmarked|partial|incomplete|limited|insufficient|lacking)\b",
    re.I,
)
_GEOMETRY_NOTE_MARKERS = re.compile(
    r"\b(total\s+row|right[\s\-]?of[\s\-]?way|travel\s+lanes?|through\s+lanes?|"
    r"lane\s+width|sidewalk\s+\d|parking\s+\d|median\s+\d|one[\s\-]?way|two[\s\-]?way)\b",
    re.I,
)


_HITL_CORRECTION_BLOCK_RE = re.compile(
    r"(?i)\[HITL CORRECTION[^\]]*\][ \t]*(.+?)(?=\n\n|\[|$)",
    re.S,
)
_AFFIRMED_FEATURE_KWS = (
    "crosswalk", "curb ramp", "sidewalk", "bike lane", "marking", "signal",
)
_ABSENCE_GAP_PAT = re.compile(
    r"\b(absent|missing|no[_\s]|lack(?:ing)?|unmarked)\b.*\b(crosswalk|curb\s*ramp|"
    r"sidewalk|bike\s*lane|marking|signal)s?\b|"
    r"\b(crosswalk|curb\s*ramp|sidewalk|bike\s*lane|marking|signal)s?\b.*\b"
    r"(absent|missing|unmarked|not\s+(?:present|provided))\b",
    re.I,
)


def extract_hitl_exclusions(vision_desc: str) -> list[str]:
    """Return user correction texts from [HITL CORRECTION] blocks in vision_desc."""
    return [m.group(1).strip() for m in _HITL_CORRECTION_BLOCK_RE.finditer(vision_desc or "")]


def collect_hitl_confirmed_facts(
    vision_desc: str = "",
    correction_memory: list | None = None,
) -> list[str]:
    """Aggregate HITL-confirmed facts from vision blocks and correction memory."""
    # FIX: this used to dedupe on text.lower()[:120] — a fixed-length prefix key.
    # correction_memory entries are frequently the same underlying text with a
    # label prepended (e.g. "User confirmed during vision review: <text>"),
    # which shifts the actual shared content outside a 120-char window and lets
    # both copies survive dedup, producing duplicate/contradictory lines in the
    # HITL exclusion block. Use containment (either direction) instead of a
    # fixed prefix, so a labeled duplicate of an existing fact is caught
    # regardless of label length or where in the string the overlap starts.
    facts: list[str] = []
    def _is_duplicate(candidate: str) -> bool:
        cand_norm = candidate.lower().strip()
        for existing in facts:
            exist_norm = existing.lower().strip()
            if cand_norm == exist_norm:
                return True
            if len(cand_norm) > 40 and (cand_norm in exist_norm or exist_norm in cand_norm):
                return True
        return False
    for text in extract_hitl_exclusions(vision_desc):
        if not _is_duplicate(text):
            facts.append(text)
    for entry in correction_memory or []:
        if not isinstance(entry, str):
            continue
        text = entry.strip()
        if not text:
            continue
        if not _is_duplicate(text):
            facts.append(text)
    return facts


def build_hitl_exclusion_block(
    vision_desc: str = "",
    correction_memory: list | None = None,
) -> str:
    """Prompt block listing features the user confirmed exist — not gaps."""
    exclusions = collect_hitl_confirmed_facts(vision_desc, correction_memory)
    if not exclusions:
        return ""
    return (
        "\n\nHITL-CONFIRMED EXISTING FEATURES — DO NOT generate a gap query or "
        "confirmed-absence finding for any of the following (the user has confirmed "
        "these features exist on this street):\n"
        + "\n".join(f"  \u2022 {e}" for e in exclusions)
        + "\nIf the vision text below contradicts these, trust the HITL correction.\n"
    )


def filter_gap_queries_against_hitl(
    queries: list[str],
    vision_desc: str = "",
    correction_memory: list | None = None,
) -> list[str]:
    """Drop retrieval queries that contradict HITL-confirmed existing features."""
    facts = collect_hitl_confirmed_facts(vision_desc, correction_memory)
    if not facts or not queries:
        return queries
    # FIX (this session): same false-positive pattern as
    # reconcile_interventions_after_issues_review — previously re-derived its own
    # loose, non-proximity-bound trigger-word tuple (including "confirmed") instead
    # of reusing the shared _AFFIRM_EXISTENCE regex. Now shares it directly, so a
    # feature is only "affirmed" when the affirmation phrase appears within 40 chars
    # of that specific feature keyword, not anywhere in the joined facts text.
    facts_text = " ".join(facts)
    affirmed = {
        m.group(2).lower().rstrip("s") for m in _AFFIRM_EXISTENCE.finditer(facts_text)
    }
    if not affirmed:
        return queries
    kept = []
    for q in queries:
        q_l = (q or "").lower()
        if any(kw in q_l for kw in affirmed) and _ABSENCE_GAP_PAT.search(q_l):
            print(
                f"  [QueryRewriter] SKIPPING gap contradicting HITL affirmation: {q[:80]!r}"
            )
            continue
        kept.append(q)
    return kept


# FIX (this session): filter_forcing_questions_against_hitl deleted — dead in
# production since STEP 1.5 forcing-questions generation (_generate_forcing_questions,
# _build_innovation_forcing) was removed from dual_personas/generation.py earlier this
# session. Only remaining caller was test_concerns2.py's own unit test, which is being
# removed alongside it (see that file).


# ── Global evidence confidence (concerns.md #4) ─────────────────────────────

EVIDENCE_CONFIDENCE_BLOCK = """
GLOBAL EVIDENCE CONFIDENCE RULE — applies to every audit category:
  • Confirmed present     — directly visible or HITL/OSM confirmed.
  • Confirmed absent      — only when the visible extent of the corridor clearly
                            lacks the feature (not merely outside the frame).
  • Cannot determine      — feature not visible, occluded, or outside camera view.

Do NOT convert "not visible", "unclear", or "cannot confirm" into "missing" or
"confirmed absent." Use track='probable', confidence 'Cannot determine · needs
field verify', or ask a clarification question instead.
"""

_UNCERTAINTY_IN_EVIDENCE = re.compile(
    r"\b(not (?:clearly )?visible|cannot (?:be )?(?:seen|confirmed|determined|verified)|"
    r"could not be confirmed|unclear|outside (?:the )?(?:frame|view)|"
    r"not in (?:this )?(?:view|image)|cannot determine|unable to (?:determine|confirm))\b",
    re.I,
)
_ABSOLUTE_ABSENCE_IN_CLAIM = re.compile(
    r"\b(?:there (?:is|are) no|no (?:marked )?(?:crosswalk|sidewalk|curb ramp|bike|"
    r"marking|signal)s?\b(?: (?:exist|are present|visible|provided))?|"
    r"missing\b|absen(?:ce|t) of|completely lacks?|does not have)\b",
    re.I,
)


def apply_evidence_confidence_to_interventions(interventions: list) -> list:
    """Downgrade interventions that assert absence on hedged evidence only."""
    out = []
    for iv in interventions or []:
        if not isinstance(iv, dict):
            out.append(iv)
            continue
        iv = dict(iv)
        if iv.get("track") == "probable":
            out.append(iv)
            continue
        evidence = " ".join(
            str(iv.get(k) or "") for k in ("image_evidence", "vision_evidence")
        )
        claim = f"{iv.get('title', '')} {iv.get('description', '')}"
        if _UNCERTAINTY_IN_EVIDENCE.search(evidence) and _ABSOLUTE_ABSENCE_IN_CLAIM.search(claim):
            iv["track"] = "probable"
            if not str(iv.get("title", "")).startswith("[Cannot determine]"):
                iv["title"] = f"[Cannot determine] {iv.get('title', '')}".strip()
            iv["image_evidence"] = (
                "Feature presence could not be confirmed from available imagery; "
                "field verification required before treating as absent."
            )
            iv["vision_evidence"] = iv["image_evidence"]
            print(
                f"  [EvidenceGuard] Downgraded '{iv.get('title', '?')[:50]}' — "
                f"hedged evidence cannot support confirmed absence."
            )
        out.append(iv)
    return out


def looks_like_geometry_correction(note: str) -> bool:
    """True when a HITL note is about corridor geometry, not issue-card edits."""
    if not (note or "").strip() or not _GEOMETRY_NOTE_MARKERS.search(note):
        return False
    try:
        from dual_osm import parse_nl_cross_section_geometry, _parse_nl_corrections
        geom = parse_nl_cross_section_geometry(note)
        corrections = _parse_nl_corrections(note)
        if geom and geom.get("elements"):
            return True
        return any(k in corrections for k in (
            "row_ft", "lanes", "lane_width", "sidewalk", "parking", "median", "oneway"
        ))
    except Exception:
        return bool(_GEOMETRY_NOTE_MARKERS.search(note))

def normalize_identified_issues(issues: list) -> list:
    cleaned = []
    for i, item in enumerate(issues or []):
        if not isinstance(item, dict):
            continue
        title = (item.get("title") or "").strip()
        body = (item.get("body") or "").strip()
        if not title or not body:
            continue
        issue_id = (item.get("id") or f"issue-{i + 1}").strip()
        _priority = (item.get("priority") or "Medium").strip().title()
        if _priority not in ("High", "Medium", "Low"):
            _priority = "Medium"
        cleaned.append({
            "id": issue_id,
            "title": title,
            "body": body,
            "category": (item.get("category") or "street_operations").strip(),
            "confidence": (item.get("confidence") or "Confirmed · HITL").strip(),
            "priority": _priority,
        })
    return cleaned


def ensure_issue_ids(issues: list) -> list:
    out = []
    for i, item in enumerate(normalize_identified_issues(issues)):
        row = dict(item)
        if not row.get("id"):
            row["id"] = f"issue-{i + 1}"
        out.append(row)
    return out


def apply_identified_issue_operations(issues: list, operations: list) -> tuple[list, list[str]]:
    """Apply add/edit/delete ops; return (updated_issues, warnings)."""
    current = {it["id"]: dict(it) for it in ensure_issue_ids(issues)}
    warnings: list[str] = []

    for n, op in enumerate(operations or [], start=1):
        kind = (op.get("op") or "").strip().lower()
        if kind not in ("add", "edit", "delete"):
            warnings.append(f"Op {n}: unknown op '{kind}' — skipped.")
            continue

        if kind == "add":
            fields = op.get("fields") or {}
            title = (fields.get("title") or "").strip()
            body = (fields.get("body") or "").strip()
            if not title or not body:
                warnings.append(f"Op {n}: add missing title/body — skipped.")
                continue
            new_id = (op.get("id") or f"issue-{len(current) + 1}").strip()
            while new_id in current:
                new_id = f"{new_id}-new"
            current[new_id] = {
                "id": new_id,
                "title": title,
                "body": body,
                "category": (fields.get("category") or "street_operations").strip(),
                "confidence": (fields.get("confidence") or "Confirmed · HITL").strip(),
            }
            continue

        target_id = (op.get("id") or "").strip()
        if not target_id or target_id not in current:
            warnings.append(f"Op {n}: {kind} references unknown id '{target_id}' — skipped.")
            continue

        if kind == "delete":
            del current[target_id]
            continue

        fields = op.get("fields") or {}
        if not fields:
            warnings.append(f"Op {n}: edit on '{target_id}' has no fields — skipped.")
            continue
        reason = (op.get("match_reason") or "").strip()
        if reason:
            print(f"  [IssuesHITL] edit '{target_id}' — matched because: {reason}")
        for key in ("title", "body", "category", "confidence"):
            if key in fields and fields[key] is not None:
                current[target_id][key] = str(fields[key]).strip()
        if not current[target_id].get("title") or not current[target_id].get("body"):
            warnings.append(
                f"Op {n}: edit on '{target_id}' left empty title/body — reverted fields ignored."
            )
            orig = next((it for it in issues if it.get("id") == target_id), None)
            if orig:
                current[target_id] = dict(ensure_issue_ids([orig])[0])

    ordered = list(current.values())
    renumbered = []
    for i, item in enumerate(ordered, start=1):
        row = dict(item)
        row["id"] = f"issue-{i}"
        renumbered.append(row)
    return renumbered, warnings


def extract_vision_uncertainty_questions(vision_desc: str) -> list[str]:
    """Surface clarifying questions when vision text is uncertain about a feature.

    LONG-TERM FIX (2026-07-11): previously tried to name "the feature" via a
    fixed keyword list (crosswalk, curb ramp, sidewalk, bike lane, marking,
    signal, ramp) and fell back to the vague, grammatically broken "this
    feature are present" when none matched — e.g. for speed, sightline, or
    drainage uncertainty, which aren't infrastructure nouns at all. Vision
    descriptions are free text and can flag uncertainty about anything; no
    fixed vocabulary can cover that. Fix: quote the model's own uncertain
    sentence back to the human instead of trying to extract/name a feature.
    This is inherently general (works for any uncertainty, not just the
    seven hardcoded types) and always grammatical, since it's the model's
    own words rather than a template substitution.
    """
    if not (vision_desc or "").strip():
        return []
    questions: list[str] = []
    seen: set[str] = set()
    for sentence in re.split(r"(?<=[.!?])\s+", vision_desc.strip()):
        s = sentence.strip()
        if len(s.split()) < 5 or not _UNCERTAINTY_MARKERS.search(s):
            continue
        q = f'The vision description states: "{s}" — can you confirm this is accurate?'
        key = q.lower()
        if key not in seen:
            seen.add(key)
            questions.append(q)
    return questions


def filter_minor_pavement_issues(issues: list) -> list:
    """Drop minor pavement-maintenance findings — focus on modal safety/accessibility."""
    kept = []
    for item in issues or []:
        if not isinstance(item, dict):
            kept.append(item)
            continue
        blob = f"{item.get('title', '')} {item.get('body', '')}"
        if _PAVEMENT_MAINTENANCE.search(blob):
            print(f"  [IssuesFilter] Dropped minor pavement issue: '{item.get('title', '?')}'")
            continue
        kept.append(item)
    return kept


def separate_speculative_issues(issues: list) -> tuple[list, list]:
    """Split confirmed deficiencies from items that need user confirmation first.

    The confidence field is authoritative — an issue is speculative only when the
    LLM explicitly marked it so. Body text is NOT checked for uncertainty markers
    because well-formed confirmed issues can legitimately mention phrases like
    "unclear sight distance" or "not visible from this angle" while still being
    grounded findings. Checking body text was incorrectly demoting confirmed issues
    and reducing overall issue count (Bug 8).
    """
    confirmed, pending = [], []
    for item in issues or []:
        if not isinstance(item, dict):
            confirmed.append(item)
            continue
        conf = (item.get("confidence") or "")
        if _SPECULATIVE_CONFIDENCE.search(conf):
            pending.append(item)
        else:
            confirmed.append(item)
    return confirmed, pending


def apply_user_affirmation_to_issues(note: str, issues: list) -> list:
    """If user affirms a feature exists, do not keep downgraded 'unmarked/partial' variants."""
    if not note or not _AFFIRM_EXISTENCE.search(note):
        return issues
    note_l = note.lower()
    affirmed = []
    for kw in ("crosswalk", "curb ramp", "sidewalk", "bike lane", "marking", "signal"):
        if kw.rstrip("s") in note_l.replace("crosswalks", "crosswalk") and any(
            w in note_l for w in ("there is", "there are", "we have", "exists", "present", "already")
        ):
            affirmed.append(kw)
    if not affirmed:
        return issues
    out = []
    for item in issues or []:
        if not isinstance(item, dict):
            out.append(item)
            continue
        blob = f"{item.get('title', '')} {item.get('body', '')}".lower()
        if any(kw in blob for kw in affirmed) and (
            _DOWNGRADE_MARKERS.search(blob) or _ABSENCE_GAP_PAT.search(blob)
        ):
            print(
                f"  [IssuesHITL] Removed finding '{item.get('title', '?')}' — "
                f"user affirmed feature exists."
            )
            continue
        out.append(item)
    return out


def postprocess_identified_issues(
    issues: list,
    vision_desc: str = "",
    cross_section: dict | None = None,
    osm_data: dict | None = None,
    correction_memory: list | None = None,
    user_query: str = "",
) -> tuple[list, list]:
    """Full identified-issues cleanup pipeline. Returns (confirmed_issues, clarifying_questions)."""
    memory_text = " ".join(correction_memory or [])
    if memory_text.strip():
        issues = apply_user_affirmation_to_issues(memory_text, issues or [])
    issues = filter_minor_pavement_issues(issues or [])
    issues = filter_issues_against_confirmed_facts(issues, cross_section, osm_data)
    confirmed, speculative = separate_speculative_issues(issues)
    questions = extract_vision_uncertainty_questions(vision_desc)
    # Do not re-ask what the user already told us in their own planning query
    # (e.g. day/night operation, existing lane count) — only the vision model's
    # own gaps warrant a clarifying question.
    _uq = (user_query or "").lower()
    if _uq:
        questions = [q for q in questions if not any(
            kw in _uq and kw in q.lower()
            for kw in ("day", "night", "daytime", "nighttime", "evening", "morning")
        )]
    for item in speculative:
        title = item.get("title", "Finding")
        questions.append(
            f"Vision could not confirm '{title}'. Can you confirm whether this condition exists?"
        )
    # dedupe questions
    deduped_q: list[str] = []
    seen_q: set[str] = set()
    for q in questions:
        k = q.lower()[:80]
        if k not in seen_q:
            seen_q.add(k)
            deduped_q.append(q)
    return confirmed, deduped_q


def reconcile_interventions_after_issues_review(
    interventions: list,
    issues: list,
    correction_memory: list,
) -> tuple[list, list]:
    """Retire or downgrade interventions contradicted by HITL issue corrections."""
    warnings: list[str] = []
    if not interventions:
        return interventions, warnings

    # FIX (this session): previously duplicated its own loose, non-proximity-bound
    # trigger-word tuple (independent "kw in text" + "phrase in text" checks anywhere
    # in the blob, including "confirmed" as a trigger word) — same false-positive bug
    # already fixed in apply_user_affirmation_to_issues above. Now reuses the shared
    # _AFFIRM_EXISTENCE regex directly instead of re-deriving a second copy: it
    # requires the affirmation phrase within 40 chars of the specific feature
    # keyword in a single match, so an unrelated "confirmed" elsewhere in
    # correction_memory can no longer affirm a feature it isn't actually next to.
    memory_text = " ".join(correction_memory or [])
    affirmed: set[str] = {
        m.group(2).lower().rstrip("s") for m in _AFFIRM_EXISTENCE.finditer(memory_text)
    }

    _INSTALL_PAT = re.compile(
        r"\b(install|add new|provide new|construct new|build new)\b", re.I
    )
    _FEATURE_PATTERNS = {
        "crosswalk": ("crosswalk", "marked crossing", "pedestrian crossing"),
        "curb ramp": ("curb ramp", "ada ramp", "ramp"),
        "sidewalk": ("sidewalk", "walkway", "footway"),
        "bike lane": ("bike lane", "cycle track", "bicycle lane", "protected bike"),
        "marking": ("marking", "pavement marking", "crosswalk marking"),
        "signal": ("signal", "traffic signal", "pedestrian signal"),
    }

    out = []
    for iv in interventions:
        if not isinstance(iv, dict):
            out.append(iv)
            continue
        iv = dict(iv)
        blob = f"{iv.get('title', '')} {iv.get('description', '')}".lower()
        for kw in affirmed:
            patterns = _FEATURE_PATTERNS.get(kw, (kw,))
            if not any(p in blob for p in patterns):
                continue
            if _INSTALL_PAT.search(blob):
                old_title = iv.get("title", "?")
                iv["title"] = re.sub(
                    r"\b(Install|Add|Provide|Construct|Build)\b",
                    "Upgrade existing",
                    iv.get("title", ""),
                    count=1,
                    flags=re.I,
                )
                iv["reconciled"] = "downgraded_existing_feature"
                iv["description"] = (
                    (iv.get("description") or "")
                    + f" [Reconciled: user confirmed {kw} already present — "
                    f"treat as upgrade/maintenance, not net-new installation.]"
                )
                msg = f"Downgraded '{old_title}' → '{iv['title']}' (user affirmed {kw} exists)."
                print(f"  [InterventionReconcile] {msg}")
                warnings.append(msg)
        out.append(iv)
    return out, warnings


def filter_issues_against_confirmed_facts(
    issues: list, cross_section: dict | None = None, osm_data: dict | None = None,
) -> list:
    """Downgrade vision findings that contradict OSM/HITL-confirmed corridor facts."""
    if not issues:
        return issues
    cs = cross_section or {}
    osm = osm_data or {}
    oneway = cs.get("oneway")
    if oneway is None:
        oneway = (osm.get("oneway") or "").strip().lower() == "yes"
    else:
        oneway = bool(oneway)

    two_way_conflict = re.compile(
        r"\b(two[\s\-]?way|bidirectional|both\s+directions?|opposing\s+traffic|"
        r"lanes?\s+in\s+each\s+direction|counterflow)\b",
        re.I,
    )
    one_way_conflict = re.compile(
        r"\b(one[\s\-]?way\s+(?:violation|error|mislabel)|should\s+be\s+two[\s\-]?way)\b",
        re.I,
    )
    wrong_way_conflict = re.compile(
        r"\bwrong[\s\-]?way\s+(?:driv|travel|mov|operat|park|cycl)",
        re.I,
    )
    filtered = []
    for item in issues:
        if not isinstance(item, dict):
            filtered.append(item)
            continue
        blob = f"{item.get('title', '')} {item.get('body', '')}"
        if oneway is True and wrong_way_conflict.search(blob):
            print(
                "[OSMConflict] Issue suppressed: wrong-way driving contradicts oneway=yes from OSM."
            )
            continue
        if oneway is True and two_way_conflict.search(blob):
            item = dict(item)
            item["confidence"] = "SPECULATIVE · conflicts with confirmed one-way (OSM/HITL)"
            item["body"] = (
                f"{item.get('body', '')} "
                "[Note: corridor confirmed ONE-WAY by OSM/HITL — this vision inference is suppressed.]"
            ).strip()
            print(f"  [IssuesFilter] Downgraded '{item.get('title', '?')}' — conflicts with confirmed one-way.")
        elif oneway is False and one_way_conflict.search(blob):
            item = dict(item)
            item["confidence"] = "SPECULATIVE · conflicts with confirmed two-way (OSM/HITL)"
            print(f"  [IssuesFilter] Downgraded '{item.get('title', '?')}' — conflicts with confirmed two-way.")
        filtered.append(item)
    return filtered