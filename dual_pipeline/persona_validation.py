import re
from persona_relevance import is_persona_relevant


_FRAGMENT_STARTERS = re.compile(
    r"^(however|but|although|though|yet|nevertheless|moreover|furthermore|"
    r"additionally|also|and|or|so|because|since|which|that|this|these|those|"
    r"despite|in addition|as a result)[,\s]",
    re.I,
)

_SUBJECT_TOKENS = frozenset((
    "i", "we", "my", "the", "this", "it", "they", "there",
    "pedestrians", "cyclists", "drivers", "users", "children",
    "residents", "commuters",
))


def _is_fragment(text: str) -> bool:
    """Return True if text is a conjunctive/dangling fragment with no antecedent."""
    text = (text or "").strip()
    if not text:
        return False
    if _FRAGMENT_STARTERS.match(text):
        return True
    words = text.split()
    if len(words) < 15:
        first_chunk = words[:8]
        has_subject = any(
            w.lower() in _SUBJECT_TOKENS
            or (w[0].isupper() and w.lower() not in ("however", "but", "although"))
            for w in first_chunk
        )
        if not has_subject:
            return True
    return False


# ── Persona role / column integrity validation ────────────────────────────────
# Four audit-documented failure modes, applied generically to any persona dict
# that comes from any upstream source (specialist agents, loop evaluations, or
# parallel evaluation).  No persona names or image content are hardcoded.

# Phrases whose presence in a "current design" field signals that the column
# was reversed — these are intervention/proposed actions, not existing conditions.
_PROPOSED_SIGNAL_PATTERNS = re.compile(
    r"\b(installation of|install|proposed|will be installed|to be installed|"
    r"high.visibility crosswalk|protected bike lane|raised median|chicane|"
    r"new signal|new crossing|add (?:a |an |the )?(?:lane|signal|crosswalk|median|buffer|bike|cycle|protected)|"
    r"implement|introduce)\b",
    re.I,
)

# Geometric / technical object names that are not valid persona names.
_NON_PERSONA_TERMS = re.compile(
    r"\b(intersection geometry|cross.?section|lane configuration|"
    r"right.?of.?way|signal timing|pavement|drainage|utility|"
    r"striping|signage|channelization|"
    r"road diet|alternative \d|design option|geometric constraint|"
    r"feasibility|corridor geometry|spatial analysis)\b",
    re.I,
)

# Economic/stakeholder language that should not appear in a user-experience persona.
_STAKEHOLDER_LEAKAGE_PATTERNS = re.compile(
    r"\b(parking revenue|business concern|loss of parking|property value|"
    r"local business(?:es)?|economic impact|tax base|retail viability|"
    r"commute time concern for drivers|congestion.*cost|"
    r"parking (loss|demand|supply|turnover)|on.street parking (removal|elimination)|"
    r"business (owner|district) (concern|impact|loss|opposition)|"
    r"loading zone (revenue|concern|loss)|freight (revenue|stakeholder)|"
    r"curb (revenue|management) (concern|issue)|mobility.as.a.service|ride.?hail|"
    r"commercial vehicle (revenue|stakeholder|concern))\b",
    re.I,
)


# Pipeline/HITL metadata that must never be quoted into persona-facing prose.
# Matches bracketed or parenthetical annotations like "[HITL correction: ...]",
# "(hitl correction ...)", "[pipeline note: ...]", etc., case-insensitively,
# including the case where the annotation is left unterminated (no closing
# bracket before the field ends).
_PIPELINE_ANNOTATION_PATTERN = re.compile(
    r"[\[(]\s*(hitl|pipeline|system|debug|internal)[\s_-]*"
    r"(correction|note|flag|override|comment)?[^\])]*[\])]?",
    re.I,
)


def _strip_pipeline_annotations(text: str) -> str:
    """Remove HITL/pipeline metadata annotations from text before it is ever
    quoted into a persona narrative field. Must be applied to any raw
    upstream string (vision_desc, persona field values) before splicing
    fragments of it into report-facing prose."""
    if not text:
        return text
    cleaned = _PIPELINE_ANNOTATION_PATTERN.sub("", text)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _looks_like_raw_correction(text: str) -> bool:
    text_l = (text or "").lower()
    return bool(
        "===" in text_l
        or re.search(r"\b\d+\s+lanes?\s+not\s+\d+\b", text_l)
        or re.search(r"\b(hitl|pipeline|system)\s*(correction|override|note)\b", text_l)
    )


def _clean_persona_candidate(text: str) -> str:
    """Return report-safe persona text, or blank if it is pipeline metadata."""
    clean = _strip_pipeline_annotations(re.sub(r"\s+", " ", (text or "").strip()))
    if not clean or _looks_like_raw_correction(clean):
        return ""
    if clean in {"Not assessed.", "Not assessed"}:
        return ""
    return clean


def _human_review_required(pname: str, field: str, reason: str) -> str:
    display = pname.replace("_", " ")
    return (
        f"Human review required for {display}: the upstream persona field "
        f"'{field}' was removed because it contained {reason}. Re-run persona "
        f"evaluation after confirming the corrected vision/cross-section inputs."
    )


def _fallback_persona_key_concern(pname: str, pdata: dict, vision_desc: str = "") -> str:
    """Create a non-empty key concern from available persona fields."""
    display = pname.replace("_", " ")
    candidates = [
        pdata.get("current_safety"), pdata.get("current_comfort"),
        pdata.get("current_willingness"), pdata.get("proposed_safety"),
        pdata.get("proposed_comfort"), pdata.get("proposed_willingness"),
    ]
    for val in candidates:
        clean = _strip_pipeline_annotations(re.sub(r"\s+", " ", (val or "").strip()))
        if clean and clean not in {"Not assessed.", "Not assessed"}:
            if len(clean) <= 180:
                return f"Key concern to verify for {display}: {clean}"
            return f"Key concern to verify for {display}: {clean[:177].rstrip()}…"
    return (
        f"Key concern to verify for {display}: confirm whether the proposed "
        "design resolves visible safety and comfort gaps for this user group."
    )


def _fallback_persona_recommendation(pname: str, pdata: dict, vision_desc: str = "") -> str:
    """Create a non-empty recommendation from available persona fields."""
    display = pname.replace("_", " ")
    candidates = [
        pdata.get("key_concern"), pdata.get("proposed_safety"),
        pdata.get("proposed_comfort"), pdata.get("current_safety"),
        pdata.get("current_comfort"), pdata.get("current_willingness"),
    ]
    for val in candidates:
        clean = _strip_pipeline_annotations(re.sub(r"\s+", " ", (val or "").strip()))
        if clean and clean not in {"Not assessed.", "Not assessed"}:
            if len(clean) <= 160:
                return f"Recommendation for {display}: review this concern with the design team and adjust the proposal before finalizing: {clean}"
            return f"Recommendation for {display}: review this concern with the design team and adjust the proposal before finalizing: {clean[:157].rstrip()}…"
    return (
        f"Recommendation for {display}: validate the corridor from this user's "
        "perspective and retain design changes that improve safety, comfort, "
        "and willingness to use."
    )


def _validate_persona_evals(persona_evals: dict, vision_desc: str = "") -> dict:
    """
    Sanitise persona evaluation dicts produced by any upstream generator.

    Catches and fixes (without LLM calls):
      (a) Non-persona keys — geometric/technical objects that slipped in as personas.
      (b) Current/proposed column reversal — proposed-action language in current fields.
      (c) Stakeholder-economics leakage into user-experience fields.
      (d) Cyclist/pedestrian personas voicing motorist operations concerns.

    Returns a cleaned dict.  Issues are logged; no exception is raised so the
    pipeline always continues.
    """
    if not persona_evals:
        return persona_evals

    # Defense-in-depth: strip pipeline/HITL annotations from vision_desc once,
    # up front, so nothing downstream can splice raw metadata into narrative
    # text even if a new fallback path is added later.
    vision_desc = _strip_pipeline_annotations(vision_desc or "")

    cleaned = {}
    for pname, pdata in persona_evals.items():
        if not is_persona_relevant(pname, vision_desc=vision_desc):
            print(f"  [PersonaValidation] ⚠ Dropping not-applicable persona for this facility: '{pname}'")
            continue

        # (a) Drop non-persona keys
        if _NON_PERSONA_TERMS.search(pname):
            print(f"  [PersonaValidation] ⚠ Dropping non-persona key: '{pname}'")
            continue

        if not isinstance(pdata, dict):
            cleaned[pname] = pdata
            continue

        pdata = dict(pdata)

        validation_warnings = list(pdata.get("validation_warnings") or [])

        # (a.1) Strip any pipeline/HITL annotations baked into the persona's
        # own fields *before* any other rule runs, so they never reach the
        # final report regardless of which downstream branch handles the field.
        for _field in ("current_safety", "current_comfort", "current_willingness",
                       "proposed_safety", "proposed_comfort", "proposed_willingness",
                       "key_concern", "recommendation"):
            if pdata.get(_field):
                _orig = pdata[_field]
                _sanitized = _strip_pipeline_annotations(_orig)
                if _sanitized != _orig:
                    pdata[_field] = _sanitized
                    print(f"  [PersonaValidation] ⚠ '{pname}.{_field}': pipeline annotation stripped.")
                if _looks_like_raw_correction(pdata.get(_field, "")):
                    pdata[_field] = ""
                    validation_warnings.append(
                        f"{_field}: raw HITL/pipeline correction text removed"
                    )
                    print(f"  [PersonaValidation] ⚠ '{pname}.{_field}': raw correction text removed.")

        # (a.2) Replace grammatically broken fragments with empty string so
        # downstream fallbacks fire rather than surfacing "However, ..." prose.
        # Applies to all six UX narrative fields plus key_concern/recommendation.
        for _field in ("current_safety", "current_comfort", "current_willingness",
                       "proposed_safety", "proposed_comfort", "proposed_willingness",
                       "key_concern", "recommendation"):
            _val = pdata.get(_field) or ""
            if _val and _is_fragment(_val):
                _new_val = ""
                # Only update and warn when the value actually changed — mirrors
                # the "only if changed" guard used in the stakeholder-leakage
                # branch below, so a field that's already been cleared on a
                # prior pass (or resume) doesn't re-print the same warning.
                if _new_val != _val:
                    pdata[_field] = _new_val
                    validation_warnings.append(f"{_field}: grammatical fragment replaced")
                    print(f"  [PersonaValidation] ⚠ '{pname}.{_field}': fragment removed ({_val[:60]!r}).")

        # (b) Detect current/proposed column reversal
        current_safety = pdata.get("current_safety", "") or ""
        current_comfort = pdata.get("current_comfort", "") or ""
        proposed_safety = pdata.get("proposed_safety", "") or ""
        proposed_comfort = pdata.get("proposed_comfort", "") or ""

        current_has_proposed_language = bool(
            _PROPOSED_SIGNAL_PATTERNS.search(current_safety)
            or _PROPOSED_SIGNAL_PATTERNS.search(current_comfort)
        )
        proposed_has_current_language = (
            not _PROPOSED_SIGNAL_PATTERNS.search(proposed_safety)
            and not _PROPOSED_SIGNAL_PATTERNS.search(proposed_comfort)
            and (proposed_safety or proposed_comfort)
        )

        if current_has_proposed_language and proposed_has_current_language:
            print(f"  [PersonaValidation] ⚠ '{pname}': current/proposed columns appear reversed — swapping.")
            pdata["current_safety"], pdata["proposed_safety"] = proposed_safety, current_safety
            pdata["current_comfort"], pdata["proposed_comfort"] = proposed_comfort, current_comfort

        # (c) Remove stakeholder-economics language from user-experience fields
        _UX_FIELDS = ("current_safety", "current_comfort", "current_willingness",
                      "proposed_safety", "proposed_comfort", "proposed_willingness",
                      "key_concern")
        _CRITERION_STUBS = {
            "safety": "feel safe navigating this street",
            "comfort": "be comfortable using this street",
            "willingness": "choose to use this street",
        }
        # Freight and driver personas are allowed to discuss loading, delivery,
        # curb access, and driver delay as lived operational concerns. Strip
        # economic/stakeholder language only from vulnerable-user personas where
        # it would be a role leak.
        _STAKEHOLDER_SCRUB_PERSONAS = re.compile(
            r"\b(cyclist|pedestrian|child|wheelchair|blind|senior|older|"
            r"transit.rider|bus.rider|vulnerable.road.user)\b",
            re.I,
        )
        if _STAKEHOLDER_SCRUB_PERSONAS.search(pname):
            for field in _UX_FIELDS:
                val = pdata.get(field, "") or ""
                if not _STAKEHOLDER_LEAKAGE_PATTERNS.search(val):
                    continue
                sentences = re.split(r"(?<=[.!?])\s+", val)
                kept = [s for s in sentences if not _STAKEHOLDER_LEAKAGE_PATTERNS.search(s)]
                remainder = " ".join(kept).strip()
                if not remainder and vision_desc and vision_desc.strip():
                    if field.startswith("current_"):
                        _criterion = field.replace("current_", "")
                        _criterion_stub = _CRITERION_STUBS.get(
                            _criterion, f"experience this street's {_criterion}"
                        )
                        remainder = (
                            f"Right now, I don't {_criterion_stub} on this street — "
                            f"the existing conditions present real concerns for someone in my situation."
                        )
                    elif field.startswith("proposed_"):
                        _criterion = field.replace("proposed_", "")
                        _criterion_stub = _CRITERION_STUBS.get(
                            _criterion, f"experience this street's {_criterion}"
                        )
                        remainder = (
                            f"The proposed changes are a step in the right direction, but I'd "
                            f"need to see the design implemented before I can fully confirm "
                            f"whether I'll {_criterion_stub}."
                        )
                    elif field == "key_concern":
                        remainder = (
                            f"My primary concern is whether the proposed design will genuinely "
                            f"address the safety and comfort gaps that affect users like me on this corridor."
                        )
                # Only update and warn when the value actually changed — suppresses
                # spurious repeated warnings on fields that were already clean or
                # were fixed in a prior iteration but the upstream generator keeps
                # being called with the same leaky template.
                if remainder != val:
                    pdata[field] = remainder
                    print(f"  [PersonaValidation] ⚠ '{pname}.{field}': stakeholder leakage removed.")

        # (d) Motorist-operations language in non-motorist personas
        _MOTORIST_OPS_PATTERN = re.compile(
            r"\b(traffic calming.*congestion|congestion.*traffic calming|"
            r"traffic flow.*concern|delay.*drivers|driver.*delay)\b",
            re.I,
        )
        _NON_MOTORIST_PERSONAS = re.compile(
            r"\b(cyclist|pedestrian|child|wheelchair|blind|senior|transit.rider|"
            r"bus.rider|vulnerable.road.user)\b",
            re.I,
        )
        if _NON_MOTORIST_PERSONAS.search(pname):
            for field in _UX_FIELDS:
                val = pdata.get(field, "") or ""
                if _MOTORIST_OPS_PATTERN.search(val):
                    sentences = re.split(r"(?<=[.!?])\s+", val)
                    kept = [s for s in sentences if not _MOTORIST_OPS_PATTERN.search(s)]
                    pdata[field] = " ".join(kept).strip() or ""
                    print(f"  [PersonaValidation] ⚠ '{pname}.{field}': motorist-ops language removed.")

        # (e) Empty key_concern / recommendation after scrubbing. Do not invent
        # a persona opinion, but also do not kill the whole report. Surface a
        # clear human-review message and retain the validation warning so the
        # issue is visible downstream.
        if not (pdata.get("key_concern") or "").strip():
            candidates = list(pdata.get("objections") or []) + [
                pdata.get("current_safety"),
                pdata.get("proposed_safety"),
                pdata.get("current_comfort"),
                pdata.get("proposed_comfort"),
            ]
            cleaned_candidate = next(
                (c for c in (_clean_persona_candidate(v) for v in candidates) if c),
                "",
            )
            if cleaned_candidate:
                pdata["key_concern"] = cleaned_candidate
                validation_warnings.append(
                    "key_concern restored from a sanitized upstream persona objection/field"
                )
            else:
                pdata["key_concern"] = _human_review_required(
                    pname, "key_concern", "raw HITL/pipeline correction text"
                )
                validation_warnings.append(
                    "key_concern replaced with explicit human-review requirement"
                )

        if not (pdata.get("recommendation") or "").strip():
            candidates = list(pdata.get("edits") or []) + [
                pdata.get("proposed_comfort"),
                pdata.get("proposed_safety"),
                pdata.get("key_concern"),
            ]
            cleaned_candidate = next(
                (c for c in (_clean_persona_candidate(v) for v in candidates) if c),
                "",
            )
            if cleaned_candidate:
                pdata["recommendation"] = cleaned_candidate
                validation_warnings.append(
                    "recommendation restored from a sanitized upstream persona edit/field"
                )
            else:
                pdata["recommendation"] = _human_review_required(
                    pname, "recommendation", "raw HITL/pipeline correction text"
                )
                validation_warnings.append(
                    "recommendation replaced with explicit human-review requirement"
                )

        if validation_warnings:
            pdata["validation_warnings"] = validation_warnings

        cleaned[pname] = pdata

    return cleaned