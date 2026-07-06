import re
from dual_personas import PERSONAS

PERSONA_NARRATIVE_FIELDS = [
    "current_safety", "current_comfort", "current_willingness",
    "proposed_safety", "proposed_comfort", "proposed_willingness",
]

_PERSONA_STUB_FIELDS = ["key_concern", "recommendation"]

def _summarize_proposed_design(interventions, cross_section=None):
    if not interventions:
        return "(no interventions proposed)"
    iv_lines = "\n".join(
        f"  - {iv.get('title', '(untitled)')}: {iv.get('description', '')}".rstrip()
        for iv in interventions
    )
    if not cross_section:
        return iv_lines
    # Format cross-section as label+width pairs so personas can react to
    # specific geometry (e.g. "6 ft protected bike lane" vs "4 ft shared lane").
    xs_valid = [
        el for el in cross_section
        if isinstance(el, dict) and el.get("label")
    ]
    if not xs_valid:
        return iv_lines
    def _w_ft(el):
        if el.get("width_ft"):
            try:
                return f"{float(el['width_ft']):.0f} ft"
            except (TypeError, ValueError):
                pass
        if el.get("width_m"):
            try:
                return f"{float(el['width_m']) * 3.28084:.0f} ft"
            except (TypeError, ValueError):
                pass
        return ""
    xs_parts = ", ".join(
        f"{el['label']} {_w_ft(el)}".strip() for el in xs_valid
    )
    total_ft = sum(
        float(el.get("width_ft") or 0) or float(el.get("width_m") or 0) * 3.28084
        for el in xs_valid
    )
    total_note = f" (total ROW: {total_ft:.0f} ft)" if total_ft > 0 else ""
    return (
        f"{iv_lines}\n"
        f"PROPOSED CROSS-SECTION (left to right){total_note}: {xs_parts}"
    )

def _as_int_id(v):
    """Coerce an intervention id to int. LLM-returned JSON may carry a string id
    ('5'), which breaks max()/sorted() when mixed with int ids ('>'/'<' not
    supported between 'str' and 'int'). Non-numeric/None -> 0."""
    try:
        return int(v)
    except (TypeError, ValueError):
        return 0


def _words(text):
    return set(w for w in re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split() if len(w) > 3)

_LEAKAGE_PATTERNS = re.compile(
    r"\binstall\b|\bimplement\b|\badd (a |an )?(raised|protected|center|continuous)\b|"
    r"\bnarrow the existing\b|\breallocat(e|ing)\b|\bthe proposed interventions\b|"
    r"\bthe installation of\b|\bthe addition of\b|"
    r"\[n/?a\]|\[not applicable\]|\[removed|\bno outstanding\b|"
    r"based on (?:current|visible|existing) conditions\b|"
    r"\brequires field (?:verification|measurement|assessment)\b|"
    r"\bpresents (?:challenges|barriers|concerns) for\b|"
    r"because (?:implement|install|add|reallocate|narrow|convert|construct)\b|"
    r"(?:since|as|given that|due to) (?:implement|install|add|reallocate|construct)\b",
    re.I,
)

# Proposed-action ("column reversal") language in a current_* field. Only genuine
# directive/transitive-verb forms count — NOT bare adjectives or intransitive
# descriptions of existing geometry. A freight driver or wheelchair user
# legitimately describes today's street as "the lanes are too narrow" / "the path
# narrows to under 4 ft" — those are current conditions, not proposed changes.
# We match the gerund forms ("narrowing the lanes"), the imperative "reconfigure",
# and the clearly-directive "reduce the lanes/speed/width" / "add a protected ..."
# clauses, which are the real signals that a proposed intervention leaked in.
_CURRENT_FIELD_LEAKAGE_PATTERNS = re.compile(
    r"\bnarrowing\b|\bwidening\b|\bconverting\b|\bconversion\b|\bextending\b|\bextension\b|"
    r"\bupgrading\b|\bupgrade\b|\brepaving\b|\breconfigur(?:e|ing|ation)\b|"
    r"\breduc(?:e|ing|tion) (?:the |of )?(?:the )?"
    r"(?:lanes?|speeds?|width|capacity|footprint|allocation)\b|"
    r"\badd(?:ing|ition)? (?:of |a |an )?(?:protected|buffered|raised|dedicated|separated)\b",
    re.I,
)

def _field_leaks_interventions(value: str, iv_words: set, iv_titles: list,
                               iv_descriptions: list = None, field_name: str = "") -> str | None:
    val = (value or "").strip()
    if not val:
        return "empty"

    if val.count(";") >= 2:
        return "semicolon-joined intervention dump"

    val_lower = val.lower()
    for title in iv_titles:
        t = (title or "").strip().lower()
        if t and len(t) > 8 and t in val_lower:
            return f"contains intervention title verbatim ({title!r})"

    if field_name.startswith("current_") and iv_descriptions:
        for desc in iv_descriptions:
            d = (desc or "").strip().lower()
            if len(d) > 20:
                desc_words = _words(d)
                val_words = _words(val_lower)
                if desc_words and val_words:
                    desc_overlap = len(desc_words & val_words) / max(1, len(desc_words))
                    if desc_overlap >= 0.45:
                        return f"high overlap with intervention description text ({desc_overlap:.0%}) in current_* field"

    vw = _words(val)
    if vw and iv_words:
        overlap = len(vw & iv_words) / max(1, len(vw))
        _threshold = 0.55 if field_name.startswith("current_") else 0.75
        if overlap >= _threshold:
            return f"high overlap with proposed-interventions text ({overlap:.0%})"

    if _LEAKAGE_PATTERNS.search(val):
        return "imperative design-action language (sounds like an intervention, not a first-person narrative)"

    if field_name.startswith("current_") and _CURRENT_FIELD_LEAKAGE_PATTERNS.search(val):
        return "column-reversal verb in current_* field (describes a proposed action, not existing conditions)"

    # Catch "I have concerns about [gerund/noun phrase describing a proposed action]"
    # in current_* fields. The prefix passes grammar checks but the object of
    # "concerns about" is a future intervention, not a today observation.
    # Pattern: concern/worried/concerned + about/that/regarding + proposed-action noun/gerund.
    if field_name.startswith("current_"):
        _CONCERN_ABOUT_PROPOSED = re.compile(
            r"\b(?:concerns? about|worried about|concerned about|concerned that|regarding)\s+"
            r"(?:the\s+)?(?:conversion|installation|addition|removal|narrowing|widening|"
            r"reconfiguration|reallocation|reduction|upgrade|repaving|extension|implementation)\b",
            re.I,
        )
        if _CONCERN_ABOUT_PROPOSED.search(val):
            return (
                "current_* field describes a proposed action via 'concerns about [gerund]' "
                "— the object of concern is a future intervention that does not exist today"
            )

    return None

def _validate_persona_fields(parsed: dict, interventions: list, proposed_description: str) -> dict:
    iv_titles = [iv.get("title", "") for iv in interventions]
    iv_descriptions = [iv.get("description", "") for iv in interventions]
    iv_words = _words(proposed_description) | _words(" ".join(iv_titles))

    bad = {}
    for f in PERSONA_NARRATIVE_FIELDS:
        v = parsed.get(f)
        if not isinstance(v, str):
            bad[f] = "missing or non-string"
            continue
        reason = _field_leaks_interventions(v, iv_words, iv_titles,
                                            iv_descriptions=iv_descriptions, field_name=f)
        if reason:
            bad[f] = reason

    for f in _PERSONA_STUB_FIELDS:
        v = parsed.get(f)
        if not isinstance(v, str) or not v.strip():
            bad[f] = "missing or empty"
            continue
        _stub_phrases = (
            "not assessed", "none flagged", "n/a", "no outstanding",
            "no concerns", "not applicable",
        )
        if any(s in v.strip().lower() for s in _stub_phrases):
            bad[f] = "generic stub text — must be persona-specific"
            continue
        reason = _field_leaks_interventions(v, iv_words, iv_titles,
                                            iv_descriptions=iv_descriptions, field_name=f)
        if reason:
            bad[f] = reason

    for criterion in ("safety", "comfort", "willingness"):
        cur_f  = f"current_{criterion}"
        prop_f = f"proposed_{criterion}"
        if prop_f in bad:
            # proposed_* already flagged for its own reason — don't overwrite it.
            continue
        # NOTE: deliberately do NOT skip when cur_f is in `bad`. A current_* field
        # can be flagged for an unrelated reason (grammar, stub text, leakage) while
        # still being a valid string that proposed_* redundantly mirrors — that's
        # precisely how a rewritten current_comfort ships alongside an untouched,
        # near-identical proposed_comfort (log finding #6). The isinstance check
        # below still naturally skips cur_f cases flagged "missing or non-string".
        cur_v  = parsed.get(cur_f)
        prop_v = parsed.get(prop_f)
        if not isinstance(cur_v, str) or not isinstance(prop_v, str):
            continue
        cur_w  = _words(cur_v)
        prop_w = _words(prop_v)
        if cur_w and prop_w:
            similarity = len(cur_w & prop_w) / max(1, min(len(cur_w), len(prop_w)))
            if similarity >= 0.70:
                bad[prop_f] = (
                    f"near-identical to {cur_f} ({similarity:.0%} word overlap) — "
                    f"proposed_* must describe how the experience CHANGES after interventions, "
                    f"not repeat the current state"
                )

    kc_v = parsed.get("key_concern")
    if "key_concern" not in bad and isinstance(kc_v, str) and kc_v.strip():
        kc_w = _words(kc_v)
        for comfort_f in ("current_comfort", "proposed_comfort"):
            comfort_v = parsed.get(comfort_f)
            if not isinstance(comfort_v, str):
                continue
            comfort_w = _words(comfort_v)
            if kc_w and comfort_w:
                kc_overlap = len(kc_w & comfort_w) / max(1, len(kc_w))
                if kc_overlap >= 0.65:
                    bad["key_concern"] = (
                        f"repeats {comfort_f} verbatim or near-verbatim ({kc_overlap:.0%} overlap) — "
                        f"key_concern must be a DIFFERENT observation specific to this persona's profile, "
                        f"not a restatement of the comfort field"
                    )
                    break

    return bad

def _annotate_intervention_personas(interventions, persona_evaluations):
    for iv in interventions:
        iv_words = _words(iv.get("title", "")) | _words(iv.get("description", "")[:120])
        influenced = []
        rationale = {}
        for pname, ev in (persona_evaluations or {}).items():
            rec_words = _words(ev.get("recommendation", ""))
            concern_words = _words(ev.get("key_concern", ""))
            overlap_rec = len(iv_words & rec_words) / max(1, len(rec_words)) if rec_words else 0
            overlap_con = len(iv_words & concern_words) / max(1, len(concern_words)) if concern_words else 0
            if overlap_rec >= 0.30 or overlap_con >= 0.25:
                influenced.append(pname)
                rationale[pname] = (ev.get("recommendation") or ev.get("key_concern") or "").strip()
        iv["influenced_by_personas"] = influenced
        iv["persona_rationale"] = rationale
    return interventions