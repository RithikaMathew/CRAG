import concurrent.futures
import json
import re

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text
from dual_personas import PERSONAS, _scrub_vision, _validate_interventions
from persona_relevance import is_persona_relevant
from prompt_logger import _log_prompt

from .helpers import (
    PERSONA_NARRATIVE_FIELDS,
    _summarize_proposed_design,
    _words,
    _validate_persona_fields,
    _field_leaks_interventions,
)

_PERSONA_VISION_KEYWORDS = {
    "cyclist":          ("bike", "cycl", "bicycle", "door", "shoulder", "shared lane"),
    "child_pedestrian": ("sidewalk", "crosswalk", "crossing", "curb", "school", "pedestrian"),
    "pedestrian":       ("sidewalk", "crosswalk", "crossing", "curb ramp", "pedestrian"),
    "wheelchair_user":  ("curb ramp", "tactile", "accessible", "ada", "obstruct", "width"),
    "elderly_pedestrian": ("crossing", "signal", "curb", "rest", "sidewalk"),
    "transit_rider":    ("bus", "transit", "stop", "shelter"),
    "freight_driver":   ("lane", "parking", "loading", "truck", "turning", "freight"),
    "driver":           ("lane", "speed", "parking", "turning", "signal"),
    "delivery_driver":  ("parking", "loading", "curb", "lane"),
}


def _persona_relevant_vision_sentence(vision_desc: str, persona_name: str) -> str:
    """Pick a vision sentence relevant to THIS persona so fallback filler is not
    identical across personas (each persona keys off different visible conditions)."""
    if not vision_desc:
        return ""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", vision_desc.strip())
                 if len(s.split()) >= 6]
    if not sentences:
        return vision_desc
    keys = _PERSONA_VISION_KEYWORDS.get((persona_name or "").lower(), ())
    if keys:
        for s in sentences:
            s_low = s.lower()
            if any(k in s_low for k in keys):
                return s
    # Deterministic per-persona offset so two personas without a keyword hit still
    # land on different sentences rather than all using sentence[0].
    idx = (sum(ord(c) for c in (persona_name or "x")) % len(sentences))
    return sentences[idx]


_CONFLICT_PAIRS = [
    ({"remove parking", "eliminate parking", "no parking", "convert parking"},
     {"preserve parking", "keep parking", "loading zone", "freight access", "delivery"}),
    ({"wider sidewalk", "reclaim sidewalk", "expand sidewalk"},
     {"maintain lanes", "keep lanes", "preserve capacity", "lane width"}),
    ({"remove travel lane", "lane reduction", "road diet"},
     {"maintain throughput", "preserve lanes", "traffic flow", "capacity"}),
    ({"protected bike lane", "separated bike", "cycle track"},
     {"door zone", "parking removal", "no bike lane"}),
]

def evaluate_persona_holistic(persona_name, persona_info, interventions, context_text, vision_desc="", query="",
                               no_interventions=False, emit_persona_thoughts=False, seed_eval=None,
                               cross_section=None):
    # ASSUMPTION (flagged for review): `no_interventions=True` is the Pass A code
    # path — current-conditions-only eval per the architecture doc's Phase 3.
    # Rather than calling this with interventions=[] and letting the existing
    # prompt ask the model to describe "how your experience would change after
    # the interventions listed above are built" (which breaks with nothing to
    # describe), this path drops the PROPOSED DESIGN / proposed_* instructions
    # entirely and only asks for current_* + key_concern + recommendation.
    # `emit_persona_thoughts=True` asks the model to also return a short
    # (max 5 sentence) synthesized "persona_thoughts" field in the SAME call
    # as the narrative text. This replaces the old per-metric H/M/L labels
    # (proposed_safety_hml/proposed_comfort_hml/proposed_willingness_hml),
    # removed per explicit decision: track scoring never read them anyway
    # (recommendation_tracks.py re-derives its own tier via a regex
    # classifier over the narrative text), so the H/M/L layer was mostly
    # dead weight. persona_thoughts is intended to be fed into the skeptic's
    # critique prompt as a compact per-persona reaction, cheaper for the
    # skeptic to consume than the full current_*/proposed_* narrative set.
    # Both flags are independent; no_interventions implies there is nothing
    # proposed to react to, so emit_persona_thoughts is ignored when
    # no_interventions=True.
    # `seed_eval`, if provided, is an existing loop-time persona_evaluations
    # entry for THIS persona on THIS alternative (doc Phase 8, Pass B): the
    # model is asked to EXPAND/polish that text for the final selected design
    # rather than evaluate from scratch, per the user's explicit instruction
    # to reuse rather than restart.
    vision_desc = _scrub_vision(vision_desc)
    has_image = bool(vision_desc and vision_desc.strip())
    current_description = vision_desc if has_image else (
        "(no photo provided — reason about a generic version of this street type)"
    )
    if no_interventions:
        proposed_description = ""
        ivs_block = "(none — evaluating current conditions only, no design proposed yet)"
    else:
        proposed_description = _summarize_proposed_design(interventions, cross_section=cross_section)
        ivs_block = "\n".join(
            f"  [{iv.get('id', '?')}] ({iv.get('track', '?')}) {iv.get('title', '(untitled)')}: {iv.get('description', '')}"
            for iv in interventions
        )
    _seed_block = ""
    if seed_eval and not no_interventions:
        _seed_lines = []
        for _f in ("proposed_safety", "proposed_comfort", "proposed_willingness", "key_concern", "recommendation"):
            _sv = (seed_eval.get(_f) or "").strip()
            if _sv and _sv not in ("Not assessed.", "Not assessed"):
                _seed_lines.append(f'  {_f}: "{_sv}"')
        if _seed_lines:
            _seed_block = (
                "\nYOUR EARLIER ASSESSMENT of an earlier version of this design (during "
                "alternative generation) was:\n" + "\n".join(_seed_lines) +
                "\nThis alternative has now been selected as a final recommended track. "
                "EXPAND and POLISH your assessment for the FINAL design above — deepen the "
                "reasoning, address anything the earlier quick pass missed — rather than "
                "starting over from zero. If the final design changed from what you saw "
                "earlier, update your assessment accordingly; do not just restate the lines "
                "above verbatim.\n"
            )
    bf = persona_info.get("big_five") or {}
    bf_str = ", ".join(f"{k.capitalize()} {v}/10" for k, v in bf.items()) if bf else "n/a"
    obs_rule = (
        "Ground every statement in the design descriptions above. Do NOT invent visual details."
        if has_image else
        "No photo was provided — speak about generic concerns for your persona type and say so."
    )

    _vision_lower = (vision_desc or "").lower()
    _signal_present = any(kw in _vision_lower for kw in (
        "traffic signal", "signal head", "pedestrian push button", "countdown timer",
        "push button", "signal pole", "traffic light", "pedestrian signal",
    ))
    _signal_absent = any(kw in _vision_lower for kw in (
        "not visible — unsignalized", "unsignalized", "no signal", "no traffic signal",
        "no pedestrian signal", "no push button",
    ))
    if _signal_absent or (not _signal_present and "signal" not in _vision_lower):
        _signal_gate = (
            "\nSIGNAL INFRASTRUCTURE NOTE: The vision description does not confirm any traffic "
            "signal, pedestrian push button, or countdown timer at this location. Do NOT "
            "recommend audible signals, accessible pedestrian signals (APS), signal-timing "
            "changes, or any device that requires a signal head to exist. If a crossing safety "
            "need exists, address it with geometry: raised crosswalk, curb extension, HAWK beacon "
            "(only if evidence supports an uncontrolled crossing), or high-visibility markings.\n"
        )
    elif _signal_present:
        _signal_gate = (
            "\nSIGNAL INFRASTRUCTURE NOTE: The vision description confirms signal infrastructure "
            "is present. Signal-based recommendations (APS, timing, push buttons) are permissible "
            "where they match your persona's stated needs.\n"
        )
    else:
        _signal_gate = ""

    _scope_constraints_block = ""
    _extra_constraints = (persona_info.get("scope_constraints") or "").strip()
    if _extra_constraints:
        _scope_constraints_block = (
            f"6. PERSONA-SPECIFIC CONSTRAINTS — these override general persona instincts:\n"
            f"   {_extra_constraints}\n\n"
        )

    _persona_scope_rules = (
        f"SCOPE RULES — your response must obey all of these:\n"
        f"1. STAY IN YOUR LANE — you are a {persona_name}. Describe the street from YOUR\n"
        f"   perspective. Mention other road users only where they affect your experience\n"
        f"   ('drivers pass too close to me'), never to advocate for them ('drivers need\n"
        f"   more capacity', 'businesses will lose revenue').\n"
        f"2. NO STAKEHOLDER ECONOMICS — you experience the street as a user, not a business\n"
        f"   owner or policy maker. Do not mention parking revenue, business viability,\n"
        f"   property values, foot traffic, or 'local businesses'. If a change affects your\n"
        f"   own access (e.g. fewer parking spaces), describe YOUR access challenge only.\n"
        f"3. key_concern must reflect YOUR specific profile concern (not a generic urban-design\n"
        f"   worry, not someone else's), and must raise a DIFFERENT worry from your comfort\n"
        f"   fields — your deepest concern the interventions do not fully resolve.\n"
        f"4. recommendation must be something only a {persona_name} would ask for — grounded\n"
        f"   in your profile's specific tolerances, distances, or behaviors.\n"
        f"5. NO META-COMMENTARY OR PLACEHOLDER TEXT — every field is pure in-character narrative;\n"
        f"   never a bracketed editorial note ('[N/A]', '[removed — …]'), a generic filler line\n"
        f"   that fits any persona, or a reference to these instructions. If you have little to\n"
        f"   say for a field, write one concrete sentence about your actual experience.\n"
        f"{_scope_constraints_block}"
    )

    if no_interventions:
        _design_block = (
            f"NOTE: No design has been proposed yet. You are evaluating ONLY the street "
            f"as it exists today. There is nothing to evaluate for 'after' — do not "
            f"speculate about hypothetical changes.\n\n"
        )
        _schema_fields = (
            f'{{"{persona_name}": {{'
            f'"current_safety":"TODAY in your own voice — existing conditions only",'
            f'"current_comfort":"TODAY in your own voice — existing conditions only",'
            f'"current_willingness":"TODAY in your own voice — existing conditions only",'
            f'"key_concern":"your single biggest worry about THIS street as it exists today — '
            f'specific to your {persona_name} profile — write at least 1 complete sentence (min 10 words)",'
            f'"recommendation":"one concrete ask only a {persona_name} would make about today\'s street — '
            f'grounded in your profile specifics — write at least 1 complete sentence (min 10 words)"'
            f"}}}}"
        )
        _return_keys = "current_safety, current_comfort, current_willingness, key_concern, recommendation"
        _hml_instructions = ""
    else:
        _design_block = (
            f"PROPOSED DESIGN (after interventions — use only for proposed_* fields):\n"
            f"{proposed_description}\n\n"
            f"PROPOSED INTERVENTIONS:\n{ivs_block}\n\n"
        )
        if emit_persona_thoughts:
            # Replaces the old per-metric H/M/L labels. One combined LLM call
            # still — this is not a separate classification pass — but instead
            # of three letter grades, the model writes a short synthesized
            # take (max 5 sentences) on the proposed design overall, meant to
            # be handed to the skeptic as a compact per-persona reaction.
            _hml_instructions = (
                f"\nALSO write a short synthesized reaction to the PROPOSED design as a "
                f"whole, in AT MOST 5 sentences — this will be shown to a design skeptic "
                f"as your compact take, so make it count: what's the single biggest "
                f"improvement, what's still unresolved, and would you actually use this "
                f"street after the change. Base it on the same reasoning you used to write "
                f"proposed_safety/proposed_comfort/proposed_willingness above, not a new "
                f"separate judgment — do not exceed 5 sentences.\n\n"
            )
            _schema_fields = (
                f'{{"{persona_name}": {{'
                f'"current_safety":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"current_comfort":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"current_willingness":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"proposed_safety":"AFTER interventions — what specifically improves or stays concerning for you",'
                f'"proposed_comfort":"AFTER interventions — what specifically improves or stays lacking for you",'
                f'"proposed_willingness":"AFTER interventions — would you actually use this, and under what conditions",'
                f'"persona_thoughts":"max 5 sentences — your overall synthesized reaction to the proposed design, for the skeptic",'
                f'"key_concern":"your single biggest unresolved worry — specific to your {persona_name} profile — write at least 1 complete sentence (min 10 words)",'
                f'"recommendation":"one concrete ask only a {persona_name} would make — grounded in your profile specifics — write at least 1 complete sentence (min 10 words)"'
                f"}}}}"
            )
            _return_keys = (
                ", ".join(PERSONA_NARRATIVE_FIELDS + ['key_concern', 'recommendation']) +
                ", persona_thoughts"
            )
        else:
            _hml_instructions = ""
            _schema_fields = (
                f'{{"{persona_name}": {{'
                f'"current_safety":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"current_comfort":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"current_willingness":"TODAY in your own voice — existing conditions only, no proposed language",'
                f'"proposed_safety":"AFTER interventions — what specifically improves or stays concerning for you",'
                f'"proposed_comfort":"AFTER interventions — what specifically improves or stays lacking for you",'
                f'"proposed_willingness":"AFTER interventions — would you actually use this, and under what conditions",'
                f'"key_concern":"your single biggest unresolved worry — specific to your {persona_name} profile — write at least 1 complete sentence (min 10 words)",'
                f'"recommendation":"one concrete ask only a {persona_name} would make — grounded in your profile specifics — write at least 1 complete sentence (min 10 words)"'
                f"}}}}"
            )
            _return_keys = ", ".join(PERSONA_NARRATIVE_FIELDS + ['key_concern', 'recommendation'])

    # Build a geometry-grounding block so proposed_* reactions reference actual
    # dimensions rather than generic improvement language. Extract the cross-section
    # elements most relevant to this persona's domain so the LLM has concrete
    # numbers to react to (e.g. cyclist sees "protected bike lane 6 ft" not just
    # "bike facility improved").
    _geo_grounding = ""
    if not no_interventions and cross_section:
        _xs_valid = [
            el for el in (cross_section if isinstance(cross_section, list) else [])
            if isinstance(el, dict) and el.get("label")
        ]
        if _xs_valid:
            def _w_ft(el):
                if el.get("width_ft"):
                    try: return f"{float(el['width_ft']):.0f} ft"
                    except (TypeError, ValueError): pass
                if el.get("width_m"):
                    try: return f"{float(el['width_m']) * 3.28084:.0f} ft"
                    except (TypeError, ValueError): pass
                return ""
            _xs_str = ", ".join(
                f"{el['label']} {_w_ft(el)}".strip() for el in _xs_valid
            )
            _geo_grounding = (
                f"\nGEOMETRY-GROUNDING REQUIREMENT for proposed_* fields:\n"
                f"The proposed cross-section is: {_xs_str}\n"
                f"Your proposed_* reactions MUST reference specific elements and their "
                f"dimensions from this cross-section that are relevant to your persona. "
                f"Do NOT write generic improvement language ('the design significantly "
                f"improves X') — name the actual element and width that changes your "
                f"experience (e.g. 'a 6 ft protected lane means I no longer ride in the "
                f"door zone' vs 'a 4 ft lane still forces me to merge with traffic at "
                f"pinch points'). A reaction to a 6 ft lane must sound different from a "
                f"reaction to a 4 ft lane.\n"
            )

    prompt = (
        f"Stay in character. Speak in the first person as a {persona_name}.\n\n"
        f"YOUR PERSONA:\n{persona_info['profile']}\n"
        f"VOICE: {persona_info['voice']}\n"
        f"BIG-FIVE: {bf_str}\n"
        f"BLIND SPOT (acknowledge this honestly in your response): {persona_info.get('blind_spot', 'none')}\n"
        f"STANDARDS YOU CARE ABOUT: {', '.join(persona_info.get('standards', []))}\n\n"
        f"USER QUERY: {query or '(empty)'}\n\n"
        f"CURRENT STREET (existing conditions — use only for current_* fields):\n"
        f"{current_description}\n\n"
        f"{_design_block}"
        f"{_seed_block}"
        f"CONTEXT FROM STANDARDS:\n{context_text}\n\n"
        f"OBSERVATION RULE: {obs_rule}\n"
        f"{_signal_gate}\n"
        f"{_geo_grounding}"
        f"{_persona_scope_rules}"
        f"CURRENT vs PROPOSED — the one rule that matters most:\n"
        f"  • current_* = a 1-2 sentence FIRST-PERSON narrative of how YOU experience this street\n"
        f"    TODAY, in your own voice — not a paraphrase of the vision findings, not placeholder\n"
        f"    text ('the current design presents challenges'), not a '[West-facing view]…' dump.\n"
        f"      ✓ 'I avoid this street entirely — four wide lanes with no shoulder means I'm riding\n"
        f"        with cars doing 35+ mph and nowhere to go if a door opens.'\n"
        f"  • Describing today's geometry is REQUIRED in current_* ('the lanes are too narrow for my\n"
        f"    truck', 'there is no median'). But verbs that ACT ON the street ('narrowing the lanes',\n"
        f"    'adding a protected bike lane', 'install a median') are PROPOSED changes — put them\n"
        f"    ONLY in proposed_*. current_* with intervention language means you reversed the columns.\n"
        f"  • proposed_* must differ MEANINGFULLY from current_* for the same criterion — describe what\n"
        f"    specifically improves, stays a concern, or is new. Do not copy current_* across with\n"
        f"    minor rewording; near-identical current/proposed means you described no change.\n\n"
        f"{_hml_instructions}"
        f"Return ONLY these JSON keys — any other key is invalid: {_return_keys}.\n"
        f"Do NOT include pipeline metadata, HITL corrections, or stakeholder-economics language "
        f"in current_* fields (those describe TODAY's street only).\n"
        f"Respond as JSON ONLY (no markdown fences):\n"
        f"{_schema_fields}"
    )

    # ASSUMPTION (flagged for review): PERSONA_NARRATIVE_FIELDS (from helpers.py,
    # not in the files I have) is assumed to be the full 6-field list
    # current_safety/comfort/willingness + proposed_safety/comfort/willingness,
    # based on every other usage site treating it that way. _active_fields narrows
    # validation/retry/fallback logic to current_* only when no_interventions=True,
    # so Pass A never validates or retries fields it never asked the model for.
    _active_fields = (
        [f for f in PERSONA_NARRATIVE_FIELDS if f.startswith("current_")]
        if no_interventions else PERSONA_NARRATIVE_FIELDS
    )

    log_token_usage(f"persona_{persona_name}", prompt, max_context=120000)
    _log_prompt(f"persona_{persona_name}", prompt)

    resp = _llm_text(llm.invoke(prompt))
    parsed = {}
    try:
        obj = _extract_json_payload(resp)
        if isinstance(obj, dict):
            inner = obj.get(persona_name)
            if isinstance(inner, dict):
                parsed = inner
            elif any(f in obj for f in _active_fields):
                parsed = obj
            else:
                nested = next(
                    (v for v in obj.values()
                     if isinstance(v, dict) and any(f in v for f in _active_fields)),
                    None,
                )
                parsed = nested if nested is not None else obj
    except Exception as e:
        print(f"  [Persona] {persona_name} parse failed ({e}); injecting failure markers.")
        for _f in _active_fields:
            parsed[_f] = f"[PARSE_FAILED: {e}]"

    bad_fields = _validate_persona_fields(parsed, interventions, proposed_description)
    bad_fields = {f: r for f, r in bad_fields.items() if f in _active_fields}
    for f in _active_fields:
        v = (parsed.get(f) or "").strip()
        if v and len(v) < 20 and v.lower() not in ("not assessed.", "not assessed"):
            bad_fields[f] = "narrative too short — need lived-experience contrast (min 20 chars)"
    if bad_fields:
        print(f"  [Persona] {persona_name} ⚠ {len(bad_fields)} field(s) failed validation: "
              + ", ".join(f"{f} ({r})" for f, r in bad_fields.items()))

        _bad_field_parts = []
        for f, reason in bad_fields.items():
            prev_val = parsed.get(f)
            if isinstance(prev_val, str) and prev_val.strip():
                prev_display = f'"{prev_val.strip()}"'
            else:
                prev_display = "(empty — you returned nothing for this field)"

            if reason == "empty" or reason == "missing or non-string" or reason == "missing or empty":
                diagnosis = (
                    "You did not provide a usable answer for this field. It needs a "
                    "concrete, specific, first-person sentence — not a blank or null value."
                )
            elif reason == "generic stub text — must be persona-specific":
                diagnosis = (
                    f"Your answer was generic boilerplate that could apply to ANY persona "
                    f"or ANY street ({prev_display}). Replace it with something only a "
                    f"{persona_name} — with this exact profile, on THIS street — would say."
                )
            elif "semicolon-joined" in reason or "high overlap" in reason or "contains intervention title" in reason:
                diagnosis = (
                    f"Your answer ({prev_display}) is a restatement of the PROPOSED "
                    f"INTERVENTIONS list, not your own lived experience. You copied "
                    f"intervention titles/descriptions instead of describing how the "
                    f"street feels to YOU."
                )
            elif "imperative design-action language" in reason:
                if f.startswith("current_"):
                    diagnosis = (
                        f"Your answer ({prev_display}) describes the PROPOSED/FUTURE design "
                        f"(installation, addition, reallocation) — but '{f}' is about "
                        f"THIS STREET AS IT EXISTS TODAY. You have the columns backwards: "
                        f"describe what it's like to use this street RIGHT NOW, before any "
                        f"changes."
                    )
                else:
                    diagnosis = (
                        f"Your answer ({prev_display}) reads like an engineering instruction "
                        f"(\"install\", \"add\", \"implement\") rather than your personal "
                        f"reaction. Describe how the change would feel TO YOU as a "
                        f"{persona_name}, not what gets built."
                    )
            else:
                diagnosis = f"Your answer ({prev_display}) was rejected: {reason}."

            _bad_field_parts.append(f'  - "{f}": {diagnosis}')
        bad_field_block = "\n".join(_bad_field_parts)

        _has_current_bad = any(f.startswith("current_") for f in bad_fields)
        _has_proposed_bad = any(f.startswith("proposed_") for f in bad_fields)
        _column_guidance = ""
        if _has_current_bad:
            _column_guidance += (
                "  • Any field starting with 'current_' must describe THIS STREET AS IT "
                "EXISTS TODAY — before any of the proposed interventions are built. "
                "Do not mention installations, additions, or future changes in these fields.\n"
            )
        if _has_proposed_bad:
            _column_guidance += (
                "  • Any field starting with 'proposed_' must describe how YOUR experience "
                "would change AFTER the interventions are built — your reaction to the "
                "future state, in your own words, not a restatement of what gets built.\n"
            )

        _only_current_bad = all(f.startswith("current_") for f in bad_fields)
        # Omit the proposed-design block entirely when every failing field is
        # current_* — including it caused the LLM to re-generate current_*
        # text that described the proposed interventions (e.g. "I have concerns
        # about the conversion of travel lanes...") which passes grammar checks
        # but is semantically wrong: the conversion doesn't exist yet today.
        _retry_proposed_block = (
            ""
            if _only_current_bad
            else f"PROPOSED DESIGN (after interventions):\n{proposed_description}\n\n"
        )
        _current_only_warning = (
            "IMPORTANT: The field(s) you are rewriting are current_* fields — they "
            "describe THIS STREET AS IT EXISTS TODAY, before any changes. The proposed "
            "design is intentionally hidden from you for this retry so you cannot "
            "accidentally describe it. Write only about what a {persona_name} "
            "experiences on this street RIGHT NOW.\n\n"
            if _only_current_bad else ""
        )
        retry_prompt = (
            f"Stay in character. Speak in the first person as a {persona_name}.\n\n"
            f"YOUR PERSONA:\n{persona_info['profile']}\n"
            f"VOICE: {persona_info['voice']}\n\n"
            f"You previously answered a question about this street. The following "
            f"field(s) of your JSON response were REJECTED. For each one, here is "
            f"EXACTLY what you wrote and why it doesn't work:\n\n"
            f"{bad_field_block}\n\n"
            f"CURRENT STREET (existing conditions):\n{current_description}\n\n"
            f"{_retry_proposed_block}"
            f"{_current_only_warning}"
            f"{_column_guidance}\n"
            f"Rewrite ONLY the field(s) listed above. Each must be a 1-2 sentence FIRST-PERSON "
            f"narrative in your voice — concrete, specific to THIS street and THIS persona's "
            f"profile, not a description of what will be built.\n"
            f"  ✓ CORRECT (current_*): 'Right now I have to ride in the door zone next to "
            f"parked cars, and a truck loading nearby forces me into traffic.'\n"
            f"  ✗ FORBIDDEN in current_* fields: any gerund or noun phrase that describes "
            f"a proposed change ('the conversion of...', 'the installation of...', "
            f"'the addition of...', 'narrowing the lanes', 'adding a protected lane'). "
            f"Even prefixed with 'I have concerns about', these describe a FUTURE action "
            f"that does not exist today — they are not valid current-conditions observations.\n"
            f"  ✗ FORBIDDEN: 'Install protected cycle tracks...', 'The proposed interventions...', "
            f"any intervention title, any semicolon-joined list, any generic filler that "
            f"could apply to any persona.\n\n"
            f"Respond as JSON ONLY (no markdown fences), with ONLY these key(s): "
            f"{', '.join(repr(f) for f in bad_fields)}.\n"
            f'Example shape: {{"{next(iter(bad_fields))}": "your rewritten sentence here"}}'
        )
        try:
            log_token_usage(f"persona_{persona_name}_retry", retry_prompt, max_context=120000)
            _log_prompt(f"persona_{persona_name}_retry", retry_prompt)
            retry_resp = _llm_text(llm.invoke(retry_prompt))
            retry_obj = _extract_json_payload(retry_resp)
            if isinstance(retry_obj, dict):
                inner = retry_obj.get(persona_name)
                if isinstance(inner, dict):
                    retry_obj = inner
                elif not any(f in retry_obj for f in bad_fields):
                    nested = next(
                        (v for v in retry_obj.values()
                         if isinstance(v, dict) and any(f in v for f in bad_fields)),
                        None,
                    )
                    retry_obj = nested if nested is not None else retry_obj
                for f in bad_fields:
                    v = retry_obj.get(f)
                    if isinstance(v, str) and v.strip():
                        recheck = _field_leaks_interventions(
                            v, _words(proposed_description) | _words(
                                " ".join(iv.get("title", "") for iv in interventions)
                            ),
                            [iv.get("title", "") for iv in interventions],
                            iv_descriptions=[iv.get("description", "") for iv in interventions],
                            field_name=f,
                        )
                        if recheck is None:
                            parsed[f] = v.strip()
                            print(f"  [Persona] {persona_name} ✓ '{f}' fixed on retry.")
                        else:
                            print(f"  [Persona] {persona_name} ⚠ '{f}' still invalid after retry "
                                  f"({recheck}); using vision-based fallback filler.")
                            parsed.pop(f, None)
        except Exception as e:
            print(f"  [Persona] {persona_name} retry failed ({e}); preserving original field(s).")

    result = {"persona": persona_name}
    for f in _active_fields:
        v = parsed.get(f)
        if isinstance(v, str) and v.strip():
            result[f] = v.strip()
        elif f.startswith("current_") and vision_desc and vision_desc.strip():
            _criterion = f.replace("current_", "")
            # Persona-relevant sentence (not always sentence[0]) so fallback filler
            # differs between personas instead of producing near-identical rows.
            _vd_phrase = _persona_relevant_vision_sentence(vision_desc, persona_name)
            if not _vd_phrase:
                _vd_phrase = vision_desc
            _criterion_stub = {
                "safety": "feel safe navigating this street",
                "comfort": "be comfortable using this street",
                "willingness": "choose to use this street",
            }.get(_criterion, f"experience this street's {_criterion}")
            _persona_label = (persona_name or "road user").replace("_", " ").lower()
            result[f] = (
                f"As a {_persona_label}, right now I don't {_criterion_stub} — "
                f"the visible conditions ({_vd_phrase.rstrip('.').lower()}) "
                f"raise concerns I'd need more information to fully assess."
            )
        else:
            result[f] = "Not assessed."
    if no_interventions:
        # No design exists yet — proposed_* fields are intentionally absent
        # rather than set to a placeholder, so report rendering (§05) can tell
        # "not applicable, pre-design" apart from "model failed to answer".
        pass
    elif emit_persona_thoughts:
        _raw_thoughts = (parsed.get("persona_thoughts") or "").strip()
        if _raw_thoughts:
            # Defensive cap — model instructed to stay at <=5 sentences, but
            # truncate rather than trust it blindly, since this text is meant
            # to be a compact skeptic input, not a second full narrative.
            _sentences = re.split(r"(?<=[.!?])\s+", _raw_thoughts)
            result["persona_thoughts"] = " ".join(_sentences[:5]).strip()
        else:
            result["persona_thoughts"] = "Not assessed."
    result["key_concern"] = (parsed.get("key_concern") or "").strip() or "Not assessed."
    result["recommendation"] = (parsed.get("recommendation") or "").strip() or "Not assessed."

    for _f in ("key_concern", "recommendation"):
        _v = result[_f]
        if _v and _v not in ("Not assessed.",):
            _words_in_v = _v.split()
            _looks_truncated = (
                len(_words_in_v) < 6
                or (not _v[-1] in ".!?\"')" and len(_words_in_v[-1]) <= 3)
            )
            if _looks_truncated:
                print(
                    f"  [Persona] {persona_name} ⚠ '{_f}' appears truncated "
                    f"({len(_words_in_v)} words, ends '{_v[-20:]!r}') — "
                    f"marking for retry."
                )
                result[_f] = f"[INCOMPLETE — {_v}]"
    return result

def run_parallel_persona_evaluation(interventions, context_chunks, query="", vision_desc="",
                                    active_personas_filter=None, osm_context="",
                                    no_interventions=False, emit_persona_thoughts=False,
                                    seed_evals=None, cross_section=None):
    # ASSUMPTION (flagged for review): no_interventions/emit_persona_thoughts/
    # seed_evals are optional params, all defaulting to current behavior
    # (False/None) so every EXISTING call site is unaffected unless it opts
    # in. Pass A is expected to call this with no_interventions=True;
    # loop-time eval (the branch that used to request H/M/L, now requests the
    # max-5-sentence persona_thoughts field instead) with
    # emit_persona_thoughts=True; Pass B with
    # seed_evals={persona_name: existing_loop_time_eval_dict} to expand/polish
    # rather than restart, per explicit user instruction.
    ctx = "\n\n".join(
        f"[{(getattr(c, 'metadata', None) or {}).get('source', '?')}]: {c.page_content}"
        for c, _ in context_chunks
    )
    if active_personas_filter:
        active_personas = {
            pname: PERSONAS[pname] for pname in active_personas_filter if pname in PERSONAS
        }
    else:
        active_personas = {
            pname: pinfo for pname, pinfo in PERSONAS.items()
            if is_persona_relevant(pname, vision_desc=vision_desc, query=query,
                                   osm_context=osm_context)
        }
    if "Freight_Driver" in PERSONAS and "Freight_Driver" not in active_personas:
        active_personas["Freight_Driver"] = PERSONAS["Freight_Driver"]
    skipped = sorted(set(PERSONAS) - set(active_personas))
    for pname in skipped:
        print(f"  [Persona] Skipping not-applicable persona for this facility: {pname}")
    results = {}
    _active_fields_fallback = (
        [f for f in PERSONA_NARRATIVE_FIELDS if f.startswith("current_")]
        if no_interventions else PERSONA_NARRATIVE_FIELDS
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(2, len(active_personas))) as executor:
        futures = {
            executor.submit(
                evaluate_persona_holistic, pname, pinfo, interventions, ctx, vision_desc, query,
                no_interventions, emit_persona_thoughts, (seed_evals or {}).get(pname), cross_section,
            ): pname
            for pname, pinfo in active_personas.items()
        }
        for future in concurrent.futures.as_completed(futures):
            pname = futures[future]
            try:
                results[pname] = future.result()
            except Exception as e:
                print(f"  [Persona] {pname} crashed: {e}")
                results[pname] = {"persona": pname, "key_concern": f"Error: {e}", "recommendation": "",
                                  **{f: "Not assessed (error)." for f in _active_fields_fallback}}

    # ── Count successes vs failures for accurate status reporting ──────────
    _n_failed = sum(1 for r in results.values() if _is_failed_persona(r))
    _n_ok = len(results) - _n_failed
    if _n_failed:
        print(f"  [Persona] ⚠ {_n_failed}/{len(results)} persona(s) FAILED evaluation.")
    if _n_ok > 0:
        print(f"  [Persona] ✓ {_n_ok}/{len(results)} persona(s) evaluated successfully.")
    else:
        print(f"  [Persona] ✗ ALL {len(results)} persona(s) failed — results are NOT usable.")

    results = _flag_near_duplicate_personas(results)
    return results


_FAILURE_MARKERS = (
    "Not assessed (error).", "Not assessed.", "Human review required:",
    "[PARSE_FAILED:", "Error:", "Pass A evaluation failed",
    "persona evaluation failed",
)


def _is_failed_persona(persona_eval: dict) -> bool:
    """Return True if this persona evaluation dict represents a crash / error
    output rather than genuine LLM-generated narrative.  Used to:
      1. Skip failed outputs in duplicate detection (they're trivially identical).
      2. Count real vs failed evaluations for accurate status reporting."""
    if not isinstance(persona_eval, dict):
        return True
    _narrative_keys = (
        "current_safety", "current_comfort", "current_willingness",
        "proposed_safety", "proposed_comfort", "proposed_willingness",
        "key_concern", "recommendation",
    )
    filled = 0
    for k in _narrative_keys:
        v = (persona_eval.get(k) or "").strip()
        if not v:
            continue
        if any(v.startswith(m) for m in _FAILURE_MARKERS):
            continue
        filled += 1
    return filled == 0


def _flag_near_duplicate_personas(results: dict, threshold: float = 0.82) -> dict:
    """Stamp a ``duplicate_warning`` on persona rows whose narrative fields are
    near-identical to another persona's. Personas should have distinct concerns;
    high overlap signals boilerplate (e.g. the LLM ignored the persona profile).
    Non-destructive — it surfaces the issue rather than blanking content.

    Failed / crashed persona outputs are skipped entirely — they are trivially
    identical (all empty or all error markers) and flagging them as duplicates
    creates noise that obscures the real problem (the crash itself)."""
    def _toks(text: str) -> set:
        return set(w for w in re.sub(r"[^a-z0-9 ]", " ", (text or "").lower()).split()
                   if len(w) > 3)

    def _overlap(a: str, b: str) -> float:
        ta, tb = _toks(a), _toks(b)
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / len(ta | tb)

    # Filter to only non-failed personas for duplicate comparison
    names = [n for n in results if not _is_failed_persona(results[n])]
    _fields = ("current_safety", "current_comfort", "current_willingness",
               "proposed_safety", "proposed_comfort", "proposed_willingness",
               "key_concern", "recommendation")
    for i, pa in enumerate(names):
        for pb in names[i + 1:]:
            dup_fields = [
                f for f in _fields
                if _overlap(results[pa].get(f, ""), results[pb].get(f, "")) >= threshold
            ]
            if len(dup_fields) >= 3:
                msg = f"near-duplicate of {pb} ({len(dup_fields)} fields)"
                results[pa].setdefault("duplicate_warning", msg)
                results[pb].setdefault("duplicate_warning", f"near-duplicate of {pa} ({len(dup_fields)} fields)")
                print(f"  [Persona] ⚠ {pa} and {pb} produced near-identical content "
                      f"({len(dup_fields)} fields ≥ {threshold:.0%} overlap).")
    return results


def _detect_conflicts(persona_evaluations):
    conflicts = []
    names = list(persona_evaluations.keys())
    for i, pa in enumerate(names):
        for pb in names[i + 1:]:
            text_a = (
                (persona_evaluations[pa].get("recommendation") or "") + " " +
                (persona_evaluations[pa].get("key_concern") or "")
            ).lower()
            text_b = (
                (persona_evaluations[pb].get("recommendation") or "") + " " +
                (persona_evaluations[pb].get("key_concern") or "")
            ).lower()
            for side_a, side_b in _CONFLICT_PAIRS:
                if (any(p in text_a for p in side_a) and any(p in text_b for p in side_b)) or \
                   (any(p in text_a for p in side_b) and any(p in text_b for p in side_a)):
                    topic = next(
                        (p for pair in _CONFLICT_PAIRS for p in pair[0] if p in text_a or p in text_b),
                        "design priority",
                    )
                    conflicts.append({
                        "persona_a": pa,
                        "persona_b": pb,
                        "a_wants": (persona_evaluations[pa].get("recommendation") or
                                    persona_evaluations[pa].get("key_concern") or "").strip(),
                        "b_wants": (persona_evaluations[pb].get("recommendation") or
                                    persona_evaluations[pb].get("key_concern") or "").strip(),
                        "conflict_topic": topic,
                    })
                    break
    return conflicts

def mediate_persona_conflicts(conflicts, interventions, vision_desc="", context_chunks=None):
    if not conflicts:
        return []

    iv_titles = "; ".join(iv.get("title", "") for iv in interventions)
    ctx = ""
    if context_chunks:
        ctx = "\n\n".join(
            f"[{(getattr(c, 'metadata', None) or {}).get('source', '?')}]\n{c.page_content}"
            for c, _ in context_chunks[:4]
        )
    conflict_block = "\n".join(
        f"CONFLICT {i + 1}: {c['persona_a']} vs {c['persona_b']}\n"
        f"  {c['persona_a']} wants: {c['a_wants']}\n"
        f"  {c['persona_b']} wants: {c['b_wants']}\n"
        f"  Topic: {c['conflict_topic']}"
        for i, c in enumerate(conflicts)
    )
    prompt = (
        f"You are a neutral design mediator for a Complete Streets project.\n\n"
        f"DETECTED CONFLICTS between road user groups:\n{conflict_block}\n\n"
        f"EXISTING PROPOSED INTERVENTIONS:\n{iv_titles or '(none yet)'}\n\n"
        + (f"VISION DESCRIPTION:\n{vision_desc}\n\n" if vision_desc else "")
        + (f"RELEVANT STANDARDS:\n{ctx}\n\n" if ctx else "")
        + f"For each conflict produce a CONCRETE design resolution — not a vague compromise.\n"
        f"Good: 'Retain one loading zone on the north block; convert remaining parallel parking "
        f"to a protected bike lane on the south block.'\n"
        f"Bad: 'Balance the needs of cyclists and freight users.'\n\n"
        f"Return ONLY valid JSON (no markdown fences):\n"
        f"{{\"resolutions\": [\n"
        f"  {{\"persona_a\": \"...\", \"persona_b\": \"...\",\n"
        f"    \"conflict_topic\": \"...\",\n"
        f"    \"resolution\": \"concrete design resolution (1-2 sentences)\",\n"
        f"    \"design_implication\": \"specific geometric or allocation change required\"}}\n"
        f"]}}"
    )
    for _attempt in range(2):
        try:
            log_token_usage("mediate_persona_conflicts", prompt, max_context=120000)
            _log_prompt("mediate_persona_conflicts", prompt)
            resp = _llm_text(llm.invoke(prompt))
            parsed = _extract_json_payload(resp)
            if isinstance(parsed, dict):
                resolutions = parsed.get("resolutions", [])
                if isinstance(resolutions, list):
                    return resolutions
            if _attempt == 0:
                print("  [Mediator] conflict resolution returned non-dict; retrying with strict JSON prompt.")
                prompt = prompt + (
                    "\n\nCRITICAL: your previous response could not be parsed as JSON. "
                    "Return ONLY the raw JSON object — no markdown fences, no preamble, "
                    "no trailing commentary. Start with { and end with }."
                )
        except Exception as e:
            if _attempt == 0:
                print(f"  [Mediator] conflict resolution parse failed ({e}); retrying.")
                prompt = prompt + (
                    f"\n\nCRITICAL: your previous response raised a JSON parse error: {e}. "
                    "Return ONLY valid JSON — no markdown fences, no preamble. "
                    "Start with { and end with }."
                )
            else:
                print(f"  [Mediator] conflict resolution failed after retry ({e}); skipping.")
    return []

def run_persona_evaluation_with_negotiation(
    interventions, context_chunks, query="", vision_desc="",
    active_personas_filter=None, osm_context="", no_interventions=False,
):
    # ASSUMPTION (flagged for review): when no_interventions=True (Pass A, doc
    # Phase 3), conflict detection + mediation are skipped entirely rather than
    # run on empty/current-only evaluations. Both exist to resolve disagreements
    # about a PROPOSED design; with no design yet there is nothing to mediate,
    # and running them would just be wasted LLM calls with no useful output.
    persona_evaluations = run_parallel_persona_evaluation(
        interventions, context_chunks, query=query, vision_desc=vision_desc,
        active_personas_filter=active_personas_filter, osm_context=osm_context,
        no_interventions=no_interventions,
    )
    if no_interventions:
        return persona_evaluations, [], []
    conflicts = _detect_conflicts(persona_evaluations)
    if conflicts:
        print(f"  [Mediator] {len(conflicts)} conflict(s): " +
              ", ".join(f"{c['persona_a']}↔{c['persona_b']}" for c in conflicts))
    resolutions = mediate_persona_conflicts(
        conflicts, interventions, vision_desc=vision_desc, context_chunks=context_chunks
    )
    return persona_evaluations, conflicts, resolutions