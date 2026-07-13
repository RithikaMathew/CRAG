import json
import os
import re
from typing import Any, Dict, List, Optional

from dual_core import llm, log_token_usage, full_crag_retrieve
from dual_retrieval import _extract_json_payload, _llm_text
from prompt_logger import _log_prompt

from dual_hitl_issues import (
    EVIDENCE_CONFIDENCE_BLOCK,
)
from .feasibility import (
    _alternative_from_interventions,
    _clamp_normalize_and_check_feasibility,
    _xs_from_option_a,
    _xs_is_reclaimable,
)

# Module-level set tracking sources already assigned to any alternative in this
# pipeline run.  Reset by calling reset_rag_diversity_cache() at pipeline start
# (e.g. in runner.py before the loop begins).
_USED_RAG_SOURCES: set = set()

# Matches metric dimensions in design_specs free text, e.g.:
#   "1.52 m (5 ft)"  →  "5 ft"
#   "3.96 m (13 ft)" →  "13 ft"
#   "3.5 m"          →  "11.5 ft"   (bare metric, no ft equivalent given)
_METRIC_WITH_FT_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*m\s*\((\d+(?:\.\d+)?)\s*ft\)", re.I
)
_BARE_METRIC_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*m\b(?!\s*\()", re.I
)


def _normalize_design_specs_to_ft(text: str) -> str:
    """Convert all metric dimensions in a design_specs string to feet-only.

    Handles two patterns:
      • "X m (Y ft)"  — drops the metric prefix, keeps the ft value
      • bare "X m"    — converts to nearest 0.1 ft and appends 'ft'
    Result uses feet throughout, matching every other alternative's format.
    """
    if not text:
        return text
    # First replace "X m (Y ft)" → "Y ft" (keep the already-stated ft value)
    text_out = _METRIC_WITH_FT_RE.sub(lambda m: f"{m.group(2)} ft", text)
    # Then replace bare "X m" → converted ft value
    def _to_ft(m):
        try:
            return f"{round(float(m.group(1)) * 3.28084, 1)} ft"
        except (TypeError, ValueError):
            return m.group(0)
    text_out = _BARE_METRIC_RE.sub(_to_ft, text_out)
    if text_out != text:
        print(
            f"  [UnitNorm] ⚠ design_specs had mixed/metric units — normalized to ft-only.\n"
            f"    Before: {text!r}\n"
            f"    After:  {text_out!r}"
        )
    return text_out


def reset_rag_diversity_cache() -> None:
    """Clear the cross-alternative RAG deduplication cache.
    Call once per pipeline run before alternatives generation begins."""
    global _USED_RAG_SOURCES
    _USED_RAG_SOURCES = set()


def _retrieve_rag_sources_for_alternative(alt: dict, vision_desc: str = "") -> list:
    """Run a targeted RAG retrieval for a specific alternative and return
    a deduplicated list of real source filenames from the corpus.

    Query is built from the alternative's name + design_specs + emphasis so
    the retrieval is specific to what this alternative is actually proposing,
    not the generic corridor query used at ideation time.
    """
    _rag_on = os.environ.get("RAG_ENABLED", "1").strip() == "1"
    if not _rag_on:
        return []
    name = (alt.get("name") or "").strip()

    # Build a query that targets what's UNIQUE about this alternative, not the
    # shared name/emphasis text that's nearly identical across all alternatives.
    # Priority: (1) the design_specs concrete specs, (2) the rationale's
    # standard-referenced claims, (3) name as a fallback anchor.
    design_specs = (alt.get("design_specs") or "").strip()
    rationale = (alt.get("rationale") or "").strip()
    emphasis = (alt.get("emphasis") or "").strip()
    tradeoffs = (alt.get("tradeoffs") or "").strip()

    # Extract facility/dimension tokens from design_specs — these are the most
    # retrieval-discriminating signals (e.g. "6ft protected bike lane" vs
    # "12ft sidewalk with furnishing zone").
    _spec_tokens = re.findall(
        r"[\w\-]+ (?:lane|sidewalk|cycle track|bike|pedestrian|median|buffer|"
        r"parking|transit|curb|refuge|signal|crossing|ramp)[\w\s,]*|"
        r"\d+[\.\d]*\s*(?:ft|m)\b",
        design_specs, re.I
    )
    _spec_anchor = " ".join(_spec_tokens[:12]) if _spec_tokens else design_specs[:200]

    # Pull standard-citation tokens from rationale (NACTO, AASHTO §X, etc.)
    _standard_tokens = re.findall(
        r"(?:NACTO|AASHTO|MUTCD|PROWAG|FDOT|ITE|ADA)[\s\w,\.§\-]*",
        rationale, re.I
    )
    _standard_anchor = " ".join(_standard_tokens[:4]) if _standard_tokens else ""

    # Compose query: unique design move first, then standard refs, then name
    query_parts = [p for p in [_spec_anchor, _standard_anchor, tradeoffs[:120], name] if p]
    if not query_parts:
        return []
    query = " ".join(query_parts)[:450]

    try:
        _, chunks, _ = full_crag_retrieve(
            query, k=8, vision_desc=vision_desc, allow_web_fallback=False
        )
        print(f"  [Retrieval:Mediator:{query[:40]}] {len(chunks or [])} chunks")
        for _c, _score in (chunks or [])[:8]:
            _src = (_c.metadata or {}).get("source", "?")
            _page = (_c.metadata or {}).get("page", "?")
            _snip = (_c.page_content or "").replace("\n", " ")[:120]
            print(f"    [{_score:.3f}] {_src} p.{_page}: {_snip}...")
        sources = []
        seen_local: set = set()
        for c, _score in (chunks or [])[:8]:
            src = (c.metadata or {}).get("source", "")
            if not src or src in seen_local:
                continue
            seen_local.add(src)
            # Prefer sources not yet assigned to another alternative this run;
            # fall back to them only if we haven't found 3 fresh ones yet.
            if src not in _USED_RAG_SOURCES:
                sources.append(src)
                _USED_RAG_SOURCES.add(src)
            if len(sources) >= 3:
                break

        # If we couldn't find 3 fresh sources, backfill with already-used ones
        if len(sources) < 2:
            for c, _score in (chunks or [])[:8]:
                src = (c.metadata or {}).get("source", "")
                if src and src not in {s for s in sources}:
                    sources.append(src)
                if len(sources) >= 3:
                    break

        if sources:
            print(f"  [MediatorRAG] '{name}': {len(sources)} source(s): {sources}")
        return sources
    except Exception as e:
        print(f"  [MediatorRAG] RAG retrieval failed for '{name}': {e}")
        return ["__RAG_FAILED__"]


def run_mediator(
    current_alternative: dict,
    skeptic_result: dict,
    clarification_answers: dict = None,
    vision_desc: str = "",
    typology: str = "",
    xsec_context: str = "",
    row_ft: float = None,
    prior_names: list = None,
    persona_evals: dict = None,
    persona_evals_history: list = None,
    oneway: bool = False,
    correction_memory: list = None,
    row_validation_feedback: str = "",
) -> dict:
    """Generate next alternative addressing skeptic attacks.

    oneway: True when the corridor is confirmed one-way (OSM or HITL). When True,
        the hard one-way constraint block is injected regardless of xsec_context
        content — this replaces the fragile string-scan check (P0 fix).

    row_ft / row_validation_feedback are accepted for caller compatibility but
    no longer drive any ROW arithmetic — there is no ROW budget constraint or
    width-balancing requirement placed on the mediator's output.
    """
    attacks = skeptic_result.get("attacks") or []
    _prior_block = ""
    if prior_names:
        _prior_block = (
            f"\nALREADY GENERATED ALTERNATIVES (your output MUST be spatially distinct "
            f"from all of these — different design PHILOSOPHY and structural approach, "
            f"NOT a minor tweak on the same template):\n"
            + "\n".join(f"  - {n}" for n in prior_names) + "\n"
            "Each new alternative must represent a distinct strategy emerging from corridor "
            "context (e.g. pedestrian priority, bike priority, transit priority, curbside "
            "access, shared street) — not width permutations of the same layout.\n"
        )

    _design_guidance = (
        "\nCROSS-SECTION SPATIAL ORDER — MANDATORY:\n"
        "Elements in your cross_section list MUST follow logical street geometry from "
        "left edge to right edge. The canonical outward-to-center order on each side is:\n"
        "  sidewalk/realm → parking/loading → buffer → bike/cycle facility → travel lanes\n"
        "Center elements (median, refuge island, turn pocket, roundabout) go between the "
        "two travel lane groups. Buffers ALWAYS sit between a bike facility and the "
        "adjacent parking or travel lane — never between parking and a bike lane that "
        "is itself adjacent to travel lanes. If your design omits an element type, skip "
        "it — do not insert a placeholder. Use your knowledge of street design to "
        "determine the correct spatial sequence for any facility type not listed above "
        "(e.g. flex zones, shared paths, bus lanes, curbside access zones).\n"
        "\nELEMENT LABEL GUIDANCE:\n"
        "Use short, plain-English labels for cross_section elements (1-3 words). "
        "Examples: 'sidewalk', 'bike lane', 'travel lane', 'parking lane', 'buffer', "
        "'median', 'bus lane', 'flex zone', 'roundabout', 'refuge island'. "
        "Do NOT use compound snake_case labels like 'unchanged_existing_row' or "
        "'dedicated_bus_lane_existing' — the renderer derives abbreviations from your "
        "labels and snake_case compounds produce unreadable diagram cells.\n"
    )

    _oneway_constraint = ""
    # Use the explicit oneway bool (P0 fix) — replaces the fragile
    # `"one-way: True" in xsec_context` string scan that missed when
    # xsec_context used different capitalisation or was empty.
    if oneway or "one-way: True" in (xsec_context or "") or "one-way: true" in (xsec_context or "").lower():
        _lane_note = ""
        _lc_m = re.search(r"OSM lanes:\s*(\d+)", xsec_context or "")
        if _lc_m:
            _lane_note = (
                f"This road also has {_lc_m.group(1)} through lanes (OSM authoritative) — "
                f"unless explicitly removed by this alternative, preserve that count.\n"
                f"CRITICAL: Your cross_section list MUST contain exactly the number of "
                f"travel_lane elements stated in your description. If your description says "
                f"'2 travel lanes', include exactly 2 travel lane elements. If it says "
                f"'4 travel lanes', include exactly 4. Mismatches between description and "
                f"cross_section elements are invalid.\n"
            )
        _oneway_constraint = (
            "\n⛔ ONE-WAY ROAD — NON-NEGOTIABLE HARD CONSTRAINT:\n"
            "This road carries traffic in ONE DIRECTION ONLY. Your next_alternative MUST NOT:\n"
            "  • introduce a centre median, refuge island, or any element whose purpose is to\n"
            "    separate or manage OPPOSING traffic flows;\n"
            "  • imply two-way operation in cross_section labels, descriptions, or design_specs;\n"
            "  • reverse, split, or add an 'opposing'/'oncoming' lane;\n"
            "  • include a left_protected_bike_lane (or left_bike_lane / left_cycle_track) as a\n"
            "    unidirectional facility — this would require cyclists to ride AGAINST traffic.\n"
            "    If a left-side cycling facility is desired, it MUST be a two-way protected bike\n"
            "    lane (2-way PBL) explicitly labelled as such and sized ≥10 ft / 3.05 m;\n"
            "  • add through_lane_3, through_lane_4, or any additional carriageway lanes beyond\n"
            "    what the OSM lane count confirms — phantom lanes are invalid;\n"
            "  • use right_travel_lane_*, right_through_lane_*, or right_carriageway_lane_* labels —\n"
            "    on a one-way road all travel lanes flow the same direction; label them\n"
            "    left_travel_lane_* or unprefixed travel_lane_* only.\n"
            "Valid moves on a one-way road include: lane reduction (reclaiming width for bike\n"
            "lanes, sidewalks, parking, transit), buffer/parking reallocation, and pedestrian\n"
            "realm improvements on either side — all flowing the SAME direction.\n"
            "If a skeptic attack seems to call for a median or refuge island, resolve it with a\n"
            "same-direction alternative (e.g. protected bike lane, curb extension) instead —\n"
            "do NOT violate this constraint to satisfy the attack.\n"
            + _lane_note
        )

    _persona_block = ""
    if persona_evals:
        _plines = []
        for pname, pdata in persona_evals.items():
            edits = (pdata.get("edits") or [])[:2]
            objs = (pdata.get("objections") or [])[:2]
            if edits or objs:
                _plines.append(f"  [{pname}] edits: {edits}  objections: {objs}")
        if _plines:
            _persona_block = (
                "\nPERSONA FEEDBACK (incorporate where it resolves attacks or adds stakeholder value):\n"
                + "\n".join(_plines) + "\n"
            )

    _persona_history_block = ""
    if persona_evals_history:
        _hlines = []
        for _entry in persona_evals_history[-3:]:
            _rnd = _entry.get("round")
            _alt_name = _entry.get("alternative")
            for pname, pdata in (_entry.get("evals") or {}).items():
                _sig = (
                    pdata.get("objections")
                    or pdata.get("persona_thoughts")
                    or pdata.get("key_concern")
                )
                if not _sig:
                    continue
                if isinstance(_sig, list):
                    _sig = "; ".join(str(s) for s in _sig[:2])
                _hlines.append(f"  Round {_rnd} ({_alt_name}) [{pname}]: {_sig}")
        if _hlines:
            _persona_history_block = (
                "\nPERSONA REACTION HISTORY (prior rounds — track what's already been\n"
                "raised across the loop, don't just react to this round in isolation):\n"
                + "\n".join(_hlines) + "\n"
            )

    _current_iv_count = len(current_alternative.get("interventions") or [])
    _iv_titles = [iv.get("title", "?") for iv in (current_alternative.get("interventions") or [])]

    _facts_block = ""
    if correction_memory:
        _facts_block = (
            "CONFIRMED FACTS (human-verified — treat as ground truth,\n"
            "do not contradict these under any circumstances):\n"
            + "\n".join(f"  • {m}" for m in correction_memory)
            + "\n\n"
        )

    prompt = (
        _facts_block
        + EVIDENCE_CONFIDENCE_BLOCK
        + "\n"
        + (row_validation_feedback or "")
        + "You are a Complete Streets mediator. Generate the NEXT design alternative that "
        "specifically addresses the skeptic's attacks — not a fresh design from scratch.\n"
        "Never average conflicts — pick a side and justify. Document which attacks you resolve "
        "and which trade-offs you accept.\n\n"
        "CHANGE 4 — ORTHOGONALITY RULE:\n"
        "This alternative MUST use the SAME element-type inventory as the FIXED\n"
        "ELEMENT INVENTORY listed below (and as used by prior alternatives) — do\n"
        "not invent new element types or drop existing ones, EXCEPT as the explicit\n"
        "core tradeoff of this alternative (e.g. 'no bike lane on either side' is a\n"
        "valid tradeoff if framed that way, but silently dropping a sidewalk is not).\n"
        "Vary 1-2 SPATIAL AXES from prior alternatives — e.g.:\n"
        "  - through lane count: reduce (road diet) / maintain / consolidate\n"
        "    A road diet is a VALID and ENCOURAGED move — removing a through lane\n"
        "    reclaims space for bikes, pedestrians, or transit. This is NOT dropping\n"
        "    an element — it is a structural reallocation. Mark the removed lane\n"
        "    action: 'remove' in cross_section_changes, and mark whichever elements\n"
        "    gain space as action: 'add' or 'widen' explicitly.\n"
        "  - bike facility: absent / one-way only / two one-way lanes / widened\n"
        "  - pedestrian realm (sidewalk + furnishing/tree zone): narrow / medium / wide\n"
        "  - curb-access lane: one side / both sides / none\n"
        "  - parking: full / reduced / removed (one or both sides)\n"
        "Identify the top spatial constraint in the current alternative and RELAX A\n"
        "DIFFERENT axis than prior alternatives did. If two alternatives would produce\n"
        "the same element/action composition, they are the same alternative — vary a\n"
        "different axis instead.\n"
        "At least one alternative across the set SHOULD attempt a lane reduction if\n"
        "the road has more lanes than needed for its land use context.\n"
        "Name this alternative after its DESIGN PHILOSOPHY, not a letter:\n"
        "  ✅ 'Parking-to-Bike Conversion'  ✅ 'Lane Reduction with Transit Priority'\n"
        "  ❌ 'Option B — Enhanced Safety with Optimized Flow'\n\n"
        f"CURRENT ALTERNATIVE has {_current_iv_count} interventions: {_iv_titles}\n"
        f"CURRENT ALTERNATIVE (full):\n{json.dumps(current_alternative, indent=2)}\n\n"
        f"SKEPTIC ATTACKS:\n{json.dumps(attacks, indent=2)}\n\n"
        f"CLARIFICATIONS: {json.dumps(clarification_answers or {}, indent=2)}\n\n"
        f"VISION (truncated): {(vision_desc or '')}\n"
        f"TYPOLOGY: {typology}\n"
        f"{xsec_context}\n"
        f"{_prior_block}"
        f"{_persona_block}"
        f"{_persona_history_block}"
        f"{_design_guidance}"
        f"{_oneway_constraint}\n"
        "PARKING REMOVAL GATE — applies any time this alternative removes or converts a parking lane:\n"
        "  • State what visual evidence confirms the parking exists in the vision description.\n"
        "  • Acknowledge that utilization and loading demand cannot be confirmed from a photograph.\n"
        "  • Add to 'tradeoffs': the specific stakeholder impact (e.g. 'removes N on-street spaces;\n"
        "    requires utilization study and coordination with city parking department and adjacent\n"
        "    commercial tenants before implementation').\n"
        "  • Do NOT present parking removal as a cost-free space gain — it is a contested tradeoff\n"
        "    that requires its own justification independent of the bike/sidewalk benefit.\n\n"
        "CRITICAL — INTERVENTIONS FIELD COMPLETENESS:\n"
        f"The \"interventions\" field in next_alternative MUST contain ALL {_current_iv_count} "
        "interventions from CURRENT ALTERNATIVE (copied verbatim), with your edits applied "
        "in-place to the ones affected by this round's changes. You may ADD new intervention "
        "objects or REMOVE ones rendered obsolete by your tradeoff, but do NOT drop "
        "interventions simply because they're unchanged — copy them through unmodified. "
        f"The output list length should be approximately {_current_iv_count} "
        "(±1-2 for additions/removals), NOT a short list of only the changed items.\n\n"
        "RAG EVIDENCE SYNTHESIS RULE:\n"
        "  Use RAG evidence to justify your design choices in your own words.\n"
        "  Do NOT reproduce raw source text or chunk excerpts in rationale fields.\n"
        "  Cite sources with [SourceName, p.X] tags only when referencing standards.\n\n"
        "RAG SOURCES ANTI-FABRICATION RULE:\n"
        "  Set 'rag_sources' to an empty list []. Do NOT invent or guess document names\n"
        "  (e.g. 'Austin Complete Streets Guidelines', 'NACTO Urban Street Design Guide').\n"
        "  Real source filenames are attached by the pipeline after retrieval — anything\n"
        "  you put here will be overwritten or flagged as hallucinated if it does not\n"
        "  match the actual corpus. Leave it empty.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "next_alternative": {\n'
        '    "name": "Philosophy-based name (NOT Option X — ...)",\n'
        '    "description": "what spatial tradeoff this alternative makes vs the others",\n'
        '    "emphasis": "one sentence naming the specific user groups that gain space and the specific groups that lose it (e.g. \'Cyclists and pedestrians gain protected space; delivery drivers lose a parking lane\') — do NOT repeat the rationale here",\n'
        '    "design_specs": "semicolon-separated key design specs in FEET ONLY — no metres (e.g. \'2 travel lanes at 11ft; protected bike lane 6ft; sidewalk 12ft; asphalt surface\')",\n'
        '    "rag_sources": [],\n'
        '    "rationale": "one sentence explaining WHY this spatial tradeoff is the right policy choice for this specific road context — do NOT restate which groups gain/lose (that is emphasis); focus on the policy justification",\n'
        '    "tradeoffs": "what is explicitly sacrificed (parking? lanes? trees?)",\n'
        f'    "interventions": [ ALL ~{_current_iv_count} intervention objects from current, edited/added/removed as needed ],\n'
        '    "cross_section_changes": [{"label": "...", "action": "add"|"remove"|"widen"|"narrow"|"unchanged"}, ...one entry per element in the existing cross-section, left-to-right, reflecting this alternative\'s changes]\n'
        "  },\n"
        '  "attacks_resolved": [\n'
        '    {"attack": "VERBATIM text of the skeptic attack from SKEPTIC ATTACKS above", '
        '"resolution": "specific change made that resolves it"}\n'
        "  ],\n"
        '  "accepted_tradeoffs": ["we accept reduced transit speed because...", ...]\n'
        "}"
    )
    log_token_usage("mediator_agent", prompt, max_context=120000)
    _log_prompt("mediator_agent", prompt)
    default = {
        "next_alternative": None,
        "attacks_resolved": [],
        "accepted_tradeoffs": [],
    }

    def _repair_interventions(next_alt: dict, current_ivs: list) -> None:
        """In-place: merge truncated interventions list with current alternative's
        full list so unchanged interventions are never silently dropped.
        Also raises a warning when the interventions key is missing entirely —
        previously this caused a silent fallback to current's interventions that
        made Alt 2 geometry identical to Alt 1 (root cause of identical skeptic attacks).
        """
        next_ivs = next_alt.get("interventions")
        if not isinstance(next_ivs, list):
            print(
                "  [Mediator] ⚠ next_alternative missing 'interventions' key — "
                "inheriting current alternative's full intervention list. "
                "This is a mediator output quality failure; the cross-section "
                "may not reflect the stated spatial tradeoff."
            )
            next_alt["interventions"] = list(current_ivs)
            return

        _repair_threshold = max(int(len(current_ivs) * 0.75), 1)
        if current_ivs and len(next_ivs) < _repair_threshold:
            print(
                f"  [Mediator] interventions list truncated "
                f"({len(next_ivs)} of {len(current_ivs)}) — merging with current."
            )

            def _content_key(iv: dict) -> str:
                desc = (iv.get("description") or "").strip().lower()
                if desc:
                    return f"desc:{desc}"
                _stable = {
                    k: v for k, v in iv.items()
                    if k not in ("id",) and isinstance(v, (str, int, float, bool, type(None)))
                }
                return "content:" + repr(sorted(_stable.items()))

            by_id: dict = {}
            by_title: dict = {}
            for iv in current_ivs:
                if not isinstance(iv, dict):
                    continue
                _ckey = iv.get("id") or iv.get("title") or _content_key(iv)
                by_id[_ckey] = iv
                if iv.get("title"):
                    by_title[iv["title"]] = _ckey
            for iv in next_ivs:
                if not isinstance(iv, dict):
                    continue
                _iv_id = iv.get("id")
                _iv_title = iv.get("title")
                if _iv_id and _iv_id in by_id:
                    by_id[_iv_id] = iv
                elif _iv_title and _iv_title in by_title:
                    by_id[by_title[_iv_title]] = iv
                else:
                    _key = _iv_id or _iv_title or _content_key(iv)
                    by_id[_key] = iv
                    if _iv_title:
                        by_title[_iv_title] = _key
            next_alt["interventions"] = list(by_id.values())

    _active_prompt = prompt
    for _attempt in range(2):
        try:
            parsed = _extract_json_payload(_llm_text(llm.invoke(_active_prompt)))
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            default.update(parsed)
            next_alt = default.get("next_alternative")
            if isinstance(next_alt, dict):
                _repair_interventions(next_alt, current_alternative.get("interventions") or [])
            break
        except Exception as e:
            if _attempt == 0:
                print(f"  [Mediator] parse failed ({e}); retrying with strict JSON instruction.")
                _active_prompt = _active_prompt + (
                    f"\n\nCRITICAL: your previous response raised a JSON parse error: {e}. "
                    "Return ONLY valid JSON — no markdown fences, no prose preamble. "
                    "The response MUST start with { and end with }. "
                    "The next_alternative object MUST include an 'interventions' key "
                    "containing the full list of intervention objects."
                )
            else:
                print(f"  [Mediator] failed after retry ({e})")

    # ── Post-LLM: normalize units + retrieve real RAG sources ─────────────
    _next_alt = default.get("next_alternative")
    if isinstance(_next_alt, dict):
        # Normalize design_specs to ft-only — LLM sometimes emits mixed units
        # (e.g. "1.52 m (5 ft)") even when prompted with ft examples.
        if _next_alt.get("design_specs"):
            _next_alt["design_specs"] = _normalize_design_specs_to_ft(_next_alt["design_specs"])
        _raw_sources = _retrieve_rag_sources_for_alternative(_next_alt, vision_desc=vision_desc)
        _next_alt["rag_sources"] = [s for s in _raw_sources if s != "__RAG_FAILED__"]

    return default


def run_mediator_critique(
    concept: dict,
    skeptic_result: dict,
    clarification_answers: dict = None,
    vision_desc: str = "",
    typology: str = "",
    target_philosophy: dict = None,
    xsec_context: str = "",
    oneway: bool = False,
    correction_memory: list = None,
) -> dict:
    """Critique-only mode: judge whether `concept` (a Gemini-generated concept —
    name/description/design_specs/rationale/tradeoffs text, NOT a full alternative
    with interventions/cross_section) resolves the skeptic's attacks, without
    generating a next design.

    This exists because gemini_loop.py's per-round loop (Gemini generates the
    concept; Qwen critiques it; Gemini reads the critique for the next concept)
    was calling run_mediator() just to get attacks_resolved/accepted_tradeoffs —
    paying for a full next_alternative generation (cross_section, interventions,
    design_specs, RAG retrieval, unit normalization, intervention repair) whose
    output was thrown away. This function skips all of that: no next_alternative
    is requested from the LLM, and there is no post-LLM RAG/normalization pass
    because there's no alternative dict to attach it to.

    Returns:
        {
          "attacks_resolved": [{"attack": ..., "resolution": ..., "status": "resolved"|"partial"|"unresolved"}],
          "unresolved_from_history": [...],
          "accepted_tradeoffs": [...],
          "critique_summary": "2-3 sentences, suitable for feeding into the next round's
                                Gemini concept-generation prompt",
        }
    """
    attacks = skeptic_result.get("attacks") or []

    _oneway_note = ""
    if oneway:
        _oneway_note = (
            "\nNOTE: this corridor is ONE-WAY. If the concept introduces a median, "
            "refuge island, opposing/oncoming lane, or a unidirectional left-side "
            "bike facility, flag that as an unresolved/failed attack regardless of "
            "what the skeptic actually attacked — it's an independent hard violation.\n"
        )

    _facts_block = ""
    if correction_memory:
        _facts_block = (
            "CONFIRMED FACTS (human-verified — treat as ground truth,\n"
            "do not contradict these under any circumstances):\n"
            + "\n".join(f"  • {m}" for m in correction_memory)
            + "\n\n"
        )

    _concept_text = (
        f"Name: {concept.get('name', '')}\n"
        f"Description: {concept.get('description', '')}\n"
        f"Design specs: {concept.get('design_specs', '')}\n"
        f"Rationale: {concept.get('rationale', '')}\n"
        f"Tradeoffs: {concept.get('tradeoffs', '')}\n"
    )

    # Reuse the existing retrieval helper (already builds a query from
    # design_specs/rationale/tradeoffs and dedupes sources across this run)
    # so any design_suggestions the mediator proposes can cite a real source
    # instead of being an unsupported opinion.
    _mediator_sources = []
    try:
        _mediator_sources = _retrieve_rag_sources_for_alternative(concept, vision_desc=vision_desc)
    except Exception as e:
        print(f"  [MediatorCritique] source retrieval failed ({e}) — proceeding without citations.")
    _sources_block = ""
    if _mediator_sources:
        _sources_block = (
            "\nAVAILABLE SOURCES (cite by name in design_suggestions where relevant, "
            "e.g. '[source: NACTO Urban Bikeway Design Guide]' — only cite a source if "
            "it actually supports the specific suggestion, do not cite decoratively):\n"
            + "\n".join(f"  - {s}" for s in _mediator_sources)
            + "\n"
        )

    _philosophy_block = ""
    if target_philosophy:
        _philosophy_block = (
            f"\nASSIGNED PHILOSOPHY: {target_philosophy.get('name', 'Unknown')}\n"
            f"OBJECTIVE: {target_philosophy.get('objective', 'Unknown')}\n"
        )

    prompt = (
        _facts_block
        + "You are a Complete Streets mediator acting as a constraint-aware EDITOR.\n"
        "A separate model already produced the concept below. Your job is to address the "
        "skeptic's attacks and output textual design tweaks/suggestions to fix those attacks. "
        "CRITICALLY: You must PRESERVE the concept's ASSIGNED PHILOSOPHY. Do not attempt "
        "to 'balance everything out' or revert the design back to a generic Complete Street. "
        "If the skeptic attacked an intentional trade-off required by the philosophy, ignore "
        "the attack. Only fix genuine engineering, operational, or safety violations.\n\n"
        f"CONCEPT BEING EVALUATED:\n{_concept_text}\n"
        f"{_philosophy_block}\n"
        f"SKEPTIC ATTACKS:\n{json.dumps(attacks, indent=2)}\n\n"
        f"CLARIFICATIONS: {json.dumps(clarification_answers or {}, indent=2)}\n\n"
        f"VISION (truncated): {(vision_desc or '')}\n"
        f"TYPOLOGY: {typology}\n"
        f"{xsec_context}\n"
        f"{_oneway_note}\n"
        f"{_sources_block}"
        "Return ONLY valid JSON. Provide 'design_suggestions' as text that will be appended "
        "to the concept's design_specs to fix the valid attacks without changing the base "
        "philosophy. Do not return cross_section or interventions.\n"
        "{\n"
        '  "attacks_resolved": [\n'
        '    {"attack": "VERBATIM text of the skeptic attack", '
        '"resolution": "what in the concept resolves it, or empty if unresolved", '
        '"status": "resolved" | "partial" | "unresolved"}\n'
        "  ],\n"
        '  "design_suggestions": "Add loading zones at the corners, provide vertical separators...",\n'
        '  "sources_cited": ["exact source name from AVAILABLE SOURCES above, only if actually used"],\n'
        '  "accepted_tradeoffs": ["trade-offs implied by this concept"],\n'
        '  "critique_summary": "2-3 sentences a downstream concept-generation prompt '
        'can use as feedback for the next round"\n'
        "}\n"
        "IMPORTANT: \"attack\" fields must be copied VERBATIM from SKEPTIC ATTACKS above. "
        "\"sources_cited\" must ONLY contain names copied verbatim from AVAILABLE SOURCES "
        "above — never invent or paraphrase a source name."
    )
    log_token_usage("mediator_critique_only", prompt, max_context=120000)
    _log_prompt("mediator_critique_only", prompt)

    default = {
        "attacks_resolved": [],
        "design_suggestions": "",
        "sources_cited": [],
        "accepted_tradeoffs": [],
        "critique_summary": ""
    }

    _active_prompt = prompt
    for _attempt in range(2):
        try:
            parsed = _extract_json_payload(_llm_text(llm.invoke(_active_prompt)))
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")
            default.update(parsed)
            # Guard against hallucinated citations: only keep sources that were
            # actually offered to the LLM in AVAILABLE SOURCES.
            _valid_sources = set(_mediator_sources)
            default["sources_cited"] = [
                s for s in (default.get("sources_cited") or [])
                if isinstance(s, str) and s in _valid_sources
            ]
            break
        except Exception as e:
            if _attempt == 0:
                print(f"  [MediatorCritique] parse failed ({e}); retrying with strict JSON instruction.")
                _active_prompt = _active_prompt + (
                    f"\n\nCRITICAL: your previous response raised a JSON parse error: {e}. "
                    "Return ONLY valid JSON — no markdown fences, no prose preamble. "
                    "The response MUST start with { and end with }."
                )
            else:
                print(f"  [MediatorCritique] failed after retry ({e})")
                raise RuntimeError(
                    f"MediatorCritique failed to produce a critique after retry "
                    f"for concept '{concept.get('name', '?')}': {e}"
                )

    return default


def _cross_section_signature(cross_section_changes: list) -> tuple:
    """Coarse structural signature of a cross-section changes list:
    (canonical label, action) pair counts. Used to detect whether an
    alternative is architecturally different from its predecessor — a
    different element set, or a different action on the same element
    (e.g. 'widen' vs 'add' vs 'remove'). There is no width to bucket
    anymore, so this signature IS the diversity signal, not an
    approximation of a width-based one.
    """
    sig = {}
    for el in cross_section_changes or []:
        label = (el.get("label") or "").strip().lower()
        key = re.sub(r"\s*\d+\s*$", "", label).strip()
        key = re.sub(r"\s+", " ", key)
        action = (el.get("action") or "").strip().lower()
        sig_key = f"{key}::{action}"
        sig[sig_key] = sig.get(sig_key, 0) + 1
    return tuple(sorted(sig.items()))


def _cross_section_structurally_different(prev_xs: list, new_xs: list) -> bool:
    """True if the element/action composition changed (element added,
    removed, or its action changed vs the predecessor) — this is now the
    ONLY diversity signal available, since there is no width to compare
    within an unchanged element set."""
    return _cross_section_signature(prev_xs) != _cross_section_signature(new_xs)


def _run_exploratory_mediator(
    option_a: dict,
    vision_desc: str,
    typology: str,
    clarification_answers: dict,
    xsec_context: str,
    row_ft: float,
    oneway: bool,
    prior_names: list,
    relax_target: str = None,
    persona_eval_fn=None,
    persona_evals_history: list = None,
) -> dict | None:
    """Generate one additional alternative via the mediator in "exploration
    mode" — used by the post-loop diversity guard when the main loop converged
    on Option A alone.

    Unlike a fresh design-from-scratch, this frames the request as: "explore
    a different point in the design space by relaxing `relax_target` (a
    cross-section element actually present in Option A)." relax_target is
    derived dynamically from option_a's own cross-section by the caller, so
    no street-specific or hardcoded element names are introduced here.

    Returns a built alternative dict, or None if generation fails.
    """
    persona_evals: dict = {}
    if persona_eval_fn is not None:
        try:
            persona_evals = persona_eval_fn(option_a) or {}
        except Exception:
            persona_evals = {}

    if relax_target:
        _explore_attack = (
            f"This option keeps '{relax_target}' unchanged. Explore a "
            f"genuinely different spatial tradeoff by narrowing or removing "
            f"'{relax_target}' and reallocating that space to whichever "
            f"element would most improve safety or comfort for the user "
            f"groups represented in the persona feedback below. "
            f"Mark '{relax_target}' with action 'narrow' or "
            f"'remove' and the beneficiary element(s) with 'add' or 'widen'."
        )
    else:
        _explore_attack = (
            "Explore a genuinely different spatial tradeoff than this option, "
            "narrowing or removing a non-pedestrian/cycling element and "
            "reallocating that space toward whichever improvement would most "
            "benefit the user groups represented in the persona feedback below."
        )

    _exploration_skeptic_result = {
        "attacks": [_explore_attack],
        "satisfied": False,
        "unresolved_from_history": [],
    }

    mediator = run_mediator(
        option_a, _exploration_skeptic_result,
        clarification_answers, vision_desc, typology,
        xsec_context=xsec_context,
        row_ft=row_ft,
        prior_names=prior_names,
        persona_evals=persona_evals,
        persona_evals_history=persona_evals_history,
        oneway=oneway,
    )
    next_alt = mediator.get("next_alternative")
    if not isinstance(next_alt, dict):
        return None

    next_alt.setdefault("name", "Alternative Allocation")
    _generic = re.match(r"^Option\s+[A-E]\s*[—\-]", next_alt.get("name", ""))
    if _generic:
        next_alt["name"] = "Alternative Allocation"

    _attacks_resolved_raw = mediator.get("attacks_resolved") or []
    _resolved_texts = []
    for item in _attacks_resolved_raw:
        if isinstance(item, dict):
            _resolved_texts.append(item.get("resolution") or item.get("attack", ""))
        elif isinstance(item, str):
            _resolved_texts.append(item)

    next_alt.setdefault("emphasis", _resolved_texts[0] if _resolved_texts else "Alternative spatial allocation")
    next_alt.setdefault(
        "tradeoffs",
        "; ".join(mediator.get("accepted_tradeoffs") or []) or "Residual trade-offs accepted.",
    )

    next_ivs = next_alt.get("interventions") or (option_a.get("interventions") or [])
    next_ivs, _, _, _ = _clamp_normalize_and_check_feasibility(
        next_ivs, next_alt, oneway, row_ft,
    )

    built = _alternative_from_interventions(
        next_alt.get("name"),
        next_alt.get("emphasis", ""),
        next_alt.get("tradeoffs", ""),
        next_ivs,
        resolves_from=option_a.get("name"),
        description=next_alt.get("description", ""),
        design_specs=_normalize_design_specs_to_ft(next_alt.get("design_specs", "")),
        rag_sources=[s for s in _retrieve_rag_sources_for_alternative(next_alt, vision_desc=vision_desc)
                     if s != "__RAG_FAILED__"],
        rationale=next_alt.get("rationale", ""),
        oneway=oneway,
    )
    built["attacks_resolved"] = _resolved_texts
    built["accepted_tradeoffs"] = mediator.get("accepted_tradeoffs") or []
    return built