import concurrent.futures
import json
import os
import re

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text

from .definition import PERSONAS, DESIGN_DIMENSIONS
from .rules import _load_judge_rules, _load_pattern_rules
from .validation import _validate_interventions, _scrub_vision, _recover_partial_interventions
from .normalization import _normalize_cross_section_widths
from dual_report.helpers import strip_duplicate_raw_annotation_blocks
from .prompts import STEP_INSTRUCTIONS, SHARED_RULES_AND_SCHEMA
from dual_hitl_issues import (
    apply_evidence_confidence_to_interventions,
    build_hitl_exclusion_block,
    collect_hitl_confirmed_facts,
    filter_forcing_questions_against_hitl,
    _AFFIRMED_FEATURE_KWS,
)

_HITL_CORRECTION_RE = re.compile(
    r"\[HITL CORRECTION — AUTHORITATIVE\]\s*(.+?)(?:\n\n|$)", re.DOTALL
)


def _hitl_correction_banner(vision_desc: str) -> str:
    """Build an explicit override banner for any human vision correction.

    node_vision_hitl prepends '[HITL CORRECTION — AUTHORITATIVE] <text>' to
    vision_desc, but that text is plain prose with no semantic handling
    downstream — unlike lane count or one-way, which get dedicated banners
    telling the LLM they override contradicting text. A free-text correction
    (e.g. 'crosswalk is there') has no structured field to land in, so without
    this banner the LLM sees the correction and the original (possibly
    contradicting) vision text side by side with no instruction on which
    wins. This is intentionally generic — it does not special-case any
    specific fact (crosswalks, signals, etc.); it always tells the model the
    human's statement is correct and the original AI observation may not be.
    """
    m = _HITL_CORRECTION_RE.search(vision_desc or "")
    if not m:
        return ""
    correction_text = m.group(1).strip()
    if not correction_text:
        return ""
    return (
        "══════════════════════════════════════════════════════\n"
        "⚠ HUMAN-CONFIRMED CORRECTION — AUTHORITATIVE.\n"
        f"The human reviewer explicitly stated: \"{correction_text}\"\n"
        "This statement OVERRIDES any contradicting claim elsewhere in the\n"
        "vision description (including the original AI-generated analysis).\n"
        "If the vision description asserts something that conflicts with\n"
        "this correction, the human correction is correct and the AI's\n"
        "original observation is wrong — do not propose an intervention,\n"
        "forcing question, or road_context field premised on the\n"
        "contradicted (incorrect) claim.\n"
        "══════════════════════════════════════════════════════\n\n"
    )


def _filter_interventions_against_hitl(ivs: list, vision_desc: str, correction_memory: list = None) -> list:
    """Deterministic backstop: drop interventions that propose adding, installing,
    or marking a feature the human has explicitly confirmed already exists.

    _hitl_correction_banner already instructs the ideation LLM not to do this,
    but on long/complex prompts the instruction can be lost mid-context and the
    model still proposes a contradicting intervention (e.g. "Mark Mid-Block
    Crosswalk" after the human confirmed a crosswalk is already present). This
    reuses the same affirmed-feature detection already proven correct in
    filter_gap_queries_against_hitl (dual_hitl_issues.py) rather than
    duplicating that logic, applied here to intervention title/description text
    instead of retrieval query strings.
    """
    if not ivs:
        return ivs
    facts = collect_hitl_confirmed_facts(vision_desc, correction_memory)
    if not facts:
        return ivs
    facts_l = " ".join(facts).lower()
    affirmed = [
        kw for kw in _AFFIRMED_FEATURE_KWS
        if kw.rstrip("s") in facts_l.replace("crosswalks", "crosswalk")
        and any(w in facts_l for w in ("there is", "there are", "exists", "present", "already", "confirmed"))
    ]
    if not affirmed:
        return ivs
    _add_verb_pat = re.compile(
        r"\b(add|install|mark|create|introduce|provide( a| an)? new|construct)\b", re.I
    )
    kept = []
    for iv in ivs:
        combined = " ".join(
            str(iv.get(f, "")) for f in ("title", "description", "why_needed", "rationale")
        ).lower()
        if any(kw in combined for kw in affirmed) and _add_verb_pat.search(combined):
            print(
                f"  [Ideation] ⚠ SKIPPING intervention contradicting HITL affirmation: "
                f"{iv.get('title', '?')[:80]!r}"
            )
            continue
        kept.append(iv)
    return kept


def _build_innovation_forcing(pregenerated_questions: list | None = None) -> str:
    if pregenerated_questions:
        numbered = "\n".join(
            f"  Q{i+1}: {q}" for i, q in enumerate(pregenerated_questions)
        )
        return (
            "STEP 1.5 — ANSWER THESE PRE-GENERATED FORCING QUESTIONS.\n"
            "\n"
            "These questions were derived specifically from this road's vision description\n"
            "BEFORE you were asked to generate interventions. You MUST address every one:\n"
            "\n"
            f"{numbered}\n"
            "\n"
            "For EACH question, produce either:\n"
            "  (a) An intervention — in the intervention's 'forcing_question_answered' field\n"
            "      write the Qn number and how it is answered (e.g. 'Q3 — 13-ft lanes free\n"
            "      5 ft per direction; reallocated to buffered cycle track').\n"
            "  (b) A documented skip — one sentence in road_analysis.forcing_questions[n].answer\n"
            "      explaining why this road doesn't warrant that intervention.\n"
            "\n"
            "An innovation intervention with no Q-citation is BOILERPLATE — it will be\n"
            "flagged and may be removed in post-processing. A question with no answer is\n"
            "an omission error. Both are validation failures.\n"
        )
    return (
        "STEP 1.5 — GENERATE YOUR OWN FORCING QUESTIONS BEFORE WRITING ANY INTERVENTION.\n"
        "\n"
        "Read the vision description above. Write 5–8 questions that arise specifically\n"
        "from what you observe in THIS road — its geometry, its users, its context, its\n"
        "gaps. Do not use a fixed template.\n"
        "\n"
        "A forcing question is a specific tension or opportunity visible in the street:\n"
        "  - a width disproportion between lanes and the users who need space\n"
        "  - a missing facility that severs a likely desire line\n"
        "  - a geometry that invites a speed inconsistent with the adjacent land use\n"
        "  - a conflict point where two modes interact without protection\n"
        "  - an environmental condition (heat, flooding, noise) that design could mitigate\n"
        "  - an underserved user group implied by the surrounding context\n"
        "  - anything else the road reveals when you look carefully\n"
        "\n"
        "For each question, answer it with either:\n"
        "  (a) an intervention — add it to the interventions list, and in causal_chain\n"
        "      write 'Answers forcing question: [your question here]'\n"
        "  (b) a documented skip — one sentence explaining why this road doesn't warrant it\n"
        "\n"
        "Record your questions and answers in the 'road_analysis' field of the JSON output.\n"
        "An intervention with no corresponding forcing question, and a forcing question with\n"
        "no answer, are both validation errors.\n"
        "\n"
        "The forcing questions are your primary innovation source. Generic interventions\n"
        "(sidewalk, crosswalk, bike lane) that are not grounded in a specific forcing\n"
        "question from this road will be flagged as boilerplate.\n"
    )


def _intervention_similarity(a: dict, b: dict) -> float:
    def _words(iv):
        blob = " ".join([
            str(iv.get("title", "")),
            str(iv.get("design_dimension", "")),
            str(iv.get("description", ""))[:200],
            str(iv.get("why_needed", ""))[:200],
        ]).lower()
        blob = re.sub(r"[^a-z0-9\s]", " ", blob)
        return set(w for w in blob.split() if len(w) > 2)

    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return 0.0
    inter = len(wa & wb)
    union = len(wa | wb)
    return inter / union if union else 0.0


def dedup_interventions(ivs: list, threshold: float = 0.85) -> list:
    if not ivs:
        return ivs

    kept: list = []
    for iv in ivs:
        merged_into = None
        for k_iv in kept:
            if _intervention_similarity(iv, k_iv) >= threshold:
                merged_into = k_iv
                break
        if merged_into is None:
            kept.append(iv)
            continue

        base, other = merged_into, iv
        if len(str(other.get("description", ""))) > len(str(base.get("description", ""))):
            base, other = other, base
            merged_into.update(base)
            base = merged_into
        for key, val in other.items():
            if key in ("id",):
                continue
            if not str(base.get(key, "")).strip() and str(val).strip():
                base[key] = val
        print(f"  [Dedup] Merged '{iv.get('title','?')[:50]}' into "
              f"'{merged_into.get('title','?')[:50]}' (similarity ≥ {threshold}).")

    return kept


def _generate_forcing_questions(
    vision_desc: str,
    gaps: list | None = None,
    query: str = "",
    use_gpt: bool = False,
    correction_memory: list | None = None,
) -> list[str]:
    if not vision_desc or not vision_desc.strip():
        return []

    _gap_lines = ""
    if gaps:
        _gap_lines = "Identified design gaps (for context only — questions should go beyond these):\n" + "\n".join(
            f"  • {g.get('gap_type', g.get('gap', g)) if isinstance(g, dict) else g}" for g in gaps
        ) + "\n\n"

    _fq_exclusion = build_hitl_exclusion_block(vision_desc, correction_memory=correction_memory)

    fq_prompt = (
        "You are a senior Complete Streets engineer reviewing a road photo.\n"
        "Your ONLY task is to produce 5–8 precise FORCING QUESTIONS about THIS road.\n\n"
        + (_fq_exclusion if _fq_exclusion else "")
        + "A forcing question identifies a specific tension or opportunity visible in the road:\n"
        "  - a width disproportion (e.g. 'The travel lanes appear wider than NACTO's urban\n"
        "    standard for this speed context. Where does that excess space go?')\n"
        "  - a severed desire line (e.g. 'There is no ped facility on the east side despite\n"
        "    what appears to be residential driveways. How do those residents reach the bus stop?')\n"
        "  - a speed-context mismatch (e.g. 'Geometry suggests a higher design speed but land\n"
        "    use appears commercial/mixed. What physical change would signal a lower speed?')\n"
        "  - an unprotected conflict point\n"
        "  - an underserved user group\n"
        "  - a missing facility type for this road class\n"
        "  - an environmental condition (heat island, flooding, noise) the design could address\n\n"
        "Rules:\n"
        "  • Every question MUST reference a specific observable feature from the vision description.\n"
        "  • ⚠ DO NOT STATE OR INVENT NUMERIC DIMENSIONS (e.g. '13 ft', '3.5 m') in your questions\n"
        "    unless that EXACT number appears verbatim in the VISION DESCRIPTION below. If you\n"
        "    want to reference a width, describe it qualitatively ('appears wider than typical',\n"
        "    'oversized for the posted speed') rather than inventing a figure. Any specific\n"
        "    measurements belong to road_context / before_after_widths, generated later from\n"
        "    actual vision/HITL data — not from these questions.\n"
        "  • Do NOT use generic questions like 'Is there adequate lighting?' unless lighting is\n"
        "    specifically described as absent or deficient in the vision text.\n"
        "  • Do NOT repeat the gap list — go deeper or in different directions.\n"
        "  • Aim for questions that push toward TRANSFORMATIVE interventions — not just paint/signs:\n"
        "    - Road diet / lane removal: does lane COUNT match actual demand and land use?\n"
        "    - Pedestrian realm expansion: what if the reclaimed width went to sidewalk/plaza?\n"
        "    - Curbside reallocation: is parking the best use of that width given observed demand?\n"
        "    - Programmatic design: does the street have time-of-day or event-based use patterns\n"
        "      that a static geometry cannot serve — and could retractable/convertible design help?\n"
        "    - Crossing distance: how far must a pedestrian travel curb-to-curb, and is that\n"
        "      acceptable given the land use and user population visible?\n"
        "  • Do NOT infer social, economic, or investment conditions from aesthetic observations.\n"
        "    Graffiti, weathered surfaces, and worn paint are surface conditions, NOT evidence\n"
        "    of neglect, poverty, or disinvestment. Questions must stay physical and geometric.\n"
        "  • ⚠ DO NOT PROPOSE A FACILITY TYPE ABSENT FROM THE VISION DESCRIPTION — not even as a\n"
        "    hypothetical or an aside. If the vision text does not mention transit, buses, bus\n"
        "    stops, or a bus route, do NOT reference bus infrastructure in a question (e.g. a\n"
        "    'floating bus stop') — even while asking about something else, like sightlines.\n"
        "    Anchor every proposed facility type strictly to what a gap in the vision text\n"
        "    actually points toward, not a generic Complete Streets vocabulary item that\n"
        "    happens to be topically adjacent.\n"
        "  • When citing an environmental condition (heat island, flooding, stormwater), the\n"
        "    vision description must contain SOME supporting signal beyond generic surface wear.\n"
        "    'Cracked/degraded pavement' alone does NOT support stormwater or heat-island framing\n"
        "    unless drainage issues, ponding, heat exposure, or lack of shade/tree canopy are\n"
        "    also described. Otherwise, describe the pavement issue on its own physical terms\n"
        "    (ride quality, cyclist hazard, maintenance need) without the added environmental claim.\n"
        "  • Do NOT propose standalone amenity/placemaking items (seating, decorative planting,\n"
        "    public art) as their own question. If greening or amenity space is worth raising,\n"
        "    frame it as integrated into a structural move already implied by the vision evidence\n"
        "    (e.g. a sidewalk widened by removing a travel lane, not a bare 'add seating' prompt).\n\n"
        f"VISION DESCRIPTION:\n{vision_desc}\n\n"
        f"{_gap_lines}"
        f"USER QUERY (context):\n{query}\n\n"
        "Return ONLY a JSON array of question strings, no markdown fences, no keys, no preamble.\n"
        "Example: [\"Q text here\", \"Q text here\", ...]\n"
    )

    try:
        if use_gpt:
            try:
                from dual_core import gpt_complete
                resp = gpt_complete(fq_prompt, model="gpt-4o", max_tokens=1500)
            except Exception as e:
                print(f"  [ForcingQ] GPT-4o path failed ({e}); falling back to Qwen")
                resp = _llm_text(llm.invoke(fq_prompt))
        else:
            resp = _llm_text(llm.invoke(fq_prompt))

        questions = _extract_json_payload(resp)
        if isinstance(questions, list):
            flat = [str(q).strip() for q in questions if str(q).strip()]
            # Deterministic backstop: drop any question that asserts absence of a
            # feature the human confirmed exists (e.g. "no marked crosswalks" after
            # the user confirmed a crosswalk is present) — the prompt-level HITL
            # banner can be lost mid-context on long prompts.
            flat = filter_forcing_questions_against_hitl(
                flat, vision_desc=vision_desc, correction_memory=correction_memory
            )
            if flat:
                print(f"  [ForcingQ] ✓ Generated {len(flat)} forcing questions from Call 1:")
                for i, q in enumerate(flat, 1):
                    print(f"    Q{i}: {q}")
                return flat
        print("  [ForcingQ] ⚠ Call 1 returned unexpected format — falling back to self-generate instruction.")
        return []
    except Exception as e:
        print(f"  [ForcingQ] ⚠ Call 1 failed ({e}) — falling back to self-generate instruction.")
        return []


def _format_cross_section_ft(cross_section: dict | None, header: str, footer_note: str = "") -> str:
    """Single source of truth for rendering a HITL-confirmed cross_section dict
    (element label -> width_ft) as prompt text. Used by both the forcing-questions
    call and the main ideation call, which previously each rolled their own
    near-identical loop — this keeps the two prompts from silently drifting
    apart in formatting or unit-handling."""
    if not cross_section or not isinstance(cross_section, dict):
        return "", 0.0, 0
    elements = cross_section.get("elements") or []
    if not elements:
        return "", 0.0, 0
    lines = []
    total_ft = 0.0
    for el in elements:
        label = el.get("label", "?")
        w_ft = float(el.get("width_ft", 0) or 0)
        lines.append(f"  {label}: {w_ft:.1f} ft")
        total_ft += w_ft
    oneway_str = " — ONE-WAY" if cross_section.get("oneway") else ""
    block = (
        f"{header}\n"
        + "\n".join(lines) + "\n"
        + f"Total ROW: {total_ft:.1f} ft{oneway_str}\n"
        + (footer_note + "\n" if footer_note else "")
    )
    return block, total_ft, len(elements)


def generate_interventions(query, context_chunks, gaps=None, n=None, vision_desc="", image_path=None,
                           typology=None, community_context=None, osm_context="", use_gpt=False,
                           _fallback_interventions=None,
                           cross_section=None, correction_memory=None):
    vision_desc = _scrub_vision(vision_desc)
    vision_desc = strip_duplicate_raw_annotation_blocks(vision_desc)

    _chunk_lines = []
    for c, _ in context_chunks:
        md = getattr(c, "metadata", {}) or {}
        header = f"[{md.get('source','?')} p{md.get('page',0)} - {md.get('tier','?')}]"
        _chunk_lines.append(f"{header}\n{c.page_content}")
    ctx = "\n\n".join(_chunk_lines)

    if ctx.strip():
        print(f"  [LLM] Including {len(context_chunks)} RAG context chunks ({len(ctx)} chars)")
    else:
        print(f"  [LLM] VISION-ONLY MODE — no RAG context available ({len(context_chunks)} chunks provided)")
 
    lower_vision = (vision_desc or "").lower()
 
    if vision_desc and vision_desc.strip():
        import re as _re
        _sec8 = _re.search(r'(8\.\s+SIGNAL INFRASTRUCTURE.*?)(?=\n\d+\.|\Z)', vision_desc, _re.DOTALL | _re.IGNORECASE)
        _sec9 = _re.search(r'(9\.\s+EXISTING PEDESTRIAN PATH.*?)(?=\n\d+\.|\Z)', vision_desc, _re.DOTALL | _re.IGNORECASE)
        _pinned = "\n\n".join(filter(None, [
            _sec8.group(1).strip() if _sec8 else None,
            _sec9.group(1).strip() if _sec9 else None,
        ]))
        _body = vision_desc
        if _pinned and _pinned not in _body:
            _vision_for_prompt = _body + f"\n\n[CRITICAL SECTIONS PINNED — always present regardless of truncation]\n{_pinned}"
        else:
            _vision_for_prompt = _body
        vision_block = (
            f"══════════════════════════════════════════════════════\n"
            f"GROUND TRUTH — ANALYZE THIS FIRST before consulting RAG context.\n"
            f"Every intervention MUST be traceable to a specific observable\n"
            f"feature named below (e.g. 'no sidewalk on either shoulder',\n"
            f"'oversized ~13-ft lanes', 'exposed W-beam guardrail drop-off').\n"
            f"If an intervention cannot be tied to a visible feature, do NOT include it.\n"
            f"══════════════════════════════════════════════════════\n"
            f"VISION DESCRIPTION:\n{_vision_for_prompt}\n"
            f"══════════════════════════════════════════════════════\n\n"
        )
    else:
        vision_block = (
            "VISION DESCRIPTION: (none available. Do not invent site-specific gaps, "
            "visual evidence, facilities, lane layouts, signals, sidewalks, guardrails, "
            "or defects. Return an empty interventions list unless the user query itself "
            "contains concrete road facts.)\n\n"
        )

    _hitl_correction = _hitl_correction_banner(vision_desc)
    if _hitl_correction:
        vision_block += _hitl_correction
        print(f"  [Ideation] ⚠ HITL correction banner injected: "
              f"{_hitl_correction.splitlines()[2][:90] if len(_hitl_correction.splitlines()) > 2 else ''}")

    if osm_context and osm_context.strip():
        vision_block += (
            "══════════════════════════════════════════════════════\n"
            "CURRENT KNOWLEDGE — OpenStreetMap corridor data (existing conditions).\n"
            "Treat these attributes as authoritative for existing geometry where\n"
            "they conflict with visual estimates.\n"
            f"{osm_context}\n"
            "══════════════════════════════════════════════════════\n\n"
        )

    if cross_section and isinstance(cross_section, dict):
        _cs_block_text, _cs_total_ft, _cs_n = _format_cross_section_ft(
            cross_section,
            header=(
                "\n══════════════════════════════════════════════════════\n"
                "HITL-CONFIRMED CROSS-SECTION GEOMETRY — use these element\n"
                "widths as the authoritative baseline for before_after_widths.\n"
                "These values replace any visual estimates for the same elements."
            ),
            footer_note="══════════════════════════════════════════════════════\n",
        )
        if _cs_block_text:
            vision_block += _cs_block_text + "\n"
            print(f"  [CrossSection] HITL-confirmed cross-section ({_cs_n} elements, "
                  f"{_cs_total_ft:.1f} ft total) injected into ideation prompt.")

    _oneway_confirmed = bool(
        cross_section.get("oneway") if cross_section and isinstance(cross_section, dict) else False
    ) or (
        "ONE-WAY road" in (osm_context or "")
        or "ONE-WAY road" in (vision_desc or "")
        or "DIRECTIONALITY (OSM authoritative): ONE-WAY" in (vision_desc or "")
    )
    if _oneway_confirmed:
        vision_block += (
            "══════════════════════════════════════════════════════\n"
            "⛔ ONE-WAY ROAD — HARD CONSTRAINT (OSM authoritative).\n"
            "ALL travel lanes flow in a SINGLE direction.\n"
            "The following elements are PHYSICALLY INCOMPATIBLE with this road\n"
            "and MUST NOT appear in any intervention or cross-section:\n"
            "  • A centre median whose purpose is to separate opposing flows.\n"
            "  • Chicanes or alternating narrowings that assume two-way traffic.\n"
            "  • Pedestrian refuge islands designed for crossing two-way traffic.\n"
            "  • Any cross-section element or arrow implying opposing vehicle flow.\n"
            "  • Dedicated 'opposing' or 'oncoming' lane labels.\n"
            "  • ANY element keyed as 'center_turn_lane', 'center_transit_lane',\n"
            "    'central_turn_lane', or any other 'center_*' / 'central_*' element\n"
            "    that implies a shared median position serving both directions of\n"
            "    travel. A turn lane or transit lane on a one-way road is a SIDE\n"
            "    lane within the one-directional flow, not a center lane — key it\n"
            "    as e.g. 'left_turn_lane', 'curbside_transit_lane', or\n"
            "    'left_turn_pocket' and place it in left-to-right order with the\n"
            "    other one-directional lanes (NOT between two opposing carriageways,\n"
            "    because there is only one carriageway).\n"
            "  • ANY travel lane element labeled 'right_travel_lane_*',\n"
            "    'right_through_lane_*', or 'right_carriageway_lane_*'. On a one-way\n"
            "    road ALL travel lanes flow the same direction — there is no 'right'\n"
            "    (opposing) side to label. Every travel lane, regardless of how many\n"
            "    lanes exist, MUST be keyed 'left_travel_lane_*' or unprefixed\n"
            "    'travel_lane_*' only. This is the same naming rule enforced\n"
            "    downstream during alternative regeneration — using 'right_' here\n"
            "    guarantees the element is stripped as a phantom opposing lane\n"
            "    before it ever reaches a human reviewer, silently losing real ROW\n"
            "    data. Get the naming right the first time.\n"
            "Cross-section diagrams MUST show all arrows pointing the same direction.\n"
            "Bus/transit lanes, protected bike lanes, parking reallocation, and\n"
            "pedestrian realm improvements are all valid on a one-way road.\n"
            "══════════════════════════════════════════════════════\n\n"
        )
        print("  [Ideation] ⛔ One-way constraint banner injected into prompt.")

    _DIVIDED_SIGNALS = [
        "central median", "centre median", "central reservation", "median strip",
        "grass median", "planted median", "tree median", "palm median",
        "green median", "central green", "central island", "median island",
        "dual carriageway", "divided road", "divided highway", "divided boulevard",
        "two carriageways", "two separate carriageways", "opposite carriageway",
        "opposing carriageway",
        "boulevard", "viale",
        "central trees", "central palms", "median trees",
        "separated by", "divided by a", "divided by the",
    ]
    _vision_lower = (vision_desc or "").lower()
    _detected_divided = any(sig in _vision_lower for sig in _DIVIDED_SIGNALS)
    if not _detected_divided and osm_context:
        _detected_divided = any(sig in osm_context.lower() for sig in
                                ("dual_carriageway", "divided road", "divided highway",
                                 "divided boulevard", "median", "boulevard"))

    if _detected_divided:
        vision_block += (
            "══════════════════════════════════════════════════════\n"
            "⚠ DIVIDED ROAD / BOULEVARD DETECTED from vision description.\n"
            "This road has a CENTRAL MEDIAN or dual-carriageway layout.\n"
            "MANDATORY cross-section rules for divided roads:\n"
            "  1. Model BOTH carriageways and the central median as SEPARATE elements.\n"
            "  2. Do NOT model this as a single undivided carriageway.\n"
            "  3. The central median/green area must appear in before_after_widths\n"
            "     as its own element (e.g. 'central_green_median') with existing_m\n"
            "     reflecting its actual estimated width.\n"
            "  4. Interventions that operate on ONE carriageway must state which\n"
            "     (left or right) and whether the same treatment applies to both.\n"
            "  5. Design opportunities specific to divided roads: median activation\n"
            "     (pedestrian refuge, bioswale, centre-running bike/transit),\n"
            "     carriageway road diet (each carriageway independently), and\n"
            "     median-edge pedestrian realm.\n"
            "══════════════════════════════════════════════════════\n\n"
        )
        print("  [Ideation] ⚠ Divided road detected from vision — dual-carriageway "
              "cross-section rules injected into prompt.")

    print("  [ForcingQ] Running Call 1: generating road-specific forcing questions...")
    # Build a compact cross-section suffix for the forcing-questions prompt so
    # that any HITL-confirmed widths override vision estimates. Without this, the
    # forcing-question LLM reads the raw vision text (which may still say "~13 ft
    # lanes") and contaminates road_context.lane_config with the uncorrected value.
    _fq_xsec_suffix = ""
    if cross_section and isinstance(cross_section, dict):
        _fq_block_text, _fq_total, _fq_n = _format_cross_section_ft(
            cross_section,
            header="\nHITL-CONFIRMED CROSS-SECTION (authoritative — supersedes any visual "
                   "width estimates in the vision description above):",
            footer_note="Use ONLY these widths when referencing lane or element dimensions. "
                        "Do NOT quote widths from the vision description if they contradict these values.",
        )
        if _fq_block_text:
            _fq_xsec_suffix = "\n\n" + _fq_block_text
    _forcing_questions = _generate_forcing_questions(
        vision_desc=_hitl_correction + vision_desc + _fq_xsec_suffix,
        gaps=gaps,
        query=query,
        use_gpt=use_gpt,
        correction_memory=correction_memory,
    )
    innovation_forcing = _build_innovation_forcing(pregenerated_questions=_forcing_questions or None)
    if innovation_forcing:
        innovation_forcing += (
            "\n⚠ NOTE ON THE FORCING QUESTIONS ABOVE: they are prompts to provoke ideas, NOT a\n"
            "source of dimensions. Any numeric width/dimension you cite in image_evidence,\n"
            "why_needed, or before_after_widths MUST come from the VISION DESCRIPTION or\n"
            "road_context — never copied from a forcing question, even if a question mentions\n"
            "a number.\n"
        )

    _typology_block = ""
    if typology and str(typology).strip():
        _conf = ""
        _ev = ""
        if isinstance(typology, dict):
            _ty = typology.get("typology", "")
            _conf = f" (confidence: {typology.get('confidence', 'n/a')})"
            _ev = typology.get("vision_evidence", "") or typology.get("evidence", "")
        else:
            _ty = str(typology)
        if _ty:
            _typology_block = (
                f"STREET TYPOLOGY (inferred from the vision — governs which interventions fit):\n"
                f"  • typology: {_ty}{_conf}\n"
                + (f"  • evidence: {_ev}\n" if _ev else "")
                + f"Choose interventions appropriate to this typology; flag any that fight it.\n\n"
            )

    _ty_str = ""
    if typology:
        _ty_str = (typology if isinstance(typology, str)
                   else (typology or {}).get("typology", "")) or ""
    _vision_lower_for_p5 = (vision_desc or "").lower()
    _is_arterial_context = any(
        k in _ty_str.lower() or k in _vision_lower_for_p5
        for k in ("arterial", "collector", "commercial arterial",
                  "urban commercial", "highway", "boulevard")
    )
    if _is_arterial_context:
        _typology_block += (
            "══════════════════════════════════════════════════════\n"
            "⚠ ARTERIAL / COMMERCIAL CORRIDOR — SPEED MANAGEMENT CONSTRAINT.\n"
            "Speed humps and speed bumps are NOT appropriate on this road class:\n"
            "  • They cause bus-bounce, ambulance delay, and freight damage.\n"
            "  • FDOT, AASHTO, and ITE guidelines prohibit them on arterials.\n"
            "For speed management use instead:\n"
            "  ✓ Raised intersections (at intersections only, not mid-block)\n"
            "  ✓ Lane narrowing / road diet\n"
            "  ✓ Signal timing and access management\n"
            "  ✓ Curb-radius tightening at turning movements\n"
            "Speed tables are acceptable ONLY at signalised intersections,\n"
            "not mid-block on a corridor of this classification.\n"
            "══════════════════════════════════════════════════════\n\n"
        )
        print("  [P5] Arterial speed-management constraint injected into prompt.")

    _community_block = ""
    if community_context and any((community_context or {}).get(k) for k in
                                 ("nearby_land_uses", "vulnerable_populations", "known_issues")):
        cc = community_context
        _community_block = (
            f"[COMMUNITY_CONTEXT] (optional planner input — weight interventions accordingly):\n"
            f"  • Nearby land uses: {cc.get('nearby_land_uses') or 'NOT_ASSESSED'}\n"
            f"  • Vulnerable populations: {cc.get('vulnerable_populations') or 'NOT_ASSESSED'}\n"
            f"  • Known issues: {cc.get('known_issues') or 'NOT_ASSESSED'}\n\n"
        )

    _judge_rules = _load_judge_rules(max_rules=8, image_path=image_path, query=query, vision_desc=vision_desc)
    _learned_rules_block = ""
    if _judge_rules:
        _rules_text = "\n".join(f"  • {r}" for r in _judge_rules)
        _learned_rules_block = (
            f"=== LEARNED CONSTRAINTS (from past human reviewer corrections) ===\n"
            f"Apply strictly — these override generic defaults:\n"
            f"{_rules_text}\n"
            f"=== END LEARNED CONSTRAINTS ===\n\n"
        )

    gaps_block = (
        "\n".join(
            f"  • [{(g.get('gap_type') or g.get('gap') or str(g)) if isinstance(g, dict) else g}]"
            + (f" — evidence: \"{g.get('evidence', '').strip()[:120]}\"" if isinstance(g, dict) and g.get('evidence') else "")
            for g in (gaps or [])
        ) or "  (none extracted — use vision description only)"
    )

    instructions = STEP_INSTRUCTIONS.format(
        gaps_block=gaps_block,
        innovation_forcing=innovation_forcing,
        ctx=ctx,
    )

    schema_prompt = SHARED_RULES_AND_SCHEMA.format(
        known_dims=DESIGN_DIMENSIONS[:8],
        query=query
    )

    prompt = (
        f"{vision_block}"
        # EVIDENCE_CONFIDENCE_BLOCK intentionally omitted here — STEP 2 in
        # prompts.py (the ⚠ NOT VISIBLE ≠ CONFIRMED ABSENT block) already covers
        # this exact rule with more actionable detail (required phrasing templates,
        # forbidden/required chain). Keeping both was pure duplication in this
        # specific prompt. The constant itself is untouched — it's still imported
        # and may still be used by other prompts (vision HITL / gap extraction)
        # in dual_hitl_issues.py that don't have their own version of this rule.
        + _typology_block
        + _community_block
        + _learned_rules_block
        + instructions
        + schema_prompt
    )

    # The vLLM model has a HARD total-context ceiling (input + output ≤ limit). That
    # ceiling is set once, in the notebook's vLLM launch (--max-model-len), and exported
    # as VLLM_MAX_MODEL_LEN — read it here rather than hardcoding a number, so this stays
    # correct if the launch config changes. (The 120 K seen in [TOKEN] logs is only a
    # cosmetic display denominator, not the real window.) A fixed output request on top
    # of a large prompt overflows the window and vLLM rejects the whole request with a
    # 400 BadRequestError before generating anything, so budget output from what is left.
    _MODEL_CONTEXT_LIMIT = int(
        os.environ.get("VLLM_MAX_MODEL_LEN")
        or os.environ.get("MODEL_MAX_CONTEXT")
        or "32768"  # last-resort fallback if the launch cell didn't export it
    )

    _tokens_used = log_token_usage("generate_interventions", prompt, max_context=_MODEL_CONTEXT_LIMIT)

    # Ideation is the heaviest generation in the pipeline. Two per-call overrides on the
    # vLLM path (both forwarded through langchain to the OpenAI client, matching
    # validation.py's field-fix pass):
    #   • timeout — the call is NON-STREAMING, so the httpx read-timeout counts the FULL
    #     server-side generation (prefill + decode) as idle socket time; give it headroom.
    #   • max_tokens — NOT a target length. It is only the ceiling, set to the ENTIRE
    #     window remaining after the input, so the model emits as much as it needs and
    #     stops naturally at EOS — while input + output can never exceed the limit.
    #     _tokens_used is a ~len/3 estimate that can under-count JSON-heavy prompts and
    #     the chat template adds a little, so hold back a safety margin (the retry path's
    #     grounding suffix is absorbed by the same margin).
    _IDEATION_TIMEOUT = 2000
    _OUTPUT_SAFETY_MARGIN = 2048
    _IDEATION_MAX_TOKENS = _MODEL_CONTEXT_LIMIT - _tokens_used - _OUTPUT_SAFETY_MARGIN
    if _IDEATION_MAX_TOKENS < 2048:
        # Input alone has nearly filled the window — even the whole remaining budget may
        # truncate the response. The real fix is trimming the input (fewer/shorter RAG
        # chunks or a shorter vision block), not a larger output cap. Clamp to whatever
        # room is left (never above it) so the request still fits the window.
        _IDEATION_MAX_TOKENS = max(256, _IDEATION_MAX_TOKENS)
        print(
            f"  [Ideation] ⚠ input ≈{_tokens_used} tok nearly fills the "
            f"{_MODEL_CONTEXT_LIMIT}-tok window — only {_IDEATION_MAX_TOKENS} tok left for "
            f"output; response may be truncated. Reduce RAG chunks or vision length."
        )
    else:
        print(
            f"  [Ideation] output ceiling: {_IDEATION_MAX_TOKENS} tok remaining "
            f"(input ≈{_tokens_used} / {_MODEL_CONTEXT_LIMIT}); model stops at EOS when done"
        )

    if use_gpt:
        try:
            from dual_core import gpt_complete
            print("  [LLM] Routing ideation through GPT-4o (UFL proxy)")
            resp = gpt_complete(prompt, model="gpt-4o", max_tokens=16000)
        except Exception as e:
            print(f"  [LLM] GPT-4o path failed ({e}); falling back to Qwen vLLM")
            resp = _llm_text(llm.invoke(prompt, timeout=_IDEATION_TIMEOUT, max_tokens=_IDEATION_MAX_TOKENS))
    else:
        resp = _llm_text(llm.invoke(prompt, timeout=_IDEATION_TIMEOUT, max_tokens=_IDEATION_MAX_TOKENS))

    try:
        parsed = _extract_json_payload(resp)
        if isinstance(parsed, dict) and "interventions" in parsed:
            ivs = parsed["interventions"]
            road_ctx = parsed.get("road_context", {})
            for iv in ivs:
                iv.setdefault("road_context", road_ctx)
        elif isinstance(parsed, list):
            ivs = parsed
        else:
            raise ValueError(f"Unexpected top-level type: {type(parsed)}")

        if isinstance(ivs, list) and ivs:
            for i, iv in enumerate(ivs):
                if not iv.get("id"):
                    iv["id"] = i + 1
                else:
                    try:
                        iv["id"] = int(iv["id"])
                    except (ValueError, TypeError):
                        iv["id"] = i + 1

            _TITLE_ALIASES = ["name", "intervention_title", "intervention", "label", "heading"]
            missing_titles = []
            for i, iv in enumerate(ivs):
                if not iv.get("title", "").strip():
                    for alias in _TITLE_ALIASES:
                        if iv.get(alias, "").strip():
                            iv["title"] = iv[alias]
                            break
                    else:
                        desc = iv.get("description", "").strip()
                        if desc:
                            import re as _re
                            first_sent = _re.split(r"(?<=[.!?])\s", desc)[0]
                            iv["title"] = first_sent[:80].rstrip(".!?,;")
                        else:
                            iv["title"] = f"Intervention {iv.get('id', i + 1)}"
                        missing_titles.append(iv["id"])
            if missing_titles:
                print(f"  [Ideation] ⚠ title key missing for ids {missing_titles}; "
                      f"auto-named. Model returned keys: {list(ivs[0].keys())}")

            for iv in ivs:
                if not iv.get("why_designers_skip", "").strip():
                    iv["why_designers_skip"] = (
                        "[FIELD MISSING — model did not provide a specific barrier. "
                        "Expected: a named institutional, regulatory, or political obstacle "
                        "explaining why a typical engineer would skip this intervention.]"
                    )
                    print(
                        f"  [Ideation] ⚠ id:{iv.get('id','?')} ('{iv.get('title','?')[:50]}') "
                        f"missing 'why_designers_skip' — filled with placeholder. "
                        f"Consider increasing max_tokens if this happens frequently."
                    )
            ivs = _validate_interventions(ivs, vision_desc=vision_desc)
            ivs = apply_evidence_confidence_to_interventions(ivs)

            _forcing_uncited = []
            if _forcing_questions:
                _forcing_uncited = [
                    iv for iv in ivs
                    if iv.get("track") == "innovation"
                    and (iv.get("forcing_question_answered") or "").strip().lower() in ("", "n/a", "none")
                ]
                if _forcing_uncited:
                    print(
                        f"  [ForcingQ] ⚠ {len(_forcing_uncited)} innovation item(s) have no Q-citation "
                        f"(potential checklist boilerplate): "
                        f"{[iv.get('title','?')[:50] for iv in _forcing_uncited]}"
                    )
                else:
                    print(f"  [ForcingQ] ✓ All {sum(1 for iv in ivs if iv.get('track')=='innovation')} "
                          f"innovation items cite a forcing question.")

            _grounded = []
            _rag_needs_retry = False
            if ctx.strip():
                _grounded = [
                    iv for iv in ivs
                    if iv.get("rag_sourced_detail", "").strip().lower() not in ("", "n/a")
                ]
                _expected_min = max(1, len(ivs) // 2)
                _rag_needs_retry = len(_grounded) < _expected_min

            # Combined retry: both RAG-grounding and forcing-question citation checks can
            # request a retry, but they share ONE retry call rather than firing two separate
            # LLM calls back-to-back. This also gives forcing-question non-compliance actual
            # corrective retry — previously it only printed a warning while RAG-grounding got
            # a real fix-it retry, an unjustified asymmetry between two similar quality checks.
            if _rag_needs_retry or _forcing_uncited:
                _retry_parts = []
                if _rag_needs_retry:
                    _retry_parts.append(
                        f"Only {len(_grounded)}/{len(ivs)} interventions cited a retrieved chunk.\n"
                        "For THIS attempt, at least HALF of all interventions MUST populate\n"
                        "'rag_sourced_detail' with a specific measurement, section number, or\n"
                        "technical threshold quoted verbatim from the RETRIEVED CHUNKS above.\n"
                        "A document name alone does NOT count — quote a specific fact from the\n"
                        "chunk text. If you cannot find a supporting chunk for an intervention,\n"
                        "write 'n/a'. Do NOT invent section numbers."
                    )
                if _forcing_uncited:
                    _retry_parts.append(
                        f"{len(_forcing_uncited)} innovation-track intervention(s) had no "
                        f"'forcing_question_answered' citation: "
                        f"{[iv.get('title','?')[:50] for iv in _forcing_uncited]}.\n"
                        "Every innovation-track intervention MUST cite which forcing question\n"
                        "(Qn) it answers and how, in 'forcing_question_answered'. An innovation\n"
                        "item with no Q-citation is boilerplate — fix this on retry."
                    )
                _retry_suffix = (
                    "\n\n══════════════════════════════════════════════════════\n"
                    "⚠ MANDATORY RETRY — PREVIOUS ATTEMPT FAILED VALIDATION\n"
                    + "\n\n".join(_retry_parts) + "\n"
                    "══════════════════════════════════════════════════════\n"
                )
                print(
                    f"  [Ideation] ⚠ Retrying with stricter instruction "
                    f"({'RAG-grounding' if _rag_needs_retry else ''}"
                    f"{' + ' if _rag_needs_retry and _forcing_uncited else ''}"
                    f"{'forcing-question citation' if _forcing_uncited else ''})..."
                )
                try:
                    if use_gpt:
                        from dual_core import gpt_complete as _gpt
                        _retry_resp = _gpt(prompt + _retry_suffix,
                                           model="gpt-4o", max_tokens=16000)
                    else:
                        _retry_resp = _llm_text(llm.invoke(prompt + _retry_suffix, timeout=_IDEATION_TIMEOUT, max_tokens=_IDEATION_MAX_TOKENS))
                    _retry_parsed = _extract_json_payload(_retry_resp)
                    if isinstance(_retry_parsed, dict) and "interventions" in _retry_parsed:
                        _retry_ivs = _retry_parsed["interventions"]
                    elif isinstance(_retry_parsed, list):
                        _retry_ivs = _retry_parsed
                    else:
                        _retry_ivs = None
                    if _retry_ivs and isinstance(_retry_ivs, list) and len(_retry_ivs) >= max(1, len(ivs) // 2):
                        _retry_grounded = [
                            iv for iv in _retry_ivs
                            if iv.get("rag_sourced_detail", "").strip().lower()
                            not in ("", "n/a")
                        ]
                        _retry_forcing_uncited = [
                            iv for iv in _retry_ivs
                            if iv.get("track") == "innovation"
                            and (iv.get("forcing_question_answered") or "").strip().lower() in ("", "n/a", "none")
                        ]
                        ivs = _retry_ivs
                        print(
                            f"  [Ideation] ✓ Retry: {len(_retry_grounded)}/{len(ivs)} grounded, "
                            f"{len(_retry_forcing_uncited)} innovation item(s) still missing Q-citation."
                        )
                    else:
                        print(f"  [Ideation] ⚠ Retry parse failed — keeping original {len(ivs)} interventions.")
                except Exception as _retry_err:
                    print(f"  [Ideation] ⚠ Retry failed ({_retry_err}) — keeping original.")
            elif ctx.strip():
                print(f"  [RAG-Audit] ✓ {len(_grounded)}/{len(ivs)} interventions grounded to retrieved chunks.")

            if vision_desc:
                lower_vd = vision_desc.lower()
                _BOILERPLATE = [
                    "vision description notes", "vision description indicates",
                    "vision description shows", "as described", "per vision",
                    "vision model", "not visible in the image",
                ]
                grounding_issues = []
                for iv in ivs:
                    ev = (iv.get("image_evidence") or "").lower()
                    is_boilerplate = not ev or any(b in ev for b in _BOILERPLATE)
                    ev_words = [w for w in ev.split() if len(w) > 4]
                    grounded = any(w in lower_vd for w in ev_words)
                    if is_boilerplate or not grounded:
                        grounding_issues.append(
                            f"  ⚠ id:{iv.get('id', '?')} \"{iv.get('title', '?')}\" — "
                            f"image_evidence not grounded in vision description: {ev[:80]!r}"
                        )
                if grounding_issues:
                    print("  [Ideation] Grounding warnings (evidence not traceable to vision desc):")
                    for g in grounding_issues:
                        print(g)

            ivs = _normalize_cross_section_widths(ivs)

            _n_before_dedup = len(ivs)
            ivs = dedup_interventions(ivs, threshold=0.70)
            _dim_seen: dict = {}
            _dim_deduped = []
            for _iv in ivs:
                _dim = (_iv.get("design_dimension") or "").strip()
                _base_dim = re.sub(r"_\d+$", "", _dim)
                if _base_dim and _base_dim in _dim_seen:
                    _existing = _dim_seen[_base_dim]
                    if len(str(_iv.get("description", ""))) > len(str(_existing.get("description", ""))):
                        _existing.update({k: v for k, v in _iv.items() if k != "id"})
                    print(f"  [Dedup-Dim] Merged '{_iv.get('title','?')[:50]}' into "
                          f"'{_existing.get('title','?')[:50]}' (same base dimension '{_base_dim}').")
                else:
                    _dim_seen[_base_dim] = _iv
                    _dim_deduped.append(_iv)
            ivs = _dim_deduped
            if len(ivs) < _n_before_dedup:
                print(f"  [Ideation] Dedup: {_n_before_dedup} → {len(ivs)} interventions "
                      f"(merged {_n_before_dedup - len(ivs)} near-duplicates).")

            print(f"  [Ideation] Parsed {len(ivs)} site-specific interventions from model JSON.")
            ivs = _filter_interventions_against_hitl(ivs, vision_desc, correction_memory)
            return ivs
    except Exception as e:
        print(f"  [Ideation] ❌ INTERVENTION GENERATION FAILED")
        print(f"  [Ideation] JSON Parse Error: {e}")
        print(f"  [Ideation] First 800 chars of raw LLM response:")
        print("  " + resp[:800].replace("\n", "\n  "))
        print(f"  [Ideation] ")
        print(f"  [Ideation] Attempting partial JSON recovery from truncated response...")

        recovered = _recover_partial_interventions(resp)
        if recovered:
            print(f"  [Ideation] ⚠ Partial recovery succeeded: {len(recovered)} complete "
                  f"intervention(s) salvaged from truncated response. "
                  f"Pipeline will continue with these. Increase max_tokens to get the full set.")
            try:
                for i, iv in enumerate(recovered):
                    if not iv.get("id"):
                        iv["id"] = i + 1
                    else:
                        try:
                            iv["id"] = int(iv["id"])
                        except (ValueError, TypeError):
                            iv["id"] = i + 1
                recovered = _validate_interventions(recovered, vision_desc=vision_desc)
                print(f"  [Ideation] Partial recovery validated: returning {len(recovered)} interventions.")
                recovered = _filter_interventions_against_hitl(recovered, vision_desc, correction_memory)
                return recovered
            except Exception as ve:
                print(f"  [Ideation] Partial recovery validation failed ({ve}); cannot salvage.")
        else:
            print(f"  [Ideation] Partial recovery found no complete objects.")

        print(f"  [Ideation] ERROR: LLM did not return valid JSON. Cannot generate interventions.")
        print(f"  [Ideation] This indicates either:")
        print(f"  [Ideation]  1. LLM response was truncated (output ceiling was {_IDEATION_MAX_TOKENS} tok; "
              f"if the input is crowding the {_MODEL_CONTEXT_LIMIT}-tok window, trim RAG/vision)")
        print(f"  [Ideation]  2. LLM failed to follow JSON format instructions")
        print(f"  [Ideation]  3. Prompt was too complex or contradictory")
        print(f"  [Ideation] ")

        if _fallback_interventions:
            raise RuntimeError(
                f"Intervention JSON parse failed and _fallback_interventions was supplied "
                f"({len(_fallback_interventions)} items) — fallbacks are disabled. "
                f"Fix the LLM response. Error: {str(e)}"
            )

        raise RuntimeError(
            f"Intervention generation failed: LLM returned invalid JSON.\n"
            f"Error: {str(e)}\n"
            f"Response preview: {resp[:200]}...\n"
            f"Check LLM logs for full response."
        )