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
    _AFFIRMED_FEATURE_KWS,
    _AFFIRM_EXISTENCE,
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


_ADD_VERB_PAT = re.compile(
    r"\b(add|install|mark|create|introduce|provide(?: a| an)? new|construct)\b", re.I
)
_UPGRADE_VERB_PAT = re.compile(
    r"\b(widen|narrow|buffer|protect|upgrade|convert|reallocate|resurface|extend|improve|replace|separate)\b",
    re.I,
)


def _kw_falsely_added(text_l: str, kw: str, window: int = 60) -> bool:
    """True only if kw appears near an add-verb WITHOUT an upgrade-verb nearby.

    Proximity-bound (not whole-blob) to avoid false positives where the keyword
    and an unrelated add-verb both appear somewhere in a long description without
    the intervention actually claiming the feature is absent. Excludes the
    upgrade-verb case (e.g. "Add Buffered Bike Lane" narrowing/upgrading an
    EXISTING facility) which is not a contradiction of "bike lanes exist."
    """
    for m in re.finditer(re.escape(kw), text_l):
        lo, hi = max(0, m.start() - window), min(len(text_l), m.end() + window)
        span = text_l[lo:hi]
        if _ADD_VERB_PAT.search(span) and not _UPGRADE_VERB_PAT.search(span):
            return True
    return False


def _filter_interventions_against_hitl(ivs: list, vision_desc: str, correction_memory: list = None) -> list:
    """Deterministic backstop: drop interventions that propose adding, installing,
    or marking a feature the human has explicitly confirmed already exists.

    _hitl_correction_banner already instructs the ideation LLM not to do this,
    but on long/complex prompts the instruction can be lost mid-context and the
    model still proposes a contradicting intervention (e.g. "Mark Mid-Block
    Crosswalk" after the human confirmed a crosswalk is already present).

    FIX (this session): previously used an ad hoc existence-phrase check that
    included "confirmed" as a trigger word — but correction_memory entries are
    wrapped as "User confirmed during vision review: <text>", so the wrapper's
    own "confirmed" falsely satisfied the check regardless of what the
    correction actually said (e.g. a correction about bike lane TYPE, not
    existence, still marked "bike lane" as affirmed-existing). Now reuses the
    proven, proximity-bound _AFFIRM_EXISTENCE regex from dual_hitl_issues.py
    (single source of truth for this pattern) which does not include
    "confirmed" as a trigger. Also switched the intervention-side match from
    whole-blob keyword+verb co-occurrence to a proximity window that excludes
    upgrade-verbs (widen/narrow/buffer/protect/...), so "Add Buffered Bike
    Lane" (upgrading an existing facility) is no longer conflated with
    "Mark New Crosswalk" (claiming a missing one).
    """
    if not ivs:
        return ivs
    facts = collect_hitl_confirmed_facts(vision_desc, correction_memory)
    if not facts:
        return ivs
    facts_l = " ".join(facts).lower().replace("crosswalks", "crosswalk")
    affirmed = sorted({
        m.group(1).lower().rstrip("s") for m in _AFFIRM_EXISTENCE.finditer(facts_l)
    })
    if not affirmed:
        return ivs
    kept = []
    for iv in ivs:
        combined = " ".join(
            str(iv.get(f, "")) for f in ("title", "description", "why_needed", "rationale")
        ).lower()
        hit_kw = next((kw for kw in affirmed if _kw_falsely_added(combined, kw)), None)
        if hit_kw:
            print(
                f"  [Ideation] ⚠ SKIPPING intervention contradicting HITL affirmation "
                f"(near '{hit_kw}'): {iv.get('title', '?')[:80]!r}"
            )
            continue
        kept.append(iv)
    return kept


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




def _filter_overscoped_interventions(ivs: list) -> list:
    """Safety-net against interventions that are really full corridor
    redesigns in disguise (should have been a design alternative, not an
    intervention). Heuristic, not semantic — flags for review rather than
    silently dropping, per loud-failure-over-silent-masking. Titles naming
    a whole named concept ("X Greenway", "X Corridor", "X Plaza", "X
    Woonerf") or listing 3+ distinct cross-section elements changing in a
    single intervention's cross_section_changes are the tell-tale signs of
    scope creep past what the prompt constraint allows."""
    _NAMED_CONCEPT_RE = re.compile(
        r"\b(greenway|corridor|woonerf|plaza)\b", re.I
    )
    kept = []
    for iv in ivs:
        title = (iv.get("title") or "").strip()
        changes = iv.get("cross_section_changes")
        n_changes = len(changes) if isinstance(changes, list) else 0
        is_named_concept = bool(_NAMED_CONCEPT_RE.search(title))
        is_broad_realloc = n_changes >= 3
        if is_named_concept or is_broad_realloc:
            print(f"  [ScopeFilter] \u26a0 '{title}' looks like a full corridor "
                  f"redesign, not a scoped intervention "
                  f"(named_concept={is_named_concept}, "
                  f"cross_section_changes={n_changes}) — dropping from "
                  f"interventions list. If this is a false positive, check "
                  f"the ideation prompt's scope constraint and this filter's "
                  f"heuristic together.")
            continue
        kept.append(iv)
    return kept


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
            f"'oversized ~13-ft lanes', 'exposed W-beam guardrail drop-off'),\n"
            f"OR to a gap in STEP 2.5 below, explicitly labeled [SPECULATIVE]\n"
            f"and track='probable' per STEP 2's rules. If an intervention is\n"
            f"neither tied to a visible feature nor labeled per STEP 2's\n"
            f"probable-track framing, do NOT include it — this banner and\n"
            f"STEP 2 govern the SAME rule, not two different ones.\n"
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
        # TOKEN-BUDGET FIX (this session): hitl_nodes.py prepends the correction as
        # "[HITL CORRECTION — AUTHORITATIVE] <text>" AND appends it again verbatim as
        # "[USER CORRECTION] <text>" (intentional audit trail in persisted vision_desc —
        # do NOT change that; other consumers like dual_persona_eval/evaluator.py key off
        # either marker). Here we ALSO re-expand the same text a third time into a larger
        # banner. That's 3x the same correction text in one prompt. Strip the trailing
        # [USER CORRECTION] copy from the LOCAL prompt-assembly string only (not from
        # vision_desc itself, which forcing-question generation and validation still use)
        # when it exactly duplicates the text already captured in the banner — exact-match
        # only, so a distinct later correction in a multi-turn session is never dropped.
        _corr_match = _HITL_CORRECTION_RE.search(vision_desc or "")
        if _corr_match:
            _corr_text = _corr_match.group(1).strip()
            _dup_suffix = f"\n\n[USER CORRECTION] {_corr_text}"
            if _vision_for_prompt.endswith(_dup_suffix):
                _vision_for_prompt = _vision_for_prompt[: -len(_dup_suffix)]
                vision_block = vision_block.replace(
                    f"VISION DESCRIPTION:\n{_vision_for_prompt}{_dup_suffix}\n",
                    f"VISION DESCRIPTION:\n{_vision_for_prompt}\n",
                    1,
                )
                print(f"  [Ideation] Trimmed duplicate [USER CORRECTION] tail "
                      f"({len(_dup_suffix)} chars) — already covered by HITL banner above.")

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
                "widths as the authoritative baseline for cross_section_changes.\n"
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
            "  3. The central median/green area must appear in cross_section_changes\n"
            "     as its own element (e.g. 'central green median').\n"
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

    # FIX (this session): STEP 1.5 forcing-questions generation removed —
    # _generate_forcing_questions/_build_innovation_forcing deleted as redundant
    # with STEP 2.5 gap coverage (see gaps_block below, now sourced from
    # HITL-approved architect_obs). No replacement call needed here.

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

            # FIX (this session): forcing-question citation check removed along with
            # STEP 1.5 / _generate_forcing_questions / _build_innovation_forcing —
            # forcing questions were judged redundant with STEP 2.5's gap coverage
            # (now itself sourced from HITL-approved architect_obs). Retry logic
            # simplified back to RAG-grounding only, its original single purpose.
            _grounded = []
            _rag_needs_retry = False
            if ctx.strip():
                _grounded = [
                    iv for iv in ivs
                    if iv.get("rag_sourced_detail", "").strip().lower() not in ("", "n/a")
                ]
                _expected_min = max(1, len(ivs) // 2)
                _rag_needs_retry = len(_grounded) < _expected_min

            if _rag_needs_retry:
                _retry_suffix = (
                    "\n\n══════════════════════════════════════════════════════\n"
                    "⚠ MANDATORY RETRY — PREVIOUS ATTEMPT FAILED VALIDATION\n"
                    f"Only {len(_grounded)}/{len(ivs)} interventions cited a retrieved chunk.\n"
                    "For THIS attempt, at least HALF of all interventions MUST populate\n"
                    "'rag_sourced_detail' with a specific measurement, section number, or\n"
                    "technical threshold quoted verbatim from the RETRIEVED CHUNKS above.\n"
                    "A document name alone does NOT count — quote a specific fact from the\n"
                    "chunk text. If you cannot find a supporting chunk for an intervention,\n"
                    "write 'n/a'. Do NOT invent section numbers.\n"
                    "══════════════════════════════════════════════════════\n"
                )
                print(f"  [Ideation] ⚠ Retrying with stricter instruction (RAG-grounding)...")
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
                        ivs = _retry_ivs
                        print(f"  [Ideation] ✓ Retry: {len(_retry_grounded)}/{len(ivs)} grounded.")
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
            ivs = _filter_overscoped_interventions(ivs)

            # Attach rag_source at generation time from the chunks that grounded
            # this call — replaces the old backfill from specialist tool calls.
            _chunk_sources: list = []
            for c, _ in (context_chunks or []):
                md = getattr(c, "metadata", {}) or {}
                src = md.get("source")
                if src and src not in _chunk_sources:
                    _chunk_sources.append(src)
            if _chunk_sources:
                for iv in ivs:
                    if iv.get("rag_source"):
                        continue
                    detail = (iv.get("rag_sourced_detail") or "").strip()
                    cited = (iv.get("standard_cited") or "").strip()
                    if not detail or detail.lower() == "n/a":
                        continue
                    detail_l, cited_l = detail.lower(), cited.lower()
                    matched = [
                        s for s in _chunk_sources
                        if s.lower() in detail_l
                        or s.lower() in cited_l
                        or any(
                            tok in detail_l or tok in cited_l
                            for tok in s.lower().replace(".pdf", "").replace("_", " ").split()
                            if len(tok) > 4
                        )
                    ]
                    iv["rag_source"] = matched or list(_chunk_sources)
                _n_sourced = sum(1 for iv in ivs if iv.get("rag_source"))
                print(f"  [Ideation] rag_source attached on {_n_sourced}/{len(ivs)} "
                      f"grounded intervention(s) from {len(_chunk_sources)} chunk source(s).")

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