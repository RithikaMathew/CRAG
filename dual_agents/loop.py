import os
import re
import copy
from typing import Tuple, List, Dict, Any

from .expert import run_expert_critique
from .mediator import (
    run_mediator,
    _run_exploratory_mediator,
    _cross_section_structurally_different,
    _cross_section_signature,
)
from .design_space import run_design_space_exploration
from .meta import AGENT_TO_PERSONA
from persona_relevance import is_persona_agent
from dual_directionality import resolve_oneway
from .feasibility import (
    _alternative_from_interventions,
    _strip_oneway_incompatible_elements,
    _clamp_normalize_and_check_feasibility,
    _revalidate_specialists_for_alternative,
    _MEDIAN_REFUGE_PATTERN,
)


def _typology_programmatic_block(typology: str) -> str:
    t = (typology or "").lower()
    if not any(x in t for x in (
        "urban commercial", "commercial", "entertainment", "nightlife",
        "high ped", "pedestrian district", "mixed use",
    )):
        return ""
    return (
        "\n\nCORRIDOR TYPOLOGY — TIME-OF-DAY / PROGRAMMATIC USE:\n"
        "Does this corridor exhibit time-of-day use patterns (day vs night, weekday vs weekend)?\n"
        "Are there programmatic closures, flexible street uses, or event-driven pedestrian volumes?\n"
        "If so, how should the design alternatives accommodate this — not just static geometry?\n"
        "At least one alternative must address programmatic/flexible street design explicitly.\n"
    )


def _policy_fingerprint(alt: dict) -> tuple:
    """Fingerprint capturing: lane count, presence of key element types,
    and dominant mode/intervention type. No width dimension — elements
    carry no width anymore (qualitative action-based schema), so the
    fingerprint is purely presence/count of element types plus the
    dominant intervention theme from titles."""
    xs = alt.get("cross_section") or []

    lane_count = 0
    has_bike = False
    has_parking = False
    has_transit = False
    has_curbside_access = False

    for el in xs:
        if not isinstance(el, dict):
            continue
        label = (el.get("label") or "").lower()
        if any(k in label for k in ("travel", "through", "lane")) and not any(
            k in label for k in ("bike", "cycle", "bus", "hov", "transit", "turn")
        ):
            lane_count += 1
        if any(k in label for k in ("bike", "cycle", "bicycle")):
            has_bike = True
        if any(k in label for k in ("parking",)):
            has_parking = True
        if any(k in label for k in ("bus", "hov", "transit")):
            has_transit = True
        if any(k in label for k in ("loading", "access", "curbside")):
            has_curbside_access = True

    title_words = " ".join(
        (iv.get("title") or "").lower()
        for iv in (alt.get("interventions") or [])
        if isinstance(iv, dict)
    )
    if any(k in title_words for k in ("transit", "bus", "hov")):
        iv_type = "transit_facility"
    elif any(k in title_words for k in ("road diet", "lane reduction", "lane narrowing")):
        iv_type = "lane_reduction"
    elif any(k in title_words for k in ("parking", "loading", "curbside")):
        iv_type = "curbside_management"
    elif any(k in title_words for k in ("bike lane", "cycle track", "protected lane", "pbl")):
        iv_type = "bike_facility"
    elif any(k in title_words for k in ("pedestrian", "sidewalk", "crosswalk", "curb")):
        iv_type = "pedestrian_facility"
    else:
        iv_type = "general"

    return (lane_count, has_bike, has_parking, has_transit,
            has_curbside_access, iv_type)


def _init_loop_variables(
    interventions: list,
    specialist_outputs: list,
    cross_section: dict,
    osm_data: dict,
    state_dot: str,
    typology: str = "",
    hitl_lane_count: int = None,
) -> Tuple[list, float, bool, str, str, dict]:
    active_ivs = [iv for iv in interventions if not iv.get("persona_driven")]
    _xsec_elements = (cross_section or {}).get("elements", [])
    _row_ft = (
        (cross_section or {}).get("confirmed_row_ft")
        or (sum(e.get("width_ft", 0) for e in _xsec_elements) if _xsec_elements else None)
    )
    _osm_lanes = (osm_data or {}).get("lane_count") or (osm_data or {}).get("lanes")
    _oneway = resolve_oneway(cross_section, osm_data)
    _dot = state_dot or "State DOT (verify jurisdiction)"

    _xsec_context = ""
    if _xsec_elements:
        _elem_strs = ", ".join(
            f"{e.get('label','?')} {e.get('width_ft',0):.1f}ft"
            for e in _xsec_elements
        )
        _row_note = f" (total ROW: {_row_ft:.1f} ft)" if _row_ft else ""
        _element_labels = [e.get("label", "?") for e in _xsec_elements]
        _oneway_constraint = ""
        if _oneway:
            _oneway_constraint = (
                f"\n\nONE-WAY ROAD CONSTRAINTS — strictly enforced:"
                f"\n  ✗ No opposing traffic lanes or bidirectional travel lanes."
                f"\n  ✗ No counterflow bike lanes (left_bike_lane, left_cycle_track,"
                f"\n    left_protected_bike_lane) unless explicitly labeled two-way PBL."
                f"\n  ✗ No median, centre island, or two-stage crossing refuge islands."
                f"\n  ✓ Crosswalks, high-visibility markings, curb extensions, raised"
                f"\n    crossings, and pedestrian signals ARE compatible with one-way roads."
                f"\n  ✓ Right-side bike lanes and cycle tracks ARE compatible."
                f"\n  Any alternative that violates the ✗ rules will be rejected."
            )
        _xsec_context = (
            f"\nCONFIRMED CROSS-SECTION{_row_note}: {_elem_strs}"
            f"\nOSM lanes: {_osm_lanes or 'unknown'}  |  one-way: {_oneway}"
            f"\nJurisdiction: {_dot}"
        )
        if hitl_lane_count:
            _xsec_context += (
                f"\nHITL-AUTHORITATIVE LANE COUNT: {hitl_lane_count} — "
                f"do not add phantom lanes beyond this count."
            )
        _vest = (cross_section or {}).get("vision_estimated_existing_row_ft")
        if _vest and not _row_ft:
            # Only surfaced as a fallback anchor when there is NO HITL-confirmed
            # element total to reallocate against. Previously this was appended
            # unconditionally whenever cached, so a corridor with a real
            # HITL-confirmed ROW still received a SECOND, independently-derived
            # ROW figure (from a separate vision-text parse) phrased with equal
            # or greater authority ("reuse for all alternatives") right next to
            # the real one — the same dual-derivation pattern already diagnosed
            # for the oneway bug, here applied to ROW. Root-cause candidate for
            # the ~50% undershoot seen across 5 independently-generated concepts
            # in production: the model appears to anchor on this cached estimate
            # rather than the confirmed row line when both are present.
            _xsec_context += (
                f"\nVISION-ESTIMATED EXISTING ROW SUM (no HITL-confirmed "
                f"cross-section available for this corridor): {_vest:.1f} ft. "
                f"Treat this as the total right-of-way to reallocate against."
            )
        elif _vest and _row_ft and abs(_vest - _row_ft) > 5:
            # Both a confirmed total and a cached vision estimate exist and
            # disagree by a nontrivial margin. Per this pipeline's "loud
            # failure over silent masking" principle: surface the discrepancy
            # in logs for human visibility rather than silently picking one or
            # feeding both to the model as if they were equally authoritative.
            print(
                f"  [Loop] \u26a0 vision-estimated ROW ({_vest:.1f} ft) diverges "
                f"from HITL-confirmed ROW ({_row_ft:.1f} ft) by "
                f"{abs(_vest - _row_ft):.1f} ft — using the HITL-confirmed value "
                f"only; vision estimate is not sent to the model."
            )
        _xsec_context += (
            f"\n\nDESIGN ALTERNATIVES — POLICY CHOICE REQUIREMENT"
            f"\nEach alternative must represent a DISTINCT POLICY POSITION — a different"
            f"\nanswer to the question 'who does this street primarily serve?'. Acceptable"
            f"\npolicy axes (choose the one most relevant to this corridor):"
            f"\n  • Pedestrian district — maximise footway/plaza realm, remove travel lanes"
            f"\n  • Protected bike corridor — continuous protected facility, remove parking or"
            f"\n    narrow lanes to fund it"
            f"\n  • Transit priority — dedicate lane(s) to bus/HOV, remove general-purpose lane"
            f"\n  • Balanced mobility — moderate improvements across all modes, no mode"
            f"\n    dramatically gains or loses"
            f"\n  • Low-cost quick-build — paint/flex-post only, no permanent geometry change,"
            f"\n    maximum reversibility"
            f"\nAlternatives that keep the same action (add/remove/widen/narrow/unchanged)"
            f"\non every element as a prior alternative are REJECTED as duplicates."
            f"\nEach alternative must change WHICH element TYPE gains space and which"
            f"\nloses it — not restate the same set of changes."
            f"\nYou MAY add new element types (e.g. transit lane, shared plaza, loading zone)"
            f"\nor remove existing ones — as long as the resulting cross-section is physically"
            f"\nbuildable."
            f"{_oneway_constraint}"
            f"{_typology_programmatic_block(typology)}"
        )

    if _oneway and active_ivs:
        active_ivs, _pre_removed_count = _strip_oneway_incompatible_elements(active_ivs, True)
        if _pre_removed_count:
            print(
                f"  [OnewayPreFilter] Stripped {_pre_removed_count} oneway-incompatible "
                f"element(s) from baseline interventions."
            )

    primary_agents = [
        so for so in specialist_outputs
        if so.get("relevance") == "primary" and so.get("agent_id") in AGENT_TO_PERSONA
    ]

    # Aggregate RAG sources surfaced by primary specialist agents (populated by
    # dual_agents/specialist.py's tool-execution loop — so["rag_sources"]).
    # There's no per-intervention join key back to a specific specialist agent
    # in this schema (interventions and specialist_outputs are independent
    # lists), so the aggregate source set is attached to every active_iv as a
    # "grounded-by" citation rather than fabricating a precise per-intervention
    # mapping that the data doesn't support. This is what makes
    # _summarize_specialist_recommendations' iv.get("rag_source") check
    # (gemini_loop.py) actually fire instead of silently finding nothing.
    _agg_rag_sources: list = []
    for _so in primary_agents:
        for _src in (_so.get("rag_sources") or []):
            if _src not in _agg_rag_sources:
                _agg_rag_sources.append(_src)
    if _agg_rag_sources:
        for _iv in active_ivs:
            if not _iv.get("rag_source"):
                _iv["rag_source"] = _agg_rag_sources

    emphasis = (
        "Balances primary stakeholder needs: "
        + ", ".join(AGENT_TO_PERSONA.get(so.get("agent_id", ""), so.get("agent_id", ""))
                    for so in primary_agents[:3])
        or "Initial alternative seeded from validated issues and RAG evidence"
    )
    tradeoffs = "May not resolve all specialist objections — expected for Option A."
    option_a = _alternative_from_interventions(
        "Compliance-First Safety Package",
        emphasis,
        tradeoffs,
        list(active_ivs),
        resolves_from=None,
        oneway=_oneway,
    )
    if _oneway:
        option_a["oneway"] = True
        option_a["_oneway"] = True

    return active_ivs, _row_ft, _oneway, _dot, _xsec_context, option_a


def run_design_alternatives_loop(
    interventions: list,
    specialist_outputs: list,
    vision_desc: str = "",
    typology: str = "",
    query: str = "",
    clarification_answers: dict = None,
    max_options: int = 5,
    cross_section: dict = None,
    osm_data: dict = None,
    state_dot: str = "",
    persona_eval_fn=None,
    osm_context: str = "",
    design_space: dict = None,
    correction_memory: list = None,
    hitl_lane_count: int = None,
) -> tuple:
    log_lines = []
    active_ivs, _row_ft, _oneway, _dot, _xsec_context, option_a = _init_loop_variables(
        interventions, specialist_outputs, cross_section, osm_data, state_dot,
        typology=typology, hitl_lane_count=hitl_lane_count,
    )

    _num_concepts = min(max_options, int(os.environ.get("DESIGN_SPACE_CONCEPTS", "5")))
    if design_space is None:
        print("  [DesignSpace] Running design-space exploration before alternatives...")
        design_space = run_design_space_exploration(
            vision_desc=vision_desc,
            query=query,
            cross_section=cross_section,
            osm_context=osm_context,
            specialist_outputs=specialist_outputs,
            row_ft=_row_ft,
            oneway=_oneway,
            num_concepts=_num_concepts,
        )
    _concepts = design_space.get("concepts") or []
    _concept_names = [c.get("name") for c in _concepts if c.get("name")]
    _philosophy_names = _concept_names or [
        "Pedestrian District",
        "Protected Bike Corridor",
        "Transit-Priority Reallocation",
        "Balanced Mobility",
        "Low-Cost Quick-Build",
    ]

    _used_concept_indices: set = set()

    # Concrete structural requirement per axis when it is the HIGH priority for
    # a concept. Without this, only vehicle_throughput/pedestrian_realm had a
    # hard requirement and every other axis (transit, bicycle_network,
    # loading_access) got only the generic "MUST maximize" line — which the
    # LLM was observed to ignore, defaulting to a lane-reduction move regardless
    # of which axis was actually High (confirmed via _policy_fingerprint
    # collisions: alternatives named "Transit Priority..." repeatedly produced
    # has_transit=False). Keyed by axis name so adding a new axis in
    # design_space.py only needs an entry here, not a prompt rewrite.
    _AXIS_HIGH_REQUIREMENT = {
        "vehicle_throughput": (
            "If 'vehicle_throughput' is LOW, remove a travel lane — this axis is "
            "satisfied by lane count, not lane width."
        ),
        "pedestrian_realm": (
            "If 'pedestrian_realm' is HIGH, widen sidewalks to \u226520ft (combined "
            "sidewalk + furnishing/tree zone)."
        ),
        "transit": (
            "If 'transit' is HIGH, the cross_section MUST include a dedicated "
            "bus/HOV/transit-priority element (label containing 'bus', 'hov', or "
            "'transit') at \u22653.5m (11.5ft) width — a transit-themed name or "
            "rationale with no such element in cross_section does NOT satisfy "
            "this axis."
        ),
        "bicycle_network": (
            "If 'bicycle_network' is HIGH, the cross_section MUST include a "
            "protected bike/cycle element (label containing 'bike' or 'cycle') "
            "at \u22651.8m (6ft) width, not merely a painted lane."
        ),
        "loading_access": (
            "If 'loading_access' is HIGH, the cross_section MUST include a "
            "dedicated loading/curbside-access element (label containing "
            "'loading', 'curbside', or 'access') distinct from general parking."
        ),
    }

    def _concept_context(idx: int) -> str:
        if not _concepts:
            return ""
        # Pick the next unused concept to ensure each alternative gets a distinct policy
        _available = [i for i in range(len(_concepts)) if i not in _used_concept_indices]
        concept_idx = _available[0] if _available else (idx % len(_concepts))
        _used_concept_indices.add(concept_idx)
        concept = _concepts[concept_idx]
        prio_lines = ", ".join(
            f"{k}={v}" for k, v in (concept.get("priorities") or {}).items()
        )
        highs = [k for k, v in (concept.get("priorities") or {}).items() if v == "High"]
        lows = [k for k, v in (concept.get("priorities") or {}).items() if v == "Low"]
        _high_requirements = "\n".join(
            f"  • {_AXIS_HIGH_REQUIREMENT[k]}" for k in highs if k in _AXIS_HIGH_REQUIREMENT
        )
        _low_requirements = "\n".join(
            f"  • If '{k}' is LOW, this concept does NOT need that axis's structural "
            f"element at all — omit or minimize it rather than including a token amount."
            for k in lows
        )
        return (
            f"\n\nDESIGN SPACE CONCEPT (mandatory policy position for this alternative):\n"
            f"  Name: {concept.get('name', '?')}\n"
            f"  Objective priorities: {prio_lines}\n"
            f"  Rationale: {concept.get('rationale', '')}\n"
            f"  HIGH priority axes (MUST maximize in cross-section): {', '.join(highs) or 'none'}\n"
            f"  LOW priority axes (MUST minimize or remove): {', '.join(lows) or 'none'}\n"
            f"Your cross-section MUST maximize the High-priority axes and minimize the Low-priority "
            f"axes — not a generic 'add bike lanes and narrow lanes' tweak, and not whatever "
            f"structural move (e.g. lane reduction) you would default to regardless of which "
            f"axis is actually High. Concrete per-axis requirements for THIS concept:\n"
            f"{_high_requirements or '  (no axis-specific requirement for this concept)'}\n"
            f"{_low_requirements}\n"
            f"A concept named after an axis (e.g. 'Transit Priority') with no corresponding "
            f"structural element in cross_section is INVALID — the name must match the geometry.\n"
        )

    alternatives = [option_a]
    log_lines.append("Option A created from specialist consensus (internal ideation package).")
    current = option_a

    resolved_attacks_history: list = []
    _recent_attack_sets: list = []

    _HARD_CEILING = max(max_options, int(os.environ.get("MAX_ALTERNATIVES", "8")))
    _MAX_CONSEC_INFEASIBLE = 6
    idx = 0
    converged = False
    _consec_infeasible = 0
    persona_evals_history: list = []

    while idx < _HARD_CEILING:
        persona_evals: dict = {}
        if persona_eval_fn is not None:
            try:
                persona_evals = persona_eval_fn(current) or {}
                current["persona_evaluations"] = persona_evals
                log_lines.append(
                    f"Persona eval on {current.get('name')}: "
                    f"{len(persona_evals)} persona(s) evaluated."
                )
            except Exception as _pe:
                log_lines.append(f"Persona eval failed on {current.get('name')}: {_pe}")

        if persona_evals:
            persona_evals_history.append({
                "round": idx,
                "alternative": current.get("name"),
                "evals": persona_evals,
            })

        _prior_attacks = list(current.get("skeptic_attacks_on_this") or [])

        # Skip the skeptic LLM call on the final iteration — its output cannot
        # produce another alternative, so the call cost is pure waste.
        if idx == _HARD_CEILING - 1:
            log_lines.append(
                f"ExpertCritique skipped on {current.get('name')}: "
                f"final iteration (idx={idx}, ceiling={_HARD_CEILING})."
            )
            print(f"  [ExpertCritique] Skipping final-iteration skeptic call "
                  f"(idx={idx}, ceiling={_HARD_CEILING}) — no further alternatives possible.")
            current["skeptic_attacks_on_this"] = []
            converged = True
            break

        skeptic = run_expert_critique(
            current, specialist_outputs, persona_evals=persona_evals,
            persona_evals_history=persona_evals_history,
            resolved_attacks_history=resolved_attacks_history,
            prior_round_attacks=_prior_attacks,
            oneway=_oneway,
            row_ft=_row_ft,
        )
        attacks = skeptic.get("attacks") or []
        current["skeptic_attacks_on_this"] = attacks
        _unresolved_count = len(skeptic.get("unresolved_from_history") or [])
        log_lines.append(
            f"ExpertCritique on {current.get('name')}: satisfied={skeptic.get('satisfied')} "
            f"attacks={len(attacks)} (unresolved-from-history={_unresolved_count})"
        )

        _attack_words = frozenset(" ".join(attacks).lower().split())
        _recent_attack_sets.append(_attack_words)
        if len(_recent_attack_sets) > 4:
            _recent_attack_sets = _recent_attack_sets[-4:]
        if len(_recent_attack_sets) >= 4:
            _jaccards = []
            for _i in range(1, len(_recent_attack_sets)):
                _a, _b = _recent_attack_sets[_i - 1], _recent_attack_sets[_i]
                _j = len(_a & _b) / len(_a | _b) if (_a | _b) else 0.0
                _jaccards.append(_j)
            if all(j > 0.70 for j in _jaccards):
                log_lines.append(
                    f"Stall detected (Jaccard overlaps {[f'{j:.2f}' for j in _jaccards]} "
                    f"over last 4 rounds) — forcing convergence."
                )
                print(
                    f"  [Supervisor] Stall detected: Jaccard={_jaccards[-1]:.2f} "
                    f"above threshold 0.70 over last 4 rounds — forcing convergence."
                )
                current["skeptic_attacks_on_this"] = []
                converged = True
                break

        if not attacks and not skeptic.get("satisfied"):
            skeptic["satisfied"] = True

        if skeptic.get("satisfied") or not attacks:
            current["skeptic_attacks_on_this"] = []
            _MIN_ALTERNATIVES = min(4, max(3, int(os.environ.get("MIN_ALTERNATIVES", "3"))))

            def _accepted_count(alt_list: list) -> int:
                cnt = 0
                for _a in alt_list:
                    if _a.get("skeptic_blocked"):
                        continue
                    cnt += 1
                return cnt

            _accepted_so_far = _accepted_count(alternatives)
            if _accepted_so_far >= _MIN_ALTERNATIVES:
                log_lines.append(
                    f"Skeptic satisfied on {current.get('name')} but accepted alternatives="
                    f"{_accepted_so_far} ≥ {_MIN_ALTERNATIVES} — converged, stopping loop."
                )
                converged = True
                break

            log_lines.append(
                f"Skeptic satisfied on {current.get('name')} but only "
                f"{_accepted_so_far}/{_MIN_ALTERNATIVES} accepted alternatives so far "
                f"— forcing mediator to continue."
            )
            attacks = [
                f"Required minimum {_MIN_ALTERNATIVES} ACCEPTED alternatives not reached "
                f"(currently {_accepted_so_far}). Generate a spatially distinct alternative "
                f"with a different structural approach from all prior alternatives."
            ]
            skeptic = dict(skeptic)
            skeptic["attacks"] = attacks
            skeptic["satisfied"] = False

        _trial_ivs = active_ivs
        # Compute concept context ONCE per outer iteration — consuming it on every
        # regen attempt was draining _used_concept_indices prematurely, causing
        # concepts to run out and the mediator to cycle the same concept repeatedly.
        _concept_ctx = _concept_context(idx)
        _row_feedback = ""

        mediator = run_mediator(
            current, skeptic, specialist_outputs,
            clarification_answers, vision_desc, typology,
            xsec_context=_xsec_context + _concept_ctx,
            row_ft=_row_ft,
            prior_names=[a.get("name", "") for a in alternatives],
            persona_evals=persona_evals,
            oneway=_oneway,
            correction_memory=correction_memory,
            row_validation_feedback=_row_feedback,
        )
        next_alt = mediator.get("next_alternative")
        if isinstance(next_alt, dict):
            _trial_ivs = next_alt.get("interventions") or active_ivs
            if isinstance(_trial_ivs, list) and _trial_ivs:
                _trial_ivs, _row_feasible, _infeasible_reason, _row_val = (
                    _clamp_normalize_and_check_feasibility(
                        _trial_ivs, next_alt, _oneway, _row_ft,
                    )
                )

        if not isinstance(next_alt, dict):
            _accepted_so_far = sum(
                1 for _a in alternatives
                if not _a.get("skeptic_blocked")
            )
            log_lines.append(
                f"Mediator returned no alternative on attempt for "
                f"{current.get('name')} (accepted so far: {_accepted_so_far}) — retrying once."
            )
            mediator = run_mediator(
                current, skeptic, specialist_outputs,
                clarification_answers, vision_desc, typology,
                xsec_context=_xsec_context + _concept_ctx,
                row_ft=_row_ft,
                prior_names=[a.get("name", "") for a in alternatives],
                persona_evals=persona_evals,
                oneway=_oneway,
                correction_memory=correction_memory,
                row_validation_feedback=_row_feedback,
            )
            next_alt = mediator.get("next_alternative")
            if not isinstance(next_alt, dict):
                raise RuntimeError(
                    f"Mediator failed to produce alternative for '{current.get('name')}' "
                    f"after retry (design concept: {_philosophy_names[idx % len(_philosophy_names)]}). "
                    f"Inspect mediator LLM response."
                )
            _trial_ivs = next_alt.get("interventions") or active_ivs
            if isinstance(_trial_ivs, list) and _trial_ivs:
                _trial_ivs, _row_feasible, _infeasible_reason, _row_val = (
                    _clamp_normalize_and_check_feasibility(
                        _trial_ivs, next_alt, _oneway, _row_ft,
                    )
                )

        philosophy_name = _philosophy_names[idx % len(_philosophy_names)]
        next_alt.setdefault("name", philosophy_name)
        _generic = re.match(r"^Option\s+[A-E]\s*[—\-]", next_alt.get("name", ""))
        if _generic:
            next_alt["name"] = philosophy_name

        _attacks_resolved_raw = mediator.get("attacks_resolved") or []
        _resolved_pairs = []
        _resolved_texts = []
        for item in _attacks_resolved_raw:
            if isinstance(item, dict):
                a_text = item.get("attack", "")
                a_res = item.get("resolution", "")
                if a_text:
                    _resolved_pairs.append({"attack": a_text, "resolution": a_res})
                    _resolved_texts.append(a_res or a_text)
            elif isinstance(item, str):
                _resolved_texts.append(item)

        next_alt.setdefault(
            "emphasis",
            _resolved_texts[0] if _resolved_texts else "Revised design",
        )
        next_alt.setdefault("tradeoffs", "; ".join(mediator.get("accepted_tradeoffs") or []) or "Residual trade-offs accepted.")
        next_ivs = _trial_ivs

        built = _alternative_from_interventions(
            next_alt.get("name"),
            next_alt.get("emphasis", ""),
            next_alt.get("tradeoffs", ""),
            next_ivs,
            resolves_from=current.get("name"),
            description=next_alt.get("description", ""),
            design_specs=next_alt.get("design_specs", ""),
            rag_sources=next_alt.get("rag_sources") or [],
            rationale=next_alt.get("rationale", ""),
            oneway=_oneway,
        )
        built["attacks_resolved"] = list(current.get("attacks_resolved") or []) + _resolved_texts
        built["accepted_tradeoffs"] = mediator.get("accepted_tradeoffs") or []
        if _oneway:
            built["oneway"] = True
            built["_oneway"] = True

        # If lane count mismatch detected, append to row_feedback for next iteration
        _lc_mismatch = built.pop("lane_count_mismatch", "")
        if _lc_mismatch:
            _row_feedback = (_row_feedback or "") + f"\n\n{_lc_mismatch}"
            log_lines.append(f"Lane count mismatch detected in '{built.get('name','?')}' — feedback injected for next mediator call.")

        _built_xs = built.get("cross_section") or []
        _dup = any(
            alt.get("cross_section") == _built_xs
            for alt in alternatives
            if alt.get("cross_section")
        )
        if _dup and _built_xs:
            log_lines.append(
                f"Rejected {built.get('name')}: identical cross-section to prior alternative "
                f"— continuing loop (not terminating)."
            )
            idx += 1
            continue

        # Policy-position dedup: reject if the (label, action) signature is
        # identical to an existing alternative. FIX: this used to compare
        # labels only, which was correct when widths carried the real
        # differentiation (same labels, different widths = same policy).
        # Under the qualitative contract there's no width left to carry that
        # differentiation — the element inventory is largely fixed across
        # alternatives and only the ACTION per element differs (add vs widen
        # vs unchanged). Comparing labels alone would now falsely flag almost
        # every alternative after the first as a duplicate. Reusing
        # _cross_section_signature (label+action) fixes this and avoids a
        # second hand-rolled signature implementation.
        _built_type_sig = frozenset(k for k, _ in _cross_section_signature(_built_xs))
        _policy_dup = any(
            frozenset(k for k, _ in _cross_section_signature(alt.get("cross_section") or [])) == _built_type_sig
            for alt in alternatives
            if alt.get("cross_section") and _built_type_sig
        )
        if _policy_dup:
            log_lines.append(
                f"Rejected {built.get('name')}: same element/action signature as a prior "
                f"alternative — mediator must propose a different policy position "
                f"(different element types or actions)."
            )
            idx += 1
            continue

        _prev_xs = current.get("cross_section") or []
        if _cross_section_structurally_different(_prev_xs, _built_xs):
            try:
                specialist_outputs = _revalidate_specialists_for_alternative(
                    built, specialist_outputs, vision_desc, typology, query,
                    clarification_answers=clarification_answers,
                )
                log_lines.append(
                    f"Structural change detected ({current.get('name')} → {built.get('name')}) "
                    f"— re-validated specialist agent(s)."
                )
            except Exception as _rv:
                log_lines.append(f"Specialist re-validation failed: {_rv}")
                built["specialist_revalidation_skipped"] = str(_rv)

        for pair in _resolved_pairs:
            resolved_attacks_history.append({
                "attack": pair["attack"],
                "alternative": built.get("name"),
                "claimed_resolution": pair["resolution"],
            })
        if len(resolved_attacks_history) > 12:
            resolved_attacks_history = resolved_attacks_history[-12:]

        _fp = _policy_fingerprint(built)
        _existing_fps = {_policy_fingerprint(a) for a in alternatives}
        if _fp in _existing_fps:
            log_lines.append(
                f"DiversityConstraint: rejected '{built.get('name')}' — duplicate policy "
                f"fingerprint primary={_fp[0]} secondary={_fp[1]} iv_type={_fp[2]}."
            )
            print(
                f"  [DiversityConstraint] Duplicate fingerprint {_fp} — "
                f"skipping '{built.get('name')}' (need distinct policy position)."
            )
            idx += 1
            continue

        alternatives.append(built)
        current = built
        _consec_infeasible = 0
        idx += 1
        log_lines.append(f"Created {built.get('name')} resolving {len(built.get('attacks_resolved', []))} attack(s).")

    if not converged and idx >= _HARD_CEILING:
        log_lines.append(f"Hard ceiling ({_HARD_CEILING}) reached — stopping loop.")

    return _finalize_alternatives(
        alternatives, option_a, specialist_outputs, vision_desc, typology,
        clarification_answers, _xsec_context, _row_ft, _oneway, persona_eval_fn,
        design_space, log_lines,
    )


def _finalize_alternatives(
    alternatives: list,
    option_a: dict,
    specialist_outputs: list,
    vision_desc: str,
    typology: str,
    clarification_answers: dict,
    xsec_context: str,
    row_ft: float,
    oneway: bool,
    persona_eval_fn,
    design_space: dict,
    log_lines: list,
) -> tuple:
    """Post-generation pipeline shared by every alternative-generation
    strategy (the Qwen-mediator loop below, the Gemini concept loop in
    gemini_loop.py, or any future generator): diversity backfill, skeptic-
    block gating, and 3-tier (conventional/transitional/innovative)
    recommendation assignment. Extracted verbatim from the former tail of
    run_design_alternatives_loop — do not duplicate this logic in a new
    generator; call this on whatever `alternatives` list it produces.
    """
    # ── Post-loop diversity guard ─────────────────────────────────────────────
    _post_loop_min = max(3, int(os.environ.get("MIN_ALTERNATIVES", "3")))
    _post_loop_accepted = [
        a for a in alternatives
        if not a.get("skeptic_blocked")
    ]
    if len(_post_loop_accepted) < _post_loop_min:
        log_lines.append(
            f"Post-loop diversity guard triggered: only {len(_post_loop_accepted)} accepted "
            f"alternative(s) (need {_post_loop_min}). "
            "Generating exploratory alternatives via mediator (relaxing different "
            "cross-section elements each time)."
        )
        print(f"  [DiversityGuard] Only {len(_post_loop_accepted)} accepted alternative(s) — generating exploratory alternatives.")

        _explore_seed = _post_loop_accepted[-1] if _post_loop_accepted else option_a
        _explore_candidates = []
        for el in (_explore_seed.get("cross_section") or []):
            if not isinstance(el, dict):
                continue
            label = (el.get("label") or "").strip()
            if not label or _MEDIAN_REFUGE_PATTERN.search(label):
                continue
            ll = label.lower()
            if any(x in ll for x in ("sidewalk", "footway", "pedestrian", "bike", "cycle")):
                continue
            if label not in _explore_candidates:
                _explore_candidates.append(label)

        _NUM_EXPLORATORY = max(4, _post_loop_min - len(_post_loop_accepted) + 2)
        for _i in range(_NUM_EXPLORATORY):
            _relax_target = _explore_candidates[_i] if _i < len(_explore_candidates) else None
            _fb = _run_exploratory_mediator(
                _explore_seed, specialist_outputs, vision_desc, typology,
                clarification_answers, xsec_context, row_ft, oneway,
                prior_names=[a.get("name", "") for a in alternatives],
                relax_target=_relax_target,
                persona_eval_fn=persona_eval_fn,
            )
            if _fb is None:
                log_lines.append(
                    f"Exploratory alternative {_i+1} generation failed or was infeasible — skipped."
                )
                print(f"  [DiversityGuard] Exploratory alternative {_i+1} skipped (no valid output).")
                continue
            # FIX: this used to key on (label, width_m) — width_m no longer
            # exists on elements, so el.get("width_m", 0.0) silently defaulted
            # to 0.0 for every element, collapsing the key to label-only and
            # over-flagging exploratory alternatives as duplicates. Reusing
            # _cross_section_signature (label+action) gives the real signal.
            _fb_key = _cross_section_signature(_fb.get("cross_section") or [])
            _duplicate = any(
                _cross_section_signature(alt.get("cross_section") or []) == _fb_key
                for alt in alternatives
            )
            if _duplicate and _fb_key:
                log_lines.append(
                    f"Exploratory alternative {_i+1} rejected: duplicate cross-section."
                )
                continue
            _fb["_is_diversity_fallback"] = True
            if oneway:
                _fb["oneway"] = True
                _fb["oneway"] = True
            alternatives.append(_fb)
            log_lines.append(f"Exploratory alternative added: '{_fb.get('name')}'.")
            print(f"  [DiversityGuard] Added exploratory alternative: '{_fb.get('name')}'.")

    _MIN_ALTERNATIVES = max(3, int(os.environ.get("MIN_ALTERNATIVES", "3")))
    _accepted = [
        a for a in alternatives
        if not a.get("skeptic_blocked")
    ]
    if len(_accepted) < _MIN_ALTERNATIVES:
        # FIX: _concept_names was a local from run_design_alternatives_loop
        # (a different function's scope) — undefined here, would raise
        # NameError instead of the intended RuntimeError. design_space is
        # already a param of this function; derive concept names from the
        # same source (design_space["concepts"]) that line 294 originally used.
        _concept_names = [
            c.get("name") for c in (design_space or {}).get("concepts") or []
            if c.get("name")
        ]
        raise RuntimeError(
            f"Only {len(_accepted)} accepted alternative(s) after design-space exploration "
            f"(minimum {_MIN_ALTERNATIVES}). Design concepts: {_concept_names}. "
            f"Review mediator output and design-space matrix."
        )

    _SKEPTIC_BLOCK_THRESHOLD = int(os.environ.get("SKEPTIC_BLOCK_THRESHOLD", "5"))
    # Proportional threshold: block only if unresolved attacks also exceed
    # SKEPTIC_BLOCK_RATIO of the total attacks ever raised on this alternative.
    # This prevents a verbose skeptic (14 boilerplate attacks) from blocking an
    # alternative that a terse skeptic (4 attacks) would pass — the raw count
    # reflects skeptic verbosity, not design quality.
    _SKEPTIC_BLOCK_RATIO = float(os.environ.get("SKEPTIC_BLOCK_RATIO", "0.6"))
    # Minimum eligible pool: if hard-blocking would leave fewer than this many
    # eligible alternatives, demote to a soft warning instead. Ensures 3-tier
    # selection always has at least 3 candidates so Balanced/Conventional cannot
    # be structurally forced onto the same index.
    _SKEPTIC_MIN_ELIGIBLE = max(3, int(os.environ.get("MIN_ALTERNATIVES", "3")))

    # First pass: mark candidates for blocking.
    _block_candidates: list[int] = []
    for _ri, _alt in enumerate(alternatives):
        _open_attacks = [
            a for a in (_alt.get("skeptic_attacks_on_this") or [])
            if a and a.strip()
        ]
        _total_attacks = len(_open_attacks) + len(_alt.get("attacks_resolved") or [])
        _ratio = len(_open_attacks) / _total_attacks if _total_attacks else 0.0
        if len(_open_attacks) >= _SKEPTIC_BLOCK_THRESHOLD and _ratio >= _SKEPTIC_BLOCK_RATIO:
            _block_candidates.append(_ri)

    # Second pass: enforce floor — demote to soft warning if blocking would
    # leave fewer than _SKEPTIC_MIN_ELIGIBLE eligible alternatives.
    _would_remain = len(alternatives) - len(_block_candidates)
    for _ri, _alt in enumerate(alternatives):
        _open_attacks = [
            a for a in (_alt.get("skeptic_attacks_on_this") or [])
            if a and a.strip()
        ]
        _total_attacks = len(_open_attacks) + len(_alt.get("attacks_resolved") or [])
        _ratio = len(_open_attacks) / _total_attacks if _total_attacks else 0.0
        if _ri in _block_candidates and _would_remain >= _SKEPTIC_MIN_ELIGIBLE:
            _alt["skeptic_blocked"] = True
            _alt["skeptic_blocked_attacks"] = _open_attacks
            print(
                f"  [SkepticGate] ⚠ '{_alt.get('name','?')}' has {len(_open_attacks)} "
                f"unresolved skeptic attack(s) (≥ threshold {_SKEPTIC_BLOCK_THRESHOLD}, "
                f"ratio={_ratio:.0%}) — excluded from recommendation."
            )
        else:
            _alt.pop("skeptic_blocked", None)
            _alt.pop("skeptic_blocked_attacks", None)
            if _open_attacks:
                _floor_note = " (floor: kept eligible to maintain 3-track pool)" if _ri in _block_candidates else ""
                print(
                    f"  [SkepticGate] ✓ '{_alt.get('name','?')}' has {len(_open_attacks)} "
                    f"open attack(s) (ratio={_ratio:.0%}){_floor_note} — eligible."
                )

    def _is_eligible(alt: dict) -> bool:
        return not alt.get("skeptic_blocked")

    _eligible_indices = [_ri for _ri, _a in enumerate(alternatives) if _is_eligible(_a)]

    if not _eligible_indices:
        _eligible_indices = list(range(len(alternatives)))
        log_lines.append("All alternatives skeptic-blocked — using all for tier selection.")

    # ── 3-tier recommendation: conventional → transitional → innovative ────
    # Distance metric: symmetric-difference size on cross-section signatures
    # relative to Option A (alternatives[0]). Higher = more structurally different.
    def _xs_distance_from_option_a(ri: int) -> float:
        sig_a = set(_cross_section_signature(option_a.get("cross_section") or []))
        sig_b = set(_cross_section_signature(alternatives[ri].get("cross_section") or []))
        union = sig_a | sig_b
        if not union:
            return 0.0
        return len(sig_a.symmetric_difference(sig_b)) / len(union)

    _eligible_with_dist = sorted(
        [(_xs_distance_from_option_a(ri), ri) for ri in _eligible_indices],
        key=lambda x: x[0],
    )

    # Tier assignment: split eligible pool into thirds by distance.
    # With fewer than 3 eligible we fill tiers by position.
    _n = len(_eligible_with_dist)
    if _n >= 3:
        _third = _n // 3
        _conventional_candidates = _eligible_with_dist[:_third or 1]
        _innovative_candidates   = _eligible_with_dist[-(_third or 1):]
        _transitional_candidates = _eligible_with_dist[(_third or 1):-((_third or 1))]
        if not _transitional_candidates:
            _transitional_candidates = [_eligible_with_dist[_n // 2]]
    elif _n == 2:
        _conventional_candidates = [_eligible_with_dist[0]]
        _innovative_candidates   = [_eligible_with_dist[1]]
        _transitional_candidates = [_eligible_with_dist[0]]  # reuse closest
    else:
        _conventional_candidates = _eligible_with_dist
        _innovative_candidates   = _eligible_with_dist
        _transitional_candidates = _eligible_with_dist

    # Within each tier prefer non-fallback alternatives.
    def _pick_tier(candidates):
        non_fb = [
            (d, ri) for d, ri in candidates
            if not alternatives[ri].get("_is_row_fallback")
            and not alternatives[ri].get("_is_diversity_fallback")
            and not alternatives[ri].get("_is_deterministic_fallback")
        ]
        return (non_fb or candidates)[0][1]

    _conv_idx  = _pick_tier(_conventional_candidates)
    _innov_idx = _pick_tier(_innovative_candidates)
    _trans_idx = _pick_tier(_transitional_candidates)

    # Deduplicate: if tiers collapse to same index, nudge to next eligible.
    _tier_indices = {_conv_idx, _trans_idx, _innov_idx}
    _remaining = [ri for _, ri in _eligible_with_dist if ri not in _tier_indices]
    if _trans_idx == _conv_idx and _remaining:
        _trans_idx = _remaining[0]
        _tier_indices.add(_trans_idx)
    if _innov_idx in (_conv_idx, _trans_idx) and _remaining:
        _innov_idx = next((ri for ri in _remaining if ri not in _tier_indices), _innov_idx)

    # primary recommended_index is the transitional (middle) option — keeps
    # backward compatibility for callers that only read recommended_index.
    recommended_index = _trans_idx

    _tier_map = {
        _conv_idx:  "conventional",
        _trans_idx: "transitional",
        _innov_idx: "innovative",
    }

    for _ri, _alt in enumerate(alternatives):
        _tier = _tier_map.get(_ri)
        _alt["recommended"] = _tier is not None
        if _tier:
            _alt["recommendation_tier"] = _tier
        else:
            _alt.pop("recommendation_tier", None)

    log_lines.append(
        f"3-tier recommendations: "
        f"conventional='{alternatives[_conv_idx].get('name')}' (dist={_xs_distance_from_option_a(_conv_idx):.2f}), "
        f"transitional='{alternatives[_trans_idx].get('name')}' (dist={_xs_distance_from_option_a(_trans_idx):.2f}), "
        f"innovative='{alternatives[_innov_idx].get('name')}' (dist={_xs_distance_from_option_a(_innov_idx):.2f})."
    )
    print(
        f"  [Recommend] conventional='{alternatives[_conv_idx].get('name')}' | "
        f"transitional='{alternatives[_trans_idx].get('name')}' | "
        f"innovative='{alternatives[_innov_idx].get('name')}'"
    )

    return alternatives, recommended_index, log_lines, design_space