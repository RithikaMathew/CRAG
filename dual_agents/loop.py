import os
import re
from typing import Tuple, List, Dict, Any

from .expert import run_expert_critique
from .mediator import (
    run_mediator,
    _run_exploratory_mediator,
    _cross_section_structurally_different,
    _cross_section_signature,
)
from .design_space import run_design_space_exploration
from dual_directionality import resolve_oneway
from .feasibility import (
    _alternative_from_interventions,
    _strip_oneway_incompatible_elements,
    _clamp_normalize_and_check_feasibility,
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
    cross_section: dict,
    osm_data: dict,
    state_dot: str,
    typology: str = "",
    hitl_lane_count: int = None,
) -> Tuple[list, float, bool, str, str, dict]:
    # "persona_driven" filter removed (this session) — confirmed dead via
    # repo-wide grep: no code anywhere sets this key on an intervention
    # (specialist agents, which may have once set it, are removed). The
    # filter always kept every intervention; removing it for honesty, not
    # behavior change.
    active_ivs = list(interventions)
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

    # Emphasis from interventions/issues directly — no specialist layer.
    # rag_source is attached at generate_interventions time.
    _dim_labels = []
    for iv in active_ivs[:3]:
        label = (iv.get("design_dimension") or iv.get("title") or "").strip()
        if label and label not in _dim_labels:
            _dim_labels.append(label)
    emphasis = (
        ("Addresses: " + ", ".join(_dim_labels))
        if _dim_labels
        else "Initial alternative seeded from validated issues and RAG evidence"
    )
    tradeoffs = "May not resolve every corridor issue — expected for Option A."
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


def _finalize_alternatives(
    alternatives: list,
    option_a: dict,
    vision_desc: str,
    typology: str,
    clarification_answers: dict,
    xsec_context: str,
    row_ft: float,
    oneway: bool,
    persona_eval_fn,
    design_space: dict,
    log_lines: list,
    persona_evals_history: list = None,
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
    _post_loop_min = max(5, int(os.environ.get("MIN_ALTERNATIVES", "5")))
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

        # FIX: this used to be max(4, gap + 2) — a hardcoded floor of 4 that
        # overshot badly when the real gap was small (e.g. gap=1 still
        # generated 4 exploratory alternatives, producing 8 total instead of
        # 5). Target the exact gap, with a small retry buffer for failures/
        # duplicates, and stop as soon as the target is met so we don't waste
        # API calls generating alternatives that just get trimmed later.
        _exploratory_gap = max(0, _post_loop_min - len(_post_loop_accepted))
        _NUM_EXPLORATORY = _exploratory_gap + 2 if _exploratory_gap else 0
        _exploratory_added = 0
        for _i in range(_NUM_EXPLORATORY):
            if _exploratory_added >= _exploratory_gap:
                break
            _relax_target = _explore_candidates[_i] if _i < len(_explore_candidates) else None
            _fb = _run_exploratory_mediator(
                _explore_seed, vision_desc, typology,
                clarification_answers, xsec_context, row_ft, oneway,
                prior_names=[a.get("name", "") for a in alternatives],
                relax_target=_relax_target,
                persona_eval_fn=persona_eval_fn,
                persona_evals_history=persona_evals_history,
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
            _exploratory_added += 1
            log_lines.append(f"Exploratory alternative added: '{_fb.get('name')}'.")
            print(f"  [DiversityGuard] Added exploratory alternative: '{_fb.get('name')}'.")

    _MIN_ALTERNATIVES = max(5, int(os.environ.get("MIN_ALTERNATIVES", "5")))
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
    _SKEPTIC_MIN_ELIGIBLE = max(5, int(os.environ.get("MIN_ALTERNATIVES", "5")))

    # First pass: mark candidates for blocking.
    _block_candidates: list[int] = []
    for _ri, _alt in enumerate(alternatives):
        _open_attacks = [
            a for a in (_alt.get("skeptic_attacks_on_this") or [])
            if (a.get("text", "").strip() if isinstance(a, dict) else str(a).strip())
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
            if (a.get("text", "").strip() if isinstance(a, dict) else str(a).strip())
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

    # ── Final trim: exactly _MIN_ALTERNATIVES (5) alternatives, always ─────
    # Must run after tier assignment (indices above are only valid against
    # the full pool) but before return. The 3 tiered alternatives are always
    # kept; remaining slots are filled preferring eligible (non-blocked)
    # alternatives in original order, falling back to blocked ones only if
    # there aren't enough eligible to reach the target. Tier indices and
    # recommended_index are then recomputed by object identity against the
    # trimmed list, so 'recommended'/'recommendation_tier' stay correct.
    if len(alternatives) > _MIN_ALTERNATIVES:
        _tier_objs = {id(alternatives[_conv_idx]), id(alternatives[_trans_idx]), id(alternatives[_innov_idx])}
        _kept = [a for a in alternatives if id(a) in _tier_objs]
        _fill_pool_eligible = [a for a in alternatives if id(a) not in _tier_objs and not a.get("skeptic_blocked")]
        _fill_pool_blocked = [a for a in alternatives if id(a) not in _tier_objs and a.get("skeptic_blocked")]
        for _a in _fill_pool_eligible + _fill_pool_blocked:
            if len(_kept) >= _MIN_ALTERNATIVES:
                break
            _kept.append(_a)
        log_lines.append(
            f"Final trim: {len(alternatives)} -> {len(_kept)} alternatives "
            f"(kept all 3 tiered + filled remaining slots)."
        )
        print(f"  [FinalTrim] {len(alternatives)} -> {len(_kept)} alternatives.")
        alternatives = _kept
        _conv_idx  = next(_i for _i, _a in enumerate(alternatives) if _a.get("recommendation_tier") == "conventional")
        _trans_idx = next(_i for _i, _a in enumerate(alternatives) if _a.get("recommendation_tier") == "transitional")
        _innov_idx = next(_i for _i, _a in enumerate(alternatives) if _a.get("recommendation_tier") == "innovative")
        recommended_index = _trans_idx

    return alternatives, recommended_index, log_lines, design_space