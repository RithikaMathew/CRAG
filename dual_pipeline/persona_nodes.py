import os
import re
import json
from typing import List, Dict, Any, Optional

from .state import PipelineState, get_confirmed_vision, get_confirmed_cross_section, get_confirmed_osm_data
from dual_directionality import resolve_oneway
from cross_section_render import render_shortlisted_alternatives
from .persona_validation import _validate_persona_evals
from .alternatives_nodes import node_design_alternatives
from dual_agents import specialist_outputs_to_persona_evaluations
from dual_persona_eval import (
    run_persona_evaluation_with_negotiation,
    _annotate_intervention_personas,
    roadway_engineer_consensus,
)
from dual_report import synthesize_report, save_report


def _default_active_personas(state: PipelineState) -> list:
    from dual_personas import PERSONAS
    from persona_relevance import is_persona_relevant

    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    
    personas = [
        p for p in PERSONAS
        if is_persona_relevant(
            p,
            vision_desc=confirmed_vision,
            query=state.get("query", ""),
            osm_context=state.get("osm_context", ""),
        )
    ]
    if "Freight_Driver" in PERSONAS and "Freight_Driver" not in personas:
        personas.append("Freight_Driver")
    return personas


def _resolve_persona_names(raw_names: list) -> list:
    from dual_personas import PERSONAS

    keys = {k.lower().replace(" ", "_"): k for k in PERSONAS}
    resolved = []
    for name in raw_names:
        key = (name or "").strip().lower().replace(" ", "_")
        if not key:
            continue
        if key in keys:
            resolved.append(keys[key])
        else:
            print(f"  [PersonaHITL] ⚠ Unknown persona '{name}' — skipped.")
    return list(dict.fromkeys(resolved))


def node_persona_hitl(state: PipelineState) -> PipelineState:
    """HITL checkpoint: confirm personas before evaluation runs."""
    print("\n[NODE] persona_hitl")
    if state.get("persona_hitl_confirmed") and state.get("active_personas"):
        print(f"  Using HITL-confirmed personas: {', '.join(state['active_personas'])}")
        return state

    auto_approve = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"
    default = _default_active_personas(state)

    if auto_approve:
        print(f"  HITL_AUTO_APPROVE=1 — personas: {', '.join(default)}")
        return {**state, "active_personas": default, "persona_hitl_confirmed": True}

    from dual_personas import PERSONAS
    print("\n" + "═" * 72)
    print("  PERSONA EVALUATION — confirm personas before scoring")
    print("═" * 72)
    print("  The system will evaluate these personas:")
    for p in default:
        label = PERSONAS.get(p, {}).get("label", p)
        print(f"    • {p} ({label})")
    print("\n  Press Enter to confirm, or type additions/removals.")
    print("  Examples: '+School_Parent  -Cyclist'  or  'Freight_Driver, Pedestrian'")
    print("═" * 72)

    from dual_hitl import _prompt_user_note
    try:
        note = _prompt_user_note("\nPersona adjustments (or Enter to confirm): ").strip()
    except EOFError:
        print("  [PersonaHITL] Non-interactive — using default persona list.")
        note = ""

    active = list(default)
    if note:
        for token in re.split(r"[,;\n]+", note):
            token = token.strip()
            if not token:
                continue
            if token.startswith("+"):
                resolved = _resolve_persona_names([token[1:].strip()])
                active.extend(resolved)
            elif token.startswith("-"):
                remove_key = token[1:].strip().lower().replace(" ", "_")
                active = [p for p in active if p.lower() != remove_key]
            else:
                active = _resolve_persona_names([token]) or active
        active = list(dict.fromkeys(active))
        if not active:
            active = default

    print(f"  ✓ Personas confirmed: {', '.join(active)}")
    return {**state, "active_personas": active, "persona_hitl_confirmed": True}


def node_persona_evaluation_current(state: PipelineState) -> PipelineState:
    # Pass A — doc Phase 3. Runs right after persona_hitl and BEFORE
    # identified_issues: personas react to TODAY's street only, with no
    # design proposed yet and no dependency on the issues list (graph edges:
    # persona_hitl -> persona_evaluation_current -> identified_issues, see
    # runner.py). identified_issues_approved is never set at this point in
    # any normal run, so it is not checked here.
    print("\n[NODE] persona_evaluation_current (Pass A — current conditions, no design)")

    from dual_persona_eval.evaluator import _is_failed_persona

    max_attempts = 2
    persona_evals_current = {}
    last_exc = None

    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    
    for attempt in range(1, max_attempts + 1):
        if attempt > 1:
            print(f"  [PersonaEval-A] Retrying Pass A persona evaluation (attempt {attempt}/{max_attempts})...")
        try:
            persona_evals_current, _conflicts, _resolutions = run_persona_evaluation_with_negotiation(
                [],  # no interventions — current conditions only
                state.get("all_chunks") or [],
                query=state.get("query", ""),
                vision_desc=confirmed_vision,
                active_personas_filter=state.get("active_personas"),
                osm_context=state.get("osm_context", ""),
                no_interventions=True,
            )
            
            n_total = len(persona_evals_current)
            n_failed = sum(1 for p, peval in persona_evals_current.items() if _is_failed_persona(peval))
            if n_failed < n_total:
                # Successfully evaluated at least one persona
                break
            else:
                print(f"  [PersonaEval-A] Attempt {attempt} failed: all {n_total} personas failed evaluation.")
        except Exception as exc:
            last_exc = exc
            print(f"  [PersonaEval-A] ⚠ Attempt {attempt} crashed: {exc}")
            if attempt == max_attempts:
                # Final attempt crashed, build fallback dictionary with failed evaluations
                active = state.get("active_personas") or ["Road_User"]
                persona_evals_current = {
                    p: {
                        "current_safety": "Human review required: current-conditions persona evaluation failed.",
                        "current_comfort": "Human review required: current-conditions persona evaluation failed.",
                        "current_willingness": "Human review required: current-conditions persona evaluation failed.",
                        "key_concern": f"Pass A evaluation failed for {p}; manual review required.",
                        "recommendation": f"Re-run Pass A persona evaluation or manually assess {p}.",
                        "validation_warnings": [f"Pass A generation failed: {exc}"],
                    }
                    for p in active
                }

    # Verify final success counts
    n_total = len(persona_evals_current)
    n_failed = sum(1 for p, peval in persona_evals_current.items() if _is_failed_persona(peval))

    if n_failed == n_total and n_total > 0:
        msg = f"All {n_total} persona evaluations failed or crashed during current conditions assessment."
        if last_exc:
            msg += f" Last exception: {last_exc}"
        print(f"  [PersonaEval-A] ✗ {msg}")
        raise RuntimeError(msg)
    elif n_failed > 0:
        print(f"  [PersonaEval-A] ⚠ {n_failed}/{n_total} persona evaluation(s) failed. "
              f"Proceeding with remaining {n_total - n_failed} successful evaluation(s).")
    else:
        print(f"  Done. {n_total} personas successfully evaluated against current conditions.")

    return {**state, "persona_evaluations_current": persona_evals_current}


def node_persona_evaluation(state: PipelineState) -> PipelineState:
    # INSTRUMENTATION FINDING: loop.py scores each alternative individually
    # during generation (alt["persona_evaluations"]) while this node writes
    # aggregate persona_evaluations and persona_scores to pipeline state for
    # the supervisor and report. They serve different consumers and are NOT
    # duplicates — but if persona_eval_fn is the same function as what this
    # node calls, individual scores are computed twice. Verify and optimize
    # in a follow-up pass once the instrumentation confirms this.
    if not state.get("hitl_approved"):
        raise RuntimeError("node_persona_evaluation reached without hitl_approved=True.")
    print("\n[NODE] persona_evaluation (holistic)")
    confirmed_vision = get_confirmed_vision(state)
    _alts = state.get("design_alternatives") or []
    _already_scored = sum(1 for a in _alts if a.get("persona_evaluations"))
    print(f"  [PersonaEval] {_already_scored}/{len(_alts)} alternatives "
          f"already have persona_evaluations from the loop.")
    print(f"  [PersonaEval] This node writes to state keys: "
          f"persona_evaluations, persona_scores")
    print(f"  [PersonaEval] loop.py writes to: alt['persona_evaluations']")
    print(f"  [PersonaEval] These are different targets — "
          f"node writes aggregate state, loop writes per-alternative.")
    original_interventions = list(state["interventions"])

    specialist_outputs = state.get("specialist_outputs") or []

    design_alternatives = state.get("design_alternatives") or []
    rec_idx = state.get("recommended_alternative_index") or 0
    _tier_indices = state.get("recommended_tier_indices") or {}
    _eval_idx = 0
    _loop_evals = None
    if design_alternatives:
        # Prefer the transitional tier alt for persona evals — it's the middle-ground
        # option most representative of the full intervention set.
        _eval_idx = _tier_indices.get("transitional", rec_idx)
        rec_alt = design_alternatives[_eval_idx] if _eval_idx < len(design_alternatives) else design_alternatives[-1]
        _loop_evals = rec_alt.get("persona_evaluations") or None

    try:
        if _loop_evals:
            persona_evals = _loop_evals
            print(f"  [PersonaEval] loop_evals keys before validation: {list(persona_evals.keys())}")
            conflicts, resolutions = [], []
            print(f"  Collected {len(persona_evals)} persona evaluation(s) from design alternatives loop.")
        elif specialist_outputs:
            persona_evals = specialist_outputs_to_persona_evaluations(specialist_outputs)
            conflicts, resolutions = [], []
            print(f"  Using {len(persona_evals)} specialist agent evaluation(s).")
        else:
            persona_evals, conflicts, resolutions = run_persona_evaluation_with_negotiation(
                original_interventions,
                state["all_chunks"],
                query=state["query"],
                vision_desc=confirmed_vision,
                active_personas_filter=state.get("active_personas"),
                osm_context=state.get("osm_context", ""),
            )
    except Exception as exc:
        print(f"  [PersonaEval] ⚠ Persona generation failed ({exc}) — using fallback review note.")
        active = state.get("active_personas") or ["Road_User"]
        persona_evals = {
            p: {
                "current_safety": "Human review required: persona evaluation failed before scoring.",
                "current_comfort": "Human review required: persona evaluation failed before scoring.",
                "current_willingness": "Human review required: persona evaluation failed before scoring.",
                "proposed_safety": "Human review required: evaluate the proposed alternative manually.",
                "proposed_comfort": "Human review required: evaluate the proposed alternative manually.",
                "proposed_willingness": "Human review required: evaluate the proposed alternative manually.",
                "key_concern": f"Persona evaluation failed for {p}; manual review required.",
                "recommendation": f"Re-run persona evaluation or manually assess {p}.",
                "validation_warnings": [f"persona generation failed: {exc}"],
            }
            for p in active
        }
        conflicts, resolutions = [], []

    try:
        persona_evals = _validate_persona_evals(persona_evals, confirmed_vision)
    except Exception as exc:
        print(f"  [PersonaEval] ⚠ Persona validation failed ({exc}) — preserving raw evaluations.")
        if not isinstance(persona_evals, dict):
            persona_evals = {}

    if design_alternatives:
        rec_alt = design_alternatives[_eval_idx] if _eval_idx < len(design_alternatives) else design_alternatives[-1]
        rec_alt_ivs = rec_alt.get("interventions") or []
        seen_ids = {iv.get("id") for iv in original_interventions}

        # rec_alt_ivs come from a structurally different construction path
        # (Gemini concept -> Schema-A conversion in gemini_loop.py's
        # _concept_to_intervention) than original_interventions (ideation
        # output, which always has id + design_dimension). They are not
        # guaranteed to carry either field. The old filter below
        # (`iv.get("id") not in seen_ids`) let every id-less item through
        # silently, since None is never "seen" — this poisoned
        # persona_refinement_pass's _validate_interventions call with a
        # genuine "blank design_dimension" error, and the resulting broken
        # list survived that error (caught further down) and crashed every
        # Pass B persona with KeyError('id'). Normalize before merging
        # instead of failing after. The real fix belongs upstream in
        # gemini_loop.py's _concept_to_intervention — this is a defensive
        # adapter, not a substitute for that.
        _next_synth_id = max([i for i in seen_ids if isinstance(i, int)], default=0) + 1
        _normalized = []
        _normalized_count = 0
        for iv in rec_alt_ivs:
            iv_id = iv.get("id")
            if iv_id is not None and iv_id in seen_ids:
                continue  # already represented in original_interventions
            needs_id = not iv_id
            needs_dim = not (iv.get("design_dimension") or "").strip()
            if needs_id or needs_dim:
                iv = dict(iv)
                if needs_id:
                    iv["id"] = _next_synth_id
                    _next_synth_id += 1
                if needs_dim:
                    iv["design_dimension"] = "alternative_geometry"
                _normalized_count += 1
            _normalized.append(iv)
        if _normalized_count:
            print(
                f"  [PersonaEval] ⚠ Normalized {_normalized_count} alternative-sourced "
                f"intervention(s) missing 'id'/'design_dimension' before persona "
                f"refinement (structural gap between Gemini-concept and ideation "
                f"intervention schemas — should be fixed at the source in "
                f"gemini_loop.py's _concept_to_intervention)."
            )
        refinement_base = list(original_interventions) + _normalized
    else:
        refinement_base = list(original_interventions)

    # persona_refinement_pass removed (this session) — was synthesizing new
    # "persona-driven" interventions from evaluation gaps that were never
    # requested by the user; pure added LLM/token cost, output never reached
    # design_alternatives[i]["interventions"] anyway (confirmed via grep —
    # persona_driven is set nowhere else, and refine_log was never actually
    # consumed: both call sites of _detect_persona_dissatisfaction pass `[]`
    # for it regardless). interventions pass through unchanged from ideation.
    interventions = refinement_base
    merged_chunks = list(state["all_chunks"])

    interventions = _annotate_intervention_personas(interventions, persona_evals)

    # ── Pass B, rescoped (this session) ─────────────────────────────────────
    # Pass B is aggregation-only: the 5-round loop already produced a
    # per-alternative persona_evaluations dict for each tier alt (loop.py),
    # and no code path regenerates alternatives after this point (supervisor
    # and its retry_persona/*_redo paths have been removed — no further
    # Gemini calls are made once the 5 alternatives exist). This block just
    # reshapes those existing per-alt evals into a tier-keyed map for the
    # report builder; it makes zero LLM calls.
    persona_evaluations_by_alt_idx = {}
    for _tier_name, _tier_idx in (_tier_indices or {}).items():
        if _tier_idx is None or _tier_idx >= len(design_alternatives or []):
            continue
        _alt = design_alternatives[_tier_idx]
        persona_evaluations_by_alt_idx[_tier_idx] = _alt.get("persona_evaluations") or {}

    # Build backward-compat tier map from _tier_indices
    persona_evaluations_by_tier = {}
    for _tier_name, _tier_idx in (_tier_indices or {}).items():
        if _tier_idx is not None and _tier_idx in persona_evaluations_by_alt_idx:
            persona_evaluations_by_tier[_tier_name] = persona_evaluations_by_alt_idx[_tier_idx]

    print(f"  Done. {len(persona_evals)} personas evaluated holistically. "
          f"Pass B: {len(persona_evaluations_by_tier)} tier(s) populated "
          f"(reused loop-time evals, no new LLM calls).")
    out = {**state, "interventions": interventions, "all_chunks": merged_chunks,
           "persona_evaluations": persona_evals, "persona_scores": {},
           "persona_conflicts": conflicts, "persona_resolutions": resolutions,
           "persona_evaluations_by_tier": persona_evaluations_by_tier,
           "persona_evaluations_by_alt_idx": persona_evaluations_by_alt_idx}
    return out



def node_architect(state: PipelineState) -> PipelineState:
    print("\n[NODE] architect")
    from dual_persona_eval import format_architect_obs_as_text
    # roadway_engineer_initial_recommendation() call removed (doc Phase 10).
    # §04 is no longer rendered; architect produces synthesized consensus across
    # all 3 tracks. architect_initial_recommendation field deleted from state.

    obs = state.get("architect_obs")
    if not obs:
        raise RuntimeError(
            "node_architect reached without identified issues. "
            "Run identified_issues + identified_issues_hitl first."
        )
    if not state.get("identified_issues_approved"):
        raise RuntimeError(
            "Identified issues have not been HITL-approved. "
            "Complete identified_issues_hitl before architect consensus."
        )
    obs_text = format_architect_obs_as_text(obs)
    consensus = roadway_engineer_consensus(
        state["query"],
        state["interventions"],
        state.get("persona_evaluations") or {},
        state["all_chunks"],
        vision_desc=state["vision_desc"],
        engineer_obs=obs_text,
    )
    return {**state, "architect_obs": obs, "architect_consensus": consensus}


_INTERNAL_MARKER_PATTERNS = [
    # Strip pipeline-plumbing strings that must not appear in the final report.
    # ⚠ DO NOT add evidence-confidence markers here ([PROBABLE], [SPECULATIVE],
    #   [UNVERIFIED]) — those must survive into the report so the reader can
    #   distinguish confirmed observations from inferred gaps.
    re.compile(r"\[SOURCE:\s*[^\]]+\]", re.I),
    re.compile(r"<<RAG:[^>]*>>", re.I),
    re.compile(r"\b(local_verified|tavily_verified|citation_unverified|verified_local_rag)\b"),
    re.compile(r"\[OSM AUTHORITATIVE OVERRIDE.*?\].*?\[END OSM OVERRIDE[^\]]*\]", re.DOTALL | re.I),
    re.compile(r"\[OSM CROSS-CHECK\].*?(?=\n\n|\Z)", re.DOTALL | re.I),
    re.compile(r"VISION REVIEW — CONFIRM BEFORE PIPELINE CONTINUES.*?(?=\n\n|\Z)", re.DOTALL | re.I),
    re.compile(r"The main alternatives loop did not produce enough spatially distinct[^.]*\.", re.I),
    re.compile(r"Fallback generated after LLM exploration[^.]*\.", re.I),
    re.compile(r"Fallback generated after LLM[^.]*\.", re.I),
    re.compile(r"\[USER CORRECTION\][^\n]*", re.I),
    re.compile(r"\[USER CLARIFICATION\][^\n]*", re.I),
    re.compile(r"\[HITL CORRECTION\s*—?\s*AUTHORITATIVE\]\s*", re.I),
    re.compile(r"ROW budget mismatch: proposed cross-section sums to[^.]*\.", re.I),
    re.compile(r"Hitl decision[^\n]*", re.I),
]


def _strip_internal_markers(text: str) -> str:
    for pattern in _INTERNAL_MARKER_PATTERNS:
        text = pattern.sub("", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def node_synthesize_report(state: PipelineState) -> PipelineState:
    print("\n[NODE] synthesize_report")

    from dual_agents.recommendation_tracks import (
        build_recommendation_tracks, format_recommendation_tracks_markdown,
    )
    _tracks_result = build_recommendation_tracks(
        alternatives=state.get("design_alternatives") or [],
        persona_evaluations=state.get("persona_evaluations") or {},
        persona_evaluations_by_tier=state.get("persona_evaluations_by_tier") or {},
        # architect_initial_recommendation is always "" now — node_architect no
        # longer calls roadway_engineer_initial_recommendation() (doc Phase 10,
        # explicit decision to remove the LLM call rather than keep computing
        # it). _build_pseudo_initial_alt in recommendation_tracks.py still runs
        # when interventions is non-empty, just without real description text —
        # see that function's docstring for the tradeoff this accepts.
        architect_initial_recommendation="",
        interventions=state.get("interventions") or [],
        recommended_alternative_index=state.get("recommended_alternative_index", 0),
        architect_obs=state.get("architect_obs") or [],
    )
    _design_alternatives = _tracks_result.get("alternatives") or state.get("design_alternatives") or []
    _rec_idx = _tracks_result.get("recommended_alternative_index",
                                   state.get("recommended_alternative_index", 0))

    # ROW validate-and-flag + Stage-10 cross-section render — moved here (from
    # node_design_alternatives / alternatives_nodes.py) so both run against
    # _tracks_result's tier_indices, the REAL final selection from
    # build_recommendation_tracks' persona/skeptic/RAG-confidence scoring, not
    # loop.py's provisional geometry-distance heuristic. That heuristic can
    # pick different alternatives than the scoring-based selection, and
    # node_design_alternatives can run multiple times per pipeline run via the
    # redo nodes — rendering there risked burning image-gen calls on
    # alternatives that never make it into the final report, and left the
    # actual 3 finalists with no image at all. Rendering now happens exactly
    # once, here, against the tiers that are guaranteed to match the report.
    _tier_indices_final = _tracks_result.get("tier_indices") or {}
    _finalist_indices = {
        i for i in _tier_indices_final.values()
        if isinstance(i, int) and 0 <= i < len(_design_alternatives)
    }
    _confirmed_cs_for_row = get_confirmed_cross_section(state) or {}
    _confirmed_row_ft = _confirmed_cs_for_row.get("confirmed_row_ft")
    if _confirmed_row_ft and _finalist_indices:
        _n_flagged = 0
        for _i in _finalist_indices:
            _alt = _design_alternatives[_i]
            _total_ft = sum(
                float(_el.get("width_ft") or 0.0)
                for _el in (_alt.get("cross_section") or [])
                if isinstance(_el, dict)
            )
            _overage = _total_ft - float(_confirmed_row_ft)
            if _total_ft > 0 and _overage > 2.0:
                _alt["row_flag"] = True
                _alt["row_flag_reason"] = (
                    f"{_total_ft:.1f} ft allocated vs {float(_confirmed_row_ft):.1f} ft "
                    f"confirmed ROW (over by {_overage:.1f} ft)"
                )
                _n_flagged += 1
            else:
                _alt["row_flag"] = False
        if _n_flagged:
            print(f"  [ROWValidate] ⚠ {_n_flagged}/{len(_finalist_indices)} finalist(s) "
                  f"flagged over ROW at final selection (validate-and-flag — not excluded from render).")
    else:
        print("  [ROWValidate] no confirmed_row_ft available or no finalists resolved — "
              "skipping ROW flag pass.")

    if _finalist_indices:
        _confirmed_osm = get_confirmed_osm_data(state) or {}
        _oneway = resolve_oneway(_confirmed_cs_for_row, _confirmed_osm)
        try:
            render_shortlisted_alternatives(
                _design_alternatives, _tier_indices_final,
                _confirmed_cs_for_row,
                user_query=state.get("query", ""),
                road_classification=_confirmed_osm.get("road_classification", "") or "",
                direction="ONE_WAY" if _oneway else "TWO_WAY",
            )
        except Exception as _re:
            # A failed image call must never take down the report — worst
            # case, every shortlisted alt just shows text only.
            print(f"  [SynthesizeReport] ⚠ Stage-10 image rendering failed entirely ({_re}) "
                  f"— shortlisted alternatives will show text descriptions only.")
    else:
        print("  [SynthesizeReport] no finalist indices resolved — skipping cross-section render.")

    _tracks_md = format_recommendation_tracks_markdown(_tracks_result)
    print(f"  [RecommendTracks] {len(_tracks_result.get('tracks') or [])} track(s) selected "
          f"(fallback={_tracks_result.get('differentiation_fallback')}).")

    report_text, ranked = synthesize_report(
        state["query"],
        state["interventions"],
        state["persona_scores"],
        state["all_chunks"],
        state["crag_verdicts"],
        state["evidence_gaps"],
        state["architect_obs"],
        state["architect_consensus"],
        vision_desc=state["vision_desc"],
        image_path=state.get("image_path"),
        persona_evaluations=state.get("persona_evaluations") or {},
        vision_error=state.get("vision_error", ""),
        osm_context=state.get("osm_context", ""),
        design_alternatives=_design_alternatives,
        recommended_alternative_index=_rec_idx,
        specialist_outputs=state.get("specialist_outputs") or [],
        cross_section=state.get("cross_section"),
        design_space=state.get("design_space") or {},
    )

    report_text = _strip_internal_markers(report_text)
    if _tracks_md and _tracks_md not in report_text:
        report_text = report_text.rstrip() + "\n\n---\n\n" + _tracks_md

    from dual_report import _split_consensus_segments as _split_segs
    _segs = _split_segs(state.get("architect_consensus", "") or "")
    # architect_initial_recommendation removed from state (field deleted). The
    # consensus-derived fallback is now the only source; save_report still
    # receives a string via its architect_initial_recommendation param.
    _initial_rec = _segs.get("recommendation", "")

    _image_inputs = state.get("image_inputs") or []
    _all_report_image_paths = [
        im["path"] for im in _image_inputs if im.get("path") and os.path.exists(im["path"])
    ] or ([state["image_path"]] if state.get("image_path") else [])

    save_report(
        state["query"],
        report_text,
        ranked,
        run_log={"thread_id": state.get("run_log", {}).get("thread_id", "?")},
        vision_desc=state["vision_desc"],
        image_paths=_all_report_image_paths,
        interventions=state["interventions"],
        persona_scores=state["persona_scores"],
        persona_evaluations=state.get("persona_evaluations") or {},
        architect_obs=state["architect_obs"],
        architect_consensus=state["architect_consensus"],
        context_chunks=state["all_chunks"],
        osm_context=state.get("osm_context", ""),
        design_alternatives=_design_alternatives,
        recommended_alternative_index=_rec_idx,
        specialist_outputs=state.get("specialist_outputs") or [],
        architect_initial_recommendation=_initial_rec,
        hitl_cross_section=state.get("cross_section") or None,
        design_space=state.get("design_space") or {},
        # NEW — completes the Pass A/B wiring from state into the report
        # builder's new §4 (current conditions) and §6 (per-tier narratives).
        persona_evaluations_current=state.get("persona_evaluations_current") or {},
        persona_evaluations_by_tier=state.get("persona_evaluations_by_tier") or {},
        recommendation_tracks=_tracks_result,
    )

    return {
        **state,
        "report_text": report_text,
        "ranked": ranked,
        "design_alternatives": _design_alternatives,
        "recommended_alternative_index": _rec_idx,
        "recommended_tier_indices": _tracks_result.get("tier_indices") or {},
        "recommendation_tracks": _tracks_result,
    }