import os
from .state import (
    PipelineState,
    _rag_active,
    get_confirmed_vision,
    get_confirmed_cross_section,
    get_confirmed_osm_data,
)
from .vision_nodes import _normalize_image_inputs, _interactive_clarifications_enabled
from dual_hitl import load_feedback_chunks
from dual_personas import generate_interventions
from dual_directionality import resolve_oneway
from dual_retrieval import rerank_chunks


def node_ideation(state: PipelineState) -> PipelineState:
    print("\n[NODE] ideation")
    vision_error = state.get("vision_error", "") or ""
    vision_failed = bool(vision_error) and not vision_error.startswith("__VISION_WEAK__")

    if vision_failed:
        print("  ⚠  Vision failed — skipping ideation; generated interventions would be ungrounded.")
        print("  Interventions: 0")
        return {**state, "interventions": [], "hitl_approved": False}

    image_key = None
    for im in _normalize_image_inputs(state):
        path = im.get("path")
        if not path:
            continue
        try:
            import hashlib as _hashlib
            with open(path, "rb") as _f:
                image_key = _hashlib.md5(_f.read(8192)).hexdigest()[:16]
            break
        except Exception:
            import os as _os
            image_key = _os.path.basename(str(path))[:40].lower()
            break

    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    confirmed_cross_section = get_confirmed_cross_section(state)
    confirmed_osm_data = get_confirmed_osm_data(state)
    
    if _rag_active():
        feedback = load_feedback_chunks(
            state["query"], confirmed_vision, max_chunks=5, image_key=image_key
        )
    else:
        feedback = []
        print("  [RAG] DISABLED — skipping feedback chunks (vision-only context)")
    
    # FIX (this session): previously an uncapped, unranked, undeduped
    # concatenation — feedback (up to 2×max_chunks=10 from load_feedback_chunks)
    # prepended to all_chunks (already capped at 20 in node_crag_retrieval) with
    # nothing to catch overlap between the two sources or re-sort the combined
    # pool by relevance to THIS query. Now follows the same dedup-before-cap
    # pattern node_crag_retrieval already uses: dedup by content key first (so
    # a duplicate doesn't steal a rerank slot from a distinct chunk), then
    # rerank_chunks against the actual query, capped at 20 — the same total
    # all_chunks was already bounded to, so this doesn't change the effective
    # context budget, just makes the combined pool relevance-ranked and
    # duplicate-free like every other merge point in the retrieval pipeline.
    _combined = feedback + list(state["all_chunks"])
    _seen_keys, _combined_deduped = set(), []
    for c, score in _combined:
        key = c.page_content[:100].lower()
        if key not in _seen_keys:
            _seen_keys.add(key)
            _combined_deduped.append((c, score))
    augmented_chunks = rerank_chunks(state["query"], _combined_deduped, top_k=20)
    _typology = {
        "typology": state.get("typology", ""),
        "confidence": state.get("typology_confidence", ""),
        "vision_evidence": state.get("typology_evidence", ""),
    } if state.get("typology") else None

    # FIX (this session): previously built from evidence_gaps / search_queries —
    # an auto-derived list the human never reviewed. architect_obs is the
    # identified_issues field the HITL loop actually approved (see
    # dual_pipeline/hitl_nodes.py:node_identified_issues_hitl,
    # identified_issues_approved gate). Ideation should be grounded in what
    # the human confirmed, not a separate, unverified derivation.
    # Reshaped to the {"gap": ..., "evidence": ...} dict shape STEP 2.5's
    # renderer expects, from architect_obs's real keys (title/body/category/
    # confidence/priority — see dual_persona_eval/roadway_engineer.py).
    _gaps = [
        {
            "gap": issue.get("title", "Untitled issue"),
            "evidence": issue.get("body", "") or "HITL-approved identified issue",
        }
        for issue in (state.get("architect_obs") or [])
    ]

    interventions = generate_interventions(
        state["query"], augmented_chunks,
        gaps=_gaps,
        vision_desc=confirmed_vision,
        image_path=state.get("image_path"),
        typology=_typology,
        community_context=state.get("community_context") or None,
        osm_context=state.get("osm_context") or "",
        use_gpt=state.get("use_gpt_interventions", False),
        cross_section=confirmed_cross_section,
        correction_memory=state.get("hitl_correction_memory") or [],
    )

    print(f"  Interventions: {len(interventions)}")

    _oneway = resolve_oneway(confirmed_cross_section, confirmed_osm_data)
    if _oneway and interventions:
        from dual_agents.feasibility import _strip_oneway_incompatible_elements
        interventions, _removed_count = _strip_oneway_incompatible_elements(interventions, True)
        # NOTE: _strip_oneway_incompatible_elements returns an element COUNT,
        # not meters — the old "_rec_m * 3.28084 ft" log here predated a
        # return-value contract change and was printing a meaningless number
        # (count treated as meters, then unit-converted). Fixed to report the
        # actual count and which interventions were affected.
        if _removed_count and _removed_count > 0:
            print(
                f"  [OneWayFilter/P1] Safety-net: stripped {_removed_count} "
                f"oneway-incompatible element(s) that should not have been "
                f"proposed. Review ideation/mediator one-way constraints if "
                f"this appears often."
            )

    print("\n  ── HITL REVIEW POINT ──────────────────────────────────")
    for iv in interventions:
        track = iv.get("track", "?")
        dim   = iv.get("design_dimension", "?")
        print(f"  [{track.upper():12s}] {iv.get('id', '?')}. {iv.get('title', '(untitled)')} ({dim})")
        desc = iv.get("description", "").strip()
        if desc:
            print(f"      Why needed : {desc[:160]}")
        rag_detail = iv.get("rag_sourced_detail", "").strip()
        if rag_detail and rag_detail.lower() != "n/a":
            print(f"      RAG detail : {rag_detail[:160]}")
        std = iv.get("standard_cited", "").strip()
        if std:
            print(f"      Standard   : {std}")
    print("  ────────────────────────────────────────────────────────\n")
    return {**state, "interventions": interventions, "hitl_approved": False}


def node_specialist_agents(state: PipelineState) -> PipelineState:
    """Removed: specialist agents deleted per fix.md. Graph now skips this node.
    Kept as a no-op so any residual edge/caller does not crash.
    """
    print("\n[NODE] specialist_agents (SKIPPED — specialists removed; persona eval + skeptic only)")
    return dict(state)
