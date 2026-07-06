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
from dual_agents import (
    run_specialists_parallel,
    handle_clarifications,
    AGENT_TO_PERSONA,
)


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
    
    augmented_chunks = feedback + list(state["all_chunks"])
    _typology = {
        "typology": state.get("typology", ""),
        "confidence": state.get("typology_confidence", ""),
        "vision_evidence": state.get("typology_evidence", ""),
    } if state.get("typology") else None

    _gaps = state.get("evidence_gaps") or []
    if not _gaps:
        _gaps = [
            {"gap": q, "evidence": "retrieved from vision"}
            for q in (state.get("search_queries") or [])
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
        interventions, _rec_m = _strip_oneway_incompatible_elements(interventions, True)
        if _rec_m and _rec_m > 0:
            print(
                f"  [OneWayFilter/P1] Safety-net: stripped oneway-incompatible elements "
                f"that should not have been proposed — recovered {_rec_m * 3.28084:.1f} ft. "
                f"Review ideation/mediator one-way constraints if this appears often."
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
    if not state.get("hitl_approved"):
        raise RuntimeError("node_specialist_agents reached without hitl_approved=True.")
    print("\n[NODE] specialist_agents")
    router_result = state.get("router_result") or {}
    agent_ids = router_result.get("agents") or []
    active_personas = state.get("active_personas") or []
    if active_personas:
        _persona_to_agent = {v: k for k, v in AGENT_TO_PERSONA.items()}
        allowed = {_persona_to_agent[p] for p in active_personas if p in _persona_to_agent}
        before = len(agent_ids)
        agent_ids = [a for a in agent_ids if a in allowed]
        if before != len(agent_ids):
            print(
                f"  [Specialist] Filtered to HITL-confirmed personas: {agent_ids}"
            )
    if not agent_ids:
        print("  (no agents selected — skipping)")
        return {**state, "specialist_outputs": []}

    clar_answers = {}
    _CLAR_TAG = "[CLARIFICATION_ANSWER] "
    for entry in state.get("clarification_log") or []:
        if not entry.startswith(_CLAR_TAG):
            # Untagged entries are narrative log lines (e.g. from the design
            # alternatives loop), not genuine clarification Q&A -- parsing them
            # by colon-split produces garbage keys/values. Skip.
            continue
        _body = entry[len(_CLAR_TAG):]
        if ":" in _body:
            k, v = _body.split(":", 1)
            clar_answers[k.strip()] = v.strip()

    original_interventions = [iv for iv in state["interventions"] if not iv.get("persona_driven")]
    specialist_outputs = []
    
    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    
    # Round 0: initial assessment. Round 1 runs ONLY when an agent requests
    # clarification and the user answers — avoids duplicate LLM/RAG cost (concerns.md #5).
    for round_num in range(2):
        specialist_outputs = run_specialists_parallel(
            agent_ids,
            original_interventions,
            confirmed_vision,
            state.get("typology", ""),
            state.get("query", ""),
            clarification_answers=clar_answers,
            round_num=round_num,
            lat=state.get("lat"),
            lon=state.get("lon"),
            osm_context=state.get("osm_context", ""),
            correction_memory=state.get("hitl_correction_memory") or [],
        )
        needs_clar = [so for so in specialist_outputs if so.get("clarification_needed")]
        if not needs_clar:
            break
        if round_num >= 1:
            break
        needs_clar = handle_clarifications(
            needs_clar, "specialist", interactive=_interactive_clarifications_enabled(),
        )
        blocking = [so for so in needs_clar if so.get("blocking") and not so.get("user_answer")]
        if blocking:
            print("  [Specialist] Blocking clarification unresolved — continuing with low confidence.")
        for so in needs_clar:
            if so.get("user_answer"):
                # Key by the question actually asked, not by which persona asked
                # it -- keying by agent_id mislabels generic answers (e.g. a
                # speed-limit answer) as persona-specific just because that
                # persona happened to raise the question.
                _question = (so.get("question") or "").strip()
                if not _question:
                    print(
                        f"  [Clarification] WARNING: {so.get('agent_id','?')} set "
                        f"clarification_needed=True with no question text — "
                        f"LLM output malformed. Using placeholder key, not agent_id."
                    )
                    _clar_key = f"unlabeled_clarification_{so.get('agent_id', 'agent')}"
                else:
                    _clar_key = _question[:80]
                clar_answers[_clar_key] = so["user_answer"]
        for so in specialist_outputs:
            if so.get("clarification_needed"):
                match = next((n for n in needs_clar if n.get("agent_id") == so.get("agent_id")), None)
                if match:
                    so.update({k: match.get(k) for k in ("user_answer", "clarification_needed", "question")})

    active = [so for so in specialist_outputs if so.get("relevance") != "not_applicable"]
    print(f"  Specialist agents active: {len(active)} / {len(specialist_outputs)}")
    return {**state, "specialist_outputs": specialist_outputs}