import os
import sqlite3 as _sqlite3
from langgraph.graph import StateGraph, END

from .state import PipelineState, _rag_active, _tavily_active
from .vision_nodes import node_vision, node_vision_clarification
from .hitl_nodes import (
    node_vision_hitl,
    node_cross_section_hitl,
    node_identified_issues,
    node_identified_issues_hitl,
    node_hitl_review,
)
from .query_nodes import (
    node_typology_classification,
    node_router,
    node_query_rewrite,
    node_crag_retrieval,
    verify_intervention_citations,
)
from .agent_nodes import node_ideation, node_specialist_agents
from .alternatives_nodes import node_design_alternatives
from .persona_nodes import (
    node_persona_hitl,
    node_persona_evaluation,
    node_persona_evaluation_current,
    node_architect,
    node_synthesize_report,
)
from dual_osm import fetch_osm_data, format_osm_for_context, get_state_dot
from dual_report import score_report_faithfulness
from dual_core import corpus_sources as _default_corpus_sources
from dual_hitl import load_identified_issues_from_file, HitlPipelinePause
from .hitl_helpers import stream_until_done_or_pause


_CHECKPOINT_DB = f"{os.environ.get('CRAG_ROOT', '.')}/logs/hitl_checkpoints.db"


def _make_checkpointer(db_path: str):
    try:
        from langgraph.checkpoint.sqlite import SqliteSaver as _SS
        conn = _sqlite3.connect(db_path, check_same_thread=False)
        try:
            cp = _SS(conn)
            from langgraph.checkpoint.base import BaseCheckpointSaver as _BCS
            if isinstance(cp, _BCS):
                print(f"[Checkpointer] SqliteSaver(conn) — langgraph ≥0.2  db={db_path}")
                return cp
        except Exception:
            pass
        try:
            ctx = _SS.from_conn_string(db_path)
            cp = ctx.__enter__()
            print(f"[Checkpointer] SqliteSaver.from_conn_string (older langgraph)  db={db_path}")
            return cp
        except Exception:
            pass
    except ImportError:
        pass
    try:
        from langgraph.checkpoint.memory import MemorySaver as _MS
        print("[Checkpointer] WARNING: falling back to InMemorySaver — state won't persist across processes.")
        return _MS()
    except ImportError:
        pass
    print("[Checkpointer] WARNING: no checkpointer available — compiling without HITL persistence.")
    return None


_checkpointer = _make_checkpointer(_CHECKPOINT_DB)

_builder = StateGraph(PipelineState)
_builder.add_node("vision",                node_vision)
_builder.add_node("vision_clarification",  node_vision_clarification)
_builder.add_node("vision_hitl",           node_vision_hitl)
_builder.add_node("typology",              node_typology_classification)
_builder.add_node("router",                node_router)
_builder.add_node("query_rewrite",         node_query_rewrite)
_builder.add_node("crag_retrieval",        node_crag_retrieval)
_builder.add_node("ideation",              node_ideation)
_builder.add_node("cross_section_hitl",    node_cross_section_hitl)
_builder.add_node("identified_issues",     node_identified_issues)
_builder.add_node("identified_issues_hitl",  node_identified_issues_hitl)
_builder.add_node("persona_evaluation_current", node_persona_evaluation_current)
_builder.add_node("hitl_review",           node_hitl_review)
_builder.add_node("specialist_agents",     node_specialist_agents)
_builder.add_node("design_alternatives",   node_design_alternatives)
_builder.add_node("persona_hitl",           node_persona_hitl)
_builder.add_node("persona_evaluation",    node_persona_evaluation)
_builder.add_node("architect",             node_architect)
_builder.add_node("synthesize_report",     node_synthesize_report)

_builder.set_entry_point("vision")
_builder.add_edge("vision",               "vision_hitl")
_builder.add_edge("vision_hitl",            "vision_clarification")
_builder.add_edge("vision_clarification", "cross_section_hitl")
_builder.add_edge("cross_section_hitl",         "persona_hitl")
_builder.add_edge("persona_hitl",               "persona_evaluation_current")
_builder.add_edge("persona_evaluation_current", "typology")
_builder.add_edge("typology",               "identified_issues")
_builder.add_edge("identified_issues",          "identified_issues_hitl")
_builder.add_edge("identified_issues_hitl",     "router")
_builder.add_edge("router",                 "query_rewrite")
_builder.add_edge("query_rewrite",          "crag_retrieval")
_builder.add_edge("crag_retrieval",         "ideation")
_builder.add_edge("ideation",               "hitl_review")
_builder.add_edge("hitl_review",          "specialist_agents")
_builder.add_edge("specialist_agents",    "design_alternatives")
_builder.add_edge("design_alternatives",  "persona_evaluation")
# Supervisor and its retry_retrieval/retry_typology/retry_persona/retry_specialist
# paths were removed: once the 5 alternatives are generated, no further Gemini
# calls are made (each retry path required regenerating alternatives, which is
# no longer permitted). persona_evaluation is now aggregation-only (reshapes
# loop-time per-alt evals for the report) and proceeds straight to architect.
_builder.add_edge("persona_evaluation",   "architect")

_builder.add_edge("architect",            "synthesize_report")
_builder.add_edge("synthesize_report",    END)

_compile_kwargs = (
    {
        "interrupt_before": ["vision_hitl", "cross_section_hitl", "identified_issues_hitl", "persona_hitl"],
    }
    if _checkpointer
    else {}
)
pipeline_graph = _builder.compile(checkpointer=_checkpointer, **_compile_kwargs)

print("LangGraph pipeline compiled.")
print(
    f"  HITL interrupts : "
    f"{'before vision_hitl, cross_section_hitl, persona_hitl, identified_issues_hitl' if _checkpointer else 'DISABLED (no checkpointer)'}"
)


def run_full_pipeline(
    query: str,
    image_inputs: list = None,
    image_path: str = None,
    thread_id: str = None,
    hitl_enabled: bool = True,
    hitl_callback=None,
    use_judge: bool = True,
    rag_enabled: bool = True,
    tavily_enabled: bool = True,
    use_sample_vision: bool = False,
    corpus_sources: list = None,
    community_context: dict = None,
    use_gpt_interventions: bool = False,
    lat: float = None,
    lon: float = None,
    road_name_hint: str = None,
):
    import uuid

    if corpus_sources is None:
        corpus_sources = _default_corpus_sources

    if not rag_enabled:
        os.environ["RAG_ENABLED"] = "0"
    else:
        os.environ["RAG_ENABLED"] = "1"

    if not tavily_enabled:
        os.environ["TAVILY_ENABLED"] = "0"
    else:
        os.environ["TAVILY_ENABLED"] = "1"

    if use_sample_vision:
        os.environ["USE_SAMPLE_VISION"] = "1"
    else:
        os.environ.pop("USE_SAMPLE_VISION", None)

    if not hitl_enabled:
        os.environ["HITL_AUTO_APPROVE"] = "1"
    else:
        os.environ["HITL_AUTO_APPROVE"] = "0"

    if thread_id is None:
        thread_id = str(uuid.uuid4())[:8]

    if image_inputs is None and image_path:
        image_inputs = [{"path": image_path, "label": "", "role": "street_view"}]
    image_inputs = image_inputs or []
    primary_image_path = image_inputs[0].get("path") if image_inputs else image_path

    config = {"configurable": {"thread_id": thread_id}}

    print("=" * 60)
    print("COMPLETE STREETS ADVISORY  v2.3  [HITL + RAG + Tavily + OSM-authority]")
    print(f"Thread ID    : {thread_id}  (use this to resume if interrupted)")
    print(f"HITL         : {'ENABLED' if hitl_enabled else 'DISABLED (auto-approve)'}")
    print(f"RAG          : {'ENABLED' if rag_enabled else 'DISABLED (vision-only)'}")
    print(f"Tavily checks : {'ENABLED' if tavily_enabled else 'DISABLED (local RAG only)'}")
    print(f"LLM judge    : {'ENABLED' if use_judge else 'DISABLED'}")
    print(f"Vision       : {'SAMPLE (no API call)' if use_sample_vision else 'LIVE API'}")
    print(f"Interventions: {'GPT-4o (UFL proxy)' if use_gpt_interventions else 'Qwen vLLM'}")
    print("=" * 60)

    from dual_retrieval.core import clear_retrieval_cache
    from dual_agents.specialist import clear_specialist_caches
    from dual_agents.mediator import reset_rag_diversity_cache
    clear_retrieval_cache()
    clear_specialist_caches()
    reset_rag_diversity_cache()

    osm_data_raw = None
    osm_context = ""
    state_dot = get_state_dot({})
    if lat is not None and lon is not None:
        print(f"\n[OSM] Fetching corridor data for ({lat}, {lon})...")
        if road_name_hint:
            _road_name_hint = road_name_hint
            print(f"  [OSM] Road name hint (explicit): {_road_name_hint!r}")
        else:
            from dual_retrieval import extract_road_name_hint as _extract_hint
            _road_name_hint = _extract_hint(vision_desc="", query=query or "") or None
        osm_data_raw = fetch_osm_data(lat, lon, road_name_hint=_road_name_hint)
        osm_context  = format_osm_for_context(osm_data_raw)
        state_dot = get_state_dot(osm_data_raw or {})
        print(f"  OSM data  : {'retrieved' if osm_context else 'unavailable'}")
        print(f"  State DOT : {state_dot}")
    else:
        print("\n[OSM] No lat/lon supplied — skipping OSM lookup (vision-only Section 2).")

    initial_state: PipelineState = {
        "query": query,
        "image_inputs": image_inputs,
        "image_path": primary_image_path,
        "vision_desc": "",
        "vision_error": "",
        "typology": "",
        "typology_confidence": "",
        "typology_evidence": "",
        "community_context": community_context or {},
        "search_queries": [],
        "all_chunks": [],
        "crag_verdicts": [],
        "evidence_gaps": [],
        "interventions": [],
        "hitl_approved": False,
        "persona_evaluations": {},
        "persona_scores": {},
        "architect_obs": "",
        "identified_issues_approved": False,
        "design_space": {},
        "architect_consensus": "",
        "report_text": "",
        "ranked": [],
        "run_log": {"thread_id": thread_id},
        "corpus_sources": corpus_sources or [],
        "use_gpt_interventions": use_gpt_interventions,
        "lat": lat,
        "lon": lon,
        "osm_data": osm_data_raw,
        "osm_context": osm_context,
        "state_dot": state_dot,
        "cross_section": None,
        "hitl_corrected_lane_count": None,
        "router_result": {},
        "specialist_outputs": [],
        "design_alternatives": [],
        "recommended_alternative_index": 0,
        "recommended_tier_indices": {},
        "recommendation_tracks": {},
        "clarification_log": [],
        "persona_conflicts": [],
        "persona_resolutions": [],
        "identified_issues_clarifying_questions": [],
        "active_personas": [],
        "persona_hitl_confirmed": False,
        "hitl_correction_memory": [],
    }

    print("\n[PHASE 1] Running vision → retrieval → ideation...")
    try:
        completed, pause = stream_until_done_or_pause(
            pipeline_graph, config, initial_state, phase_label="PHASE 1"
        )
    except HitlPipelinePause as pause:
        print(f"\n[HITL PAUSE] {pause}")
        print("  Re-run THIS cell to enter your Section 3 corrections when prompted.")
        return None, None
    if not completed:
        print(f"\n[HITL PAUSE] {pause}")
        if getattr(pause, "stage", None) == "identified_issues":
            print("  Re-run THIS cell — Section 3 review blocks here for your input.")
        else:
            print(f"  After review, run:  resume_pipeline('{thread_id}')")
        return None, None

    snapshot = pipeline_graph.get_state(config)

    if not snapshot.next:
        # Graph already reached END during the "PHASE 1" stream call. This happens
        # whenever HITL_AUTO_APPROVE=1 causes stream_until_done_or_pause to silently
        # resume past every interrupt_before pause (vision_hitl, cross_section_hitl,
        # persona_hitl, identified_issues_hitl) in the same call — note that
        # "hitl_review" is a plain graph node, not an interrupt point, so nothing
        # stops the run before specialist_agents/design_alternatives/.../
        # synthesize_report either. In that case there is no second phase to run:
        # calling stream_until_done_or_pause again with state=None on a thread whose
        # snapshot.next is already empty does not "resume" anything meaningful — it
        # re-enters the graph from the start, which is what produced the duplicate
        # "9 interventions proposed" / "[PHASE 2] Resuming..." pass appended after
        # the PDF had already been written.
        print(
            "\n[Pipeline] Graph reached END during Phase 1 — no HITL interrupt fired "
            "(HITL_AUTO_APPROVE=1 resumed past all pause points, and 'hitl_review' "
            "is not an interrupt node). Skipping redundant Phase 2 re-entry."
        )
        fv = snapshot.values
        report_text = fv.get("report_text", "")
        ranked = fv.get("ranked", [])

        faith_score, faith_reason = score_report_faithfulness(
            query, report_text, fv.get("all_chunks", [])
        )
        if faith_score is not None:
            print(f"\n[DEEPEVAL] Faithfulness: {faith_score:.2f}/1.0")
            if faith_score < 0.7:
                print(f"  ⚠ Low faithfulness: {faith_reason}")
            report_text += (
                f"\n\n## 11. Automated Faithfulness Check (DeepEval)\n"
                f"- Score: **{faith_score:.2f} / 1.0** \n"
                f"- Reason: {faith_reason or 'n/a'}\n"
            )

        print("\n" + "=" * 60)
        print(report_text[:2000])
        return report_text, ranked

    interventions = snapshot.values["interventions"]
    vision_desc   = snapshot.values.get("vision_desc", "")

    print(f"\n[HITL] {len(interventions)} interventions proposed:")
    for iv in interventions:
        track = iv.get("track", "?")
        print(f"  [{track.upper():12s}] {iv.get('id','?')}. {iv.get('title','(untitled)')} ({iv.get('design_dimension','?')})")

    print(f"\n[HITL] {len(interventions)} interventions auto-approved (review happens at vision + cross-section stages).")

    if _rag_active():
        print("\n[CITATION CHECK] Verifying each intervention against local RAG, then Tavily only if needed...")
        interventions, verified_chunks, citation_verdicts, citation_gaps = verify_intervention_citations(
            interventions,
            snapshot.values.get("all_chunks", []),
            vision_desc=vision_desc,
        )
    else:
        print("\n[CITATION CHECK] DISABLED — RAG is disabled (vision-only mode).")
        verified_chunks = []
        citation_verdicts = []
        citation_gaps = ["RAG disabled — no citation verification performed"]

    pipeline_graph.update_state(
        config,
        {
            "interventions": interventions,
            "all_chunks": verified_chunks,
            "crag_verdicts": snapshot.values.get("crag_verdicts", []) + citation_verdicts,
            "evidence_gaps": snapshot.values.get("evidence_gaps", []) + citation_gaps,
            "hitl_approved": True,
        },
    )

    print("\n[PHASE 2] Resuming: hitl_review → persona_eval → architect → report...")
    completed, pause = stream_until_done_or_pause(
        pipeline_graph, config, None, phase_label="PHASE 2"
    )
    if not completed:
        print(f"\n[HITL PAUSE] {pause}")
        print(f"  Run:  resume_pipeline('{thread_id}')")
        return None, None

    final_snapshot = pipeline_graph.get_state(config)
    fv = final_snapshot.values

    report_text = fv.get("report_text", "")
    ranked      = fv.get("ranked", [])

    faith_score, faith_reason = score_report_faithfulness(
        query, report_text, fv.get("all_chunks", [])
    )
    if faith_score is not None:
        print(f"\n[DEEPEVAL] Faithfulness: {faith_score:.2f}/1.0")
        if faith_score < 0.7:
            print(f"  ⚠ Low faithfulness: {faith_reason}")
        report_text += (
            f"\n\n## 11. Automated Faithfulness Check (DeepEval)\n"
            f"- Score: **{faith_score:.2f} / 1.0** \n"
            f"- Reason: {faith_reason or 'n/a'}\n"
        )

    print("\n" + "=" * 60)
    print(report_text[:2000])
    return report_text, ranked


def resume_pipeline(thread_id: str, edited_interventions: list = None,
                    edited_identified_issues: list = None):
    config   = {"configurable": {"thread_id": thread_id}}
    snapshot = pipeline_graph.get_state(config)
    if not snapshot or not snapshot.values:
        print(f"[Resume] No saved state found for thread_id='{thread_id}'.")
        return None, None

    # Only accept pre-edited issues when the caller explicitly passes them.
    # Do NOT auto-load the JSON file here — that bypasses the interactive input()
    # prompt and makes the next notebook cell appear to "skip" Section 3 review.
    if edited_identified_issues:
        pipeline_graph.update_state(
            config,
            {"architect_obs": edited_identified_issues, "identified_issues_approved": True},
        )
        print(f"[Resume] Applied {len(edited_identified_issues)} caller-supplied identified issue(s).")

    interventions = edited_interventions or snapshot.values.get("interventions", [])
    interventions, verified_chunks, citation_verdicts, citation_gaps = verify_intervention_citations(
        interventions,
        snapshot.values.get("all_chunks", []),
        vision_desc=snapshot.values.get("vision_desc", ""),
    )
    pipeline_graph.update_state(
        config,
        {
            "interventions": interventions,
            "all_chunks": verified_chunks,
            "crag_verdicts": snapshot.values.get("crag_verdicts", []) + citation_verdicts,
            "evidence_gaps": snapshot.values.get("evidence_gaps", []) + citation_gaps,
            "hitl_approved": True,
        },
    )
    print(f"[Resume] Resuming thread '{thread_id}'...")
    completed, pause = stream_until_done_or_pause(
        pipeline_graph, config, None, phase_label="RESUME"
    )
    if not completed:
        print(f"\n[HITL PAUSE] {pause}")
        return None, None
    final = pipeline_graph.get_state(config).values
    return final.get("report_text", ""), final.get("ranked", [])


def dump_rag_attachments(thread_id: str, verbose: bool = True) -> dict:
    """Inspect, after a completed (or paused) run, exactly which RAG chunks were
    retrieved and attached to which intervention/alternative for ``thread_id``.

    Reads the checkpointed pipeline state (no re-run) and returns a dict:
        {
          "interventions": [{id, title, citation_status, citation_source,
                             citation_snippet, rag_chunk_source, rag_snippet}, ...],
          "alternatives":  [{name, rag_sources, rag_confidence, rag_evidence}, ...],
        }
    Set verbose=False to suppress the printed table and just get the dict back.
    Use this to audit citation relevance after the fact.
    """
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = pipeline_graph.get_state(config)
    if not snapshot or not snapshot.values:
        print(f"[RAGdump] No saved state for thread_id='{thread_id}'.")
        return {"interventions": [], "alternatives": []}

    values = snapshot.values
    iv_rows = []
    for iv in (values.get("interventions") or []):
        if not isinstance(iv, dict):
            continue
        iv_rows.append({
            "id": iv.get("id"),
            "title": iv.get("title", ""),
            "citation_status": iv.get("citation_status", ""),
            "citation_source": iv.get("citation_source", ""),
            "citation_snippet": iv.get("citation_snippet", ""),
            "rag_chunk_source": iv.get("_rag_chunk_source", ""),
            "rag_snippet": iv.get("_rag_snippet", ""),
        })

    alt_rows = []
    for alt in (values.get("design_alternatives") or []):
        if not isinstance(alt, dict):
            continue
        alt_rows.append({
            "name": alt.get("name", ""),
            "rag_sources": alt.get("rag_sources") or [],
            "rag_confidence": alt.get("rag_confidence"),
            "rag_evidence": alt.get("rag_evidence") or {},
        })

    result = {"interventions": iv_rows, "alternatives": alt_rows}

    if verbose:
        print("=" * 72)
        print(f"  RAG ATTACHMENTS — thread '{thread_id}'")
        print("=" * 72)
        print(f"\n  INTERVENTIONS ({len(iv_rows)}):")
        for r in iv_rows:
            print(f"\n  [{r['id']}] {r['title']}")
            print(f"      citation_status : {r['citation_status']}")
            print(f"      citation_source : {r['citation_source']}")
            if r["citation_snippet"]:
                print(f"      citation_snippet: {r['citation_snippet'][:200]}")
            if r["rag_chunk_source"]:
                print(f"      rag_chunk_source: {r['rag_chunk_source']}")
            if r["rag_snippet"]:
                print(f"      rag_snippet     : {r['rag_snippet'][:200]}")
        print(f"\n  ALTERNATIVES ({len(alt_rows)}):")
        for a in alt_rows:
            print(f"\n  • {a['name']}  (confidence={a['rag_confidence']})")
            print(f"      sources: {a['rag_sources']}")
            for k, v in (a["rag_evidence"] or {}).items():
                print(f"        - {k}: {str(v)[:160]}")
        print("\n" + "=" * 72)

    return result