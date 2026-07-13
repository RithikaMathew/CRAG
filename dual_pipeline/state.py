import os
from typing import TypedDict, List, Dict, Any, Optional

class PipelineState(TypedDict):
    query: str
    image_inputs: List[Dict[str, Any]]
    image_path: Optional[str]
    vision_desc: str
    vision_error: str
    typology: str
    typology_confidence: str
    typology_evidence: str
    community_context: Dict[str, Any]
    search_queries: List[str]
    all_chunks: List[Any]
    crag_verdicts: List[str]
    evidence_gaps: List[str]
    interventions: List[Dict]
    hitl_approved: bool
    persona_evaluations: Dict[str, Any]
    persona_evaluations_current: Dict[str, Any]   # Pass A — current-conditions-only eval, no design (doc Phase 3)
    persona_evaluations_by_tier: Dict[str, Any]    # Pass B — full narrative per tier: conventional/transitional/innovative (doc Phase 8)
    persona_scores: Dict[str, Any]
    architect_obs: List[dict]
    identified_issues_approved: bool
    design_space: Dict[str, Any]
    architect_consensus: str
    report_text: str
    ranked: List[Dict]
    run_log: Dict[str, Any]
    corpus_sources: List[str]       # filenames indexed in vectorstore
    use_gpt_interventions: bool     # route ideation through GPT-4o instead of Qwen
    lat: Optional[float]            # optional coordinate for OSM lookup
    lon: Optional[float]
    osm_data: Optional[Dict]        # raw parsed OSM dict — authoritative geometry source
    osm_context: str                # rendered OSM corridor data (Section 2)
    state_dot: str                  # jurisdiction-correct DOT abbreviation from get_state_dot()
    cross_section: Optional[Dict]   # confirmed cross-section after HITL (elements list + metadata)
    hitl_corrected_lane_count: Optional[int]  # HITL-authoritative lane count; overwrites OSM+vision inferences
    router_result: Dict[str, Any]
    design_alternatives: List[Dict[str, Any]]
    near_miss_concepts: List[Dict[str, Any]]  # ROW-infeasible-but-interesting concepts, not discarded (Stage 8)
    recommended_alternative_index: int
    recommended_tier_indices: Dict[str, int]
    recommendation_tracks: Dict[str, Any]
    clarification_log: List[str]
    persona_conflicts: List[Dict[str, Any]]   # detected opposing-position pairs
    persona_resolutions: List[Dict[str, Any]] # mediator resolutions for report
    identified_issues_clarifying_questions: List[str]  # uncertain vision features — ask user before Section 3
    active_personas: List[str]                 # HITL-confirmed persona set for evaluation
    persona_hitl_confirmed: bool                # True after persona checkpoint
    hitl_correction_memory: List[str]            # human-verified facts from HITL gates
    # ── Confirmed state snapshots (concerns.md fix) ───────────────────────────
    confirmed_state: Optional[Dict[str, Any]]  # Immutable HITL-confirmed snapshot of vision + cross-section
    state_revision: int                   # Bumped on every HITL change; downstream nodes check this
    _last_invalidated_revision: int       # Internal: tracks last revision when cached data was invalidated


# Set RAG_ENABLED=0 at runtime to skip all local RAG retrieval:
#   os.environ["RAG_ENABLED"] = "0"   # disable
#   os.environ["RAG_ENABLED"] = "1"   # enable  (default)

def _rag_active() -> bool:
    return os.environ.get("RAG_ENABLED", "1").strip() == "1"


def enable_rag():
    """Enable local RAG retrieval for subsequent pipeline runs."""
    os.environ["RAG_ENABLED"] = "1"
    print("[RAG] local retrieval ENABLED.")


def disable_rag():
    """Disable local RAG retrieval (uses vision-only for interventions)."""
    os.environ["RAG_ENABLED"] = "0"
    print("[RAG] local retrieval DISABLED — using vision-only.") 


def rag_status() -> str:
    status = "ENABLED" if _rag_active() else "DISABLED"
    print(f"[RAG] local retrieval is currently {status}.")
    return status


# ── Tavily toggle ─────────────────────────────────────────────────────────────────
# Set TAVILY_ENABLED=0 at runtime to skip all Tavily citation-check calls:
#   os.environ["TAVILY_ENABLED"] = "0"   # disable
#   os.environ["TAVILY_ENABLED"] = "1"   # enable  (default)

def _tavily_active() -> bool:
    return os.environ.get("TAVILY_ENABLED", "1").strip() == "1"


def enable_tavily():
    """Enable targeted Tavily citation verification for subsequent pipeline runs."""
    os.environ["TAVILY_ENABLED"] = "1"
    print("[Tavily] targeted citation verification ENABLED.")


def disable_tavily():
    """Disable Tavily citation verification (uses local RAG only)."""
    os.environ["TAVILY_ENABLED"] = "0"
    print("[Tavily] citation verification DISABLED — using local RAG corpus only.")


def tavily_status() -> str:
    status = "ENABLED" if _tavily_active() else "DISABLED"
    print(f"[Tavily] targeted citation verification is currently {status}.")
    return status


# ── HITL toggle ───────────────────────────────────────────────────────────────
# Set HITL_AUTO_APPROVE=1 to bypass the human-review pause entirely.

def enable_hitl():
    """Re-enable human-in-the-loop review for subsequent pipeline runs."""
    os.environ["HITL_AUTO_APPROVE"] = "0"
    print("[HITL] Human-in-the-loop ENABLED.")


def disable_hitl():
    """Disable human-in-the-loop review (auto-approve all interventions)."""
    os.environ["HITL_AUTO_APPROVE"] = "1"
    print("[HITL] Human-in-the-loop DISABLED — all interventions auto-approved.")


def hitl_status() -> str:
    enabled = os.environ.get("HITL_AUTO_APPROVE", "0").strip() != "1"
    status = "ENABLED" if enabled else "DISABLED"
    print(f"[HITL] Human-in-the-loop is currently {status}.")
    return status


# ── Confirmed state snapshot management (concerns.md fix) ─────────────────────

def create_confirmed_state_snapshot(
    vision_desc: str,
    cross_section: dict,
    osm_data: dict,
    revision: int,
) -> dict:
    """
    Create an immutable snapshot of HITL-confirmed state.
    Downstream nodes must read from this snapshot, not from raw state fields.
    """
    return {
        "vision_desc": vision_desc,
        "cross_section": dict(cross_section) if cross_section else {},
        "osm_data": dict(osm_data) if osm_data else {},
        "revision": revision,
        "created_at": __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat(),
    }


def bump_state_revision(state: PipelineState) -> int:
    """Increment state_revision and return new value."""
    current = state.get("state_revision", 0)
    new_rev = current + 1
    print(f"[StateRevision] Bumped revision {current} → {new_rev}")
    return new_rev


def get_confirmed_vision(state: PipelineState) -> str:
    """
    Get HITL-confirmed vision description from confirmed_state snapshot.
    Falls back to raw vision_desc only if no snapshot exists (legacy compat).
    """
    confirmed = state.get("confirmed_state")
    if confirmed and isinstance(confirmed, dict):
        return confirmed.get("vision_desc", "")
    return state.get("vision_desc", "")


def get_confirmed_cross_section(state: PipelineState) -> dict:
    """
    Get HITL-confirmed cross_section from confirmed_state snapshot.
    Falls back to raw cross_section only if no snapshot exists (legacy compat).
    """
    confirmed = state.get("confirmed_state")
    if confirmed and isinstance(confirmed, dict):
        return confirmed.get("cross_section") or {}
    return state.get("cross_section") or {}


def get_confirmed_osm_data(state: PipelineState) -> dict:
    """
    Get HITL-confirmed osm_data from confirmed_state snapshot.
    Falls back to raw osm_data only if no snapshot exists (legacy compat).
    """
    confirmed = state.get("confirmed_state")
    if confirmed and isinstance(confirmed, dict):
        return confirmed.get("osm_data") or {}
    return state.get("osm_data") or {}


def invalidate_cached_state_on_revision_change(state: PipelineState) -> PipelineState:
    """
    Invalidate cached downstream data when state_revision changes.
    
    When HITL corrections occur (vision, cross-section, or issues), the state_revision
    is bumped. This function resets any cached reasoning that depends on the old state
    to prevent stale data from leaking into downstream nodes (concerns.md fix).
    
    Fields invalidated:
    - identified_issues_approved (force re-generation from new confirmed state)
    - architect_obs (cached issues from old state, only if previously approved)
    - persona_evaluations_current (Pass A ran against the pre-correction vision/cross-section)
    - design_alternatives (Stage 8 loop alternatives generated against stale geometry)
    - near_miss_concepts (same staleness as design_alternatives — generated in the same loop)
    """
    current_revision = state.get("state_revision", 0)
    last_invalidated_revision = state.get("_last_invalidated_revision", -1)
    
    if current_revision <= last_invalidated_revision:
        # No new HITL changes since last invalidation
        return state
    
    print(f"[StateInvalidation] Revision {last_invalidated_revision} → {current_revision}: invalidating cached downstream data")
    
    state_updates = {
        "_last_invalidated_revision": current_revision,
        "identified_issues_approved": False,  # Force re-generation
        "persona_evaluations_current": None,
        "design_alternatives": [],
        "near_miss_concepts": [],
    }
    
    # Previously: cleared architect_obs to None on any revision bump if it had
    # been approved, relying on forward graph traversal to reach
    # node_identified_issues again and repopulate it. That assumption breaks
    # under the notebook HITL workflow, where a correction can be re-applied
    # at vision_hitl/cross_section_hitl (manually re-running that cell) AFTER
    # identified_issues_hitl already approved architect_obs in an earlier
    # pass — the linear graph has no back-edge to re-reach identified_issues
    # in that scenario, so architect_obs stayed None all the way through to
    # the Gemini concept prompt ("(none captured)"). Fix: regenerate inline,
    # synchronously, instead of nulling and hoping. node_identified_issues()
    # already guards against redundant regeneration
    # (if architect_obs and identified_issues_approved: return state), so
    # calling it here is safe and idempotent when nothing actually changed.
    if state.get("identified_issues_approved"):
        merged_state = {**state, **state_updates}
        from dual_pipeline.hitl_nodes import node_identified_issues
        regenerated = node_identified_issues(merged_state)
        state_updates["architect_obs"] = regenerated.get("architect_obs")
        state_updates["identified_issues_clarifying_questions"] = regenerated.get(
            "identified_issues_clarifying_questions"
        )
        state_updates["identified_issues_approved"] = False
        print("  [StateInvalidation] Regenerated architect_obs inline "
              f"({len(state_updates['architect_obs'] or [])} issue(s)) instead "
              "of nulling — avoids empty issues if this correction bypasses "
              "normal forward graph traversal back to identified_issues.")

    return {**state, **state_updates}