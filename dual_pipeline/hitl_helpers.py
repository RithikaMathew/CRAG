"""Helpers for LangGraph HITL interrupt/resume (notebook-safe)."""

import os
from typing import Callable, Optional, Tuple

from dual_hitl import HitlPipelinePause


def _normalize_next_nodes(nxt) -> list[str]:
    """Flatten LangGraph ``StateSnapshot.next`` into node name strings."""
    names: list[str] = []
    for item in nxt or ():
        if hasattr(item, "name"):
            names.append(str(item.name))
        else:
            names.append(str(item))
    return names


def _state_updates_from_node_result(before: dict, after: dict) -> dict:
    """Return keys whose values changed in a node return payload."""
    updates: dict = {}
    for key, value in after.items():
        if before.get(key) != value:
            updates[key] = value
    return updates


def _apply_hitl_node(
    pipeline_graph,
    config: dict,
    node_name: str,
    node_fn: Callable[[dict], dict],
) -> dict:
    """Run a HITL node inline and mark it complete in the checkpointer."""
    snap = pipeline_graph.get_state(config)
    before = dict(snap.values)
    result = node_fn(before)
    updates = _state_updates_from_node_result(before, result)
    pipeline_graph.update_state(config, updates, as_node=node_name)
    return result


def _run_vision_hitl_interactive_review(pipeline_graph, config: dict) -> None:
    from dual_pipeline.hitl_nodes import node_vision_hitl

    _apply_hitl_node(pipeline_graph, config, "vision_hitl", node_vision_hitl)


def _run_cross_section_hitl_interactive_review(pipeline_graph, config: dict) -> None:
    from dual_pipeline.hitl_nodes import node_cross_section_hitl

    _apply_hitl_node(pipeline_graph, config, "cross_section_hitl", node_cross_section_hitl)


def _run_identified_issues_interactive_review(pipeline_graph, config: dict) -> list:
    """Block for notebook input at the Section 3 HITL gate."""
    from dual_pipeline.hitl_nodes import node_identified_issues_hitl

    # A stale checkpoint may still have identified_issues_approved=True from a prior
    # run on the same thread_id — always re-open Section 3 when this gate fires.
    pipeline_graph.update_state(config, {"identified_issues_approved": False})

    snap = pipeline_graph.get_state(config)
    issues = snap.values.get("architect_obs") or []
    if not issues:
        pipeline_graph.update_state(
            config,
            {"identified_issues_approved": True},
            as_node="identified_issues_hitl",
        )
        return issues

    print("\n" + "═" * 72)
    print("  SECTION 3 — IDENTIFIED ISSUES REVIEW (pipeline paused for your input)")
    print("  Type corrections below, or press Enter to approve as-is.")
    print("═" * 72)

    result = _apply_hitl_node(
        pipeline_graph,
        config,
        "identified_issues_hitl",
        node_identified_issues_hitl,
    )
    approved = result.get("architect_obs") or []
    print(f"  ✓ {len(approved)} identified issue(s) saved to pipeline state.")
    return approved


def _run_persona_hitl_interactive_review(pipeline_graph, config: dict) -> list:
    """Block for notebook input at the persona HITL gate."""
    from dual_pipeline.persona_nodes import node_persona_hitl

    result = _apply_hitl_node(pipeline_graph, config, "persona_hitl", node_persona_hitl)
    return result.get("active_personas") or []


def graph_is_paused(pipeline_graph, config: dict) -> bool:
    snap = pipeline_graph.get_state(config)
    return bool(getattr(snap, "next", None))


def pending_hitl_stage(pipeline_graph, config: dict) -> Optional[str]:
    snap = pipeline_graph.get_state(config)
    joined = " ".join(n.lower() for n in _normalize_next_nodes(getattr(snap, "next", None)))
    if "identified_issues_hitl" in joined:
        return "identified_issues"
    if "persona_hitl" in joined:
        return "persona"
    if "vision_hitl" in joined:
        return "vision"
    if "cross_section_hitl" in joined:
        return "cross_section"
    return None


def stream_graph(pipeline_graph, stream_input, config: dict) -> list:
    names = []
    for event in pipeline_graph.stream(stream_input, config):
        node_name = list(event.keys())[0] if event else "?"
        print(f"  ✓ {node_name}")
        names.append(node_name)
    return names


def _stream_graph_or_pause(pipeline_graph, stream_input, config: dict) -> Tuple[list, Optional[HitlPipelinePause]]:
    try:
        return stream_graph(pipeline_graph, stream_input, config), None
    except HitlPipelinePause as pause:
        return [], pause


def _handle_paused_hitl_stage(
    pipeline_graph,
    config: dict,
    stage: str,
) -> Optional[HitlPipelinePause]:
    """Run inline review for a known interrupt gate and advance the graph."""
    handlers = {
        "vision": _run_vision_hitl_interactive_review,
        "cross_section": _run_cross_section_hitl_interactive_review,
        "identified_issues": _run_identified_issues_interactive_review,
        "persona": _run_persona_hitl_interactive_review,
    }
    handler = handlers.get(stage)
    if handler is None:
        return None
    try:
        handler(pipeline_graph, config)
    except HitlPipelinePause as pause:
        return pause
    return None


def stream_until_done_or_pause(
    pipeline_graph,
    config: dict,
    initial_state=None,
    *,
    phase_label: str = "",
) -> Tuple[bool, Optional[HitlPipelinePause]]:
    """Stream until graph completes or hits a HITL pause.

    Returns (completed, pause_exception).
    When HITL_AUTO_APPROVE=1, automatically resumes through all interrupts.
    """
    if initial_state and graph_is_paused(pipeline_graph, config):
        print("\n  [Resume] Thread is paused. Resuming from checkpoint (ignoring initial_state to prevent overwriting values).")
        stream_input = None
    else:
        stream_input = initial_state
    auto_approve = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"
    max_hops = int(os.environ.get("HITL_MAX_RESUME_HOPS", "20"))

    for _hop in range(max_hops):
        if phase_label:
            print(f"\n[{phase_label}] hop {_hop + 1}...")
        _, pause_exc = _stream_graph_or_pause(pipeline_graph, stream_input, config)
        if pause_exc is not None:
            return False, pause_exc
        if not graph_is_paused(pipeline_graph, config):
            return True, None

        stage = pending_hitl_stage(pipeline_graph, config)
        if auto_approve and stage:
            print(f"  [HITL] Auto-resuming past {stage} (HITL_AUTO_APPROVE=1)...")

        if stage:
            pause_exc = _handle_paused_hitl_stage(pipeline_graph, config, stage)
            if pause_exc is not None:
                return False, pause_exc
            stream_input = None
            continue

        snap = pipeline_graph.get_state(config)
        nxt = _normalize_next_nodes(getattr(snap, "next", None))
        raise RuntimeError(
            f"HITL paused at unrecognized checkpoint {nxt!r}. "
            f"Expected one of vision_hitl, cross_section_hitl, identified_issues_hitl, persona_hitl."
        )

    raise RuntimeError(
        f"HITL resume loop exceeded {max_hops} hops — check for a stuck interrupt."
    )
