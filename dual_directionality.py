"""Single source of truth for corridor directionality (one-way vs two-way).

Every stage that needs to know whether a corridor is one-way must call
resolve_oneway() rather than re-deriving the bool inline. Five independent
inline derivations previously existed (dual_pipeline/persona_nodes.py,
dual_pipeline/agent_nodes.py, dual_pipeline/alternatives_nodes.py,
dual_pipeline/query_nodes.py, dual_agents/loop.py); only loop.py's correctly
respected the `direction_conflict_unresolved` flag that hitl_nodes.py sets
when OSM and vision markings disagree and HITL hasn't resolved it. The other
four silently fell back to OSM's raw oneway=yes even after hitl_nodes.py had
explicitly popped cross_section["oneway"] to signal "unresolved" -- producing
a real, simultaneous three-way contradiction across the mediator prompt, its
own CLARIFICATIONS block, and the cross-section render prompt in the same
run. See audit P1 issue #6.

This module has zero internal-package imports so it can be safely imported
from both dual_pipeline/* and dual_agents/* without creating an import cycle
(dual_pipeline already imports from dual_agents in several places).
"""


def resolve_oneway(cross_section: dict | None, osm_data: dict | None) -> bool:
    """Resolve whether the corridor is one-way.

    Priority: HITL-confirmed cross_section["oneway"] > OSM oneway tag.
    Returns False (treat as two-way / apply no one-way constraints) whenever
    cross_section["direction_conflict_unresolved"] is True, regardless of what
    either source says -- an unresolved conflict must never silently resolve
    itself in either direction.
    """
    cross_section = cross_section or {}
    osm_data = osm_data or {}
    if cross_section.get("direction_conflict_unresolved"):
        return False
    return bool(cross_section.get("oneway")) or (
        (osm_data.get("oneway") or "").strip().lower() == "yes"
    )
