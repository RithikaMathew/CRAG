import re


_NON_PERSONA_AGENT_IDS = frozenset({
    "intersection_geometry",
})


def is_persona_agent(agent_id: str) -> bool:
    """Return True if agent_id maps to a user-facing persona (not a geometry specialist)."""
    return (agent_id or "").strip().lower() not in _NON_PERSONA_AGENT_IDS


def is_persona_relevant(persona_name: str, vision_desc: str = "", query: str = "",
                        osm_context: str = "") -> bool:
    """Return whether a persona should be evaluated/rendered for this facility.

    The rule is intentionally text-signal based rather than keyed to one hardcoded
    location. Limited-access/high-speed facilities without pedestrian or cycling
    access should not produce child/pedestrian/cyclist persona tables.
    """
    pname = (persona_name or "").lower()
    if pname in _NON_PERSONA_AGENT_IDS or "intersection_geometry" in pname:
        return False
    context = " ".join([vision_desc or "", query or "", osm_context or ""]).lower()

    limited_access = bool(re.search(
        r"\b(highway|freeway|interstate|expressway|limited[-\s]?access|"
        r"controlled[-\s]?access|ramp|rural highway)\b",
        context,
    ))
    no_active_users = bool(re.search(
        r"\b(no pedestrian|no sidewalk|pedestrian(?:s)? prohibited|"
        r"no bike|no bicycle|cyclist(?:s)? prohibited|not expected|"
        r"should not walk|should not cycle)\b",
        context,
    ))

    if limited_access and no_active_users:
        if any(token in pname for token in ("child", "pedestrian", "cyclist", "bike")):
            return False

    # Freight is relevant on most corridors unless explicitly a ped/bike-prohibited facility.
    if "freight" in pname:
        return True

    return True
