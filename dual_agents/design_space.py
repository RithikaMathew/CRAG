"""Design Space Exploration — produces objective-priority concepts before alternatives."""

import json
from typing import Any, Dict, List, Optional

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text

DESIGN_OBJECTIVE_AXES = [
    ("pedestrian_realm", "Pedestrian Realm"),
    ("bicycle_network", "Bicycle Network"),
    ("loading_access", "Loading/Business Access"),
    ("transit", "Transit"),
    ("vehicle_throughput", "Vehicle Throughput"),
]

PRIORITY_LEVELS = ("Low", "Medium", "High")


def _axes_prompt_block() -> str:
    lines = [f"  • {key}: {label}" for key, label in DESIGN_OBJECTIVE_AXES]
    return "\n".join(lines)


def format_design_space_markdown(design_space: dict) -> str:
    """Render the design-space priority matrix as markdown."""
    concepts = design_space.get("concepts") or []
    if not concepts:
        return "_No design-space concepts generated._"

    headers = ["Concept"] + [label for _, label in DESIGN_OBJECTIVE_AXES]
    parts = [
        "## Design Space Exploration\n",
        "Each concept below maximizes a **different** objective set — not minor "
        "width tweaks of the same complete-street package.\n",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for i, concept in enumerate(concepts, start=1):
        name = concept.get("name") or f"Concept {i}"
        priorities = concept.get("priorities") or {}
        row = [name]
        for key, _ in DESIGN_OBJECTIVE_AXES:
            row.append(str(priorities.get(key, "—")))
        parts.append("| " + " | ".join(row) + " |")
        rationale = (concept.get("rationale") or "").strip()
        if rationale:
            parts.append(f"\n*{name}:* {rationale}\n")
    return "\n".join(parts)


def run_design_space_exploration(
    vision_desc: str = "",
    query: str = "",
    cross_section: dict = None,
    osm_context: str = "",
    identified_issues: list = None,
    interventions: list = None,
    row_ft: float = None,
    oneway: bool = False,
    num_concepts: int = 5,
) -> dict:
    """LLM agent: map the corridor to distinct design-space concepts.

    Returns {"concepts": [...], "markdown_table": str}.
    Raises RuntimeError if the LLM response cannot be parsed.
    """
    _xsec_lines = []
    for el in (cross_section or {}).get("elements") or []:
        if isinstance(el, dict) and el.get("label"):
            _xsec_lines.append(f"  - {el['label']}: {el.get('width_ft', '?')} ft")
    _xsec_block = "\n".join(_xsec_lines) if _xsec_lines else "(not confirmed)"

    _spec_lines = []
    for issue in (identified_issues or [])[:6]:
        if isinstance(issue, dict):
            title = issue.get("title") or issue.get("gap") or "?"
            body = (issue.get("body") or issue.get("evidence") or "")[:120]
            _spec_lines.append(f"  [issue] {title}: {body}" if body else f"  [issue] {title}")
        elif issue:
            _spec_lines.append(f"  [issue] {str(issue)[:140]}")
    if not _spec_lines:
        for iv in (interventions or [])[:6]:
            if not isinstance(iv, dict):
                continue
            title = iv.get("title") or "?"
            dim = iv.get("design_dimension") or ""
            _spec_lines.append(f"  [intervention] {title}" + (f" ({dim})" if dim else ""))
    _spec_block = "\n".join(_spec_lines) if _spec_lines else "(none)"

    _axis_keys = [k for k, _ in DESIGN_OBJECTIVE_AXES]


    _programmatic_line = ""
    if any(x in (vision_desc or "").lower() for x in (
        "bar", "restaurant", "nightlife", "entertainment", "weekend", "closure",
        "commercial", "festival", "pedestrian volume", "crowd",
    )):
        _programmatic_line = (
            "\nThis corridor has HIGH PEDESTRIAN ACTIVITY or programmatic use patterns "
            "(bars, restaurants, nightlife, weekend closures). At least one concept MUST "
            "address flexible/convertible street design — e.g. retractable bollards, "
            "festival street, day-vs-night configuration — not just static geometry.\n"
        )

    prompt = (
        "You are a Complete Streets design-space explorer. Before any cross-section "
        "alternatives are drawn, define a design space: distinct policy positions that "
        "answer 'who does this street primarily serve?'.\n\n"
        f"USER QUERY: {query or '(empty)'}\n"
        f"ONE-WAY: {oneway}\n"
        f"CONFIRMED CROSS-SECTION:\n{_xsec_block}\n\n"
        f"OSM CONTEXT:\n{(osm_context or '')}\n\n"
        f"VISION (full — do not assume truncation):\n{vision_desc or '(none)'}\n\n"
        f"IDENTIFIED ISSUES / INTERVENTIONS:\n{_spec_block}\n\n"
        f"OBJECTIVE AXES (use exactly these keys in priorities):\n{_axes_prompt_block()}\n\n"
        f"{_programmatic_line}"
        f"Generate exactly {num_concepts} concepts. Each concept MUST:\n"
        f"  • Have a distinct primary objective (different High priorities across concepts).\n"
        f"  • Represent a BOLD, distinct spatial trade-off — not minor width tweaks.\n"
        f"    REQUIRED: at least 2 of the {num_concepts} concepts must involve LANE REMOVAL "
        f"    (reducing vehicle through-lanes) or PARKING REMOVAL as the primary reallocation move.\n"
        f"    REQUIRED: at least 1 concept must maximize pedestrian realm (sidewalk + "
        f"    furnishing zone ≥ 20 ft each side) at the expense of vehicle lanes.\n"
        f"    REQUIRED: at least 1 concept must explore curbside access management "
        f"    (loading zones, rideshare staging, managed curb) as the primary intervention.\n"
        f"  • Be spatially plausible and internally consistent — widths should reflect "
        f"    realistic, standards-based dimensions for each element type.\n"
        f"  • Assign Low/Medium/High to every axis key: {', '.join(_axis_keys)}.\n"
        f"  • Be named after its DESIGN PHILOSOPHY (e.g. 'Pedestrian Plaza Priority', "
        f"    'Road Diet + Bike', 'Managed Curb + Walk'), NOT a letter or generic label.\n\n"
        "REJECTED concept patterns (do not generate these):\n"
        "  ✗ 'Add 5 ft bike lane, narrow travel lane by 0.5 ft' — not a distinct policy\n"
        "  ✗ Concepts that differ only in bike lane width\n"
        "  ✗ Concepts that keep all existing lanes and only add paint/markings\n\n"
        "GOOD concept examples for high-pedestrian urban corridors:\n"
        "  ✓ Remove 2 travel lanes → 25 ft pedestrian realm each side (pedestrian plaza)\n"
        "  ✓ Remove parking both sides → protected bike lanes + widened sidewalk\n"
        "  ✓ Remove 1 travel lane → managed curbside access lane + bike lane\n"
        "  ✓ Convertible street: retractable bollards for day/night mode switch\n"
        "  ✓ Transit priority: dedicated bus/HOV lane replacing a general-purpose lane\n\n"
        "Return ONLY valid JSON:\n"
        '{"concepts": [{"name": "...", "priorities": {"pedestrian_realm": "High", ...}, '
        '"rationale": "one sentence describing the spatial trade-off"}]}'
    )

    log_token_usage("design_space_exploration", prompt, max_context=120000)
    resp = _llm_text(llm.invoke(prompt))
    try:
        parsed = _extract_json_payload(resp)
        raw = parsed.get("concepts") if isinstance(parsed, dict) else None
        if not isinstance(raw, list) or not raw:
            raise ValueError("missing or empty concepts list")
        concepts: List[Dict[str, Any]] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = (item.get("name") or "").strip()
            priorities = item.get("priorities") or {}
            if not name or not isinstance(priorities, dict):
                continue
            cleaned_prio = {}
            for key, _ in DESIGN_OBJECTIVE_AXES:
                val = str(priorities.get(key, "Medium")).strip().title()
                if val not in PRIORITY_LEVELS:
                    raise ValueError(
                        f"concept '{name}': invalid priority '{val}' for axis '{key}' "
                        f"(expected Low/Medium/High)"
                    )
                cleaned_prio[key] = val
            concepts.append({
                "name": name,
                "priorities": cleaned_prio,
                "rationale": (item.get("rationale") or "").strip(),
            })
        if len(concepts) < 2:
            raise ValueError(f"only {len(concepts)} valid concept(s) — need at least 2")
    except Exception as exc:
        raise RuntimeError(
            f"Design space exploration failed: {exc}. "
            f"Inspect the LLM response and fix vision/cross-section inputs. "
            f"Response preview: {resp[:300]}"
        ) from exc

    result = {"concepts": concepts}
    result["markdown_table"] = format_design_space_markdown(result)
    print(f"  [DesignSpace] Generated {len(concepts)} distinct concept(s):")
    for c in concepts:
        highs = [k for k, v in c["priorities"].items() if v == "High"]
        print(f"    • {c['name']} (High: {', '.join(highs) or 'none'})")
    return result