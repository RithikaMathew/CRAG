import os
import re
from .state import PipelineState, get_confirmed_vision
from dual_core import describe_road_images
from dual_vision import SAMPLE_VISION
from .hedges import _hedge_vision_absolutes
from dual_agents import handle_clarifications, vision_needs_clarification

def _interactive_clarifications_enabled() -> bool:
    return os.environ.get("INTERACTIVE_CLARIFICATION", "1").strip() == "1"


def _normalize_image_inputs(state: PipelineState) -> list:
    """Every image in image_inputs is processed; single-image = one-item list."""
    inputs = state.get("image_inputs") or []
    if inputs:
        return inputs
    image_path = state.get("image_path")
    if image_path:
        return [{"path": image_path, "label": "", "role": "street_view"}]
    return []


def node_vision(state: PipelineState) -> PipelineState:
    print("\n[NODE] vision")
    image_inputs = _normalize_image_inputs(state)
    vision_desc, vision_error = "", ""

    use_sample = os.environ.get("USE_SAMPLE_VISION", "").strip() == "1"

    if use_sample:
        vision_desc = SAMPLE_VISION
        print(f"  [Vision] USE_SAMPLE_VISION — canned description ({len(vision_desc)} chars), no API call.")
    elif image_inputs:
        print(f"  [Vision] Processing {len(image_inputs)} image(s)...")
        raw = describe_road_images(image_inputs, use_sample=False)
        if raw.startswith("__VISION_ERROR__:"):
            vision_error = raw[len("__VISION_ERROR__:"):].strip()
            print("  ✗  VISION FAILED — evidence-grounded generation disabled.")
            print(f"  ✗  Reason: {vision_error}")
            print("  ✗  No evidence-grounded gaps or interventions will be generated.")
        elif raw.startswith("__VISION_WEAK__:"):
            vision_desc = raw[len("__VISION_WEAK__:"):].strip()
            vision_error = "__VISION_WEAK__"
            print(f"  ⚠  VISION WEAK — partial output ({len(vision_desc)} chars). "
                  "Continuing with reduced confidence.")
        else:
            vision_desc = raw
            print(f"  ✓ Vision returned {len(vision_desc)} chars.")
    else:
        print("  (no images provided — text-only mode)")

    osm_data = state.get("osm_data") or {}
    if osm_data and vision_desc:
        osm_overrides = []

        road_name = osm_data.get("road_name")
        if road_name:
            osm_overrides.append(f"ROAD NAME (OSM authoritative): {road_name}")

        lane_count = osm_data.get("lane_count")
        try:
            lane_count = int(str(lane_count).strip()) if lane_count is not None else None
        except (TypeError, ValueError):
            lane_count = None
        if lane_count:
            # Excise contradicting inline lane counts from the vision body BEFORE
            # appending the OSM override block.  Patterns like "5 travel lane(s)",
            # "Parsed from vision_desc — 5 travel lane(s)", "five lanes" etc. are
            # replaced with a bracketed correction so the LLM never sees the stale figure.
            _NUM_WORD = (
                r"one|two|three|four|five|six|seven|eight|nine|ten"
            )
            # Form A: "<n> [travel] lane(s)" and hyphenated "two-lane road".
            _lane_pat = re.compile(
                r"(\bParsed from vision[_\s]desc\s*[—–-]\s*)?"
                r"(\b\d+\b|\b(?:" + _NUM_WORD + r")\b)"
                r"([\s-]*(travel\s+)?lane[s]?\b)",
                re.I,
            )
            # Form B: "...lanes per direction: <n>" / "<n> lanes in each direction"
            # where the count appears AFTER the word "lane(s)".
            _lane_after_pat = re.compile(
                r"(through\s+|travel\s+)?lanes?\s*(?:per|in\s+each)\s+direction\s*[:=]?\s*"
                r"(\d+|" + _NUM_WORD + r")",
                re.I,
            )

            def _replace_lane_count(m: re.Match) -> str:
                stated = m.group(2)
                try:
                    stated_n = int(stated)
                except ValueError:
                    stated_n = -1  # word form — always replace
                if stated_n == lane_count:
                    return m.group(0)  # already correct, leave intact
                return f"[VISION STATED {stated} LANES — OVERRIDDEN BY OSM: {lane_count} lanes]"

            def _replace_lane_after(m: re.Match) -> str:
                stated = m.group(2)
                try:
                    stated_n = int(stated)
                except ValueError:
                    stated_n = -1
                if stated_n == lane_count:
                    return m.group(0)
                return (
                    f"[VISION STATED {stated} LANES PER DIRECTION — OVERRIDDEN BY OSM: "
                    f"{lane_count} total through lanes]"
                )

            vision_desc = _lane_pat.sub(_replace_lane_count, vision_desc)
            vision_desc = _lane_after_pat.sub(_replace_lane_after, vision_desc)

            osm_overrides.append(
                f"LANE COUNT (OSM authoritative): {lane_count} total through lanes — "
                f"discard any vision-inferred lane count that differs from this value."
            )

        oneway = osm_data.get("oneway")
        if oneway == "yes":
            # ── Direction-conflict gate ───────────────────────────────────────
            # If the vision description contains markings that only appear on
            # two-way roads (double-yellow centerline, opposing-direction
            # language) while OSM asserts oneway:yes, that is a hard conflict.
            # Do NOT silently override — inject a named conflict marker so the
            # cross-section HITL node can raise it for human resolution.
            _TWOWAY_VISION_PAT = re.compile(
                r"double\s+yellow|"
                r"center\s+line\s+separating\s+opposing|"
                r"separating\s+opposing\s+travel|"
                r"opposing\s+(?:travel\s+)?directions?|"
                r"bidirectional|"
                r"\btwo[\s-]way\s+(?:traffic|road|street|flow)\b",
                re.I,
            )
            if _TWOWAY_VISION_PAT.search(vision_desc):
                vision_desc += (
                    "\n\n[DIRECTION CONFLICT — HITL REQUIRED]\n"
                    "OSM reports oneway:yes, but the vision description contains "
                    "markings or language consistent with a two-way road "
                    "(e.g. double yellow centerline, opposing travel directions). "
                    "These cannot both be correct. This conflict MUST be resolved "
                    "by the reviewer before direction is locked. Do NOT treat OSM "
                    "or vision as authoritative until a human confirms.\n"
                    "[END DIRECTION CONFLICT]"
                )
                print(
                    "  ⚠ [DirectionConflict] OSM oneway:yes contradicts two-way "
                    "markings in vision — HITL flag injected, direction NOT locked."
                )
                # Do not append the OSM DIRECTIONALITY override — it would
                # silently resolve the conflict the wrong way.
            else:
                osm_overrides.append(
                    "DIRECTIONALITY (OSM authoritative): ONE-WAY road. "
                    "All travel lanes flow in a single direction. "
                    "Do NOT infer bidirectional traffic or lanes 'in each direction'. "
                    "Cross-section arrows must all point the same way."
                )
        elif oneway == "no":
            osm_overrides.append(
                "DIRECTIONALITY (OSM authoritative): TWO-WAY road confirmed."
            )

        speed = osm_data.get("speed_limit_kmh")
        if speed:
            osm_overrides.append(
                f"SPEED LIMIT (OSM authoritative): {speed} — use this for all "
                "intervention speed-reduction calculations, not vision-estimated speed."
            )

        surface = osm_data.get("surface")
        if surface:
            osm_overrides.append(f"SURFACE (OSM authoritative): {surface}")

        if osm_overrides:
            vision_desc += (
                "\n\n[OSM AUTHORITATIVE OVERRIDE — SUPERSEDES ALL VISION INFERENCES ABOVE]\n"
                "The following values are ground-truth from OpenStreetMap. "
                "All vision-inferred values for these attributes are DISCARDED. "
                "Every downstream section (interventions, alternatives, cross-section, personas) "
                "MUST use ONLY these values and MUST NOT reference any contradicting vision inference:\n"
                + "\n".join(f"• {o}" for o in osm_overrides)
                + "\n[END OSM OVERRIDE — do not use vision-inferred lane count, "
                "directionality, road name, or speed above this line]"
            )
            print(f"  [OSM→Vision] {len(osm_overrides)} OSM hard constraint(s) injected.")

    osm_context = state.get("osm_context", "") or ""
    _dual = (osm_data.get("dual_carriageway") or "").strip().lower()
    if (vision_desc
            and _dual == "yes"
            and "median" not in vision_desc.lower()
            and "central reservation" not in vision_desc.lower()
            and "divider" not in vision_desc.lower()):
        vision_desc += (
            "\n\n[OSM CROSS-CHECK] OpenStreetMap data indicates this is a "
            "DIVIDED ROAD or BOULEVARD with a central median/reservation. "
            "The vision audit above may not have fully described this central "
            "ROW element. Treat it as a primary design opportunity: assess its "
            "current condition, use, and potential for pedestrian/cycling "
            "reallocation before finalising interventions."
        )
        print("  [OSM⚡Vision] Divided-road warning injected into vision_desc.")

    if vision_desc:
        vision_desc = _hedge_vision_absolutes(vision_desc)

    cross_section = state.get("cross_section")
    if vision_desc:
        from dual_osm import parse_cross_section_from_vision

        parsed = parse_cross_section_from_vision(vision_desc)
        if parsed.get("elements"):
            cross_section = parsed
            print(
                f"  [Vision→CrossSection] Cached {len(parsed['elements'])} element(s) "
                f"(ROW ≈ {parsed.get('confirmed_row_ft', '?')} ft)."
            )

    primary_path = image_inputs[0].get("path") if image_inputs else state.get("image_path")
    return {
        **state,
        "vision_desc": vision_desc,
        "vision_error": vision_error,
        "image_inputs": image_inputs,
        "image_path": primary_path,
        "cross_section": cross_section,
    }


def node_vision_clarification(state: PipelineState) -> PipelineState:
    print("\n[NODE] vision_clarification")
    clar_log = list(state.get("clarification_log") or [])
    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    item = vision_needs_clarification(confirmed_vision, state.get("vision_error", ""))
    items = [item] if item else []
    if items:
        items = handle_clarifications(items, "vision", interactive=_interactive_clarifications_enabled())
        for it in items:
            if it.get("user_answer"):
                clar_log.append(f"[CLARIFICATION_ANSWER] vision: {it.get('user_answer')}")
                state = {
                    **state,
                    "vision_desc": confirmed_vision + f"\n\n[USER CLARIFICATION] {it['user_answer']}",
                }
            if it.get("blocking") and not it.get("user_answer"):
                clar_log.append("vision: blocking clarification unresolved")
    return {**state, "clarification_log": clar_log}