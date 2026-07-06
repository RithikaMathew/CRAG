import copy
import re
from typing import Any, Dict, List, Optional

from .specialist import run_specialists_parallel

# Generic vocabulary for elements/interventions whose purpose is to separate
# opposing directions of travel — physically incompatible with a confirmed
# one-way corridor.
_MEDIAN_REFUGE_PATTERN = re.compile(
    r"\b(median|refuge island|pedestrian refuge|center island|centre island|"
    r"crossing island|two.?stage crossing|"
    r"(?<!\w)refuge(?!\s*lane)|ref(?:uge)?[_\s]island|"
    r"center[_\s]turn[_\s]lane|center[_\s]transit[_\s]lane|"
    r"central[_\s]turn[_\s]lane|central[_\s]transit[_\s]lane|"
    r"centre[_\s]turn[_\s]lane|centre[_\s]transit[_\s]lane)\b",
    re.I,
)

# Phantom lane pattern: through_lane_3, through_lane_4, ... are LLM hallucinations
# on roads where OSM confirms only 2 travel lanes. Strip them before they inflate ROW.
_PHANTOM_THROUGH_LANE_PATTERN = re.compile(r"\bthrough[_\s]lane[_\s]([3-9]|\d{2,})\b", re.I)

# Counter-flow cycling: left_protected_bike_lane on a one-way road means cyclists
# ride against traffic. Must be removed unless explicitly a two-way PBL.
_LEFT_BIKE_LANE_PATTERN = re.compile(
    r"\bleft[_\s](protected[_\s])?(bike|cycle|bicycle)[_\s](lane|track|path)\b", re.I
)
# On a one-way road all travel lanes flow in one direction. right_travel_lane_* /
# right_through_lane_* are phantom opposing-direction lanes — strip them.
_RIGHT_TRAVEL_LANE_PATTERN = re.compile(
    r"\bright[_\s](travel|through|carriageway)[_\s]lane", re.I
)


def _alternative_from_interventions(
    name: str,
    emphasis: str,
    tradeoffs: str,
    interventions: list,
    resolves_from: Optional[str] = None,
    description: str = "",
    design_specs: str = "",
    rag_sources: Optional[List[str]] = None,
    rationale: str = "",
    oneway: bool = False,
) -> dict:
    cross_section_changes = []
    # ── Qualitative structural-changes contract ─────────────────────────────
    # dual_personas/prompts.py now emits, per intervention:
    #   cross_section_changes: [{"label": ..., "action": "add"|"remove"|
    #                             "widen"|"narrow"|"unchanged"}]
    # No numeric widths anywhere in ideation/loop. This replaces the old
    # before_after_widths / is_primary_redesign contract and the WidthGuard
    # primary-selection heuristic it required — there is no longer a single
    # "real geometry" intervention to pick out of the list, because nothing
    # carries geometry. Every intervention's structural claims are collected.
    # Duplicate claims (two interventions both saying "add bike lane") are
    # harmless to just dedupe — unlike duplicate numeric widths, which could
    # silently inflate or shadow ROW, a duplicate structural claim doesn't
    # change what's physically true about the cross-section.
    _VALID_ACTIONS = {"add", "remove", "widen", "narrow", "unchanged"}

    def _iv_changes(iv: dict) -> list:
        changes = iv.get("cross_section_changes")
        if not isinstance(changes, list):
            return []
        out = []
        for el in changes:
            if not isinstance(el, dict) or not el.get("label"):
                continue
            action = str(el.get("action", "")).strip().lower()
            if action not in _VALID_ACTIONS:
                print(f"  [StructuralSchema] ⚠ Unrecognized action '{action}' on "
                      f"'{el.get('label')}' in '{iv.get('title','?')}' — skipping "
                      f"element (expected one of {sorted(_VALID_ACTIONS)}).")
                continue
            out.append({"label": el.get("label"), "action": action})
        return out

    for iv in interventions:
        cross_section_changes.extend(_iv_changes(iv))

    # Deduplicate by (canonical label, action) — case/space/underscore
    # insensitive. "Bike Lane"/add and "bike_lane"/add from two different
    # interventions are the same structural claim; collapse those. A
    # different action on the same label (e.g. one intervention says
    # "widen sidewalk", another says "add sidewalk") is NOT collapsed —
    # that's a real disagreement the mediator should see, not noise.
    def _lbl_canonical(lbl: str) -> str:
        return re.sub(r"[\s_]+", "_", (lbl or "").strip().lower())

    _seen_label_actions: set = set()
    _deduped_xs: list = []
    for el in cross_section_changes:
        _key = (_lbl_canonical(el.get("label") or ""), el.get("action"))
        if _key[0] and _key in _seen_label_actions:
            continue
        if _key[0]:
            _seen_label_actions.add(_key)
        _deduped_xs.append(el)
    cross_section_changes = _deduped_xs

    # Left/right symmetry check
    _BILATERAL_PATS = {
        "sidewalk": ("sidewalk", "footpath", "walkway", "ped_path"),
        "bike_lane": ("bike_lane", "bike lane", "cycle track", "bicycle"),
        "parking": ("parking",),
    }
    _xs_labels_current = [el.get("label", "").lower() for el in cross_section_changes if isinstance(el, dict)]
    _has_left_pfx = any(l.startswith("left_") for l in _xs_labels_current)
    _has_right_pfx = any(l.startswith("right_") for l in _xs_labels_current)
    _symmetry_errors: list = []

    if _has_left_pfx and _has_right_pfx:
        for _btype, _pats in _BILATERAL_PATS.items():
            if oneway:
                continue
            _left_els = [
                el for el in cross_section_changes
                if isinstance(el, dict)
                and el.get("label", "").lower().startswith("left_")
                and any(p in el.get("label", "").lower() for p in _pats)
            ]
            _right_els = [
                el for el in cross_section_changes
                if isinstance(el, dict)
                and el.get("label", "").lower().startswith("right_")
                and any(p in el.get("label", "").lower() for p in _pats)
            ]
            # Mirror carries over the SAME action as its counterpart — there's
            # no width to copy anymore, but "left has a new bike lane and
            # right doesn't" is still a real asymmetry worth flagging with a
            # matching action, not just a bare label.
            if _left_els and not _right_els:
                _src = _left_els[0]
                _mirror = dict(_src)
                _mirror["label"] = _src["label"].replace("left_", "right_", 1).replace("Left_", "Right_", 1)
                cross_section_changes.append(_mirror)
                _msg = f"Auto-mirrored missing right_{_btype} from '{_src['label']}' in '{name}' (action={_src.get('action')})."
                print(f"  [Symmetry] ⚠ {_msg}")
                _symmetry_errors.append(_msg)
            elif _right_els and not _left_els:
                _src = _right_els[0]
                _mirror = dict(_src)
                _mirror["label"] = _src["label"].replace("right_", "left_", 1).replace("Right_", "Left_", 1)
                cross_section_changes.append(_mirror)
                _msg = f"Auto-mirrored missing left_{_btype} from '{_src['label']}' in '{name}' (action={_src.get('action')})."
                print(f"  [Symmetry] ⚠ {_msg}")
                _symmetry_errors.append(_msg)

    # ── Lane count consistency check ──────────────────────────────────────────
    _lane_count_mismatch = ""
    _desc_lc_m = re.search(r"\b(\d+)\s+travel\s+lane", (description or "").lower())
    if _desc_lc_m:
        _desc_lane_count = int(_desc_lc_m.group(1))
        _xs_lane_count = sum(
            1 for el in cross_section_changes
            if isinstance(el, dict)
            and any(k in (el.get("label") or "").lower()
                    for k in ("travel_lane", "through_lane", "left_travel", "left_through"))
            and not any(k in (el.get("label") or "").lower()
                        for k in ("bike", "cycle", "bus", "hov", "transit"))
            # A lane tagged action="remove" no longer exists in the resulting
            # cross-section — don't count it toward the post-change lane
            # count. FLAG: this is a new judgment call, not in the original
            # numeric logic (which had no action concept at all). Confirm
            # this is the intended semantics before relying on it.
            and el.get("action") != "remove"
        )
        if _xs_lane_count != _desc_lane_count and _xs_lane_count > 0:
            print(
                f"  [LaneCountCheck] ⚠ '{name}': description says {_desc_lane_count} travel lane(s) "
                f"but cross_section has {_xs_lane_count} — mismatch flagged for mediator regen."
            )
            # Store mismatch so loop.py can include it in regen feedback to mediator
            _lane_count_mismatch = (
                f"LANE COUNT MISMATCH: your description states {_desc_lane_count} travel lane(s) "
                f"but your cross_section contains {_xs_lane_count} travel lane element(s). "
                f"Rewrite the cross_section so the number of travel lane elements exactly matches "
                f"the lane count in your description, and reallocate widths accordingly."
            )
        else:
            _lane_count_mismatch = ""

    alt_dict = {
        "name": name,
        "description": description,
        "emphasis": emphasis,
        "design_specs": design_specs,
        "rag_sources": rag_sources or [],
        "rationale": rationale,
        "tradeoffs": tradeoffs,
        "interventions": interventions,
        # FLAG: key name kept as "cross_section" for backward compatibility
        # with existing readers (mediator.py, evaluator.py, report_pdf/),
        # but its shape has changed: it is now a list of
        # {"label", "action"} qualitative entries, NOT {"label", "width_m"}.
        # Any caller doing arithmetic on el["width_m"] here will now KeyError
        # instead of silently computing on stale/wrong numbers — that's
        # intentional (loud failure over silent degradation), but it means
        # every reader of alt["cross_section"] needs to be swept before this
        # goes live. Needed before I can sign off on this:
        #   grep -rn '\["cross_section"\]\|\.get("cross_section")' --include="*.py" .
        "cross_section": cross_section_changes,
        "skeptic_attacks_on_this": [],
        "resolves_attacks_from": resolves_from,
    }
    if _lane_count_mismatch:
        alt_dict["lane_count_mismatch"] = _lane_count_mismatch
    if _symmetry_errors:
        alt_dict["symmetry_errors"] = _symmetry_errors
    return alt_dict


def _strip_oneway_incompatible_elements(interventions: list, oneway: bool) -> tuple:
    # Returns (filtered_interventions, removed_count). Previously returned
    # recovered_m (meters freed up for ROW reallocation) — that no longer
    # means anything here since interventions carry no widths. FLAG: if
    # loop.py or anything else consumes the second return value as a meter
    # figure (e.g. to report "X ft reclaimed" to the mediator), that message
    # needs to change to a count or be dropped. Needed before this is safe:
    #   grep -rn "_strip_oneway_incompatible_elements(" --include="*.py" .
    if not oneway or not interventions:
        return interventions, 0

    def _is_twoway_pbl(iv: dict) -> bool:
        text = f"{iv.get('title','')} {iv.get('description','')}".lower()
        return bool(re.search(r"two.?way\s*(protected)?\s*(bike|cycle|pbl)", text))

    removed_count = 0
    filtered = []
    # Crosswalk pattern — interventions that primarily serve pedestrian crossing
    # are COMPATIBLE with one-way streets. Only drop if the title is purely a
    # median/refuge/center-lane element with no crosswalk intent.
    _CROSSWALK_PATTERN = re.compile(
        r"\b(crosswalk|crossing|pedestrian crossing|zebra|stop bar|"
        r"high.visibility|curb extension|bulb.?out|raised crossing|"
        r"pedestrian signal|ped crossing)\b",
        re.I,
    )
    for iv in interventions:
        title = iv.get("title", "") or ""
        if _MEDIAN_REFUGE_PATTERN.search(title) and not _CROSSWALK_PATTERN.search(title):
            removed_count += 1
            print(f"  [OneWayFilter] ❌ Dropped intervention "
                  f"'{iv.get('title','?')}' — incompatible with one-way corridor.")
            continue

        iv = dict(iv)
        _twoway_pbl = _is_twoway_pbl(iv)

        def _should_strip_label(label: str) -> tuple:
            if _MEDIAN_REFUGE_PATTERN.search(label):
                return True, "median/refuge element"
            if _PHANTOM_THROUGH_LANE_PATTERN.search(label):
                return True, "phantom through-lane (exceeds OSM lane count)"
            if not _twoway_pbl and _LEFT_BIKE_LANE_PATTERN.search(label):
                return True, "counter-flow left bike lane on one-way road"
            if _RIGHT_TRAVEL_LANE_PATTERN.search(label):
                return True, "right_travel_lane on one-way road (phantom opposing lane)"
            return False, ""

        # FLAG (compatibility gap): this only reads iv["cross_section_changes"].
        # Any cached/older intervention that still carries the legacy
        # before_after_widths / quantitative_specs.before_after_widths keys
        # (e.g. mid-migration outputs) will pass through this filter
        # untouched — median/phantom-lane/counter-flow elements in the old
        # numeric shape won't be stripped. Confirm whether legacy-shaped
        # interventions can still reach this function before relying on it.
        changes = iv.get("cross_section_changes")
        if isinstance(changes, list):
            kept = []
            for el in changes:
                if isinstance(el, dict):
                    strip, reason = _should_strip_label(el.get("label", "") or "")
                    if strip:
                        removed_count += 1
                        print(f"  [OneWayFilter] ❌ Removed element "
                              f"'{el.get('label','?')}' (action={el.get('action','?')}) from "
                              f"'{iv.get('title','?')}' — {reason}.")
                        continue
                kept.append(el)
            iv["cross_section_changes"] = kept

        filtered.append(iv)

    if removed_count > 0:
        print(f"  [OneWayFilter] Removed {removed_count} incompatible element(s).")
    return filtered, removed_count


# FLAG (dead code candidate): nothing in this file calls _sum_proposed_widths
# anymore now that _strip_oneway_incompatible_elements no longer accumulates
# meters. Left in place rather than deleted, per scoping discipline — need:
#   grep -rn "_sum_proposed_widths(" --include="*.py" .
# to confirm no external caller before removing it.
def _sum_proposed_widths(iv: dict) -> float:
    total = 0.0
    flat = iv.get("before_after_widths") or iv.get("cross_section") or []
    if isinstance(flat, list):
        for el in flat:
            if isinstance(el, dict):
                total += float(el.get("proposed_m") or el.get("width_m") or 0)
    qs_baw = (iv.get("quantitative_specs") or {}).get("before_after_widths")
    if isinstance(qs_baw, dict):
        for widths in qs_baw.values():
            if isinstance(widths, dict):
                total += float(widths.get("proposed_m") or 0)
    return total


def _revalidate_specialists_for_alternative(
    built: dict,
    prior_specialist_outputs: list,
    vision_desc: str,
    typology: str,
    query: str,
    clarification_answers: dict = None,
    lat: float = None,
    lon: float = None,
    osm_context: str = "",
    correction_memory: list = None,
) -> list:
    affected_ids = [
        so.get("agent_id") for so in prior_specialist_outputs
        if so.get("relevance") in ("primary", "secondary") and so.get("agent_id")
    ]
    if not affected_ids:
        return prior_specialist_outputs

    new_ivs = built.get("interventions") or []
    refreshed = run_specialists_parallel(
        affected_ids,
        new_ivs,
        vision_desc,
        typology,
        query,
        clarification_answers=clarification_answers,
        round_num=0,
        lat=lat,
        lon=lon,
        osm_context=osm_context,
        correction_memory=correction_memory,
    )
    refreshed_by_id = {so.get("agent_id"): so for so in refreshed}

    updated = []
    for so in prior_specialist_outputs:
        aid = so.get("agent_id")
        updated.append(refreshed_by_id.get(aid, so))
    return updated


def _clamp_normalize_and_check_feasibility(
    next_ivs: list, next_alt: dict, oneway: bool, row_ft: float,
) -> tuple:
    """Returns (interventions, feasible, reason, row_validation_meta).

    ROW budget enforcement (rescaling, reclaiming, targeted repair, regen
    gating) has been removed. Width clamping to design-standard minimums
    was also removed (per explicit decision): interventions at this stage
    are proposed ideas, not final geometry — they haven't gone through
    cross-section/HITL yet, and silently pushing proposed_m up to a floor
    here masked what the design-alternatives loop actually produced. That
    check belongs solely in the final cross-section generation step, not
    here. This function now only strips elements that are physically
    incompatible with a confirmed one-way corridor (a hard physical
    constraint, not a design-standard opinion). It always reports
    feasible=True — ROW is no longer a gating constraint.
    """
    if not isinstance(next_ivs, list) or not next_ivs:
        return next_ivs, True, None, {}

    next_ivs, _removed_count = _strip_oneway_incompatible_elements(next_ivs, oneway)

    return next_ivs, True, None, {}


def _xs_width_m(el: dict) -> float:
    if "width_m" in el:
        try:
            return float(el["width_m"])
        except (TypeError, ValueError):
            return 0.0
    if "width_ft" in el:
        try:
            return float(el["width_ft"]) / 3.28084
        except (TypeError, ValueError):
            return 0.0
    return 0.0


# Hard design-standard minimums (meters) — a display/pre-constraint floor,
# not a ROW-budget enforcement mechanism. No longer used by
# _clamp_normalize_and_check_feasibility (clamping removed there per
# explicit decision — see that function's docstring). Kept here for
# _xs_min_width_m, which may still be used by the final cross-section
# generation step; verify before deleting.
_MIN_TRAVEL_LANE_M = 3.05   # 10 ft — absolute floor for any motor-vehicle lane
_MIN_BIKE_LANE_M = 1.52     # 5 ft
_MIN_SIDEWALK_M = 1.83      # 6 ft
_MIN_WIDTH_LABEL_RULES = [
    (re.compile(r"travel lane|through lane|left lane|right lane|turn lane", re.I), _MIN_TRAVEL_LANE_M),
    (re.compile(r"bike lane|cycle track|protected lane|bicycle", re.I), _MIN_BIKE_LANE_M),
    (re.compile(r"sidewalk|footway|pedestrian", re.I), _MIN_SIDEWALK_M),
]


def _xs_min_width_m(label: str) -> float:
    """Hard design-standard minimum width (meters) for a cross-section
    element label, or 0.0 if the label doesn't match any known
    minimum-width category. This is a floor, not a ROW-budget constraint.
    """
    label_l = label or ""
    for pattern, min_m in _MIN_WIDTH_LABEL_RULES:
        if pattern.search(label_l):
            return min_m
    return 0.0


def _xs_is_protected(label: str) -> bool:
    label_l = (label or "").lower()
    return any(k in label_l for k in (
        "sidewalk", "footway", "pedestrian", "bike", "cycle", "bicycle"
    ))


def _xs_is_reclaimable(label: str) -> bool:
    label_l = (label or "").lower()
    if _xs_is_protected(label_l):
        return False
    if _MEDIAN_REFUGE_PATTERN.search(label_l):
        return False
    return bool(label_l)


def _xs_from_option_a(option_a: dict) -> list:
    xs = []
    for el in (option_a.get("cross_section") or []):
        if not isinstance(el, dict) or not el.get("label"):
            continue
        xs.append({"label": str(el.get("label")), "width_m": _xs_width_m(el)})
    if xs:
        return xs

    for iv in (option_a.get("interventions") or []):
        for el in (iv.get("before_after_widths") or iv.get("cross_section") or []):
            if not isinstance(el, dict) or not el.get("label"):
                continue
            xs.append({"label": str(el.get("label")), "width_m": _xs_width_m(el)})
    return xs