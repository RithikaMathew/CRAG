import re
from typing import Tuple

# Kept for caller compatibility (some callers still reference this name);
# no longer used to gate any ROW balance check.
ROW_BALANCE_TOLERANCE_M = 0.15


def _safe_float(v) -> float:
    """Parse a numeric value, stripping annotation strings like '(est.)'."""
    try:
        return float(str(v).replace("(est.)", "").strip())
    except (TypeError, ValueError):
        return 0.0


def _normalize_baw(baw: dict, lane_config: str = "", osm_row_m: float = None,
                   cached_existing_row_m: float = None) -> tuple:
    """Normalize before/after widths.

    This no longer does any ROW budget accounting — no rescaling existing_m
    to a confirmed ROW anchor, no imbalance reclaim pass, and no lane-count
    width redistribution. It only:
      1. Dedupes literally-repeated elements (LLM sometimes emits the same
         label twice) — cleanup of LLM noise, not a design-standard opinion.
      2. Checks left/right sidewalk symmetry and warns (non-blocking) if one
         side is missing a sidewalk the other side has.

    Minimum-design-width floor clamping was removed (per explicit decision):
    this function runs during ideation (dual_personas/generation.py:727),
    before interventions have gone through cross-section/HITL. Interventions
    at this stage are proposed ideas, not final geometry, and silently
    pushing proposed_m up to a floor here masked what the model actually
    proposed. That check belongs solely in the final cross-section
    generation step, not here (same decision already applied to
    dual_agents/feasibility.py's _clamp_normalize_and_check_feasibility).

    ``osm_row_m``, ``cached_existing_row_m``, and ``lane_config`` are accepted
    for caller compatibility but no longer drive any width math. Always
    returns feasible=True.
    """
    _LANE_PATS = ("through_lane", "travel_lane", "lane", "turn_lane")

    def _is_lane_key(k):
        k = k.lower()
        return (any(p in k for p in _LANE_PATS)
                and not any(x in k for x in ("bike", "bus", "hov", "cycle", "parking")))

    # ── Dedup literal duplicate elements ────────────────────────────────────
    _dup_groups: dict = {}
    for k in list(baw.keys()):
        if not isinstance(baw.get(k), dict):
            continue
        if _is_lane_key(k):
            continue
        base = re.sub(r"_\d+$", "", k)
        _dup_groups.setdefault(base, []).append(k)

    for base, keys in _dup_groups.items():
        if len(keys) <= 1:
            continue
        keys_sorted = sorted(
            keys,
            key=lambda k: (
                len(str(baw[k].get("material", ""))),
                _safe_float(baw[k].get("proposed_m")),
            ),
            reverse=True,
        )
        keeper = keys_sorted[0]
        dropped = keys_sorted[1:]
        for dk in dropped:
            del baw[dk]
        print(f"  [XSection] ⚠ Duplicate element '{base}' found {len(keys)}x "
              f"(keys={keys}) — kept {keeper!r}, dropped {dropped} "
              f"(likely a repeated block in the LLM's cross-section output).")

    # ── Left/right sidewalk symmetry (informational, non-blocking) ────────
    _SW_PATS = ("sidewalk", "footpath", "walkway", "ped_path")
    _has_left_prefixed = any(k.lower().startswith("left_") for k in baw if isinstance(baw.get(k), dict))
    _has_right_prefixed = any(k.lower().startswith("right_") for k in baw if isinstance(baw.get(k), dict))
    if _has_left_prefixed and _has_right_prefixed:
        def _side_has_sidewalk(prefix):
            return any(
                k.lower().startswith(prefix) and any(p in k.lower() for p in _SW_PATS)
                and _safe_float(v.get("proposed_m")) > 0
                for k, v in baw.items() if isinstance(v, dict)
            )
        _left_sw = _side_has_sidewalk("left_")
        _right_sw = _side_has_sidewalk("right_")
        if _left_sw != _right_sw:
            missing_side = "right" if _left_sw else "left"
            print(f"  [XSection] ⚠ Sidewalk present on one side only "
                  f"(missing on {missing_side} side) — flagging for review; "
                  f"Complete Streets cross-sections should generally provide "
                  f"pedestrian access on both sides.")

    return baw, True, None


def _normalize_cross_section_widths(
    ivs: list,
    osm_row_ft: float = None,
    vision_estimated_existing_row_ft: float = None,
) -> list:
    """Merge each intervention's before_after_widths into one canonical
    cross-section and run it through ``_normalize_baw`` for dedup + floor
    clamping. ``osm_row_ft`` / ``vision_estimated_existing_row_ft`` are
    accepted for caller compatibility but no longer drive any ROW rescaling
    or balance check.
    """
    _LANE_PATS = ("through_lane", "travel_lane", "lane", "turn_lane")

    def _is_lane_key(k):
        k = k.lower()
        return (any(p in k for p in _LANE_PATS)
                and not any(x in k for x in ("bike", "bus", "hov", "cycle", "parking")))

    lane_config = ""
    for iv in ivs:
        rc = iv.get("road_context") or {}
        if rc.get("lane_config"):
            lane_config = rc["lane_config"]
            break

    # ── Deterministic baw selection ────────────────────────────────────────
    # Build one merged baw by collecting every unique label from ALL
    # interventions (lane keys from any iv, non-lane keys from any iv). When
    # the same label appears in multiple ivs, keep the entry from the iv with
    # the most lane keys (most complete cross-section).
    iv_baws: list = []  # list of (lane_count, baw_copy, iv_index)
    for idx, iv in enumerate(ivs):
        qs = iv.get("quantitative_specs") or {}
        baw = qs.get("before_after_widths")
        if not isinstance(baw, dict):
            continue
        cnt = sum(1 for k in baw if _is_lane_key(k))
        iv_baws.append((cnt, dict((k, dict(v) if isinstance(v, dict) else v)
                                  for k, v in baw.items()), idx))

    if not iv_baws:
        return ivs

    # Sort descending by lane count so highest-fidelity iv wins ties.
    iv_baws.sort(key=lambda t: t[0], reverse=True)

    # Merge into one canonical baw — later (lower-priority) ivs only
    # contribute labels not already present.
    merged_baw: dict = {}
    for _, baw_copy, _ in iv_baws:
        for k, v in baw_copy.items():
            if k not in merged_baw:
                merged_baw[k] = v

    # Identify which original iv to write results back to (highest lane count).
    _, _, best_idx = iv_baws[0]
    best_iv = ivs[best_idx]
    qs = best_iv["quantitative_specs"]

    baw, row_feasible, infeasible_reason = _normalize_baw(merged_baw, lane_config)

    qs["before_after_widths"] = baw
    qs["row_feasible"] = row_feasible
    qs.pop("infeasible_reason", None)

    alts = qs.get("design_alternatives")
    if isinstance(alts, list) and alts:
        normalized_alts = []
        for alt in alts:
            if not isinstance(alt, dict):
                continue
            alt_baw = alt.get("before_after_widths")
            if isinstance(alt_baw, dict):
                alt_baw, alt_feasible, alt_reason = _normalize_baw(dict(
                    (k, dict(v) if isinstance(v, dict) else v) for k, v in alt_baw.items()
                ), lane_config)
                alt["before_after_widths"] = alt_baw
                alt["row_feasible"] = alt_feasible
                alt.pop("infeasible_reason", None)
            normalized_alts.append(alt)
        qs["design_alternatives"] = normalized_alts

    return ivs