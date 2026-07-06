"""Three-track final recommendation selection (Session C).

Selects INNOVATIVE / BALANCED / CONVENTIONAL tracks from existing design
alternatives using persona willingness, compliance/RAG evidence, and a mandatory
5-element differentiation check.  Does not invent new designs.
"""
from __future__ import annotations

import re
from typing import Any

from .formatter import _cross_section_for_alternative

TRACK_KEYS = ("innovative", "balanced", "conventional")
# NOTE (fixed): internally this module calls the middle tier "balanced"
# (matches the README's INNOVATIVE/BALANCED/CONVENTIONAL terminology, and is
# the term _score_balanced/TRACK_LABELS/TRACK_FRAMING use). But
# recommended_tier_indices is a state key ALSO written earlier, by
# alternatives_nodes.py's Jaccard-midpoint tier selection (doc Phase 7), which
# calls its middle pick "transitional" — and formatter.py / cross_section_
# render.py both index tier_indices by "transitional" for the middle tier.
# build_recommendation_tracks() runs later (in node_synthesize_report) and
# overwrites the same state key with its own independently-scored picks, so
# its output dict must speak "transitional" at that boundary even though the
# scoring/labels internally stay "balanced". That translation happens via
# tier_map at the return statement below — do not change TRACK_KEYS/
# TRACK_LABELS/_score_balanced to "transitional", that would break the
# README-documented display term for no benefit, since the two systems can
# still pick different alternative indices for "the middle tier" (that
# divergence is unchanged by this fix).
TRACK_LABELS = {
    "innovative": "INNOVATIVE",
    "balanced": "BALANCED",
    "conventional": "CONVENTIONAL",
}
TRACK_FRAMING = {
    "innovative": "Prioritizes the most vulnerable or underserved road users, even at significant cost elsewhere.",
    "balanced": "Best compromise across personas — no single persona should score low on willingness-to-use.",
    "conventional": "Closest to established standards/guidance with fewest deviations — favors implementability.",
}

_VULNERABLE_PERSONAS = (
    "child_pedestrian", "wheelchair_user", "elderly_pedestrian",
    "cyclist", "pedestrian", "child", "elderly",
)

_WILLINGNESS_LOW = re.compile(
    r"\b(not willing|unlikely|avoid|would not|won't|refuse|limited because|"
    r"still concerned|uncomfortable|unsafe|not safe|low willingness)\b",
    re.I,
)
_WILLINGNESS_HIGH = re.compile(
    r"\b(would use|comfortable|feel safe|willing|likely to use|improved|"
    r"much better|significantly better|welcome)\b",
    re.I,
)


def _willingness_tier(text: str) -> str:
    t = (text or "").strip()
    if not t or "not assessed" in t.lower():
        return "unknown"
    if _WILLINGNESS_LOW.search(t):
        return "low"
    if _WILLINGNESS_HIGH.search(t):
        return "high"
    return "medium"


def _width_ft(el: dict) -> float:
    if "width_ft" in el:
        try:
            return float(el["width_ft"])
        except (TypeError, ValueError):
            return 0.0
    if "width_m" in el:
        try:
            return float(el["width_m"]) * 3.28084
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def _extract_load_bearing_elements(alt: dict) -> dict[str, Any]:
    """Five comparable design elements for differentiation checks."""
    xs = _cross_section_for_alternative(alt) or []
    lane_widths: list[float] = []
    sidewalk_widths: list[float] = []
    bike_ft = 0.0
    has_bike = False
    parking_ft = 0.0
    loading_ft = 0.0

    for el in xs:
        label = (el.get("label") or "").lower()
        w = _width_ft(el)
        if "travel lane" in label or (label.endswith("lane") and "bike" not in label
                                      and "parking" not in label and "bus" not in label):
            lane_widths.append(round(w, 1))
        elif any(k in label for k in ("sidewalk", "pedestrian")):
            sidewalk_widths.append(round(w, 1))
        elif any(k in label for k in ("bike", "cycle", "bicycle")):
            has_bike = True
            bike_ft = max(bike_ft, w)
        elif "parking" in label:
            parking_ft += w
        elif any(k in label for k in ("loading", "curb", "access")):
            loading_ft += w

    lane_count = len(lane_widths) or int((alt.get("quantitative_specs") or {}).get("through_lanes") or 0)
    avg_lane = round(sum(lane_widths) / len(lane_widths), 1) if lane_widths else 0.0
    avg_sw = round(sum(sidewalk_widths) / len(sidewalk_widths), 1) if sidewalk_widths else 0.0

    if parking_ft > 0 and loading_ft > 0:
        curb = f"parking+loading ({parking_ft:.0f}+{loading_ft:.0f} ft)"
    elif parking_ft > 0:
        curb = f"parking ({parking_ft:.0f} ft)"
    elif loading_ft > 0:
        curb = f"loading ({loading_ft:.0f} ft)"
    else:
        curb = "no parking/loading"

    return {
        "lane_count": lane_count,
        "lane_width": avg_lane,
        "bike_facility": f"{bike_ft:.0f} ft" if has_bike else "none",
        "sidewalk_width": avg_sw,
        "curb_management": curb,
    }


def _element_diff_count(a: dict, b: dict) -> int:
    ea, eb = _extract_load_bearing_elements(a), _extract_load_bearing_elements(b)
    return sum(1 for k in ea if ea[k] != eb[k])


def _persona_evals_for(alt: dict, global_evals: dict) -> dict:
    pe = alt.get("persona_evaluations")
    if isinstance(pe, dict) and pe:
        return pe
    return global_evals or {}


def _score_innovative(alt: dict, global_evals: dict) -> float:
    evals = _persona_evals_for(alt, global_evals)
    score = 0.0
    for pname, ev in evals.items():
        if not isinstance(ev, dict):
            continue
        pn = pname.lower().replace(" ", "_")
        weight = 2.0 if any(v in pn for v in _VULNERABLE_PERSONAS) else 0.5
        wtext = " ".join(str(ev.get(k) or "") for k in (
            "proposed_willingness", "proposed_safety", "proposed_comfort", "key_concern",
        ))
        tier = _willingness_tier(wtext)
        score += weight * {"high": 3.0, "medium": 1.5, "low": 0.0, "unknown": 0.5}[tier]

    elems = _extract_load_bearing_elements(alt)
    if elems["bike_facility"] != "none":
        score += 2.0
    if elems["sidewalk_width"] >= 6.0:
        score += 1.5
    if "no parking" in elems["curb_management"]:
        score += 1.0

    trade = (alt.get("tradeoffs") or alt.get("accepted_tradeoffs") or "")
    if isinstance(trade, list):
        trade = "; ".join(trade)
    if re.search(r"parking|throughput|vehicle|delay|capacity", str(trade), re.I):
        score += 1.5

    if alt.get("skeptic_blocked"):
        score -= 5.0
    return score


def _score_balanced(alt: dict, global_evals: dict) -> float:
    evals = _persona_evals_for(alt, global_evals)
    if not evals:
        return 0.0
    tiers: list[str] = []
    for ev in evals.values():
        if not isinstance(ev, dict):
            continue
        wtext = " ".join(str(ev.get(k) or "") for k in (
            "proposed_willingness", "proposed_safety", "proposed_comfort",
        ))
        tiers.append(_willingness_tier(wtext))
    if not tiers:
        return 0.0
    low_count = sum(1 for t in tiers if t == "low")
    high_count = sum(1 for t in tiers if t == "high")
    # Penalise any low; reward breadth of medium/high.
    return high_count * 2.0 + (len(tiers) - low_count) * 1.0 - low_count * 5.0


def _score_conventional(alt: dict) -> float:
    score = float(alt.get("rag_confidence") or 0.0) * 5.0
    attacks = alt.get("skeptic_attacks_on_this") or []
    score -= len([a for a in attacks if a and str(a).strip()]) * 1.5
    sources = alt.get("rag_sources") or []
    score += min(len(sources), 3) * 0.75
    if alt.get("_is_diversity_fallback"):
        score -= 2.0
    for iv in (alt.get("interventions") or []):
        if (iv.get("track") or "").lower() == "compliance":
            score += 0.5
    return score


def _build_pseudo_initial_alt(
    architect_initial_recommendation: str,
    interventions: list,
    recommended_index: int,
    alternatives: list,
) -> dict | None:
    """Wrap the Section-4 initial recommendation as an eligible candidate.

    DEPRECATED PATH (flagged for review): per the architecture doc, §04 /
    roadway_engineer_initial_recommendation() is no longer called
    (node_architect stopped calling it — see persona_nodes.py). This function
    is now ALWAYS called with architect_initial_recommendation="" from its
    only call site (build_recommendation_tracks below). It will only return
    a non-None pseudo-candidate when `interventions` is non-empty (see the
    guard below) — at that point the candidate's "description" field is
    empty, which is different from its old behavior (a real architect
    write-up). This is intentional: removing the LLM call (per explicit
    decision) means there is no text to put there anymore. Tracks that used
    to have this as a scored fallback option now have one fewer candidate in
    edge cases where the alternatives loop produced weak candidates — that
    tradeoff was the explicit point of removing the call.
    """
    if not architect_initial_recommendation:
        # architect_initial_recommendation is always "" now (node_architect no
        # longer calls roadway_engineer_initial_recommendation). Injecting a
        # pseudo-candidate with an empty description corrupts track scoring by
        # adding a candidate whose only content is the recommended alternative's
        # cross-section copy. Return None unconditionally when the field is
        # empty — the caller (_build_recommendation_tracks) handles None safely.
        return None
    base = {}
    if alternatives and 0 <= recommended_index < len(alternatives):
        base = dict(alternatives[recommended_index])
    return {
        "_pseudo_initial": True,
        "name": "Initial Architect Recommendation",
        "description": architect_initial_recommendation,
        # Shallow-copy mutable fields pulled from `base` (this session's fix).
        # Previously these were handed through by reference: any future code
        # that mutates them on the pseudo dict (e.g. an in-place normalization
        # pass) would silently corrupt the REAL alternatives[recommended_index]
        # entry too, since both would point at the same list/dict objects.
        # Currently unreachable in practice (this function always returns None
        # above while architect_initial_recommendation stays "") but fixing at
        # the source rather than leaving a live landmine for when that changes.
        "interventions": list(interventions) if interventions else list(base.get("interventions") or []),
        "cross_section": list(base.get("cross_section") or []),
        "persona_evaluations": dict(base.get("persona_evaluations") or {}),
        "tradeoffs": base.get("tradeoffs") or "",
        "rag_confidence": base.get("rag_confidence"),
        "rag_sources": list(base.get("rag_sources") or []),
        "skeptic_attacks_on_this": list(base.get("skeptic_attacks_on_this") or []),
    }


def _collect_evidence(alt: dict, track_key: str, global_evals: dict) -> list[str]:
    lines: list[str] = []
    evals = _persona_evals_for(alt, global_evals)
    for pname, ev in sorted(evals.items()):
        if not isinstance(ev, dict):
            continue
        concern = (ev.get("key_concern") or "").strip()
        if concern and concern.lower() not in ("not assessed.", "not assessed"):
            lines.append(f"Persona {pname.replace('_', ' ')}: {concern}")
    for atk in (alt.get("skeptic_attacks_on_this") or [])[:2]:
        if atk and str(atk).strip():
            lines.append(f"Skeptic objection: {str(atk).strip()}")
    if alt.get("rag_sources"):
        lines.append(f"Corpus sources: {', '.join(alt['rag_sources'][:3])}")
    trade = alt.get("tradeoffs") or ""
    if trade:
        lines.append(f"Trade-off: {str(trade)}")
    return lines[:5]


def _persona_best_worst(alt: dict, global_evals: dict) -> tuple[list[dict], list[dict]]:
    evals = _persona_evals_for(alt, global_evals)
    ranked: list[tuple[str, str, str]] = []
    for pname, ev in evals.items():
        if not isinstance(ev, dict):
            continue
        # proposed_*_hml fields no longer exist (removed — track scoring never
        # read them, and the user asked for the whole H/M/L layer to go away
        # in favor of persona_thoughts, a max-5-sentence synthesis). This was
        # previously the "preferred" branch reading proposed_willingness_hml;
        # now the text-based tier inference is the only path, widened to also
        # check persona_thoughts (the field that replaced HML) alongside the
        # existing proposed_willingness/proposed_safety fallback.
        wtext = (
            ev.get("proposed_willingness") or ev.get("persona_thoughts")
            or ev.get("proposed_safety") or ""
        )
        tier = _willingness_tier(wtext)
        note = ev.get("proposed_willingness") or ev.get("proposed_safety") or ""
        ranked.append((pname, tier, str(note)))
    ranked.sort(key=lambda x: {"high": 0, "medium": 1, "unknown": 2, "low": 3}.get(x[1], 2))
    best = [{"persona": p.replace("_", " "), "tier": t, "note": n} for p, t, n in ranked[:2]]
    worst = [{"persona": p.replace("_", " "), "tier": t, "note": n} for p, t, n in ranked[-2:]]
    return best, worst


def _pick_top(scores: dict[int, float], exclude: set[int]) -> int | None:
    candidates = [(s, i) for i, s in scores.items() if i not in exclude]
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]


def _eligible_for_recommendation(alt: dict) -> bool:
    if not isinstance(alt, dict):
        return False
    if alt.get("skeptic_blocked"):
        return False
    return True


def _warn_zero_persona_variance(
    alternatives: list,
    global_evals: dict,
    persona_evaluations_by_tier: dict | None = None,
) -> None:
    """Log when persona willingness tiers are identical across all alternatives."""
    _TIER_MAP = {"conventional": "conventional", "balanced": "transitional", "innovative": "innovative"}
    per_persona: dict[str, list[str]] = {}
    for alt in alternatives or []:
        # Resolve the best available evals for this alt, same priority order as
        # the tracks loop, so diagnostic output reflects actual per-tier data.
        _evals: dict = {}
        if isinstance(alt.get("persona_evaluations"), dict) and alt["persona_evaluations"]:
            _evals = alt["persona_evaluations"]
        elif persona_evaluations_by_tier:
            _tier = (alt.get("recommendation_tier") or "").lower().strip()
            _evals = (
                persona_evaluations_by_tier.get(_tier)
                or persona_evaluations_by_tier.get(_TIER_MAP.get(_tier, _tier))
                or {}
            )
        if not _evals:
            _evals = global_evals
        for pname, ev in _evals.items():
            if not isinstance(ev, dict):
                continue
            wtext = (ev.get("proposed_willingness") or ev.get("proposed_safety") or "")
            per_persona.setdefault(pname, []).append(_willingness_tier(wtext))
    for pname, tiers in per_persona.items():
        if len(tiers) > 1 and len(set(tiers)) == 1:
            print(
                f"[PersonaScoring] WARN: zero variance across alternatives for persona "
                f"{pname} (all tiers={tiers[0]!r})."
            )


def build_recommendation_tracks(
    alternatives: list,
    persona_evaluations: dict | None = None,
    architect_initial_recommendation: str = "",
    interventions: list | None = None,
    recommended_alternative_index: int = 0,
    architect_obs: list | None = None,
    persona_evaluations_by_tier: dict | None = None,
) -> dict:
    """Score, differentiate, and package three recommendation tracks."""
    global_evals = persona_evaluations or {}
    _warn_zero_persona_variance(alternatives, global_evals, persona_evaluations_by_tier)
    candidates: list[tuple[int, dict]] = [
        (i, alt) for i, alt in enumerate(alternatives or [])
        if _eligible_for_recommendation(alt)
    ]

    pseudo = _build_pseudo_initial_alt(
        architect_initial_recommendation,
        interventions or [],
        recommended_alternative_index,
        alternatives or [],
    )
    if pseudo and _eligible_for_recommendation(pseudo):
        candidates.append((-1, pseudo))

    if not candidates:
        return {"tracks": [], "architect_lean": {}, "differentiation_fallback": True,
                "alternatives": alternatives or []}

    innov_scores = {i: _score_innovative(a, global_evals) for i, a in candidates}
    bal_scores = {i: _score_balanced(a, global_evals) for i, a in candidates}
    conv_scores = {i: _score_conventional(a) for i, a in candidates}

    selected: dict[str, int] = {}
    used: set[int] = set()
    for key, scores in (
        ("innovative", innov_scores),
        ("balanced", bal_scores),
        ("conventional", conv_scores),
    ):
        pick = _pick_top(scores, used)
        if pick is not None:
            selected[key] = pick
            used.add(pick)

    # If fewer than 3 distinct eligible alts exist, allow reuse so every track
    # is populated.  A track with a reused alt still renders with its own
    # framing/label/persona-tier lens — the reader sees three distinct
    # perspectives on the same design rather than a missing section.
    if len(selected) < len(TRACK_KEYS):
        _all_idxs = [i for i, _ in candidates]
        for key, scores in (
            ("innovative", innov_scores),
            ("balanced", bal_scores),
            ("conventional", conv_scores),
        ):
            if key in selected:
                continue
            # Pick best scorer ignoring the used-set constraint.
            pick = _pick_top(scores, set())
            if pick is None and _all_idxs:
                pick = _all_idxs[0]
            if pick is not None:
                selected[key] = pick
                # Do NOT add to used — multiple tracks may share this index.

    # Differentiation check — re-select if any pair shares <2 differing elements.
    def _alt_for(idx: int) -> dict:
        return next(a for i, a in candidates if i == idx)

    diff_fallback = False
    collapsed: list[str] = []
    for attempt in range(3):
        ok = True
        keys = [k for k in TRACK_KEYS if k in selected]
        undiff_pair: tuple[str, str] | None = None
        for i, ka in enumerate(keys):
            for kb in keys[i + 1:]:
                if _element_diff_count(_alt_for(selected[ka]), _alt_for(selected[kb])) < 2:
                    ok = False
                    undiff_pair = (ka, kb)
                    break
            if not ok:
                break
        if ok:
            break
        # Nudge only the lower-priority track of the first undifferentiated pair.
        # Rebuild `others` after each nudge so subsequent picks see the updated set.
        diff_fallback = True
        if undiff_pair:
            # Lower priority = later in TRACK_KEYS order (conventional > balanced > innovative)
            key = max(undiff_pair, key=lambda k: TRACK_KEYS.index(k))
            pool = {"innovative": innov_scores, "balanced": bal_scores,
                    "conventional": conv_scores}[key]
            others = {selected[k] for k in selected if k != key}
            nxt = _pick_top(pool, others)
            if nxt is not None and nxt != selected[key]:
                selected[key] = nxt
    else:
        collapsed = [k for k in TRACK_KEYS if k not in selected]

    tracks: list[dict] = []
    initial_alt = pseudo
    _TIER_MAP = {"conventional": "conventional", "balanced": "transitional", "innovative": "innovative"}
    for key in TRACK_KEYS:
        if key not in selected:
            continue
        idx = selected[key]
        alt = _alt_for(idx)

        # Resolve tier-specific persona evals: prefer alt's own, then per-tier dict, then global.
        _tier_evals: dict = {}
        if isinstance(alt.get("persona_evaluations"), dict) and alt["persona_evaluations"]:
            _tier_evals = alt["persona_evaluations"]
        elif persona_evaluations_by_tier:
            _tier_evals = (
                persona_evaluations_by_tier.get(key)
                or persona_evaluations_by_tier.get(_TIER_MAP.get(key, key))
                or {}
            )
        if not _tier_evals:
            _tier_evals = global_evals

        best, worst = _persona_best_worst(alt, _tier_evals)
        gives_up = alt.get("tradeoffs") or ""
        if isinstance(gives_up, list):
            gives_up = "; ".join(gives_up)
        if not gives_up:
            gives_up = (
                "Some parking, vehicle throughput, or mode-specific convenience "
                "may be sacrificed to achieve this track's priority."
            )

        initial_note = ""
        if initial_alt and idx != -1:
            if _element_diff_count(alt, initial_alt) < 1:
                initial_note = (
                    "No alternative clearly improves on the initial architect recommendation "
                    "for this criterion; selected the closest available option. "
                    f"Considered persona and skeptic inputs: "
                    f"{'; '.join(_collect_evidence(alt, key, _tier_evals)[:2]) or 'none captured'}."
                )
        elif idx == -1:
            initial_note = (
                "This track retains the initial architect recommendation because no scored "
                "alternative better satisfies this criterion."
            )

        tracks.append({
            "key": key,
            "name": TRACK_LABELS[key],
            "framing": TRACK_FRAMING[key],
            "gives_up": str(gives_up).strip(),
            "serves_best": best,
            "serves_worst": worst,
            "evidence": _collect_evidence(alt, key, _tier_evals),
            "alternative_index": idx,
            "alternative_name": alt.get("name") or TRACK_LABELS[key],
            "cross_section": _cross_section_for_alternative(alt),
            "cross_section_image_path": alt.get("cross_section_image_path") or alt.get("cross_section_image"),
            "cross_section_image_unavailable": bool(alt.get("cross_section_image_unavailable")),
            "differentiation_elements": _extract_load_bearing_elements(alt),
            "initial_rec_note": initial_note,
            "is_pseudo_initial": bool(alt.get("_pseudo_initial")),
        })

    # Architect's Lean — pick balanced if present, else highest avg persona tier.
    lean_key = "balanced" if "balanced" in selected else (
        max(selected, key=lambda k: bal_scores.get(selected[k], 0)) if selected else None
    )
    lean_just = ""
    if lean_key and lean_key in selected:
        la = _alt_for(selected[lean_key])
        lean_just = (
            f"If forced to choose one implementation path, I would lean toward the "
            f"{TRACK_LABELS[lean_key]} track ('{la.get('name', '')}') because it best "
            f"balances implementability with stakeholder acceptance. This is a judgment "
            f"call — not a fourth design superseding the other tracks."
        )

    # Stamp recommendation_tier on real alternatives for downstream renderers.
    updated_alts = [dict(a) for a in (alternatives or [])]
    tier_map = {"conventional": "conventional", "balanced": "transitional", "innovative": "innovative"}
    for alt in updated_alts:
        alt.pop("recommendation_tier", None)
        alt.pop("recommendation_tiers", None)
        alt["recommended"] = False
    for t in tracks:
        idx = t["alternative_index"]
        if idx >= 0 and idx < len(updated_alts):
            _tier = tier_map[t["key"]]
            # Fallback logic above explicitly allows multiple tracks to share
            # one alternative index when fewer than 3 distinct eligible alts
            # exist ("multiple tracks may share this index" — see selection
            # loop). Without this, whichever track happened to be stamped
            # last here silently overwrote the others' tier on this alt, so a
            # downstream renderer keying off recommendation_tier alone would
            # see only one of the (possibly 2-3) tracks this alt actually
            # serves. recommendation_tier keeps its exact prior behavior
            # (last-processed track wins) for backward compatibility with
            # existing single-value readers; recommendation_tiers (new,
            # additive) exposes the full set for anything that wants it.
            updated_alts[idx]["recommendation_tier"] = _tier
            _tiers_list = updated_alts[idx].get("recommendation_tiers") or []
            if _tier not in _tiers_list:
                _tiers_list.append(_tier)
            updated_alts[idx]["recommendation_tiers"] = _tiers_list
            updated_alts[idx]["recommended"] = True

    rec_idx = selected.get("balanced", selected.get("conventional",
                 next(iter(selected.values()), recommended_alternative_index)))
    if rec_idx < 0:
        rec_idx = recommended_alternative_index

    return {
        "tracks": tracks,
        "architect_lean": {"track": lean_key, "justification": lean_just},
        "differentiation_fallback": diff_fallback,
        "collapsed_tracks": collapsed,
        "recommended_alternative_index": rec_idx,
        "alternatives": updated_alts,
        # Translate internal "balanced" key to "transitional" at this boundary —
        # formatter.py and cross_section_render.py both index tier_indices by
        # "transitional" for the middle tier (they never look for "balanced"),
        # and alternatives_nodes.py's earlier writer of the same state key
        # (recommended_tier_indices) also uses "transitional". Internal scoring
        # (_score_balanced, TRACK_LABELS, TRACK_FRAMING) keeps "balanced" —
        # that's the doc-correct display term — only this output dict changes.
        "tier_indices": {tier_map.get(k, k): selected[k] for k in selected},
    }


def format_recommendation_tracks_markdown(result: dict) -> str:
    """Render Section 8 — three recommendation tracks + Architect's Lean."""
    tracks = result.get("tracks") or []
    if not tracks:
        return "_No recommendation tracks could be generated._\n"

    parts = ["## 8. Architect's Final Recommendation — Three Tracks\n"]
    if result.get("differentiation_fallback"):
        parts.append(
            "> ⚠ **Differentiation check:** at least one pair of tracks had fewer than "
            "two differing load-bearing elements; alternate candidates were attempted.\n"
        )
    if result.get("collapsed_tracks"):
        parts.append(
            f"> ⚠ **Collapsed tracks:** {', '.join(result['collapsed_tracks'])} — "
            "not enough genuinely distinct alternatives among current options.\n"
        )

    for t in tracks:
        _idx = t.get("alternative_index", 0)
        _concept = chr(ord("A") + _idx) if isinstance(_idx, int) and _idx >= 0 else "?"
        _tier = (t.get("name") or "").lower()
        parts.append(
            f"The *{_tier} option* corresponds to **Alternative {_idx + 1} "
            f"(Concept {_concept} · {t.get('alternative_name', '')})**.\n"
        )
        parts.append(f"### {t['name']}: {t['alternative_name']}\n")
        parts.append(f"**Priority:** {t['framing']}\n")
        parts.append(f"**What it gives up:** {t['gives_up']}\n")
        if t.get("serves_best"):
            best = "; ".join(
                f"{b['persona']} ({b['tier']} willingness)" for b in t["serves_best"]
            )
            parts.append(f"**Serves best:** {best}\n")
        if t.get("serves_worst"):
            worst = "; ".join(
                f"{w['persona']} ({w['tier']} willingness)" for w in t["serves_worst"]
            )
            parts.append(f"**Serves worst:** {worst}\n")
        if t.get("evidence"):
            parts.append("**Upstream evidence:**\n")
            for ev in t["evidence"]:
                parts.append(f"- {ev}\n")
        if t.get("initial_rec_note"):
            parts.append(f"**vs. initial recommendation:** {t['initial_rec_note']}\n")
        elems = t.get("differentiation_elements") or {}
        if elems:
            parts.append(
                "**Load-bearing elements:** "
                + ", ".join(f"{k}={v}" for k, v in elems.items())
                + "\n"
            )
        if t.get("cross_section_image_path"):
            parts.append("**Cross Section (AI-rendered):**\n")
            parts.append(f"![{t.get('alternative_name', '')} cross section]({t['cross_section_image_path']})\n")
        elif t.get("cross_section_image_unavailable"):
            parts.append(
                "_Cross-section image unavailable — see Load-bearing elements above "
                "for this track's geometry._\n"
            )
        parts.append("\n---\n")

    lean = result.get("architect_lean") or {}
    if lean.get("justification"):
        parts.append("### Architect's Lean\n")
        parts.append(lean["justification"] + "\n")

    return "\n".join(parts)