import os
import re
from typing import List, Dict, Any, Optional

from .state import (
    PipelineState,
    get_confirmed_vision,
    get_confirmed_cross_section,
    get_confirmed_osm_data,
)
from .persona_validation import _validate_persona_evals
from dual_agents.gemini_loop import run_gemini_design_alternatives_loop
from dual_osm import get_state_dot
from dual_directionality import resolve_oneway
from dual_core import full_crag_retrieve
from dual_persona_eval import run_parallel_persona_evaluation


_IMPERATIVE_VERBS = re.compile(
    r"^(implement|install|ensure|add|remove|reduce|create|consider|use|"
    r"apply|place|provide|upgrade|resurface|widen|narrow)\b",
    re.I,
)


_FRAGMENT_STARTERS = re.compile(
    r"^(however|but|although|though|yet|nevertheless|moreover|furthermore|"
    r"additionally|also|and|or|so|because|since|which|that|this|these|those|"
    r"with|without|despite|in addition|as a result)[,\s]",
    re.I,
)

_FRAGMENT_FALLBACK = "Not assessed."


def _clean_fragment(text: str) -> str:
    """Return _FRAGMENT_FALLBACK if `text` is a grammatically broken fragment.

    Detects two failure modes:
    1. Starts with a conjunctive/adversative word that implies a missing
       antecedent ("However, the safety benefits..." with no prior sentence).
    2. Very short text (< 15 words) that contains no subject-like pronoun or
       noun phrase — usually a dangling clause or bare imperative stripped of
       its subject by upstream LLM output.
    """
    text = (text or "").strip()
    if not text:
        return _FRAGMENT_FALLBACK
    if _FRAGMENT_STARTERS.match(text):
        return _FRAGMENT_FALLBACK
    # Short text with no plausible subject: heuristic — no pronoun or
    # capitalized noun in the first 8 tokens.
    words = text.split()
    if len(words) < 15:
        first_chunk = words[:8]
        has_subject = any(
            w.lower() in ("i", "we", "my", "the", "this", "it", "they", "there",
                          "pedestrians", "cyclists", "drivers", "users", "children",
                          "residents", "commuters")
            or (w[0].isupper() and w.lower() not in ("however", "but", "although"))
            for w in first_chunk
        )
        if not has_subject:
            return _FRAGMENT_FALLBACK
    return text


def _first_person_wrap(frame: str, edit_text: str) -> str:
    edit_text = _clean_fragment((edit_text or "").strip())
    if edit_text == _FRAGMENT_FALLBACK:
        return _FRAGMENT_FALLBACK
    if edit_text.lower().startswith("i "):
        return edit_text
    if _IMPERATIVE_VERBS.match(edit_text):
        body = edit_text[0].lower() + edit_text[1:]
        return f"{frame} the street needs work to {body}"
    return f"{frame} {edit_text[0].lower()}{edit_text[1:]}"

def _extract_alt_cross_section(alt: dict) -> list:
    """Build a top-level cross_section from intervention schemas if absent."""
    existing = [
        el for el in (alt.get("cross_section") or [])
        if isinstance(el, dict) and el.get("label")
    ]
    if existing:
        return existing

    out = []
    seen = set()

    def _add(label, width_ft=0.0):
        label = str(label or "").strip()
        if not label:
            return
        key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if key in seen:
            return
        seen.add(key)
        out.append({"label": label, "width_ft": round(float(width_ft or 0.0), 1)})

    for iv in alt.get("interventions") or []:
        if not isinstance(iv, dict):
            continue
        for el in (iv.get("before_after_widths") or iv.get("cross_section") or []):
            if not isinstance(el, dict):
                continue
            raw = el.get("proposed_m") or el.get("width_m") or el.get("width_ft")
            try:
                width = float(str(raw).replace("(est.)", "").strip())
            except (TypeError, ValueError):
                width = 0.0
            if el.get("width_ft") is not None:
                _add(el.get("label"), width)
            else:
                _add(el.get("label"), width * 3.28084)

        baw = (iv.get("quantitative_specs") or {}).get("before_after_widths")
        if isinstance(baw, dict):
            for label, widths in baw.items():
                if not isinstance(widths, dict):
                    continue
                raw = widths.get("proposed_m") or widths.get("existing_m")
                try:
                    width_m = float(str(raw).replace("(est.)", "").strip())
                except (TypeError, ValueError):
                    continue
                if width_m > 0:
                    _add(label, width_m * 3.28084)

    return out


def _repair_alternative_geometry(alternatives: list, confirmed_row_ft: float | None) -> None:
    """Ensure every alternative has a non-empty cross_section list with
    width_ft populated (filling from width_m where needed). No ROW rescaling."""
    for alt in alternatives or []:
        xs = _extract_alt_cross_section(alt)
        if not xs:
            continue
        alt["cross_section"] = xs
        for el in xs:
            if not el.get("width_ft") and el.get("width_m"):
                el["width_ft"] = round(float(el["width_m"]) * 3.28084, 1)


def _alt_intervention_text(alternative: dict) -> str:
    ivs = alternative.get("interventions") or []
    return " ".join(
        f"{iv.get('title','')} {iv.get('description','')}".lower()
        for iv in ivs
    )


def _item_addressed(item_text: str, alt_text: str) -> bool:
    words = [w for w in re.findall(r"[a-z]{4,}", (item_text or "").lower())]
    if not words:
        return False
    hits = sum(1 for w in words if w in alt_text)
    return hits >= max(2, len(words) // 3)


# Per-persona keywords that identify the cross-section element most relevant
# to that persona's domain. Used to extract a concrete geometry note so
# proposed_* reactions reference actual dimensions rather than generic templates.
_PERSONA_GEO_KEYWORDS: dict = {
    "Cyclist":                          ("bike", "cycle", "cycl"),
    "Pedestrian":                       ("sidewalk", "pedestrian", "footway", "path"),
    "Older_Adult_Person_with_Disability": ("sidewalk", "path", "accessible", "ramp"),
    "Child_Pedestrian":                 ("sidewalk", "crossing", "path"),
    "Freight_Driver":                   ("travel", "lane", "loading", "parking"),
    "Driver":                           ("travel", "lane", "turn"),
}


def _persona_geometry_note(persona_name: str, cross_section: list) -> str:
    """Return a short geometry string (e.g. 'a 6 ft protected bike lane') for the
    cross-section element most relevant to this persona, or '' if none found.
    Used to ground proposed_* template strings in actual alternative dimensions."""
    if not cross_section:
        return ""
    keywords = _PERSONA_GEO_KEYWORDS.get(persona_name, ())
    if not keywords:
        return ""

    def _w_ft(el: dict) -> str:
        if el.get("width_ft"):
            try:
                return f"{float(el['width_ft']):.0f} ft"
            except (TypeError, ValueError):
                pass
        if el.get("width_m"):
            try:
                return f"{float(el['width_m']) * 3.28084:.0f} ft"
            except (TypeError, ValueError):
                pass
        return ""

    for el in cross_section:
        if not isinstance(el, dict):
            continue
        label = (el.get("label") or "").lower()
        if any(kw in label for kw in keywords):
            w = _w_ft(el)
            return f"a {w} {el['label']}".strip() if w else el.get("label", "")
    return ""


def node_design_alternatives(state: PipelineState) -> PipelineState:
    print("\n[NODE] design_alternatives")
    clar_answers = {}
    _CLAR_TAG = "[CLARIFICATION_ANSWER] "
    for entry in state.get("clarification_log") or []:
        if not entry.startswith(_CLAR_TAG):
            # Untagged entries are narrative log lines (e.g. from the design
            # alternatives loop), not genuine clarification Q&A -- parsing them
            # by colon-split produces garbage keys/values. Skip.
            continue
        _body = entry[len(_CLAR_TAG):]
        if ":" in _body:
            k, v = _body.split(":", 1)
            clar_answers[k.strip()] = v.strip()

    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_cross_section = get_confirmed_cross_section(state)
    confirmed_osm_data = get_confirmed_osm_data(state)
    
    cross_section = confirmed_cross_section or {}
    osm_data      = confirmed_osm_data or {}
    state_dot     = state.get("state_dot") or get_state_dot(osm_data)

    _hitl_elems = cross_section.get("elements") or []
    if _hitl_elems:
        print(
            f"  [CrossSectionAssert] Authoritative source: state.cross_section "
            f"({len(_hitl_elems)} elements, ROW={cross_section.get('confirmed_row_ft', '?')} ft)"
        )
        from dual_osm import parse_cross_section_from_vision
        # Use confirmed_state snapshot (concerns.md fix)
        confirmed_vision = get_confirmed_vision(state)
        _vp = parse_cross_section_from_vision(confirmed_vision)
        _auth_lanes = state.get("hitl_corrected_lane_count")
        _vision_lanes = _vp.get("lane_count")
        if _auth_lanes and _vision_lanes and int(_vision_lanes) != int(_auth_lanes):
            print(
                f"  [CrossSectionAssert] ⚠ Ignoring vision re-parse lane count "
                f"{_vision_lanes} — HITL authoritative: {_auth_lanes}"
            )
    else:
        print("  [CrossSectionAssert] ⚠ No HITL-confirmed cross_section.elements in state.")

    oneway = resolve_oneway(cross_section, osm_data)
    if oneway and osm_data.get("oneway") != "yes":
        osm_data = dict(osm_data)
        osm_data["oneway"] = "yes"
    elif not oneway and osm_data.get("oneway") not in ("yes", "no"):
        osm_data = dict(osm_data)
        osm_data["oneway"] = "no"
    if "oneway" not in cross_section:
        cross_section = dict(cross_section)
        cross_section["oneway"] = oneway
    if oneway:
        clar_answers["corridor_directionality"] = (
            "ONE-WAY road confirmed (OSM authoritative). "
            "Do NOT propose: opposing traffic lanes, centre medians separating "
            "opposing flows, refuge islands for two-way crossings, or any element "
            "that assumes bidirectional vehicle movement. "
            "Cross-section arrows must all point in the same direction."
        )
        print("  [Alternatives] One-way constraint injected into clarification context.")

    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    
    _all_chunks  = state.get("all_chunks") or []
    _query       = state.get("query", "")
    _vision_desc = confirmed_vision

    # Always call the real LLM-backed persona evaluation (specialist imitation
    # path deleted per fix.md).
    state["persona_eval_source"] = "loop_holistic_thoughts"
    def persona_eval_fn(alternative: dict) -> dict:
        # emit_persona_thoughts=True: the same LLM call that produces the
        # narrative text now also returns a max-5-sentence "persona_thoughts"
        # synthesis, rather than the old per-metric H/M/L labels (removed —
        # track scoring never consumed them). See evaluator.py's
        # evaluate_persona_holistic for the prompt-level change.
        alt_ivs = alternative.get("interventions") or []
        return run_parallel_persona_evaluation(
            alt_ivs, _all_chunks,
            query=_query,
            vision_desc=_vision_desc,
            emit_persona_thoughts=True,
            cross_section=alternative.get("cross_section"),
        )

    _max_options = int(os.environ.get("MAX_ALTERNATIVES", "5"))
    # state.py confirmed: no `confirmed_cross_section_image` field exists (the
    # master-doc name was aspirational). The only image fields are
    # `image_path` and `image_inputs` — the original uploaded street photo(s).
    # gemini_loop.py's `_resolve_cross_section_image_b64` reads from these
    # directly now, so pass them through instead of the old guessed key
    # (which was always None — see prior session's flagged issue).
    try:
        alternatives, rec_idx, alt_log, design_space = run_gemini_design_alternatives_loop(
            state.get("interventions") or [],
            vision_desc=_vision_desc,
            typology=state.get("typology", ""),
            query=_query,
            clarification_answers=clar_answers,
            cross_section=cross_section,
            osm_data=osm_data,
            state_dot=state_dot,
            persona_eval_fn=persona_eval_fn,
            max_options=_max_options,
            osm_context=state.get("osm_context", ""),
            design_space=state.get("design_space"),
            correction_memory=state.get("hitl_correction_memory") or [],
            hitl_lane_count=state.get("hitl_corrected_lane_count"),
            identified_issues=state.get("architect_obs") or [],
            image_path=state.get("image_path"),
            image_inputs=state.get("image_inputs") or [],
            personas=state.get("active_personas"),
            persona_evaluations_current=state.get("persona_evaluations_current") or {},
            community_context=state.get("community_context") or {},
        )
    except Exception as _ge:
        # Gemini's internal per-round retry-once already handles individual
        # round failures without stopping the loop (see gemini_loop.py) —
        # this outer except only fires on total failure: all 5 rounds
        # failed, or a hard exception outside the round loop entirely.
        # Legacy Qwen fallback removed (deliberate decision — silently
        # swapping generation backends produces alternatives from a
        # different, unaudited code path). Retry the whole loop once; if
        # that also fails, raise — do not continue with no real
        # alternatives.
        print(f"  [Alternatives] ⚠ Gemini design-alternatives loop failed entirely "
              f"({_ge}) — retrying once.")
        try:
            alternatives, rec_idx, alt_log, design_space = run_gemini_design_alternatives_loop(
                state.get("interventions") or [],
                vision_desc=_vision_desc,
                typology=state.get("typology", ""),
                query=_query,
                clarification_answers=clar_answers,
                cross_section=cross_section,
                osm_data=osm_data,
                state_dot=state_dot,
                persona_eval_fn=persona_eval_fn,
                max_options=_max_options,
                osm_context=state.get("osm_context", ""),
                design_space=state.get("design_space"),
                correction_memory=state.get("hitl_correction_memory") or [],
                hitl_lane_count=state.get("hitl_corrected_lane_count"),
                identified_issues=state.get("architect_obs") or [],
                image_path=state.get("image_path"),
                image_inputs=state.get("image_inputs") or [],
                persona_evaluations_current=state.get("persona_evaluations_current") or {},
                community_context=state.get("community_context") or {},
            )
        except Exception as _ge2:
            raise RuntimeError(
                f"Gemini design-alternatives loop failed twice in a row "
                f"(first: {_ge}; retry: {_ge2}). Halting — no legacy "
                f"Qwen fallback."
            ) from _ge2
    _repair_alternative_geometry(alternatives, cross_section.get("confirmed_row_ft"))

    if oneway:
        _CENTER_ONEWAY_RE = re.compile(r"center.*(turn|transit)", re.I)
        for alt in alternatives:
            orig_cs = alt.get("cross_section") or []
            filtered_cs = [el for el in orig_cs if not _CENTER_ONEWAY_RE.search(el.get("label", ""))]
            if len(filtered_cs) < len(orig_cs):
                removed = [el["label"] for el in orig_cs if _CENTER_ONEWAY_RE.search(el.get("label", ""))]
                print(f"  [Oneway] ⚠ Removed {len(removed)} incompatible element(s) from "
                      f"'{alt.get('name', alt.get('title','?'))}': {removed}")
                alt["cross_section"] = filtered_cs

    # ── Collect 3-tier indices from loop output ────────────────────────────
    # loop.py stamps each alternative with recommendation_tier; extract here.
    _conv_idx  = next((i for i, a in enumerate(alternatives) if a.get("recommendation_tier") == "conventional"),  rec_idx)
    _trans_idx = next((i for i, a in enumerate(alternatives) if a.get("recommendation_tier") == "transitional"), rec_idx)
    _innov_idx = next((i for i, a in enumerate(alternatives) if a.get("recommendation_tier") == "innovative"),    rec_idx)
    _tier_indices = {"conventional": _conv_idx, "transitional": _trans_idx, "innovative": _innov_idx}

    verified_chunks = state.get("all_chunks") or []
    clar_log_rerank_note = None
    if not verified_chunks:
        print("  [RAGEvidence] WARNING: all_chunks is empty — rag_sources will not be overwritten. "
              "Check that node_crag_retrieval ran and returned chunks before node_design_alternatives.")
    if verified_chunks:
        from dual_retrieval import (attach_rag_evidence_to_alternatives,
                                    select_best_grounded_alternative)
        _all_interventions = [
            iv for alt in alternatives
            for iv in (alt.get("interventions") or [])
            if isinstance(iv, dict)
        ]
        _seen_pq: set = set()
        _existing_keys: set = {
            (c.page_content if hasattr(c, "page_content") else c[0].page_content)[:100]
            for c in verified_chunks
        }
        for _iv in _all_interventions:
            _std   = (_iv.get("standard_cited") or "").strip()
            _title = (_iv.get("title") or "").strip()
            _rag_d = (_iv.get("rag_sourced_detail") or "").strip()
            _parts = []
            if _std and _std.lower() not in ("n/a", "none", ""):
                _parts.append(_std)
            if _title:
                _parts.append(_title)
            if _rag_d and _rag_d.lower() not in ("n/a", "none", "") and len(_rag_d) < 120:
                _parts.append(_rag_d)
            if not _parts:
                continue
            _pq = " ".join(_parts)
            _pqk = _pq[:60].lower()
            if _pqk in _seen_pq:
                continue
            _seen_pq.add(_pqk)
            try:
                _pv, _pc, _ = full_crag_retrieve(_pq, k=3, vision_desc="",
                                                  allow_web_fallback=False)
                print(f"  [Retrieval:PostIdeation:{_pq[:40]}] {len(_pc)} chunks")
                for _item in _pc:
                    _doc = _item[0] if isinstance(_item, (list, tuple)) else _item
                    _score = _item[1] if isinstance(_item, (list, tuple)) else None
                    _src = (_doc.metadata or {}).get("source", "?")
                    _page = (_doc.metadata or {}).get("page", "?")
                    _snip = (_doc.page_content or "").replace("\n", " ")[:120]
                    _score_str = f"{_score:.3f}" if isinstance(_score, (int, float)) else "?"
                    print(f"    [{_score_str}] {_src} p.{_page}: {_snip}...")
                    _key = (_doc.page_content or "")[:100]
                    if _key not in _existing_keys:
                        _existing_keys.add(_key)
                        verified_chunks.append(_item)
            except Exception as _pe:
                print(f"  [PostIdeationRetrieval] skipped ({_pe}): {_pq[:60]}")
        print(f"  [PostIdeationRetrieval] pool size after evidence retrieval: "
              f"{len(verified_chunks)} chunks ({len(_seen_pq)} intervention queries).")
        alternatives = attach_rag_evidence_to_alternatives(alternatives, verified_chunks)
        # NOTE: row_self_check_alternatives (formatter.py) was removed per the
        # cross-section-rendering change plan §3 — it flagged rationales with
        # no RAG grounding by appending a bracketed caveat. That's a rationale-
        # quality check, not a rendering call, so if you want that caveat back
        # it should be reimplemented rather than restored verbatim (it's gone
        # from formatter.py, not just unwired here).
        confirmed_cross_section = get_confirmed_cross_section(state)
        _row_ft = (confirmed_cross_section or {}).get("confirmed_row_ft")
        import os as _os
        for _alt in alternatives:
            _alt["rag_sources"] = [
                _os.path.basename(s) for s in (_alt.get("rag_sources") or [])
                if s != "__RAG_FAILED__"
            ]
        print(f"  [RAGEvidence] attached to {len(alternatives)} alternative(s).")

        # Rerank only affects the transitional slot — conventional and innovative
        # are distance-based and should not be overridden by RAG confidence.
        new_rec_idx, rerank_reason = select_best_grounded_alternative(alternatives, rec_idx)
        if rerank_reason:
            rec_idx = new_rec_idx
            _trans_idx = new_rec_idx
            _tier_indices["transitional"] = _trans_idx
            for i, alt in enumerate(alternatives):
                tier = alt.get("recommendation_tier")
                alt["recommended"] = tier is not None
            clar_log_rerank_note = rerank_reason
        else:
            clar_log_rerank_note = None

    _DEMAND_REQUIRED_PATTERNS = re.compile(
        r"\b(dedicated bus lane|bus rapid transit|BRT|robotaxi|autonomous vehicle lane|"
        r"AV lane|connected.?vehicle|transit.priority signal)\b",
        re.I,
    )
    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    _vision_desc_lower = confirmed_vision.lower()
    _osm_context_lower = state.get("osm_context", "").lower()
    _has_transit_evidence = any(
        kw in _vision_desc_lower or kw in _osm_context_lower
        for kw in ("bus", "transit", "stop", "route", "brt")
    )
    for alt in alternatives:
        for iv in (alt.get("interventions") or []):
            if _DEMAND_REQUIRED_PATTERNS.search(iv.get("title", "") + " " + iv.get("description", "")):
                if not _has_transit_evidence:
                    iv["confidence_override"] = "low_confidence"
                    iv["confidence_reason"] = (
                        "Transit/AV demand evidence not found in vision or OSM data. "
                        "Verify with ridership counts or service maps before designing."
                    )
                    print(f"  [EvidenceGuard] ⚠ '{iv.get('title','?')}' downgraded: no transit/AV evidence.")

    _BILATERAL_TYPES = ("sidewalk", "bike_lane", "parking")
    if not oneway:
        for alt in alternatives:
            qspecs = alt.get("quantitative_specs") or {}
            if not isinstance(qspecs, dict):
                continue
            qspecs_lower = {k.lower(): (k, v) for k, v in qspecs.items()}
            for _btype in _BILATERAL_TYPES:
                _has_left  = any(k.startswith(f"left_{_btype}") for k in qspecs_lower)
                _has_right = any(k.startswith(f"right_{_btype}") for k in qspecs_lower)
                if _has_left and not _has_right:
                    _src_key = next(k for k in qspecs_lower if k.startswith(f"left_{_btype}"))
                    _orig_key, _orig_val = qspecs_lower[_src_key]
                    _mirror_key = _orig_key.replace("left_", "right_", 1).replace("Left_", "Right_", 1)
                    qspecs[_mirror_key] = _orig_val
                    print(f"  [Symmetry] ⚠ '{alt.get('name','?')}': "
                          f"missing right_{_btype} — auto-mirrored from {_orig_key!r}.")
                elif _has_right and not _has_left:
                    _src_key = next(k for k in qspecs_lower if k.startswith(f"right_{_btype}"))
                    _orig_key, _orig_val = qspecs_lower[_src_key]
                    _mirror_key = _orig_key.replace("right_", "left_", 1).replace("Right_", "Left_", 1)
                    qspecs[_mirror_key] = _orig_val
                    print(f"  [Symmetry] ⚠ '{alt.get('name','?')}': "
                          f"missing left_{_btype} — auto-mirrored from {_orig_key!r}.")

    clar_log = list(state.get("clarification_log") or [])
    clar_log.extend(alt_log)
    if clar_log_rerank_note:
        clar_log.append(clar_log_rerank_note)
    # Surface any rounds that failed generation even after retry — extracted
    # from the tagged log lines gemini_loop.py writes on permanent failure.
    # Accumulates across multiple node_design_alternatives passes (retries/
    # redos) rather than overwriting, so a note from an earlier pass isn't
    # lost if a later pass succeeds on a different round.
    _missing_alts = list(state.get("missing_alternatives") or [])
    for _line in alt_log:
        if _line.startswith("MISSING_ALTERNATIVE:") and _line not in _missing_alts:
            _missing_alts.append(_line)

    # NOTE — ROW validate-and-flag + Stage-10 cross-section render used to run
    # here, against _tier_indices computed from loop.py's geometry-distance
    # heuristic. That heuristic is provisional: recommendation_tracks.py's
    # build_recommendation_tracks() (persona/skeptic/RAG-confidence scoring)
    # runs later in node_synthesize_report and independently re-picks which
    # alternative fills each tier — so rendering here could burn image-gen
    # calls on alternatives that don't end up as the final 3 tracks, and this
    # node can run multiple times per pipeline run (retrieval_redo/typology_redo/
    # alternatives_redo all call node_design_alternatives directly and loop
    # back to the supervisor, not through a single pass). Moved to
    # node_synthesize_report (persona_nodes.py), immediately after the real
    # build_recommendation_tracks() call, so rendering happens exactly once,
    # against the tiers that actually appear in the report. _tier_indices
    # below is now provisional-only — still used as a representative pick for
    # Pass A/holistic persona evaluation upstream, not for rendering.

    print(f"  Design alternatives: {len(alternatives)} (recommended index {rec_idx}, "
          f"provisional tiers: conventional={_tier_indices['conventional']} "
          f"transitional={_tier_indices['transitional']} "
          f"innovative={_tier_indices['innovative']} — superseded later by "
          f"build_recommendation_tracks)")
    return {
        **state,
        "design_alternatives": alternatives,
        "design_space": design_space,
        "recommended_alternative_index": rec_idx,
        "recommended_tier_indices": _tier_indices,
        "clarification_log": clar_log,
        "missing_alternatives": _missing_alts,
    }