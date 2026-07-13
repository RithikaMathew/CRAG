import os
import re
from .state import (
    PipelineState,
    bump_state_revision,
    create_confirmed_state_snapshot,
    get_confirmed_vision,
    get_confirmed_cross_section,
    get_confirmed_osm_data,
    invalidate_cached_state_on_revision_change,
)
from dual_osm import (
    hitl_confirm_cross_section,
    parse_cross_section_from_vision,
    validate_element_units,
    apply_hitl_corrections,
    _parse_nl_corrections,
    parse_nl_cross_section_geometry,
)

_HITL_CORRECTION_RE = re.compile(
    r"\[HITL CORRECTION — AUTHORITATIVE\]\s*(.+?)(?:\n\n|$)", re.DOTALL
)


def _extract_unreconciled_correction(vision_desc: str, cross_section: dict):
    """Return (correction_text, corrections_dict) from vision_desc if it
    implies a geometry change (lane count, oneway, sidewalk, parking,
    median) AND hasn't already been reconciled into this cross_section.
    Returns None otherwise."""
    m = _HITL_CORRECTION_RE.search(vision_desc or "")
    if not m:
        return None
    correction_text = m.group(1).strip()
    if not correction_text:
        return None
    if cross_section.get("_reconciled_vision_correction") == correction_text:
        return None  # already reconciled — don't re-derive on every resume
    corrections = _parse_nl_corrections(correction_text)
    if not corrections:
        return None  # correction doesn't touch geometry-relevant fields
    return correction_text, corrections


def _propagate_structured_hitl_corrections(state: PipelineState, corrections: dict) -> dict:
    """Apply parsed HITL corrections to structured numeric state, not just prose."""
    if not corrections:
        return {}
    cross_section = dict(state.get("cross_section") or {})
    osm_data = dict(state.get("osm_data") or {})
    if cross_section.get("elements"):
        cross_section = apply_hitl_corrections(cross_section, osm_data, corrections)
    updates: dict = {"osm_data": osm_data, "cross_section": cross_section}
    if "lanes" in corrections:
        try:
            updates["hitl_corrected_lane_count"] = int(str(corrections["lanes"]).strip())
        except (TypeError, ValueError):
            pass
    if "oneway" in corrections:
        ow = str(corrections["oneway"]).strip().lower() in ("yes", "true", "1")
        cross_section["oneway"] = ow
        cross_section["oneway_source"] = "hitl_corrected"
        osm_data["oneway"] = "yes" if ow else "no"
        updates["osm_data"] = osm_data
        updates["cross_section"] = cross_section
    elements = cross_section.get("elements") or []
    if elements:
        total_ft = sum(float(e.get("width_ft") or 0) for e in elements)
        cross_section["confirmed_row_ft"] = total_ft
        updates["cross_section"] = cross_section
    return updates


def _filter_issues_against_confirmed_facts(
    issues: list, cross_section: dict | None, osm_data: dict | None,
) -> list:
    from dual_hitl_issues import filter_issues_against_confirmed_facts
    return filter_issues_against_confirmed_facts(issues, cross_section, osm_data)


def node_vision_hitl(state: PipelineState) -> PipelineState:
    print("\n[NODE] vision_hitl")
    auto_approve = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"

    vision_desc  = state.get("vision_desc", "") or ""
    vision_error = state.get("vision_error", "") or ""

    if not vision_desc.strip():
        print("  (no vision description to review — skipping)")
        return state

    print("\n" + "=" * 70)
    print("  VISION REVIEW — CONFIRM BEFORE PIPELINE CONTINUES")
    print("=" * 70)
    print(f"\n{vision_desc}\n")
    if vision_error:
        print(f"  [Vision flag: {vision_error}]")

    _osm_override_m = re.search(
        r"\[OSM AUTHORITATIVE OVERRIDE.*?\](.+?)\[END OSM OVERRIDE",
        vision_desc, re.DOTALL | re.IGNORECASE,
    )
    if _osm_override_m:
        _override_lines = [
            l.strip() for l in _osm_override_m.group(1).strip().splitlines()
            if l.strip().startswith("•")
        ]
        if _override_lines:
            print("\n  ⚠  OSM AUTHORITATIVE OVERRIDES — these values REPLACE vision inferences:")
            for _ol in _override_lines:
                print(f"     {_ol}")
            print("  (Anything in the vision text above that contradicts these is DISCARDED.)\n")

    print("=" * 70)

    if auto_approve:
        print("  HITL_AUTO_APPROVE=1 — vision accepted as-is.")
        return state

    print("\n  If this is CORRECT: press Enter to continue.")
    print("  To ADD a correction: type it and press Enter.")
    print("    e.g.  The road is one-way westbound, not two-way.")
    print("  To REPLACE entirely: type  REPLACE: <new description>  and press Enter.")
    print()

    try:
        from dual_hitl import _prompt_user_note
        user_input = _prompt_user_note("  Your input (or Enter to confirm): ").strip()
    except EOFError:
        user_input = ""

    if not user_input:
        print("  ✓ Vision confirmed.")
        # Create initial confirmed_state snapshot on first confirmation
        if not state.get("confirmed_state"):
            new_revision = bump_state_revision(state)
            confirmed_snapshot = create_confirmed_state_snapshot(
                vision_desc=vision_desc,
                cross_section=state.get("cross_section") or {},
                osm_data=state.get("osm_data") or {},
                revision=new_revision,
            )
            return {
                **state,
                "confirmed_state": confirmed_snapshot,
                "state_revision": new_revision,
            }
        return state

    if user_input.upper().startswith("REPLACE:"):
        new_desc = user_input[len("REPLACE:"):].strip()
        print(f"  ✓ Vision replaced ({len(new_desc)} chars).")
        # Bump revision and create new confirmed_state snapshot
        new_revision = bump_state_revision(state)
        confirmed_snapshot = create_confirmed_state_snapshot(
            vision_desc=new_desc,
            cross_section=state.get("cross_section") or {},
            osm_data=state.get("osm_data") or {},
            revision=new_revision,
        )
        return {
            **state,
            "vision_desc": new_desc,
            "confirmed_state": confirmed_snapshot,
            "state_revision": new_revision,
        }

    # Prepend correction as a prominent header so it falls within any
    # downstream line-range slice (e.g. vision_body_lines[5:26]) and is
    # never silently ignored.  Also append verbatim for full audit trail.
    corrected = (
        f"[HITL CORRECTION — AUTHORITATIVE] {user_input}\n\n"
        + vision_desc
        + f"\n\n[USER CORRECTION] {user_input}"
    )
    structured_updates = {}
    nl_geom = parse_nl_cross_section_geometry(user_input)
    if nl_geom and nl_geom.get("elements"):
        _lane_count = nl_geom.get("lane_count") or sum(
            1 for e in nl_geom.get("elements", [])
            if "travel lane" in e.get("label", "").lower()
        )
        structured_updates["cross_section"] = {
            **(state.get("cross_section") or {}),
            **nl_geom,
            "source": "vision_hitl_nl",
        }
        if _lane_count:
            structured_updates["hitl_corrected_lane_count"] = int(_lane_count)
    else:
        parsed = _parse_nl_corrections(user_input)
        if parsed:
            structured_updates = _propagate_structured_hitl_corrections(state, parsed)
    print(f"  ✓ Correction prepended (authoritative) and appended (audit trail).")
    if structured_updates:
        print("  ✓ Structured numeric state updated from HITL correction.")
    print("=" * 70 + "\n")
    memory = list(state.get("hitl_correction_memory") or [])
    memory.append(f"User confirmed during vision review: {user_input}")
    
    # Bump revision and create new confirmed_state snapshot on correction
    new_revision = bump_state_revision(state)
    updated_cross_section = structured_updates.get("cross_section", state.get("cross_section") or {})
    updated_osm_data = structured_updates.get("osm_data", state.get("osm_data") or {})
    confirmed_snapshot = create_confirmed_state_snapshot(
        vision_desc=corrected,
        cross_section=updated_cross_section,
        osm_data=updated_osm_data,
        revision=new_revision,
    )
    
    # Invalidate cached downstream data on HITL change (concerns.md fix)
    updated_state = {
        **state,
        "vision_desc": corrected,
        "hitl_correction_memory": memory,
        **structured_updates,
        "confirmed_state": confirmed_snapshot,
        "state_revision": new_revision,
    }
    updated_state = invalidate_cached_state_on_revision_change(updated_state)
    
    return updated_state


def node_cross_section_hitl(state: PipelineState) -> PipelineState:
    print("\n[NODE] cross_section_hitl")

    cross_section = state.get("cross_section") or {}
    osm_data      = state.get("osm_data") or {}
    auto_approve  = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"
    vision_desc   = state.get("vision_desc") or ""

    if cross_section.get("elements"):
        print(
            f"  [CrossSection] Using {len(cross_section['elements'])} element(s) "
            f"cached from vision (ROW ≈ {cross_section.get('confirmed_row_ft', '?')} ft)."
        )
        pending = _extract_unreconciled_correction(vision_desc, cross_section)
        if pending:
            correction_text, corrections = pending
            print(f"  [CrossSection] ⚠ Unreconciled HITL vision correction detected — "
                  f"re-deriving cross-section instead of using stale elements.")
            print(f"    Correction: {correction_text}")
            print(f"    Parsed as : " + ", ".join(f"{k}={v}" for k, v in corrections.items()))
            cross_section = apply_hitl_corrections(cross_section, osm_data, corrections)
            cross_section["_reconciled_vision_correction"] = correction_text
            cross_section["lane_count_source"] = cross_section.get("lane_count_source", "vision_hitl_reconciled")

    if not cross_section.get("elements"):
        vision_desc = state.get("vision_desc") or ""
        _fresh_correction_m = _HITL_CORRECTION_RE.search(vision_desc)
        vision_cs = parse_cross_section_from_vision(vision_desc)
        if vision_cs.get("elements"):
            cross_section = vision_cs
            if _fresh_correction_m:
                cross_section["_reconciled_vision_correction"] = _fresh_correction_m.group(1).strip()
            n_travel = sum(1 for e in vision_cs["elements"] if "Travel Lane" in e["label"])
            n_park   = sum(1 for e in vision_cs["elements"] if "Parking"     in e["label"])
            print(f"  [CrossSection] Parsed from vision_desc — "
                  f"{n_travel} travel lane(s), {n_park} parking lane(s).")

            _osm_lanes_raw = osm_data.get("lane_count")
            try:
                _osm_lanes = int(str(_osm_lanes_raw).strip()) if _osm_lanes_raw else None
            except (TypeError, ValueError):
                _osm_lanes = None

            if _osm_lanes is not None and _osm_lanes > 0 and _osm_lanes != n_travel:
                print(
                    f"  [CrossSection] ⚠ Lane-count note: vision parsed {n_travel} travel lane(s), "
                    f"OSM reports {_osm_lanes}. Showing vision geometry for HITL confirmation — "
                    f"correct at review if OSM is wrong."
                )
                cross_section["lane_count_source"] = "vision_pending_hitl"
        else:
            # No osm_default fallback: fabricating sidewalk/lane/parking widths
            # (previously hardcoded 11.0/8.0/10.5 ft here) when vision parsing
            # found zero elements is exactly the kind of padded/fake output this
            # pipeline must never produce. Fail loudly instead so the actual
            # problem (vision node did not run, Gemini call failed, or vision_desc
            # has no [CROSS-SECTION EXTRACTION] block) gets fixed rather than
            # silently masked with invented numbers.
            raise RuntimeError(
                "[CrossSection] Vision parsing found no cross-section elements in "
                "vision_desc. The OSM-default fabrication fallback has been "
                "intentionally removed -- this pipeline does not invent lane, "
                "sidewalk, or parking widths. Check whether the vision node "
                "actually ran (e.g. USE_SAMPLE_VISION canned output, a failed "
                "Gemini call, or a missing [CROSS-SECTION EXTRACTION] block in "
                "vision_desc), fix the upstream cause, and re-run vision."
            )

    unit_warnings = validate_element_units(cross_section.get("elements", []))
    if unit_warnings:
        print("  [CrossSection] ⚠ UNIT WARNINGS (likely metres stored as feet):")
        for w in unit_warnings:
            print(f"    • {w}")
        _METRES_THRESHOLD_FT = 30.0
        for e in cross_section.get("elements", []):
            raw = e.get("width_ft")
            if raw is None:
                continue  # unlabeled element (width_unlabeled=True) -- nothing to unit-correct yet
            if raw > _METRES_THRESHOLD_FT:
                e["width_ft"] = round(raw * 3.28084, 1)
                print(f"    → Auto-corrected '{e['label']}': {raw} m → {e['width_ft']} ft")
        remaining = validate_element_units(cross_section.get("elements", []))
        if remaining:
            print("  [CrossSection] ⚠ Some elements still look wrong after auto-correction — "
                  "manual HITL review recommended.")

    # ── Direction-conflict gate ───────────────────────────────────────────────
    # If vision_nodes injected a [DIRECTION CONFLICT] marker, the oneway flag
    # above was NOT set (the marker replaces the OSM override, not supplements
    # it). Surface it here as a blocking clarifying question so the human must
    # resolve it before the cross-section is committed.
    _DIR_CONFLICT_PAT = re.compile(
        r"\[DIRECTION CONFLICT\s*[—–-]\s*HITL REQUIRED\]", re.I
    )
    # Strips the full block (not just the opening marker) once the conflict is
    # resolved here, so it never rides into the immutable confirmed_state
    # snapshot. Per design: by the time specialist prompts are built, HITL
    # resolution is final — no unresolved-conflict language should reach them.
    _DIR_CONFLICT_BLOCK_PAT = re.compile(
        r"\n*\[DIRECTION CONFLICT\s*[—–-]\s*HITL REQUIRED\].*?\[END DIRECTION CONFLICT\]",
        re.DOTALL | re.I,
    )
    if _DIR_CONFLICT_PAT.search(vision_desc):
        _conflict_q = (
            "DIRECTION CONFLICT: OSM reports this road is one-way, but the "
            "vision description contains two-way road markings (e.g. a double "
            "yellow centerline or opposing-direction language). "
            "Please clarify: (a) Is this road one-way or two-way? "
            "(b) If one-way, is the double yellow a remnant marking from a "
            "prior two-way configuration? "
            "Until resolved, no direction-dependent constraints will be applied."
        )
        # Append to clarifying questions so node_identified_issues_hitl presents
        # it to the reviewer. Also store in correction_memory so all downstream
        # nodes know the flag is unresolved.
        existing_questions = list(state.get("identified_issues_clarifying_questions") or [])
        if _conflict_q not in existing_questions:
            existing_questions.insert(0, _conflict_q)   # surface first — highest priority
        memory = list(state.get("hitl_correction_memory") or [])
        _conflict_mem = "UNRESOLVED direction conflict: OSM oneway:yes vs. two-way vision markings. Await HITL clarification before locking direction."
        if _conflict_mem not in memory:
            memory.append(_conflict_mem)
        print(
            "  ⚠ [DirectionConflict] Conflict flag found in vision_desc — "
            "blocking clarifying question queued. Direction NOT locked."
        )
        # Clear any oneway that was naively set; it must not propagate until resolved.
        cross_section.pop("oneway", None)
        cross_section.pop("oneway_source", None)
        cross_section["direction_conflict_unresolved"] = True

        # HITL_AUTO_APPROVE must NOT be allowed to silently pass through a genuine
        # flagged direction conflict — previously it did exactly that, tagging
        # "|auto_approved" onto the source and moving on with the conflict still
        # unresolved. Force the interactive prompt unconditionally here, regardless
        # of auto-approve, until hitl_confirm_cross_section actually resolves it.
        if auto_approve:
            print(
                "  ⚠ [DirectionConflict] HITL_AUTO_APPROVE=1 is set, but a genuine "
                "direction conflict is unresolved — auto-approve cannot silently "
                "resolve this. Forcing an interactive prompt despite HITL_AUTO_APPROVE."
            )
        cross_section = hitl_confirm_cross_section(cross_section, osm_data)
        # FIX: hitl_confirm_cross_section resolves direction_conflict_unresolved
        # on cross_section when the user confirms a direction, but the separate
        # _conflict_mem entry added to `memory` above was never removed to match
        # — meaning downstream prompts (e.g. roadway_engineer_observe) kept
        # seeing "UNRESOLVED direction conflict... await HITL clarification"
        # alongside the user's own confirmed correction, even after resolution.
        if not cross_section.get("direction_conflict_unresolved") and cross_section.get("oneway") is not None:
            memory = [m for m in memory if not m.startswith("UNRESOLVED direction conflict")]

        elements = cross_section.get("elements", [])
        state_updates: dict = {
            "identified_issues_clarifying_questions": existing_questions,
            "hitl_correction_memory": memory,
        }
        if elements:
            total_ft = sum(e["width_ft"] for e in elements if e.get("width_ft") is not None)
            lane_count = sum(
                1 for e in elements
                if "travel lane" in e.get("label", "").lower()
            )
            print(f"  [CrossSection] Confirmed ROW total: {total_ft:.1f} ft  "
                  f"({len(elements)} elements)")
            cross_section["confirmed_row_ft"] = total_ft
            if lane_count:
                cross_section["lane_count"] = lane_count
                state_updates["hitl_corrected_lane_count"] = lane_count

        new_revision = bump_state_revision(state)
        updated_osm_data = state_updates.get("osm_data", state.get("osm_data") or {})
        _resolved_vision_desc = _DIR_CONFLICT_BLOCK_PAT.sub("", state.get("vision_desc", ""))
        confirmed_snapshot = create_confirmed_state_snapshot(
            vision_desc=_resolved_vision_desc,
            cross_section=cross_section,
            osm_data=updated_osm_data,
            revision=new_revision,
        )
        updated_state = {
            **state,
            "cross_section": cross_section,
            **state_updates,
            "confirmed_state": confirmed_snapshot,
            "state_revision": new_revision,
        }
        updated_state = invalidate_cached_state_on_revision_change(updated_state)
        return updated_state
    # ── End direction-conflict gate ───────────────────────────────────────────
    # No conflict marker found — safe to apply the OSM-authoritative oneway value.
    # Moved here (after the conflict check) so there is no transient window where
    # cross_section["oneway"] holds an OSM value that the conflict gate above would
    # otherwise have to retract mid-function — that transient window was the root
    # cause of the audited "oneway contradicts itself" symptom.
    osm_oneway = (osm_data.get("oneway") or "").strip().lower()
    if osm_oneway == "yes":
        cross_section["oneway"] = True
        cross_section["oneway_source"] = "osm_authoritative"
        print("  [CrossSection] ONE-WAY directionality SET from OSM data "
              "— bidirectional elements locked out. You will be asked to "
              "confirm or correct this in the review prompt below.")
    elif osm_oneway == "no":
        cross_section["oneway"] = False
        cross_section["oneway_source"] = "osm_authoritative"
        print("  [CrossSection] TWO-WAY directionality SET from OSM data "
              "— you will be asked to confirm or correct this in the "
              "review prompt below.")

    if auto_approve:
        print("  [CrossSection] HITL_AUTO_APPROVE=1 — skipping interactive confirmation.")
        cross_section["source"] = cross_section.get("source", "") + "|auto_approved"
    else:
        cross_section = hitl_confirm_cross_section(cross_section, osm_data)

    elements = cross_section.get("elements", [])
    state_updates = {}
    if elements:
        total_ft = sum(e["width_ft"] for e in elements if e.get("width_ft") is not None)
        lane_count = sum(
            1 for e in elements
            if "travel lane" in e.get("label", "").lower()
        )
        travel_total = sum(
            e["width_ft"] for e in elements
            if "travel lane" in e.get("label", "").lower() and e.get("width_ft") is not None
        )
        if travel_total == 0 and any("travel lane" in e.get("label", "").lower() for e in elements):
            print("  [CrossSection] ⚠ Travel lane widths sum to 0 — likely a calculation bug. "
                  "Cross-section totals cannot be trusted; HITL review required.")
            cross_section["row_integrity_warning"] = "travel_lanes_zero_width"
        print(f"  [CrossSection] Confirmed ROW total: {total_ft:.1f} ft  "
              f"({len(elements)} elements)")
        cross_section["confirmed_row_ft"] = total_ft
        if lane_count:
            cross_section["lane_count"] = lane_count
            state_updates["hitl_corrected_lane_count"] = lane_count
            if str(osm_data.get("lane_count") or "").strip() != str(lane_count):
                osm_data = dict(osm_data)
                osm_data["lane_count"] = str(lane_count)
                state_updates["osm_data"] = osm_data
            print(f"  [CrossSection] Authoritative lane count cached: {lane_count}.")

    if not cross_section.get("vision_estimated_existing_row_ft"):
        _vp = parse_cross_section_from_vision(vision_desc)
        _vp_elems = _vp.get("elements") or []
        if _vp_elems:
            _vest = sum(float(e.get("width_ft") or 0) for e in _vp_elems)
            if _vest > 0:
                cross_section["vision_estimated_existing_row_ft"] = round(_vest, 1)
                print(
                    f"  [CrossSection] Cached vision-estimated existing ROW sum: "
                    f"{_vest:.1f} ft (reused for all alternatives)."
                )

    # Bump revision and create new confirmed_state snapshot on cross-section HITL
    new_revision = bump_state_revision(state)
    updated_osm_data = state_updates.get("osm_data", state.get("osm_data") or {})
    confirmed_snapshot = create_confirmed_state_snapshot(
        vision_desc=state.get("vision_desc", ""),
        cross_section=cross_section,
        osm_data=updated_osm_data,
        revision=new_revision,
    )
    
    # Invalidate cached downstream data on HITL change (concerns.md fix)
    updated_state = {
        **state,
        "cross_section": cross_section,
        **state_updates,
        "confirmed_state": confirmed_snapshot,
        "state_revision": new_revision,
    }
    updated_state = invalidate_cached_state_on_revision_change(updated_state)
    
    return updated_state


def node_identified_issues(state: PipelineState) -> PipelineState:
    """Generate Road Architect identified-issues cards from confirmed vision + cross-section."""
    print("\n[NODE] identified_issues")
    from dual_persona_eval import roadway_engineer_observe

    if state.get("architect_obs") and state.get("identified_issues_approved"):
        print("  Using HITL-approved identified issues from state.")
        return state

    # Use confirmed_state snapshot instead of raw state fields (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    confirmed_cross_section = get_confirmed_cross_section(state)
    confirmed_osm_data = get_confirmed_osm_data(state)
    
    obs = roadway_engineer_observe(
        confirmed_vision,
        state.get("query", ""),
        cross_section=confirmed_cross_section,
        osm_context=state.get("osm_context", ""),
        correction_memory=state.get("hitl_correction_memory") or [],
        persona_evaluations_current=state.get("persona_evaluations_current") or {},
        typology=state.get("typology", ""),
        community_context=state.get("community_context") or {},
    )
    from dual_hitl_issues import postprocess_identified_issues
    confirmed, questions = postprocess_identified_issues(
        obs,
        vision_desc=confirmed_vision,
        cross_section=confirmed_cross_section,
        osm_data=confirmed_osm_data,
        correction_memory=state.get("hitl_correction_memory") or [],
        user_query=state.get("query", ""),
    )
    _priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    confirmed = sorted(confirmed, key=lambda it: _priority_rank.get(it.get("priority", "Medium"), 1))

    print(f"  Identified {len(confirmed)} issue(s) for human review.")
    if questions:
        print(f"  {len(questions)} clarifying question(s) will be asked before Section 3 HITL.")
    
    return {
        **state,
        "architect_obs": confirmed,
        "identified_issues_clarifying_questions": questions,   # renamed
        "identified_issues_approved": False,
    }


def node_identified_issues_hitl(state: PipelineState) -> PipelineState:
    """Human review of Section 3 (Identified Issues) before downstream nodes."""
    print("\n[NODE] identified_issues_hitl")

    if state.get("identified_issues_approved"):
        print("  Identified issues already HITL-approved.")
        return state

    auto_approve = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"
    issues = state.get("architect_obs") or []

    if not issues:
        print("  (no identified issues to review — skipping)")
        return {**state, "identified_issues_approved": True}

    if auto_approve:
        print("  HITL_AUTO_APPROVE=1 — identified issues accepted as-is.")
        return {**state, "identified_issues_approved": True}

    thread_id = (state.get("run_log") or {}).get("thread_id") or "run"
    questions = state.get("identified_issues_clarifying_questions") or []   # renamed

    from dual_hitl import nl_identified_issues_hitl, HitlPipelinePause
    try:
        approved, hitl_note = nl_identified_issues_hitl(
            issues, thread_id, clarifying_questions=questions,
        )
    except HitlPipelinePause:
        raise
    memory = list(state.get("hitl_correction_memory") or [])
    if hitl_note:
        memory.append(f"User confirmed during issues review: {hitl_note}")
    structured_updates = {}
    if hitl_note:
        # GEOMETRY-LOCK FIX (this session): cross_section is frozen at Stage 3
        # (cross_section_hitl). A geometry-flavored phrase surfacing during
        # ISSUE review (this function) is at most evidence that an issue's
        # TEXT mischaracterized already-confirmed geometry (e.g. an issue
        # calling a bike lane "shared" when the locked cross-section already
        # has it as a dedicated 5' lane) — it is not a mandate to re-open and
        # rewrite cross_section state. dual_hitl.py's nl_identified_issues_hitl
        # already treats geometry language as "logged for awareness only, not
        # applied to cross-section state" (see looks_like_geometry_correction
        # usage there); this function previously contradicted that by writing
        # structured_updates["cross_section"] via TWO separate paths — the
        # nl_geom branch AND the _parse_nl_corrections/_propagate_structured_
        # hitl_corrections branch below it. Both silently mutated confirmed
        # post-lock geometry from an issue-review note. Removed. Actual
        # geometry corrections must go through the cross_section_hitl gate
        # (Stage 3), not this path.
        from dual_hitl_issues import looks_like_geometry_correction
        if looks_like_geometry_correction(hitl_note):
            print(
                "  [IssuesHITL] Geometry/cross-section language detected during "
                "issue review — logged for awareness only, not applied to "
                "cross-section state. Corridor geometry corrections must go "
                "through the cross-section HITL gate (Stage 3)."
            )
    from dual_hitl_issues import reconcile_interventions_after_issues_review, postprocess_identified_issues
    interventions = state.get("interventions") or []
    
    # Use confirmed_state snapshot for postprocessing (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)
    confirmed_cross_section = get_confirmed_cross_section(state)
    confirmed_osm_data = get_confirmed_osm_data(state)
    
    confirmed, _ = postprocess_identified_issues(
        approved,
        vision_desc=confirmed_vision,
        cross_section=structured_updates.get("cross_section") or confirmed_cross_section,
        osm_data=structured_updates.get("osm_data") or confirmed_osm_data,
        correction_memory=memory,
        user_query=state.get("query", ""),
    )
    approved = confirmed
    reconciled_ivs, iv_warnings = reconcile_interventions_after_issues_review(
        interventions, approved, memory,
    )
    for w in iv_warnings:
        print(f"  [InterventionReconcile] {w}")
    print(f"  ✓ {len(approved)} identified issue(s) approved via interactive HITL.")
    
    # Bump revision and update confirmed_state snapshot if geometry changed
    state_updates = {
        "architect_obs": approved,
        "identified_issues_approved": True,
        "hitl_correction_memory": memory,
        "interventions": reconciled_ivs,
        **structured_updates,
    }
    if structured_updates:
        new_revision = bump_state_revision(state)
        updated_cross_section = structured_updates.get("cross_section", confirmed_cross_section)
        updated_osm_data = structured_updates.get("osm_data", confirmed_osm_data)
        confirmed_snapshot = create_confirmed_state_snapshot(
            vision_desc=confirmed_vision,
            cross_section=updated_cross_section,
            osm_data=updated_osm_data,
            revision=new_revision,
        )
        state_updates["confirmed_state"] = confirmed_snapshot
        state_updates["state_revision"] = new_revision
    
    return {**state, **state_updates}


def node_hitl_review(state: PipelineState) -> PipelineState:
    print("\n[NODE] hitl_review")
    auto = os.environ.get("HITL_AUTO_APPROVE", "0").strip() == "1"
    if auto:
        print("  HITL_AUTO_APPROVE=1 — passing through automatically.")
    else:
        print("  Human review complete (hitl_approved flag set by caller).")
    return {**state, "hitl_approved": True}