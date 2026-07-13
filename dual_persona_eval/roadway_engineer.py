import re
from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text
from dual_personas import _scrub_vision, ROADWAY_ENGINEER
from .helpers import PERSONA_NARRATIVE_FIELDS, _as_int_id
from prompt_logger import _log_prompt

from dual_hitl_issues import EVIDENCE_CONFIDENCE_BLOCK

_ISSUE_CATEGORIES = [
    "street_operations", "pedestrian_safety", "cyclist_safety",
    "accessibility", "vehicle_operations", "curb_operations", "resilience",
]


def _extract_hitl_exclusions(vision_desc: str) -> list:
    from dual_hitl_issues import extract_hitl_exclusions
    return extract_hitl_exclusions(vision_desc)


def _render_cross_section_facts(cross_section):
    if not isinstance(cross_section, dict):
        return ""
    elements = cross_section.get("elements") or []
    if not elements:
        return ""
    lines = []
    unlabeled = []
    total_ft = 0.0
    for el in elements:
        label = (el.get("label") or "").strip()
        width = el.get("width_ft")
        if not label:
            continue
        if width is None:
            unlabeled.append(label)
            continue
        lines.append(f"  - {label}: {width:g} ft")
        try:
            total_ft += float(width)
        except (TypeError, ValueError):
            pass
    if not lines and not unlabeled:
        return ""
    if lines:
        lines.append(f"  - Total curb-to-curb width: {total_ft:g} ft")
    if unlabeled:
        lines.append(
            f"  - NOTE: {len(unlabeled)} element(s) present but not numerically "
            f"widthed ({', '.join(unlabeled)}) — do not assume these are absent."
        )
    return "\n".join(lines)


def format_architect_obs_as_text(issues):
    if isinstance(issues, str):
        return issues
    if not issues:
        return "(no issues identified)"
    lines = []
    for item in issues:
        if not isinstance(item, dict):
            continue
        title = item.get("title", "")
        body = item.get("body", "")
        confidence = item.get("confidence", "")
        priority = item.get("priority", "")
        pri_str = f" [Priority: {priority}]" if priority else ""
        lines.append(f"- {title} [{confidence}]{pri_str}: {body}")
    return "\n".join(lines) if lines else "(no issues identified)"


def roadway_engineer_observe(vision_desc, query, cross_section=None, osm_context="", correction_memory=None, persona_evaluations_current=None, typology="", community_context=None):
    vision_desc = _scrub_vision(vision_desc)
    has_image = bool(vision_desc and vision_desc.strip())

    if not has_image:
        return [{
            "title": "No image provided",
            "body": (
                "No street-view image was supplied, so no specific issues can be "
                "identified. Upload a photo to generate findings covering street "
                "operations, pedestrian and cyclist safety, accessibility, and "
                "curb operations."
            ),
            "category": "street_operations",
            "confidence": "Unverifiable · no image",
        }]

    cross_section_facts = _render_cross_section_facts(cross_section)
    osm_block = (osm_context or "").strip()
    typology_str = (typology or "").strip()

    facts_block = ""
    if typology_str:
        facts_block += f"CORRIDOR TYPOLOGY: {typology_str}\n\n"
    if cross_section_facts:
        facts_block += (
            f"CONFIRMED CROSS-SECTION (human-verified, authoritative over OSM if they conflict):\n"
            f"{cross_section_facts}\n\n"
        )
    if osm_block:
        facts_block += f"OSM CORRIDOR DATA:\n{osm_block}\n\n"

    if community_context and isinstance(community_context, dict):
        _ki = (community_context.get("known_issues") or "").strip()
        _nlu = (community_context.get("nearby_land_uses") or "").strip()
        if _ki or _nlu:
            facts_block += (
                "COMMUNITY / CRASH DATA CONTEXT (ground identified issues in this "
                "real-world evidence where it materially supports a finding — do not "
                "just restate it verbatim as an issue):\n"
            )
            if _ki:
                facts_block += f"  Known issues: {_ki}\n"
            if _nlu:
                facts_block += f"  Nearby land uses: {_nlu}\n"
            facts_block += "\n"

    if persona_evaluations_current:
        _persona_lines = []
        for _p, _ev in persona_evaluations_current.items():
            if not isinstance(_ev, dict):
                continue
            _concern = (_ev.get("key_concern") or "").strip()
            _low = _concern.lower()
            if _concern and not _low.startswith("no key concern") and "human review required" not in _low:
                _persona_lines.append(f"  • {_p}: {_concern}")
        if _persona_lines:
            facts_block += (
                "PASS A — PERSONA REACTIONS TO CURRENT CONDITIONS (no design proposed yet; "
                "use these as corroborating evidence when they surface something the vision "
                "description doesn't already capture — do not just restate them as issues):\n"
                + "\n".join(_persona_lines)
                + "\n\n"
            )

    _hitl_exclusions = _extract_hitl_exclusions(vision_desc)
    # Also include correction_memory entries (from vision_clarification HITL gate)
    for entry in correction_memory or []:
        if isinstance(entry, str) and entry.strip() and entry not in _hitl_exclusions:
            _hitl_exclusions.append(entry.strip())
    if _hitl_exclusions:
        _exclusion_block = (
            "HITL-CONFIRMED EXISTING FEATURES — DO NOT list any of the following as issues "
            "(the user has confirmed these features are present on this street):\n"
            + "\n".join(f"  \u2022 {e}" for e in _hitl_exclusions)
            + "\nIf the vision description below contradicts these, trust the HITL correction.\n\n"
        )
    else:
        _exclusion_block = ""

    prompt = (
        f"{_exclusion_block}"
        f"{EVIDENCE_CONFIDENCE_BLOCK}\n"
        f"VISION-MODEL DESCRIPTION:\n{vision_desc}\n\n"
        f"{facts_block}"
        f"USER QUERY: {query or '(empty)'}\n\n"
        f"IDENTIFY ISSUES FROM EVIDENCE — do not work through a checklist and do not aim for "
        f"a target number of issues or categories. Base every issue strictly on what is actually "
        f"present above: the vision description, the confirmed cross-section, the OSM data, and "
        f"the Pass A persona reactions. If a mode, user group, or scenario has no supporting "
        f"evidence anywhere above (no persona flagged it, the vision description doesn't describe "
        f"it, and OSM data doesn't reference it), do not manufacture an issue for it — its absence "
        f"from this corridor's evidence is itself the answer. The number of issues, and which "
        f"categories they fall under, should emerge entirely from what THIS corridor's evidence "
        f"actually supports, not from a fixed quota per category.\n\n"
        f"After identifying each real, evidence-grounded issue, you will label it with a "
        f"classification tag at the very end of your analysis — that tagging step is described "
        f"near the JSON schema below and must not influence which issues you look for now.\n\n"
        f"  Sentence 1: Name the specific condition present in THIS corridor — use measurements, "
        f"counts, land-use context, or operating patterns from the vision description. "
        f"NEVER open with 'The road lacks' or 'No X is visible.'\n"
        f"  Sentence 2: State the consequence for a specific user group or operation.\n"
        f"  WRONG: 'There is no dedicated cycling infrastructure.'\n"
        f"  RIGHT: 'Four travel lanes with no dedicated cycling space force riders into mixed "
        f"traffic alongside turning vehicles, leaving a gap in corridor connectivity for "
        f"non-motorized users.'\n\n"
        f"Rules:\n"
        f"• Reference ONLY facts present in the vision description, cross-section, or OSM data above.\n"
        f"• Never invent measurements, counts, or defect types not present in that material.\n"
        f"• If the confirmed cross-section and OSM data disagree, follow the cross-section.\n"
        f"• Do not repeat the same underlying fact across multiple issues — each issue must be distinct.\n"
        f"• Zero is a valid outcome for any one category — do not pad with a weak issue if no evidence exists.\n"
        f"• Title: a short headline naming the specific condition (5-9 words), not a generic label.\n"
        f"• Category (data-sorting tag only, applied AFTER you've decided an issue is real — "
        f"do not use this list to search for issues): pick whichever of {_ISSUE_CATEGORIES} "
        f"fits best; if none fits well, pick the closest one rather than inventing a new label.\n"
        f"• Confidence: 'Confirmed · GSV' (seen directly in the image), 'Confirmed · OSM' (from OSM "
        f"data), 'Confirmed · GSV + OSM' (both agree), or 'Inferred · <short basis>' (reasoned from "
        f"available facts but not directly observed) — pick whichever honestly reflects the evidence.\n"
        f"• Priority: after deciding an issue is real, rate how urgently it needs to be "
        f"addressed relative to the OTHER issues you are identifying for THIS corridor — "
        f"'High' (active, unmitigated safety/accessibility hazard to a vulnerable road user), "
        f"'Medium' (a real deficiency but contributing/secondary rather than an active conflict "
        f"point), or 'Low' (a design-quality or comfort issue with no direct safety exposure). "
        f"Base this on the evidence, not on category alone — a wide sidewalk buffer gap is Low "
        f"even though it is a design category, while an obstructed sightline is High even though "
        f"it might be tagged street_operations.\n"
        f"• If the vision description says a feature is NOT VISIBLE, UNCLEAR, or CANNOT BE CONFIRMED, "
        f"do NOT list it as a confirmed deficiency — use confidence 'Speculative · needs user confirm' "
        f"and phrase the body as an open question, not a defect.\n"
        f"• Do NOT flag minor pavement maintenance (small cracks, surface wear, cosmetic spalling) — "
        f"only include issues that materially affect modal safety or accessibility.\n\n"
        f"Respond as JSON ONLY (no markdown fences, no commentary):\n"
        f'{{"issues": [{{"title": "...", "body": "...", "category": "...", "confidence": "...", "priority": "High"|"Medium"|"Low"}}]}}'
    )
    log_token_usage("roadway_engineer_observe", prompt, max_context=120000)
    _log_prompt("roadway_engineer_observe", prompt)
    resp = _llm_text(llm.invoke(prompt))

    issues = []
    try:
        obj = _extract_json_payload(resp)
        raw_issues = obj.get("issues") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
        if isinstance(raw_issues, list):
            for item in raw_issues:
                if not isinstance(item, dict):
                    continue
                title = (item.get("title") or "").strip()
                body = (item.get("body") or "").strip()
                if not title or not body:
                    continue
                category = (item.get("category") or "").strip().lower()
                if category not in _ISSUE_CATEGORIES:
                    category = "street_operations"
                confidence = (item.get("confidence") or "").strip() or "Inferred"
                priority = (item.get("priority") or "").strip().title()
                if priority not in ("High", "Medium", "Low"):
                    priority = "Medium"
                issues.append({
                    "title": title, "body": body,
                    "category": category, "confidence": confidence,
                    "priority": priority,
                })
    except Exception as exc:
        raise RuntimeError(
            f"roadway_engineer_observe JSON parse failed: {exc}. "
            f"Inspect the LLM response in logs and fix vision/cross-section inputs."
        ) from exc

    if not issues:
        raise RuntimeError(
            "roadway_engineer_observe returned no valid issue cards. "
            "The LLM response did not contain usable title/body pairs — re-run or "
            "check vision_desc and cross_section inputs."
        )
    return issues


def roadway_engineer_initial_recommendation(query, interventions, vision_desc="", engineer_obs="", osm_context=""):
    vision_desc = _scrub_vision(vision_desc)
    has_image = bool(vision_desc and vision_desc.strip())
    evidence_block = (f"PHOTO EVIDENCE:\n{vision_desc}\n\n" if has_image else "PHOTO EVIDENCE: none.\n\n")
    osm_block = (f"OSM CORRIDOR DATA (authoritative):\n{osm_context}\n\n" if osm_context and osm_context.strip() else "")

    _track_rank_local = {"compliance": 0, "innovation": 1, "probable": 2}
    ordered = sorted(
        interventions,
        key=lambda iv: (_track_rank_local.get((iv.get("track") or "").lower(), 3), _as_int_id(iv.get("id", 0))),
    )
    iv_block = "\n".join(
        f"  [{iv.get('id')}] ({iv.get('track', '?')}) {iv.get('title', '(untitled)')}: "
        f"{(iv.get('description') or '')[:120]}"
        for iv in ordered
    ) or "  (none)"

    prompt = (
        f"You are the Road Architect (Elena Rivera, P.E.) — use no academic title.\n\n"
        f"USER QUERY: {query or '(empty)'}\n\n"
        f"{evidence_block}"
        f"{osm_block}"
        f"YOUR EARLIER OBSERVATIONS:\n{engineer_obs or '(none)'}\n\n"
        f"PROPOSED INTERVENTIONS:\n{iv_block}\n\n"
        f"Write your INITIAL RECOMMENDATION based on BOTH the vision audit AND the OSM data above.\n"
        f"This recommendation is made BEFORE reading persona evaluations or design alternatives — "
        f"it represents your independent engineering judgment.\n\n"
        f"Requirements:\n"
        f"  1. Ground every claim in specific observations from the vision AND/OR OSM data.\n"
        f"     Name the road (from OSM if available), lane count, speed, and any key OSM attributes.\n"
        f"  2. Identify the single highest-priority compliance item and the single most impactful\n"
        f"     innovation opportunity — explain the reasoning for each in 2-3 sentences.\n"
        f"  3. State a concrete design direction (e.g. 'reduce to 2 through lanes, add protected\n"
        f"     bike lane each side using recovered 6 ft per lane') — not a generic principle.\n"
        f"  4. Acknowledge the key constraint this corridor faces (ROW, jurisdiction, geometry).\n"
        f"  5. This recommendation will later be compared against design alternatives — write it\n"
        f"     as a SPECIFIC PREFERRED APPROACH, not a summary of all possible options.\n\n"
        f"Return plain text (no JSON, no headings longer than ### level)."
    )
    log_token_usage("roadway_engineer_initial_recommendation", prompt, max_context=120000)
    return _llm_text(llm.invoke(prompt)).strip()


def roadway_engineer_consensus(query, interventions, persona_evaluations, context_chunks, vision_desc="", engineer_obs=""):
    sources = list(set(
        (getattr(c, "metadata", None) or {}).get("source", "?")
        for c, _ in context_chunks
    ))
    has_image = bool(vision_desc and vision_desc.strip())
    evidence_block = (f"PHOTO EVIDENCE:\n{vision_desc}\n\n" if has_image else "PHOTO EVIDENCE: none.\n\n")

    _track_rank = {"compliance": 0, "innovation": 1, "probable": 2}
    ordered = sorted(
        interventions,
        key=lambda iv: (_track_rank.get((iv.get("track") or "").lower(), 3), _as_int_id(iv.get("id", 0))),
    )
    iv_block = "\n".join(
        f"  [{iv.get('id')}] ({iv.get('track', '?')}) {iv.get('title', '(untitled)')}"
        for iv in ordered
    ) or "  (none)"

    persona_lines = []
    for pname, ev in (persona_evaluations or {}).items():
        persona_lines.append(
            f"- {pname}:\n"
            f"    proposed safety: {ev.get('proposed_safety', '')}\n"
            f"    proposed comfort: {ev.get('proposed_comfort', '')}\n"
            f"    willingness to use: {ev.get('proposed_willingness', '')}\n"
            f"    key concern: {ev.get('key_concern', '')}\n"
            f"    wants: {ev.get('recommendation', '')}"
        )
    persona_feedback = "\n".join(persona_lines) or "(no persona feedback)"

    _combined_text = (vision_desc + " " + " ".join(
        iv.get("title", "") + " " + iv.get("description", "")
        for iv in interventions
    )).lower()
    _has_av_evidence = any(kw in _combined_text for kw in (
        "autonomous", "robotaxi", "self-driving", "av corridor", "tnc",
        "e-bike", "e-scooter", "micromobility", "dockless", "shared mobility",
    ))
    _has_bike_infra = any(kw in _combined_text for kw in (
        "bike lane", "cycle track", "bicycle lane", "buffered bike", "protected bike",
        "bike infrastructure", "cycling facility", "bike path",
    ))
    _has_ped_plaza = any(kw in _combined_text for kw in (
        "pedestrian plaza", "plaza", "shared street", "woonerf", "festival street",
        "pedestrian priority", "weekend closure", "bollard",
    ))

    if _has_av_evidence:
        _emerging_mode_section = (
            f"### Emerging Mode Consideration\n"
            f"Discuss how emerging modes interact with this specific corridor's proposed design: "
            f"e-bikes (speed differential on shared paths, minimum 6 ft shy-distance on protected "
            f"facilities), e-scooters (docking/staging zones, sidewalk intrusion risk), robotaxi "
            f"staging (curb blocking, bike-lane obstruction). Note any gaps in current state DOT "
            f"standards for these modes and flag where the proposed interventions above create "
            f"conflicts or opportunities. Ground every claim in the visible corridor evidence.\n\n"
        )
    elif _has_bike_infra or _has_ped_plaza:
        # One or more alternatives introduce bike infrastructure or pedestrian-plaza geometry —
        # the LLM must engage specifically with those, not emit a generic no-concerns line.
        _bike_note = (
            "One or more proposed alternatives introduce protected bike infrastructure. "
            "Discuss: (a) e-bike speed conflicts on any shared path or low-separation facility, "
            "(b) whether the proposed bike facility width (typically 6–10 ft for a two-way "
            "protected track) accommodates e-bike overtaking, and (c) dockless e-scooter "
            "staging — where would devices park without blocking the bike lane or sidewalk?"
        ) if _has_bike_infra else ""
        _plaza_note = (
            "One or more alternatives convert or partially convert the corridor to a "
            "pedestrian plaza or shared-street configuration. Discuss weekend/event-mode "
            "dynamics: e-scooter speed enforcement in pedestrian-dominant space, e-bike "
            "dismount-zone placement, and whether retractable bollard or time-of-day "
            "management is needed to keep micromobility out of the plaza core during "
            "high-pedestrian periods."
        ) if _has_ped_plaza else ""
        _combined_note = " ".join(filter(None, [_bike_note, _plaza_note]))
        _emerging_mode_section = (
            f"### Emerging Mode Consideration\n"
            f"{_combined_note} "
            f"If state DOT guidance does not yet address e-bikes on the proposed facility type, "
            f"flag the gap and name the NACTO or CROW reference that fills it. Do NOT write "
            f"'No emerging mode concerns identified' — engage with the specific alternatives above.\n\n"
        )
    else:
        _emerging_mode_section = (
            f"### Emerging Mode Consideration\n"
            f"No autonomous-vehicle or dedicated micromobility infrastructure is visible on this "
            f"corridor. Address only what is directly evidenced: any shared-path width constraints "
            f"that would create e-bike speed conflicts, and whether current signage or pavement "
            f"markings are adequate for dockless e-scooter operations. If nothing is evidenced, "
            f"state that explicitly and do not speculate about robotaxi staging or AV lanes.\n\n"
        )

    prompt = (
        f"You are the Road Architect (Elena Rivera, P.E.) — use no academic title.\n\n"
        f"USER QUERY: {query or '(empty)'}\n\n"
        f"{evidence_block}"
        f"YOUR EARLIER OBSERVATIONS:\n{engineer_obs or '(none)'}\n\n"
        f"PROPOSED INTERVENTIONS (compliance first, then innovation, then probable):\n{iv_block}\n\n"
        f"PERSONA FEEDBACK (qualitative — no scores):\n{persona_feedback}\n\n"
        f"AVAILABLE STANDARDS: {', '.join(sources) or '(corpus thin)'}\n\n"
        f"Respond in EXACTLY this markdown structure (keep each heading verbatim, no scores):\n\n"
        f"### Synthesis\n"
        f"2-3 sentences balancing the needs of ALL road users, grounded in the persona feedback.\n\n"
        f"### Hard Constraint\n"
        f"What is physically or politically NOT achievable here, and why (e.g. right-of-way limits, "
        f"utility conflicts, jurisdiction). One short paragraph.\n\n"
        f"### Key Trade-off\n"
        f"The single most important conflict between user groups, with a concrete design "
        f"verification note (e.g. 'curb extension vs. freight turning radius — verify the truck "
        f"turning template before finalizing the curb return radius').\n\n"
        f"### Innovative Option to Explore\n"
        f"One non-standard intervention worth piloting, with the reason it is worth the risk here.\n\n"
        f"{_emerging_mode_section}"
        f"### Recommendation\n"
        f"Name the PRIMARY recommended intervention(s). Lead with the highest-priority COMPLIANCE "
        f"item (mandatory legal / Tier-1 safety obligations first), then any co-recommendations the "
        f"persona feedback broadly supports. For EACH: (a) the visible condition that triggers it, "
        f"(b) the consequence if not done, (c) who benefits, (d) the one trade-off to manage. "
        f"2-3 sentences each. Label the primary clearly; do not pad. "
        f"IMPORTANT: Only recommend an alternative whose cross-section sum equals the confirmed ROW. "
        f"If the preferred alternative overshoots the ROW budget, name the closest-fitting one instead "
        f"and explain why.\n\n"
        f"### What's missing\n"
        f"3 bullet points: what additional field data or community input would improve this recommendation?"
    )
    log_token_usage("roadway_engineer_consensus", prompt, max_context=120000)
    return _llm_text(llm.invoke(prompt)).strip()