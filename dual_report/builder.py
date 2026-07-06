import datetime
import json
import os
import re
import traceback

from dual_persona_eval import format_architect_obs_as_text
from persona_relevance import is_persona_relevant

from .helpers import _scrub_vision_md, _sanitize_for_pdf, strip_hitl_correction_leaks, clean_persona_field
from .citations import (
    extract_citations,
    _best_citation_for_intervention,
    _build_interventions_detail_section,
    _build_post_persona_section,
    build_citation_evidence_by_intervention,
)
from .schematic import (
    _build_consolidated_persona_matrix,
    _format_persona_voice_block,
    _extract_equity_block,
    _extract_whats_missing_block,
    _green_intervention_exists,
    _build_section5_md,
)


def synthesize_report(query, interventions, persona_scores, context_chunks,
                       crag_verdicts, evidence_gaps, architect_observations,
                       architect_consensus, vision_desc="", image_path=None,
                       persona_evaluations=None, vision_error="", osm_context="",
                       design_alternatives=None, recommended_alternative_index=0,
                       specialist_outputs=None, cross_section=None,
                       design_space=None):
    _confirmed_row_ft = (cross_section or {}).get("confirmed_row_ft")
    # Scrub LaTeX/Final-Answer artifacts and HITL correction leaks from vision_desc
    vision_desc = strip_hitl_correction_leaks(_scrub_vision_md(vision_desc))
    persona_evaluations = persona_evaluations or {}
    persona_evaluations = {
        pname: pdata for pname, pdata in persona_evaluations.items()
        if is_persona_relevant(
            pname, vision_desc=vision_desc, query=query, osm_context=osm_context
        )
    }
    for _pname, _pdata in list(persona_evaluations.items()):
        if not isinstance(_pdata, dict):
            continue
        for _field in (
            "current_safety", "current_comfort", "current_willingness",
            "proposed_safety", "proposed_comfort", "proposed_willingness",
            "key_concern", "recommendation",
        ):
            if _pdata.get(_field):
                _pdata[_field] = clean_persona_field(str(_pdata[_field]))
    _missing_id = [iv for iv in interventions if not iv.get("id")]
    if _missing_id:
        print(
            f"  [ReportBuilder] ⚠ {len(_missing_id)}/{len(interventions)} intervention(s) "
            f"arrived with no 'id' (upstream ideation/refinement bug — should be fixed at "
            f"the source, not just papered over here). Backfilling positional ids so report "
            f"synthesis can proceed."
        )
        for _i, iv in enumerate(interventions):
            if not iv.get("id"):
                iv["id"] = f"missing-id-{_i}"

    iv_id_to_title = {iv.get("id"): iv.get("title") or iv.get("description", "")[:80].rstrip(".!?,;") or f"Intervention {iv.get('id')}"
                      for iv in interventions}

    # ── Add feasibility notes to interventions that need context ──────────────
    for iv in interventions:
        desc = (iv.get("description") or "").lower()
        title = (iv.get("title") or "").lower()
        if ("cycle track" in desc or "cycle track" in title) and "parking" not in desc:
            if "caveat" not in (iv.get("description") or ""):
                iv["feasibility_note"] = "Note: Cycle track feasibility depends on available right-of-way. If lane conversion is required, evaluate traffic volume and turning movement impact."
        if ("crosswalk" in desc or "crosswalk" in title) and ("mid-block" not in desc and "corridor" not in desc):
            if "context" not in (iv.get("description") or ""):
                iv["feasibility_note"] = "Note: This intervention applies at designated crossing points (mid-block, corridor endpoints, or intersections), not necessarily the visible segment."

    _track_rank = {"compliance": 0, "innovation": 1, "probable": 2}

    def _as_int_id(v):
        # LLM-sourced ids may be strings ('5'); mixing str/int breaks sort().
        try:
            return int(v)
        except (TypeError, ValueError):
            return 0

    ideation = [iv for iv in interventions if not iv.get("persona_driven")]
    ideation.sort(key=lambda iv: (_track_rank.get((iv.get("track") or "").lower(), 3), _as_int_id(iv.get("id", 0))))
    ranked = [{
        "intervention": iv,
        "avg_score": None,
        "score_spread": 0,
        "persona_scores": {},
    } for iv in ideation]

    for r in ranked:
        r["intervention"].setdefault("report_section", "main")
        r["intervention"]["contested"] = False

    def _assign_priority(r):
        track = (r["intervention"].get("track") or "compliance").lower()
        title_lower = r["intervention"].get("title", "").lower()
        desc_lower  = r["intervention"].get("description", "").lower()
        std_lower   = r["intervention"].get("standard_cited", "").lower()

        if track == "compliance":
            tier1_keywords = [
                "guardrail", "drop-off", "blunt end", "end treatment",
                "sight distance", "pavement failure", "pothole", "embankment",
            ]
            tier2_keywords = ["prowag", "ada", "accessible", "curb ramp", "detectable warning"]
            if any(k in title_lower or k in desc_lower for k in tier1_keywords):
                return "High"
            if any(k in title_lower or k in desc_lower or k in std_lower for k in tier2_keywords):
                return "High"
            return "High"
        if track == "probable":
            return "Low"
        return "Medium"

    for r in ranked:
        r["intervention_priority"] = _assign_priority(r)

    persona_matrix_md = _build_consolidated_persona_matrix(
        persona_evaluations, interventions, ranked, iv_id_to_title
    )
    
    persona_sections = []
    for p_name, p_data in persona_evaluations.items():
        persona_sections.append(_format_persona_voice_block(p_name, p_data, interventions=interventions, iv_id_to_title=iv_id_to_title))
        persona_sections.append("\n---\n")
    persona_md = "\n".join(persona_sections) if persona_sections else "_No persona evaluations recorded._"

    summary = json.dumps([{
        "rank": i + 1,
        "title": r["intervention"].get("title") or r["intervention"].get("description", "")[:80].rstrip(".!?,;") or f"Intervention {r['intervention'].get('id', i+1)}",
        "track": r["intervention"].get("track", "?"),
        "intervention_priority": r["intervention_priority"],
        "design_dimension": r["intervention"].get("design_dimension", "?"),
        "standard": r["intervention"].get("standard_cited"),
        "citation_status": r["intervention"].get("citation_status", "unverified"),
        "citation_source": r["intervention"].get("citation_source", ""),
        "vision_evidence": r["intervention"].get("vision_evidence", ""),
    } for i, r in enumerate(ranked)], indent=2)

    sources = sorted(set(c.metadata["source"] for c, _ in context_chunks))
    has_image = bool(vision_desc and vision_desc.strip())

    _OSM_OVERRIDE_MARKER = "[OSM AUTHORITATIVE OVERRIDE"
    if has_image:
        _override_start = vision_desc.find(_OSM_OVERRIDE_MARKER)
        if _override_start != -1:
            _override_block = vision_desc[_override_start:].strip()
            _vision_body = vision_desc[:_override_start].rstrip()
            vision_block_for_prompt = (
                f"VISION DESCRIPTION:\n{_vision_body}\n\n{_override_block}\n\n"
            )
        else:
            vision_block_for_prompt = f"VISION DESCRIPTION:\n{vision_desc}\n\n"
    else:
        vision_block_for_prompt = "VISION DESCRIPTION: (no photo uploaded)\n\n"

    road_mode = "THREE-TRACK — compliance fixes, balanced mobility, AND complete-streets innovation (Innovative / Transitional / Conventional)"

    _is_oneway = bool(
        re.search(r"one.?way\s*[:=]?\s*(yes|true|1)\b", osm_context or "", re.I)
        or re.search(r"ONE.WAY road|DIRECTIONALITY.*ONE.WAY", vision_desc or "", re.I)
    )
    # Suppress the oneway constraint block if a direction conflict is flagged as
    # unresolved — asserting it as settled fact is exactly the propagation bug
    # this gate was designed to prevent.
    if (cross_section or {}).get("direction_conflict_unresolved") or re.search(
        r"\[DIRECTION CONFLICT\s*[—–-]\s*HITL REQUIRED\]", vision_desc or "", re.I
    ):
        _is_oneway = False
    _oneway_constraint = ""
    if _is_oneway:
        _oneway_constraint = (
            "\nONE-WAY ROAD CONSTRAINT (OSM authoritative — do NOT violate):\n"
            "  This road is ONE-WAY. All motor-vehicle travel lanes run in ONE direction only.\n"
            "  • Do NOT propose a left_protected_bike_lane as a standard unidirectional lane —\n"
            "    a left-side lane would require cyclists to ride AGAINST traffic flow.\n"
            "  • If a left-side cycling facility is proposed, it MUST be explicitly labelled as\n"
            "    a TWO-WAY protected bike lane (2-way PBL, minimum 10 ft / 3.0 m wide) and the\n"
            "    design spec must note bidirectional operation.\n"
            "  • Do NOT add through_lane_3, through_lane_4 or any extra carriageway lanes beyond\n"
            "    what the OSM lane count confirms.\n\n"
        )

    def _iv_title(iv, fallback_index):
        t = iv.get("title") or iv.get("description", "")[:80].rstrip(".!?,;")
        return t or ("Intervention " + str(iv.get("id", fallback_index)))

    ranked_order_hint = "\n".join(
        f"  {i+1}. [TRACK={r['intervention'].get('track','?').upper()} — DO NOT CHANGE] "
        f"{_iv_title(r['intervention'], i+1)} "
        f"(priority={r['intervention_priority']}, "
        f"citation={r['intervention'].get('citation_status','unverified')})"
        for i, r in enumerate(ranked)
    )

    llm_prompt = (
        f"Write a professional complete-streets intervention report in markdown.\n\n"
        f"QUERY: {query}\n"
        f"ROAD CONDITION: {road_mode}\n\n"
        f"{_oneway_constraint}"
        f"{vision_block_for_prompt}"
        f"RANKED INTERVENTIONS (use this EXACT order for Section 3 — do NOT re-rank):\n"
        f"{ranked_order_hint}\n\n"
        f"FULL INTERVENTION DATA (for descriptions):\n{summary}\n\n"
        f"SOURCES IN CORPUS: {', '.join(sources) or '(empty)'}\n\n"
        f"INLINE CITATION RULES (follow exactly):\n"
        f"  Whenever you reference a standard or make a claim traceable to a source document,\n"
        f"  append a citation tag immediately after the sentence in this exact format:\n"
        f"  [SOURCE: <filename>, <claim in 5 words>]\n"
        f"  Example: Install detectable warning surfaces per PROWAG R305.1. [SOURCE: fhwasa13027.pdf, detectable warning at curb ramp]\n"
        f"  Only cite sources that appear in SOURCES IN CORPUS above.\n"
        f"  If no source supports the claim, write it without a tag — do NOT invent a source.\n\n"
        f"MUTCD CITATION GUARD:\n"
        f"  Only cite MUTCD section numbers you are certain exist. Known valid sections:\n"
        f"  §2B (regulatory signs), §2C (warning), §3B (pavement markings), §3H (speed humps),\n"
        f"  §4D (signal phases), §4E (pedestrian signals), §4F (HAWK), Chapter 6 (TTC), Chapter 7 (school zones).\n"
        f"  Do NOT cite §3.7, §3.11, §4.05, §4.6 (speed humps use §3H), §4.24 or any section you cannot verify.\n"
        f"  These do not exist. Write 'MUTCD — [topic]' if unsure of the exact section.\n\n"
        f"EVIDENCE CONFIDENCE RENDERING (follow exactly):\n"
        f"  Interventions carry a pipeline marker — render each by its marker, and never flatten\n"
        f"  them all to the same confidence level in prose:\n"
        f"    [PROBABLE]    (identified but not directly visible) → ⚠ *Field verification required* — [title];\n"
        f"                  state what the view could not confirm.\n"
        f"    [SPECULATIVE] (inferred from typology/policy, no vision/RAG evidence) → ℹ *Conditional recommendation* — [title].\n"
        f"    [UNVERIFIED]  (citation not found in RAG corpus) → ⚠ *Standard citation unverified* — note in Section 2.\n"
        f"  Interventions with NO marker are confirmed from imagery/OSM — render as statements of fact.\n"
        f"  In Section 3, add an 'Evidence' column: Confirmed / Field-verify / Conditional / Citation-unverified.\n\n"
        f"Produce ONLY these sections (exact headings, in this order):\n\n"
        f"## 1. Problem Summary\n"
        f"   2-3 sentences grounded in what is VISIBLE in the photo or described in the query.\n"
        f"   Name specific observed conditions (e.g. 'blunt guardrail end', 'no pedestrian path').\n"
        f"   Do NOT write generic statements about roads in general.\n\n"
        f"## 2. Applicable Standards & Guides\n"
        f"   Bullets: mandatory standards (FDOT, ADA PROWAG, MUTCD, AASHTO) AND non-mandatory guides\n"
        f"   (NACTO Urban Street Design Guide, ITE Complete Streets, FHWA Every Day Counts,\n"
        f"   Vision Zero Network, Bloomberg Cities) relevant to the specific conditions observed.\n\n"
        f"NOTE: Design alternatives (Section 6 in the PDF report) are assembled deterministically\n"
        f"from the design-space exploration agent — do NOT emit a ranked intervention table or\n"
        f"intervention list here. Interventions are internal pipeline inputs only.\n\n"
        f"## Complete Streets Vision & Equity Highlights\n"
        f"   (This content is folded into Section 5.2 — Architect's Design Suggestions — of the\n"
        f"    final report. Do NOT add a section number; just write the heading exactly as above.)\n"
        f"   Go beyond minimum compliance. For this specific road, describe:\n"
        f"     • The modern complete-streets transformation opportunity — not just what is broken,\n"
        f"       but what this corridor could become for ALL users (walkers, cyclists, transit riders,\n"
        f"       freight, drivers). Reference NACTO, Vision Zero, or FHWA EDC where applicable.\n"
        f"     • Which user groups gain the most from the proposed innovations, and which face trade-offs.\n"
        f"     • At least one comfort-focused improvement (not just safety), e.g. shade, seating,\n"
        f"       wayfinding, surface quality, noise buffer — grounded in what is visible.\n"
        f"     • HUMAN ACTIVITY SCENE: describe the street in active use after the interventions —\n"
        f"       name real user types and the specific design elements that enable them, anchored to\n"
        f"       the visible land use context (commercial strip, residential, etc.), not generic prose.\n"
        f"     • URBAN ENCLOSURE & FRONTAGE: describe how the new cross-section shifts the building-to-\n"
        f"       street relationship toward a human-scale corridor (setback, façade activation,\n"
        f"       ground-floor retail spilling onto a widened sidewalk). Reference NACTO 'street as place'.\n\n"
        f"## 6. What's Missing / Implementation Barriers\n"
        f"   List 3-5 actionable items that are NOT in the intervention list but matter for delivery:\n"
        f"     • Coordination dependencies (e.g. DCR/agency jurisdiction, NEPA review triggers,\n"
        f"       utility relocation, stormwater permitting for green infrastructure).\n"
        f"     • Data gaps (e.g. pedestrian counts needed, speed study required, ADA transition plan).\n"
        f"     • Funding or political barriers specific to this corridor type.\n"
        f"     • Quick wins that could be done in <6 months with maintenance budget (paint, signage,\n"
        f"       temporary flex posts) to demonstrate intent before capital project delivery.\n\n"
        f"SECTION NUMBERING NOTE: Section 5 (Architect's Design Suggestions & Recommendations) is\n"
        f"assembled deterministically by the report builder, NOT by you. Do NOT emit a Section 5\n"
        f"heading or a 'Architect's Design Suggestions and Recommendation' section. Emit only the\n"
        f"'Complete Streets Vision & Equity Highlights' block above (no number) and Section 6.\n"
        f"Do NOT write sections 7+. End after section 6."
    )

    from dual_core import llm, _llm_text, log_token_usage, vllm_output_budget
    # Report synthesis is a large, non-streaming generation. Without a per-call timeout
    # the httpx read-timeout counts the whole server-side generation as idle socket time
    # and trips (APITimeoutError); without a max_tokens the model can generate until the
    # context fills. Size max_tokens to the window remaining after the prompt (as the
    # ideation call does) — input + output fit by construction, model stops at EOS.
    _report_max_tokens, _tokens_used, _ctx_limit = vllm_output_budget(llm_prompt)
    log_token_usage("synthesize_report", llm_prompt, max_context=_ctx_limit)
    print(f"  [Report] output ceiling: {_report_max_tokens} tok remaining "
          f"(input ≈{_tokens_used} / {_ctx_limit}); model stops at EOS when done")

    raw_body = _llm_text(
        llm.invoke(llm_prompt, timeout=2000, max_tokens=_report_max_tokens)
    ).strip()

    _SOURCE_TAG = re.compile(r'\[SOURCE:\s*([^,\]]+),\s*([^\]]+)\]')
    footnotes = []
    _seen_fn = {}

    def _resolve_source_tag(m):
        fname = m.group(1).strip()
        claim = m.group(2).strip()
        key = f"{fname.lower()[:40]}|{claim.lower()[:40]}"
        if key not in _seen_fn:
            footnotes.append((fname, claim))
            _seen_fn[key] = len(footnotes)
        num = _seen_fn[key]
        return f" <sup>[{num}]</sup>"

    body_with_refs = _SOURCE_TAG.sub(_resolve_source_tag, raw_body)
    body_with_refs = re.sub(r'([A-Za-z]\s+Guide)\s*•\s+([A-Za-z])', r'\1 — \2', body_with_refs)
    body = _sanitize_for_pdf(body_with_refs)

    rag_cites = extract_citations(context_chunks)

    inline_fn_lines = []
    for i, (fname, claim) in enumerate(footnotes, 1):
        rag_match = next((c for c in rag_cites if fname.lower() in c.get("source","").lower()), None)
        if rag_match:
            page_part = f" p.{rag_match['page']}" if rag_match.get("page") else ""
            sec_part  = f" — {rag_match['section']}" if rag_match.get("section") else ""
            quote_part = f"\n   > _{rag_match['quote'][:220]}_" if rag_match.get("quote") else ""
            inline_fn_lines.append(
                f"**[{i}]** `{fname}`{page_part}{sec_part} — _{claim}_{quote_part}"
            )
        else:
            inline_fn_lines.append(f"**[{i}]** `{fname}` — _{claim}_")

    cited_fnames = {fn.lower() for fn, _ in footnotes}
    extra_rag = [c for c in rag_cites if c.get("source","").lower() not in cited_fnames]
    extra_lines = []
    for c in extra_rag:
        bits = [c.get("source","unknown")]
        if c.get("url") and c.get("url") not in bits:
            bits.append(c["url"])
        if c.get("page"): bits.append(f"p.{c['page']}")
        if c.get("section"): bits.append(c["section"])
        extra_lines.append(f"> _{c['quote'][:220]}_\n_Source: {' — '.join(bits)}_")

    inline_cite_md = ""
    if inline_fn_lines:
        inline_cite_md = "\n\n**Inline citations used in narrative:**\n\n" + "\n\n".join(inline_fn_lines)
        if extra_lines:
            inline_cite_md += "\n\n**Additional retrieved context (not directly cited above):**\n\n" + "\n\n".join(extra_lines)
    elif extra_lines:
        inline_cite_md = "\n\n**Additional retrieved context (not directly cited above):**\n\n" + "\n\n".join(extra_lines)

    cite_md = build_citation_evidence_by_intervention(ranked, context_chunks)
    if inline_cite_md:
        cite_md += inline_cite_md

    image_attached = bool(image_path and os.path.exists(image_path))
    vision_ok = bool(vision_desc and vision_desc.strip())

    if image_attached and vision_ok:
        showcase_md = (
            f"- **Image attached:** Yes — {os.path.basename(image_path)}\n"
            f"- **Vision summary:**\n\n> "
            + vision_desc.replace(chr(10), chr(10) + "> ")
        )
    elif image_attached and not vision_ok:
        err = vision_error or "no description returned (no specific error captured)"
        showcase_md = (
            f"- **Image attached:** Yes — {os.path.basename(image_path)}\n"
            f"- **Vision:** ⚠ **VISION CALL FAILED — interventions below are generic, not site-specific.**\n"
            f"- **Vision error:** `{err}`\n"
        )
    else:
        showcase_md = (
            "- **Image attached:** No\n"
            "- **Vision:** _text-only analysis._"
        )

    retrieval_rows = []
    for r in ranked:
        src  = r["intervention"].get("standard_cited", "") or ""
        status = r["intervention"].get("citation_status", "")
        if status == "verified_local_rag":
            citation_flag = "✓ Document"
        elif status == "verified_tavily":
            citation_flag = "✓ Web"
        elif src:
            citation_flag = "⚠ Unverified"
        else:
            citation_flag = "—"
        tavily_flag = "✅ Web" if status == "verified_tavily" else "—"
        retrieval_rows.append(
            f"| {r['intervention']['title'][:45]} | {r['intervention'].get('track','?')} | {citation_flag} | {tavily_flag} |"
        )

    tavily_used_queries = [
        f"- `{v}`: targeted post-intervention citation verification used Tavily"
        for v in (crag_verdicts or [])
        if "tavily" in str(v).lower()
    ]
    tavily_block = (
        "\n".join(tavily_used_queries) if tavily_used_queries
        else "_Tavily citation verification not triggered this run._"
    )

    retrieval_table = (
        "| Intervention | Track | Citation Source | Tavily Check |\n"
        "|---|---|---|---|\n"
        + "\n".join(retrieval_rows)
    ) if retrieval_rows else "_No retrieval data._"

    transparency_md = (
        f"### Retrieval Confidence\n\n"
        f"{retrieval_table}\n\n"
        f"**Citation legend:** ✓ Document-verified = claim traceable to local corpus document · "
        f"✓ Web-verified = local search was weak, web research confirmed · "
        f"⚠ Unverified (manual check required) = citation not found in corpus or web verification · "
        f"— = no standard cited\n\n"
        f"### Web Verification Checks\n\n"
        f"{tavily_block}"
    )

    osm_md = (osm_context or "").strip()
    current_knowledge_md = (
        f"## Current Knowledge (OpenStreetMap)\n\n{osm_md}\n\n---\n\n"
        if osm_md else
        "## Current Knowledge (OpenStreetMap)\n\n"
        "_No coordinate (lat/lon) supplied for this run — existing conditions are inferred "
        "from the image only. Provide `lat`/`lon` to pull live OSM corridor data._\n\n---\n\n"
    )

    alternatives_md = ""
    if design_space and design_space.get("markdown_table"):
        alternatives_md += design_space["markdown_table"] + "\n\n---\n\n"
    if design_alternatives:
        from dual_agents import format_alternatives_markdown
        alternatives_md += format_alternatives_markdown(
            design_alternatives, recommended_alternative_index or 0,
        )
        na_agents = [
            so.get("agent_id", "?")
            for so in (specialist_outputs or [])
            if so.get("relevance") == "not_applicable"
        ]
        if na_agents:
            alternatives_md += (
                "\n\n_Footnote: not applicable for this corridor — "
                + ", ".join(na_agents) + " (excluded from score tables)._"
            )

        if _is_oneway:
            _flagged_alts = []
            for _i, _alt in enumerate(design_alternatives):
                _xs_labels = [
                    (el.get("label") or "").lower()
                    for el in (_alt.get("cross_section") or [])
                    if isinstance(el, dict)
                ]
                _has_left_bike = any(
                    "left_protected_bike_lane" in lbl or "left_bike" in lbl
                    for lbl in _xs_labels
                )
                _desc = (_alt.get("description") or _alt.get("name") or f"Alternative {_i+1}").strip()
                _is_twoway_pbl = bool(re.search(r"two.?way\s*(protected)?\s*(bike|cycle|pbl)", _desc, re.I))
                if _has_left_bike and not _is_twoway_pbl:
                    _flagged_alts.append(f"Alternative {_i+1}")
            if _flagged_alts:
                alternatives_md += (
                    "\n\n> ⚠ **One-way road — bike lane review required:** "
                    + ", ".join(_flagged_alts)
                    + " include a `left_protected_bike_lane` on a confirmed one-way road. "
                    "A left-side unidirectional lane would run counter to traffic flow. "
                    "Convert to a **right-side lane only**, or redesign as a **two-way protected bike lane (2-way PBL, ≥10 ft)** "
                    "on one side with explicit bidirectional signage per NACTO."
                )

        alternatives_md = alternatives_md + "\n\n---\n\n"

    preamble = (
        f"## Image & Analysis Context\n\n"
        f"{showcase_md}\n\n"
        f"---\n\n"
        f"{current_knowledge_md}"
        f"{alternatives_md}"
        f"## Retrieval Transparency\n\n"
        f"{transparency_md}\n\n"
        f"---\n\n"
    )

    clean_arch_obs = _sanitize_for_pdf(format_architect_obs_as_text(architect_observations).strip() or "_(none generated)_")
    clean_arch_consensus = _sanitize_for_pdf(architect_consensus.strip() or "_(none generated)_")

    clean_arch_consensus = re.sub(
        r'(\• [^\n]+)\n\s*\•\s*\((scores[^\)]+)\)',
        r'\1 (\2)',
        clean_arch_consensus, flags=re.MULTILINE)
    
    clean_arch_consensus = re.sub(
        r'(?m)^(#{1,2})\s+(Synthesis|Hard Constraint|Key Trade.?off|Innovative Option[^\n]*|Emerging Mode[^\n]*|Recommendation|What.s missing)',
        r'### \2', clean_arch_consensus)

    _LEGACY_SECTION_PATTERNS = [
        re.compile(
            r"(?m)^#{1,3}\s+(?:7|8|9|10)\.\s+[^\n]+\n.*?(?=^#{1,3}\s+\d+\.\s+|\Z)",
            re.DOTALL,
        ),
        re.compile(
            r"(?m)^#{1,4}\s+(?:Proposed\s+)?Cross.Section\s+(?:Visualization|Diagram|Table)[^\n]*\n.*?(?=^#{1,3}\s|\Z)",
            re.DOTALL | re.IGNORECASE,
        ),
        re.compile(
            r"(?m)^#{2,3}\s+(?:Recommended\s+)?Interventions?\s*\n.*?(?=^#{2,3}\s|\Z)",
            re.DOTALL | re.IGNORECASE,
        ),
    ]
    for _pat in _LEGACY_SECTION_PATTERNS:
        _before = body
        body = _pat.sub("", body)
        if body != _before:
            print("  [ReportScrub] Stripped legacy/unexpected section from LLM body.")
    body = re.sub(r"\n{3,}", "\n\n", body).strip()

    post_persona_md = _build_post_persona_section(interventions)

    equity_md, body = _extract_equity_block(body)
    missing_md, body = _extract_whats_missing_block(body)

    green_note_md = ""
    if not _green_intervention_exists(interventions):
        green_note_md = (
            "\n\n> **Green infrastructure:** NOT_ASSESSED — no green/placemaking "
            "intervention (bioswale, permeable surface, street tree, canopy, rain "
            "garden, planter) was generated during ideation for this corridor.\n"
        )

    section5_md = _build_section5_md(
        clean_arch_consensus, equity_md, post_persona_md,
        interventions=interventions,
        ranked=ranked,
        confirmed_row_ft=_confirmed_row_ft,
        cross_section=cross_section,
    )

    section6_body = (missing_md.strip() if missing_md and missing_md.strip()
                     else "_No implementation-barrier analysis was generated._")
    section6_md = (
        "### What's Missing / Implementation Barriers\n\n"
        + section6_body
        + green_note_md
    )

    appendix = (
        f"\n\n---\n\n"
        f"## Appendix B — Multi-Stakeholder Evaluation Summary\n\n"
        f"{persona_matrix_md}\n\n"
        f"**Key:** One row per persona. Personas give qualitative current-vs-proposed feedback "
        f"(safety, comfort, willingness) — there are no numeric scores.\n\n"
        f"---\n\n"
        f"## Appendix C — Road Architect's Initial Observations\n\n"
        f"{clean_arch_obs}\n\n"
        f"---\n\n"
        f"## Appendix D — Individual Persona Voices & Detailed Rationales\n\n"
        f"{persona_md}\n\n"
        f"---\n\n"
        f"## Appendix E — Citation Evidence by Intervention\n\n"
        f"{cite_md}\n\n"
        f"---\n\n"
        f"## Appendix F — Generation Metadata (Technical)\n\n"
        f"**Analysis mode:** Three-track (Innovative / Transitional / Conventional)\n"
        f"**Query (system):** {query or '(empty)'}\n"
        f"**Generated:** {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S UTC')}\n"
        f"**Pipeline:** LangGraph (Qwen 72B + Gemini Flash 2.5 + GPT-4o Judge + 6 Personas)\n"
        f"**Vectorstore:** Qdrant (24 standards documents, 33,137 chunks)\n"
        f"**Note:** This section is internal only."
    )

    body_assembled = (
        body.strip()
        + "\n\n---\n\n" + section5_md
        + "\n\n" + section6_md
    )

    return preamble + body_assembled + appendix, ranked


def _build_full_md(query, report_text, ranked, vision_desc, image_path,
                   interventions, persona_evaluations, architect_obs,
                   architect_consensus, context_chunks,
                   design_alternatives=None, recommended_alternative_index=0,
                   osm_context="", hitl_cross_section=None,
                   specialist_outputs=None, architect_initial_recommendation="",
                   design_space=None, persona_matrix_md="",
                   persona_evaluations_current=None, persona_evaluations_by_tier=None,
                   recommendation_tracks_md=""):
    """Build canonical markdown — section order matches report_pdf/builder.py TOC.

    NOTE: architect_initial_recommendation is still accepted as a param (for
    backward compatibility with existing call sites that pass it) but is no
    longer used in the body — §4 "Initial Architect Recommendation" was
    removed per the architecture doc (node_architect no longer computes this
    value; see persona_nodes.py / recommendation_tracks.py for the full
    removal). persona_evaluations is ALSO still accepted/unused in the body
    for the same reason — it was the old single-pass matrix that §5 used to
    render; that's superseded by persona_evaluations_current (new §4) and
    persona_evaluations_by_tier (new §6). Left in the signature rather than
    removed since other call sites may still pass it positionally.
    """
    persona_evaluations_current = persona_evaluations_current or {}
    persona_evaluations_by_tier = persona_evaluations_by_tier or {}
    parts = ["# COMPLETE STREETS ADVISORY REPORT\n"]

    # §1 Vision Description
    if vision_desc and vision_desc.strip():
        parts.append("## 1. Vision Description\n")
        if image_path:
            parts.append(f"**Image:** {os.path.basename(image_path)}\n")
        # Strip all pipeline-internal annotation blocks before writing to the report.
        # strip_hitl_correction_leaks covers HITL markers, [VISION STATED ... OVERRIDDEN
        # BY OSM: ...] inline brackets, and [DIRECTION CONFLICT] blocks.
        # The OSM override block (everything from the marker to end-sentinel) is also
        # removed since it is a prompt-injection block, not client-facing prose.
        from dual_report.helpers import strip_hitl_correction_leaks as _strip_leaks
        _clean_vision = vision_desc.strip()
        _clean_vision = re.sub(
            r"\n*\[OSM AUTHORITATIVE OVERRIDE[^\]]*\].*?\[END OSM OVERRIDE[^\]]*\]",
            "",
            _clean_vision,
            flags=re.DOTALL | re.I,
        )
        _clean_vision = _strip_leaks(_clean_vision)
        parts.append(_clean_vision)
        parts.append("\n\n---\n")

    # §2 Current Knowledge (OSM)
    if osm_context and osm_context.strip():
        parts.append("## 2. Current Knowledge (OpenStreetMap)\n")
        parts.append(osm_context.strip())
        parts.append("\n\n---\n")

    if hitl_cross_section and hitl_cross_section.get("elements"):
        elements = hitl_cross_section["elements"]
        total_ft = sum(e.get("width_ft", 0) for e in elements)
        oneway_label = "ONE-WAY" if hitl_cross_section.get("oneway") else "two-way"
        parts.append(f"### Confirmed Cross-Section ({oneway_label}, {total_ft:.1f} ft ROW)\n")
        parts.append("| Element | Width (ft) | Source |")
        parts.append("|---|---|---|")
        for e in elements:
            parts.append(
                f"| {e.get('label','?')} | {float(e.get('width_ft',0)):.1f} | {e.get('source','?')} |"
            )
        parts.append("\n\n---\n")

    # §3 Identified Issues
    _architect_obs_text = format_architect_obs_as_text(architect_obs)
    if _architect_obs_text and _architect_obs_text.strip() and _architect_obs_text != "(no issues identified)":
        parts.append("## 3. Identified Issues\n")
        parts.append(_architect_obs_text.strip())
        parts.append("\n\n---\n")

    # §4 Persona Evaluations — CURRENT CONDITIONS (Pass A)
    # ASSUMPTION (flagged for review): renders persona_evaluations_current
    # (doc Phase 3) as a simple table — current_safety/comfort/willingness +
    # key_concern, full text, no H/M/L (this section predates any design, so
    # there's no "proposed" axis to bucket). Built standalone rather than via
    # _build_consolidated_persona_matrix (schematic.py, not reviewed) since
    # that function's signature is built around interventions + design
    # alternatives, neither of which exist at this point in the report.
    if persona_evaluations_current:
        parts.append("## 4. Persona Evaluations — Current Conditions\n")
        parts.append(
            "_How each persona experiences this street as it exists today, "
            "before any design changes are proposed._\n"
        )
        for _pname, _peval in persona_evaluations_current.items():
            _label = (_pname or "?").replace("_", " ")
            parts.append(f"**{_label}**\n")
            for _field, _heading in (
                ("current_safety", "Safety"),
                ("current_comfort", "Comfort"),
                ("current_willingness", "Willingness to use"),
            ):
                _val = (_peval.get(_field) or "").strip()
                if _val:
                    parts.append(f"- *{_heading}:* {_val}")
            _kc = (_peval.get("key_concern") or "").strip()
            if _kc and _kc != "Not assessed.":
                parts.append(f"- *Key concern:* {_kc}")
            parts.append("")
        parts.append("\n---\n")

    # §5 Design Alternatives — STAYS NEUTRAL (no recommended marker, per
    # explicit user direction). Previously added a 3-column H/M/L dot grid
    # per persona per metric, sourced from alt["persona_evaluations"][persona]
    # ["proposed_*_hml"]. Those fields are gone (removed per explicit
    # decision — track scoring never read them, replaced with a single
    # max-5-sentence "persona_thoughts" synthesis instead). The dot grid is
    # replaced with a one-column persona_thoughts table below.
    if design_alternatives or (design_space and design_space.get("markdown_table")):
        parts.append("## 5. Design Alternatives\n")
        if design_space and design_space.get("markdown_table"):
            parts.append(design_space["markdown_table"].strip())
            parts.append("")
        if design_alternatives:
            from dual_agents import format_alternatives_markdown
            try:
                parts.append(format_alternatives_markdown(
                    design_alternatives,
                    recommended_alternative_index or 0,
                ))
            except Exception as _alt_err:
                parts.append(f"_(Error rendering alternatives: {_alt_err})_")
            # Persona-thoughts table — appended per alt, separate from
            # format_alternatives_markdown (schematic/formatter internals not
            # reviewed) so this doesn't risk depending on that function's
            # output format matching what's expected here.
            for _i, _alt in enumerate(design_alternatives):
                _alt_evals = _alt.get("persona_evaluations") or {}
                _rows = []
                for _pname, _pe in _alt_evals.items():
                    _thoughts = (_pe.get("persona_thoughts") or "").strip()
                    if not _thoughts or _thoughts == "Not assessed.":
                        _thoughts = "— n/a"
                    _rows.append((_pname.replace("_", " "), _thoughts))
                if _rows:
                    parts.append(f"\n**{_alt.get('name', f'Alternative {_i+1}')} — persona reactions at a glance**\n")
                    parts.append("| Persona | Reaction to this alternative |")
                    parts.append("|---|---|")
                    for _pname, _thoughts in _rows:
                        parts.append(f"| {_pname} | {_thoughts} |")
                    parts.append("")
        parts.append("\n---\n")

    # §6 Recommended Tracks — the ONLY place tiers are highlighted (per
    # explicit user direction; §5 above stays neutral). Full LLM persona
    # narratives per track from persona_evaluations_by_tier (doc Phase 8 /
    # Pass B), which already exists only for the 3 selected
    # conventional/transitional/innovative tier alts.
    if recommendation_tracks_md and recommendation_tracks_md.strip():
        parts.append("## 6. Recommended Tracks\n")
        parts.append(recommendation_tracks_md.strip())
        parts.append("\n")
        if persona_evaluations_by_tier:
            for _tier_name in ("conventional", "transitional", "innovative"):
                _tier_evals = persona_evaluations_by_tier.get(_tier_name)
                if not _tier_evals:
                    continue
                parts.append(f"### Persona reactions — {_tier_name.capitalize()} track\n")
                for _pname, _peval in _tier_evals.items():
                    _label = (_pname or "?").replace("_", " ")
                    parts.append(f"**{_label}**\n")
                    for _field, _heading in (
                        ("proposed_safety", "Safety"),
                        ("proposed_comfort", "Comfort"),
                        ("proposed_willingness", "Willingness to use"),
                    ):
                        _val = (_peval.get(_field) or "").strip()
                        if _val:
                            parts.append(f"- *{_heading}:* {_val}")
                    _kc = (_peval.get("key_concern") or "").strip()
                    if _kc and _kc != "Not assessed.":
                        parts.append(f"- *Key concern:* {_kc}")
                    parts.append("")
        parts.append("\n---\n")

    # §7+ narrative body (standards, architect final rec, appendices from synthesize_report)
    body = report_text
    body = re.sub(
        r"## Image & Analysis Context.*?(?=\n---\n)",
        "",
        body,
        flags=re.DOTALL,
    ).lstrip("\n")
    body = re.sub(
        r"## Current Knowledge \(OpenStreetMap\).*?(?=## Retrieval Transparency)",
        "",
        body,
        flags=re.DOTALL,
    ).lstrip("\n")
    body = re.sub(
        r"## 3\. Ranked Intervention Table.*?(?=##|\Z)",
        "",
        body,
        flags=re.DOTALL,
    ).lstrip("\n")

    parts.append(body.strip())

    return "\n".join(parts)


def save_report(query, report_text, ranked, run_log,
                vision_desc="", image_path=None, image_paths=None,
                interventions=None, persona_scores=None,
                persona_evaluations=None,
                architect_obs="", architect_consensus="",
                context_chunks=None, osm_context="",
                design_alternatives=None, recommended_alternative_index=0,
                specialist_outputs=None,
                architect_initial_recommendation="",
                hitl_cross_section=None,
                design_space=None,
                recommendation_tracks=None,
                persona_evaluations_current=None,
                persona_evaluations_by_tier=None):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    lpath = f"{os.environ.get('CRAG_ROOT','.')}/logs/run_{ts}.json"

    # ASSUMPTION (flagged for review): recommendation_tracks is a dict (the
    # same _tracks_result shape persona_nodes.py already converts via
    # format_recommendation_tracks_markdown for its own report_text). It was
    # previously passed to build_pdf only, never rendered into the markdown
    # report here — converting it here too so §6 "Recommended Tracks" (new
    # numbering, per user decision) has real content in the .md output, not
    # just the PDF.
    _tracks_md = ""
    if recommendation_tracks:
        try:
            from dual_agents.recommendation_tracks import format_recommendation_tracks_markdown
            _tracks_md = format_recommendation_tracks_markdown(recommendation_tracks)
        except Exception as _tracks_err:
            _tracks_md = f"_(Error rendering recommendation tracks: {_tracks_err})_"

    rpath_md = f"{os.environ.get('CRAG_ROOT','.')}/outputs/report_{ts}.md"
    full_md = _build_full_md(
        query, report_text, ranked, vision_desc, image_path,
        interventions, persona_evaluations, architect_obs,
        architect_consensus, context_chunks,
        design_alternatives=design_alternatives or [],
        recommended_alternative_index=recommended_alternative_index or 0,
        osm_context=osm_context,
        hitl_cross_section=hitl_cross_section,
        specialist_outputs=specialist_outputs or [],
        architect_initial_recommendation=architect_initial_recommendation or "",
        design_space=design_space or {},
        persona_evaluations_current=persona_evaluations_current or {},
        persona_evaluations_by_tier=persona_evaluations_by_tier or {},
        recommendation_tracks_md=_tracks_md,
    )
    with open(rpath_md, "w") as f:
        f.write(full_md)

    rpath_pdf = None
    try:
        import sys
        sys.modules.pop("report_pdf", None)
        from report_pdf import build_pdf

        _equity_md = ""
        _eq_m = re.search(
            r"(?ms)^\s*#{2,4}\s*Complete Streets Vision\s*&?\s*Equity Highlights\s*\n(.*?)(?=^\s*#{1,4}\s+\S|\Z)",
            report_text or "",
        )
        if _eq_m:
            _equity_md = _eq_m.group(1).strip()

        _missing_md = ""
        _mi_m = re.search(
            r"(?ms)^\s*#{1,3}\s*(?:\d+\.\s*)?What.?s Missing[^\n]*\n(.*?)(?=^\s*#{1,3}\s+\S|\Z)",
            report_text or "",
        )
        if _mi_m:
            _missing_md = _mi_m.group(1).strip()

        # ── Appendix extraction (P0-5 fix) ──────────────────────────────────
        # synthesize_report() bakes Appendices B-F directly into the returned
        # markdown string (see the `appendix = (...)` block, ~line 545 above)
        # rather than returning them as separate values. build_pdf() lives in
        # a different function (report_pdf/builder.py) that never received
        # this content at all -- it was never "dropped by a dedup regression"
        # as first suspected; it was simply never wired through in the first
        # place. Fix follows the exact extraction pattern already used above
        # for _equity_md/_missing_md: pull each appendix back out of the
        # already-assembled report_text via regex, then pass it through to
        # build_pdf as a first-class parameter instead of leaving it stranded
        # in a markdown string build_pdf never sees.
        def _extract_appendix(label, text):
            m = re.search(
                rf"(?ms)^\s*#{{1,3}}\s*Appendix\s+{label}\b[^\n]*\n(.*?)"
                rf"(?=^\s*#{{1,3}}\s*Appendix\s|\Z)",
                text or "",
            )
            return m.group(1).strip() if m else ""

        _appendix_b_md = _extract_appendix("B", report_text)
        _appendix_c_md = _extract_appendix("C", report_text)
        _appendix_d_md = _extract_appendix("D", report_text)
        _appendix_e_md = _extract_appendix("E", report_text)
        _appendix_f_md = _extract_appendix("F", report_text)
        _missing_appendices = [
            lbl for lbl, val in (
                ("B", _appendix_b_md), ("C", _appendix_c_md), ("D", _appendix_d_md),
                ("E", _appendix_e_md), ("F", _appendix_f_md),
            ) if not val
        ]
        if _missing_appendices:
            # Loud-failure-over-silent-masking: if synthesize_report's markdown
            # shape ever changes and an appendix stops matching, this must be
            # visible in logs immediately, not discovered by a human diffing
            # PDF page counts again.
            print(f"  [PDF] \u26a0 Appendix extraction found no content for: "
                  f"{', '.join(_missing_appendices)} — check synthesize_report's "
                  f"appendix header format hasn't drifted from the regex above.")

        _resolved_image_paths = image_paths or ([image_path] if image_path else [])

        rpath_pdf = f"{os.environ.get('CRAG_ROOT','.')}/outputs/report_{ts}.pdf"
        build_pdf(
            output_path=rpath_pdf,
            query=query,
            interventions=interventions or [],
            persona_scores=persona_scores or {},
            persona_evaluations=persona_evaluations or {},
            ranked=ranked,
            architect_obs=architect_obs,
            architect_consensus=architect_consensus,
            context_chunks=context_chunks or [],
            vision_desc=vision_desc,
            image_paths=_resolved_image_paths,
            equity_md=_equity_md,
            whats_missing_md=_missing_md,
            osm_context=osm_context,
            design_alternatives=design_alternatives or [],
            recommended_alternative_index=recommended_alternative_index or 0,
            architect_initial_recommendation=architect_initial_recommendation or "",
            hitl_cross_section=hitl_cross_section or None,
            design_space=design_space or {},
            recommendation_tracks=recommendation_tracks,
            persona_evaluations_current=persona_evaluations_current,
            persona_evaluations_by_tier=persona_evaluations_by_tier,
            appendix_b_md=_appendix_b_md,
            appendix_c_md=_appendix_c_md,
            appendix_d_md=_appendix_d_md,
            appendix_e_md=_appendix_e_md,
            appendix_f_md=_appendix_f_md,
        )
    except ModuleNotFoundError as e:
        print(f"[PDF] Skipped — required module missing: {e}. Install with: pip install reportlab")
        rpath_pdf = None
    except Exception as _pdf_err:
        print(f"[PDF] Could not generate PDF: {_pdf_err}")
        traceback.print_exc()
        rpath_pdf = None

    with open(lpath, "w") as f:
        json.dump({"timestamp": ts, "query": query, "ranked": [{"title": r["intervention"]["title"], "priority": r.get("intervention_priority"), "track": r["intervention"].get("track")} for r in ranked], "run_log": run_log}, f, indent=2)

    print(f"MD  backup : {rpath_md}")
    return rpath_pdf or rpath_md


def score_report_faithfulness(query, report_text, context_chunks):
    try:
        from deepeval.metrics import FaithfulnessMetric
        from deepeval.test_case import LLMTestCase
        test_case = LLMTestCase(input=query, actual_output=report_text[:3000], retrieval_context=[c.page_content for c, _ in context_chunks[:8]])
        metric = FaithfulnessMetric(threshold=0.7, model="gpt-4o-mini", include_reason=True)
        metric.measure(test_case)
        return metric.score, getattr(metric, "reason", None)
    except Exception as e:
        return None, f"DeepEval skipped: {e}"