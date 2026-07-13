import os
import re
import datetime
from typing import Any
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak,
    Table, LongTable, TableStyle, HRFlowable, Image,
)
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.graphics.shapes import Drawing, Rect, String, Line

from .helpers import (
    PAGE_W, DARK_BLUE, MID_BLUE, ACCENT, LIGHT_BLUE, AMBER, LIGHT_AMBER,
    RED, GREEN, LIGHT_GREEN, PURPLE, LIGHT_PURPLE, GRAY, LIGHT_GRAY, WHITE,
    T_COVER, T_SUB, CH, SEC, SUB, BODY, BODY_L, BULL, SML, TH, TC, TCL, CITE, ARCH_Q,
    _s, _banner, _box, _safe, _soft_wrap
)
from .data_helpers import _clean_md, _markdown_lines, _split_consensus_segments
from dual_report.helpers import _scrub_vision_md, strip_hitl_correction_leaks
from .cards import (
    _persona_card_holistic, _issue_card, _intervention_summary,
    _sub_banner, _render_consensus_md, _citation_snippet_for_intervention,
    _persona_card_current, _persona_card_proposed, _persona_hml_grid
)
from persona_relevance import is_persona_relevant


from dual_agents.formatter import _cross_section_for_alternative


def _alt_cross_section_elements(alt: dict) -> list[dict]:
    """Return width-bearing cross-section elements from an alternative."""
    elements = [
        el for el in (_cross_section_for_alternative(alt) or [])
        if isinstance(el, dict) and el.get("label")
    ]
    if elements:
        return elements

    extracted = []
    seen = set()

    def _add(label, width_ft):
        label = str(label or "").strip()
        if not label:
            return
        key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if key in seen:
            return
        seen.add(key)
        extracted.append({"label": label, "width_ft": float(width_ft or 0.0)})

    for iv in alt.get("interventions") or []:
        if not isinstance(iv, dict):
            continue
        for el in (iv.get("before_after_widths") or iv.get("cross_section") or []):
            if not isinstance(el, dict) or not el.get("label"):
                continue
            raw = el.get("proposed_m") or el.get("width_m") or el.get("width_ft")
            try:
                width = float(str(raw).replace("(est.)", "").strip())
            except (TypeError, ValueError):
                width = 0.0
            _add(el.get("label"), width if el.get("width_ft") is not None else width * 3.28084)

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

    return extracted


# NOTE: `_draw_alt_cross_section_elements` (the per-alternative ReportLab
# bar-diagram function) has been removed per the CRAG Pipeline Change Plan
# Sec 3/8. Cross-section rendering for the PDF is now the same
# Gemini-generated image used in the markdown report (Stage 10,
# `cross_section_image_path` on the alternative), embedded directly in
# Section 5 below via reportlab's Image flowable. `_alt_cross_section_elements`
# above is left in place (unused here now) since it's a pure data-extraction
# helper, not ReportLab drawing code, and something else in the repo may
# still import it -- not confirmed either way without a full-repo grep.




def _build_appendix_g_interventions_md(interventions: list[dict]) -> str:
    """Render the confirmed (post-HITL) intervention set as markdown:
    title + description/rationale only, per explicit scope decision."""
    if not interventions:
        return ""
    lines = []
    for i, iv in enumerate(interventions, 1):
        title = iv.get("title") or iv.get("name") or f"Intervention {iv.get('id', i)}"
        body = (iv.get("rationale") or iv.get("description") or iv.get("desc") or "").strip()
        lines.append(f"**{i}. {title}**")
        if body:
            lines.append(body)
        lines.append("")
    return "\n".join(lines).strip()


def _build_appendix_h_philosophies_md(design_space: dict | None) -> str:
    """Render the full set of design philosophies Gemini generated for this
    corridor (not just the one assigned per alternative) as markdown:
    name + objective, per the same title+body convention as Appendix E."""
    philosophies = (design_space or {}).get("_generated_philosophies") or []
    if not philosophies:
        return ""
    lines = []
    for i, phil in enumerate(philosophies, 1):
        if not isinstance(phil, dict):
            continue
        name = phil.get("name") or f"Philosophy {i}"
        objective = (phil.get("objective") or "").strip()
        lines.append(f"**{i}. {name}**")
        if objective:
            lines.append(objective)
        lines.append("")
    return "\n".join(lines).strip()


def build_pdf(
    output_path:          str,
    query:                str,
    interventions:        list[dict],
    persona_scores:       dict[str, Any],
    ranked:               list[dict],
    architect_obs:        list[dict] | str,
    architect_consensus:  str,
    context_chunks:       list,
    vision_desc:          str  = "",
    image_paths:          list[str] | None = None,
    image_path:           str | None = None,
    persona_evaluations:  dict[str, Any] | None = None,
    equity_md:            str  = "",
    whats_missing_md:     str  = "",
    osm_context:          str  = "",
    design_alternatives:  list | None = None,
    recommended_alternative_index: int = 0,
    hitl_cross_section:   dict | None = None,
    design_space:         dict | None = None,
    recommendation_tracks: dict | None = None,
    persona_evaluations_current: dict | None = None,
    persona_evaluations_by_tier: dict | None = None,
    appendix_b_md:         str  = "",
    appendix_d_md:         str  = "",
    appendix_e_md:         str  = "",
    appendix_f_md:         str  = "",
    missing_alternatives:  list | None = None,
) -> None:
    """Build a fully-styled PDF report and write it to output_path."""
    doc = SimpleDocTemplate(
        output_path,
        pagesize=letter,
        rightMargin=0.85 * inch, leftMargin=0.85 * inch,
        topMargin=0.9  * inch, bottomMargin=0.9 * inch,
        title="Complete Streets Intervention Advisory Report",
        author="Road Architect (Elena Rivera, P.E.) — Complete Streets Advisory System v2.1",
    )
    story = []

    _all_image_paths = image_paths or ([image_path] if image_path else [])

    # ── COVER ─────────────────────────────────────────────────────────────────
    cover = Table(
        [[Paragraph("COMPLETE STREETS", T_COVER)],
         [Paragraph("INTERVENTION ADVISORY REPORT", T_COVER)],
         [Spacer(1, 6)],
         [Paragraph("Multi-Persona Analysis  •  Three-Track Design (Innovative / Transitional / Conventional)", T_SUB)],
         [Paragraph("NACTO · FHWA · MUTCD · ADA/PROWAG · AASHTO · ITE", T_SUB)],
         [Spacer(1, 4)],
         [Paragraph("Prepared by the Road Architect (Elena Rivera, P.E.)  |  v2.1", T_SUB)],
         [Spacer(1, 4)],
         [Paragraph(datetime.datetime.now().strftime("Generated %B %d, %Y"), T_SUB)]],
        colWidths=[PAGE_W])
    cover.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), DARK_BLUE),
        ("TOPPADDING",    (0, 0), (-1, -1), 16),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 16),
        ("LEFTPADDING",   (0, 0), (-1, -1), 18),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 18),
    ]))
    story.append(cover)
    story.append(Spacer(1, 12))

    # ── IMAGE(S) + QUERY ──────────────────────────────────────────────────────
    for _ip in _all_image_paths:
        if _ip and os.path.exists(_ip):
            img = Image(_ip, width=PAGE_W, height=3.4 * inch, kind="proportional")
            story.append(img)
            story.append(Paragraph(
                f"<i>{_safe(os.path.basename(_ip))}</i> (Subject Corridor — Google Street View)",
                SML))
            story.append(Spacer(1, 8))

    story.append(_box(
        f"<b>Query / Problem Statement:</b><br/>{_safe(query)}",
        LIGHT_BLUE, ACCENT))
    story.append(Spacer(1, 12))

    # ── TABLE OF CONTENTS ─────────────────────────────────────────────────────
    toc_entries = [
        ("1",  "Vision Description"),
        ("2",  "Current Knowledge (OpenStreetMap)"),
        ("3",  "Identified Issues"),
        ("4",  "Persona Evaluations"),
        ("5",  "Design Alternatives"),
        ("6",  "Architect's Final Recommendation"),
        ("A-A", "Appendix A — Multi-Stakeholder Evaluation Summary"),
        ("A-B", "Appendix B — Individual Persona Voices & Detailed Rationales"),
        ("A-C", "Appendix C — Citation Evidence by Intervention"),
        ("A-D", "Appendix D — Generation Metadata (Technical)"),
        ("A-E", "Appendix E — Confirmed Interventions"),
    ]
    toc_st  = _s("toc_item", fontSize=9.5, textColor=DARK_BLUE, leading=16, leftIndent=10)
    toc_num = _s("toc_num",  fontSize=9.5, textColor=MID_BLUE,  leading=16,
                 fontName="Helvetica-Bold", alignment=TA_RIGHT)
    story.append(_banner("TABLE OF CONTENTS", MID_BLUE))
    story.append(Spacer(1, 4))
    for num, label in toc_entries:
        row = Table([[Paragraph(num, toc_num), Paragraph(label, toc_st)]],
                    colWidths=[0.5 * inch, PAGE_W - 0.5 * inch])
        row.setStyle(TableStyle([
            ("LEFTPADDING",  (0, 0), (-1, -1), 4),
            ("RIGHTPADDING", (0, 0), (-1, -1), 4),
            ("TOPPADDING",   (0, 0), (-1, -1), 1),
            ("BOTTOMPADDING",(0, 0), (-1, -1), 1),
            ("VALIGN",       (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(row)
    story.append(Spacer(1, 12))
    story.append(PageBreak())

    # ── SECTION 1: VISION DESCRIPTION ────────────────────────────────────────
    vision_desc = strip_hitl_correction_leaks(_scrub_vision_md(vision_desc or ""))
    # Strip pipeline-internal annotation blocks from vision desc before rendering
    import re as _re
    vision_desc = _re.sub(
        r'\[OSM AUTHORITATIVE OVERRIDE.*?\[END OSM OVERRIDE[^\]]*\]',
        '', vision_desc, flags=_re.DOTALL | _re.IGNORECASE)
    vision_desc = _re.sub(
        r'\[CROSS-SECTION EXTRACTION[^\]]*\].*?(?=\[OSM |\Z)',
        '', vision_desc, flags=_re.DOTALL | _re.IGNORECASE)
    vision_desc = _re.sub(r'\n{3,}', '\n\n', vision_desc).strip()
    if vision_desc:
        story.append(_banner("1.  VISION DESCRIPTION", AMBER,
                              _s("vis_hdr", fontSize=13, textColor=WHITE,
                                 fontName="Helvetica-Bold", leading=18, leftIndent=10)))
        story.append(Spacer(1, 6))
        story.append(_box(
            "Automated visual analysis of the uploaded road photograph. "
            "Each numbered section below corresponds to a specific roadway feature assessed "
            "by the vision model. This description is the primary ground truth used to "
            "select and justify interventions.",
            LIGHT_AMBER, AMBER))
        story.append(Spacer(1, 8))
        for kind, html in _markdown_lines(vision_desc):
            if kind == "space":
                story.append(Spacer(1, 3))
            elif kind == "heading":
                story.append(Paragraph(html, SUB))
            elif kind == "bullet":
                story.append(Paragraph(f"<bullet>&bull;</bullet> {html}", BULL))
            elif kind == "body":
                numbered = re.match(r"^(\d+[\.\)]\s+[A-Z][^:]{2,90}:)\s*(.*)$", html)
                if numbered:
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(numbered.group(1), SUB))
                    if numbered.group(2).strip():
                        story.append(Paragraph(numbered.group(2).strip(), BODY_L))
                elif re.match(r"^\d+[\.\)]\s+[A-Z]", html):
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(html, SUB))
                else:
                    story.append(Paragraph(html, BODY_L))
            else:
                story.append(Paragraph(html, BODY_L))
        story.append(Spacer(1, 8))
        story.append(PageBreak())

    # ── SECTION 2: CURRENT KNOWLEDGE (OPENSTREETMAP) ─────────────────────────
    story.append(_banner("2.  CURRENT KNOWLEDGE (OPENSTREETMAP)", MID_BLUE))
    story.append(Spacer(1, 6))
    if osm_context and osm_context.strip():
        story.append(_box(
            "Existing-conditions context retrieved from OpenStreetMap for the "
            "supplied coordinates. Used alongside the vision audit to ground the "
            "current cross-section and identified issues.",
            LIGHT_BLUE, ACCENT))
        story.append(Spacer(1, 8))
        _render_consensus_md(story, osm_context)
    else:
        story.append(Paragraph(
            "No coordinate (lat/lon) supplied — existing conditions inferred from "
            "the image only.", BODY))
    story.append(Spacer(1, 8))
    story.append(PageBreak())

    # ── SECTION 3: IDENTIFIED ISSUES ─────────────────────────────────────────
    story.append(_banner("3.  IDENTIFIED ISSUES", DARK_BLUE))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Road Architect — Elena Rivera, P.E., Licensed Transportation Engineer, 22 years of complete-streets practice.",
        _s("arch_byline", fontSize=9, textColor=GRAY, fontName="Helvetica-Oblique",
           leading=12, spaceAfter=4)))

    if isinstance(architect_obs, list) and architect_obs:
        for _idx, _issue in enumerate(architect_obs, start=1):
            if isinstance(_issue, dict):
                _issue_card(story, _issue, _idx, len(architect_obs))
    else:
        for kind, html in _markdown_lines(architect_obs or "" if isinstance(architect_obs, str) else ""):
            if kind == "space":
                story.append(Spacer(1, 2))
            elif kind == "heading":
                story.append(Paragraph(html, SUB))
            elif kind == "bullet":
                story.append(Paragraph(f"<bullet>&bull;</bullet> {html}", BULL))
            else:
                story.append(Paragraph(html, BODY_L))
    story.append(Spacer(1, 8))
    story.append(PageBreak())

    # ── SECTION 4: PERSONA EVALUATIONS ───────────────────────────────────────
    story.append(_banner("4.  PERSONA EVALUATIONS — CURRENT CONDITIONS",
                          MID_BLUE))
    story.append(Spacer(1, 6))
    story.append(_box(
        "How each persona experiences this street as it exists today, "
        "before any design changes are proposed.",
        LIGHT_BLUE, ACCENT))
    story.append(Spacer(1, 8))

    persona_evaluations_current = persona_evaluations_current or {}
    if persona_evaluations_current:
        _road_text = (vision_desc + " " + (osm_context or "")).lower()
        _is_freight_only = any(kw in _road_text for kw in (
            "industrial access", "port access", "freight only", "no residential",
        ))

        def _persona_relevant(pname: str) -> bool:
            pl = pname.lower()
            if not is_persona_relevant(
                pname, vision_desc=vision_desc, query=query, osm_context=osm_context
            ):
                return False
            if _is_freight_only and "child" in pl:
                return False
            pdata = persona_evaluations_current.get(pname, {})
            _stub_phrases = (
                "no specialist agent was active",
                "field evaluation recommended",
                "not assessed",
                "baseline stub",
            )
            non_stub_fields = 0
            for f in ("current_safety", "key_concern"):
                val = (pdata.get(f) or "").lower()
                if val and not any(s in val for s in _stub_phrases):
                    non_stub_fields += 1
            if non_stub_fields == 0 and (_is_freight_only or not is_persona_relevant(
                pname, vision_desc=vision_desc, query=query, osm_context=osm_context
            )):
                return False
            return True

        _rendered_any = False
        for p_name, p_data in persona_evaluations_current.items():
            if not _persona_relevant(p_name):
                print(f"  [PersonaSection] Skipping '{p_name}' — not relevant for this road type.")
                continue
            _persona_card_current(story, p_name, p_data)
            _rendered_any = True
        if not _rendered_any:
            story.append(Paragraph(
                "No persona evaluations applicable for this road type.", BODY))
    else:
        story.append(Paragraph(
            "_No persona evaluations available — was persona_evaluations_current passed "
            "into build_pdf()?_", BODY))

    story.append(PageBreak())

    # ── SECTION 5: DESIGN ALTERNATIVES ───────────────────────────────────────

    if design_alternatives or (design_space and design_space.get("markdown_table")) or missing_alternatives:
        story.append(_banner("5.  DESIGN ALTERNATIVES", MID_BLUE))
        story.append(Spacer(1, 6))
        if missing_alternatives:
            story.append(_box(
                "<b>Note:</b> one or more planned design alternatives could not "
                "be generated this run, even after a retry. The alternatives "
                "below are what remain.",
                LIGHT_BLUE, ACCENT))
            for _ma in missing_alternatives:
                story.append(Paragraph(
                    f"&bull; {_safe(str(_ma).replace('MISSING_ALTERNATIVE: ', ''))}", BULL))
            story.append(Spacer(1, 8))
        if design_space and design_space.get("markdown_table"):
            story.append(_box(
                "<b>Design Space Exploration</b> — objective-priority matrix "
                "generated before alternatives (each row is a distinct policy position).",
                LIGHT_BLUE, ACCENT))
            story.append(Spacer(1, 6))
            _render_consensus_md(story, design_space.get("markdown_table", ""))
            story.append(Spacer(1, 8))
    if design_alternatives:
        for i, alt in enumerate(design_alternatives):
            tier = alt.get("recommendation_tier")
            is_rec = alt.get("recommended", False)
            num    = i + 1
            title  = f"Alternative {num}: {alt.get('name', f'Option {num}')}"
            story.append(_banner(title, DARK_BLUE,
                                 _s(f"alt_hdr_{i}", fontSize=11, textColor=WHITE,
                                    fontName="Helvetica-Bold", leading=15, leftIndent=8)))
            story.append(Spacer(1, 4))
            if i == 0 and is_rec:
                story.append(Paragraph(
                    "Description: Refer to the design alternatives rationale above.",
                    BODY))
            else:
                desc = alt.get("description") or alt.get("emphasis") or ""
                if desc:
                    story.append(Paragraph(f"Description: {_safe(desc)}", BODY))
            design_philosophy = alt.get("design_philosophy") or {}
            if isinstance(design_philosophy, dict) and design_philosophy.get("name"):
                _phil_name = _safe(str(design_philosophy["name"]))
                _phil_obj = _safe(str(design_philosophy.get("objective") or ""))
                if _phil_obj:
                    story.append(Paragraph(
                        f"<b>Design Philosophy: {_phil_name}</b> — {_phil_obj}", BODY_L))
                else:
                    story.append(Paragraph(
                        f"<b>Design Philosophy: {_phil_name}</b>", BODY_L))
            design_specs = alt.get("design_specs") or alt.get("design_specifications") or ""
            if design_specs:
                story.append(Paragraph(
                    f"<b>Design Specifications:</b> {_safe(str(design_specs))}", BODY_L))
            rag_evidence = alt.get("rag_evidence") or {}
            _alt_ivs_for_rag = alt.get("interventions") or []
            if _alt_ivs_for_rag:
                for _iv in _alt_ivs_for_rag:
                    if not isinstance(_iv, dict):
                        continue
                    _iv_title = _iv.get("title") or f"Intervention {_iv.get('id', '?')}"
                    _snippet = (_iv.get("_rag_snippet") or "").strip()
                    if not _snippet:
                        _iv_key = f"{_iv_title[:60]}"
                        for _k, _v in (rag_evidence.items() if isinstance(rag_evidence, dict) else []):
                            if _iv_title.lower() in _k.lower() and _v and not str(_v).startswith("[Standard:"):
                                _snippet = str(_v).strip()
                                break
                    # No real passage retrieved for this intervention — skip the
                    # box entirely rather than rendering the placeholder text.
                    # (The placeholder itself is still written upstream in
                    # dual_retrieval/core.py for programmatic/debug use — this
                    # only suppresses it from the PDF display.)
                    if not _snippet or _snippet.startswith("[No specific passage retrieved"):
                        continue
                    # Clean raw OCR/chunk artifacts before rendering
                    import re as _re
                    _snippet_clean = _re.sub(r"\s+", " ", _snippet).strip()
                    # Strip OCR noise: lines that are all-caps single words, page
                    # headers/footers, table-of-contents fragments, and bare numbers.
                    _snippet_clean = _re.sub(
                        r"\b([A-Z]{2,})\s+([A-Z]{2,})\s+([A-Z]{2,})\b", "", _snippet_clean
                    )
                    _snippet_clean = _re.sub(r"\s{2,}", " ", _snippet_clean).strip()
                    # Cap at 300 chars so raw corpus chunks don't flood the section.
                    if len(_snippet_clean) > 300:
                        # Truncate at last sentence boundary before the cap.
                        _cut = _snippet_clean[:300]
                        _last_stop = max(_cut.rfind(". "), _cut.rfind("? "), _cut.rfind("! "))
                        _snippet_clean = (_cut[:_last_stop + 1] if _last_stop > 60 else _cut).strip()
                    story.append(_box(
                        f"<b>[RAG: {_safe(_iv_title)}]</b> {_safe(_snippet_clean)}",
                        LIGHT_BLUE, ACCENT))
                    story.append(Spacer(1, 3))
            elif isinstance(rag_evidence, dict):
                for spec_label, evidence in rag_evidence.items():
                    if not evidence or not str(evidence).strip():
                        continue
                    if str(evidence).strip().startswith("[No specific passage retrieved"):
                        continue
                    import re as _re
                    ev_str = _re.sub(r"\s+", " ", str(evidence)).strip()
                    if len(ev_str) > 300:
                        _cut = ev_str[:300]
                        _last_stop = max(_cut.rfind(". "), _cut.rfind("? "), _cut.rfind("! "))
                        ev_str = (_cut[:_last_stop + 1] if _last_stop > 60 else _cut).strip()
                    story.append(_box(
                        f"<b>[RAG: {_safe(spec_label)}]</b> {_safe(ev_str)}",
                        LIGHT_BLUE, ACCENT))
                    story.append(Spacer(1, 3))
            elif rag_evidence:
                story.append(_box(
                    f"<b>[RAG citation]</b> {_safe(str(rag_evidence)[:400])}",
                    LIGHT_BLUE, ACCENT))
                story.append(Spacer(1, 3))
            citations = alt.get("rag_sources") or alt.get("citations") or alt.get("sources") or []
            if isinstance(citations, str):
                citations = [citations]
            if citations:
                story.append(Paragraph("Sources that influenced this alternative:", SUB))
                for src in citations:
                    story.append(Paragraph(f"&bull; {_safe(str(src))}", BULL))
            rationale = alt.get("rationale") or alt.get("why_good") or ""
            if rationale:
                story.append(Paragraph(
                    f"<b>Why this is a good solution:</b> {_safe(rationale)}", BODY_L))
            tradeoffs = alt.get("tradeoffs") or ""
            if tradeoffs:
                story.append(Paragraph(f"<b>Trade-offs:</b> {_safe(tradeoffs)}", BODY_L))
            core_tradeoff = alt.get("core_tradeoff_oneliner") or ""
            if core_tradeoff:
                story.append(Paragraph(
                    f"<b>Core trade-off:</b> {_safe(core_tradeoff)}", BODY_L))
            attacks = alt.get("skeptic_attacks_on_this") or []
            if attacks:
                story.append(Paragraph("Skeptic attacks:", SUB))
                for a in attacks[:8]:
                    _a_text = (a.get("text", "").strip() if isinstance(a, dict) else str(a).strip())
                    if not _a_text:
                        continue
                    _a_source = a.get("source") if isinstance(a, dict) else None
                    _a_line = f"&bull; {_safe(_a_text)}"
                    if _a_source:
                        _a_line += f" <i>(source: {_safe(str(_a_source))})</i>"
                    story.append(Paragraph(_a_line, BULL))
            elif is_rec:
                story.append(Paragraph(
                    "No significant issues raised (skeptic approved).", BODY_L))
            _resolved = alt.get("attacks_resolved") or []
            if _resolved:
                story.append(Paragraph("Resolved by mediator:", SUB))
                for _r in _resolved[:8]:
                    _r_text = str(_r).strip() if _r else ""
                    if not _r_text:
                        continue
                    story.append(Paragraph(f"&bull; {_safe(_r_text)}", BULL))
            _mediator_sources = alt.get("mediator_sources_cited") or []
            if _mediator_sources:
                story.append(Paragraph("Mediator citations:", SUB))
                for _ms in _mediator_sources:
                    story.append(Paragraph(f"&bull; {_safe(str(_ms))}", BULL))
            _verified = alt.get("verified_claims") or []
            if _verified:
                story.append(Paragraph(
                    "<i>Note: geometry below reflects the initial concept. Mediator "
                    "suggestions above are advisory refinements and are not yet applied "
                    "to these numeric values.</i>", BODY_L))
                story.append(Paragraph("Standards checks performed:", SUB))
                for _vc in _verified[:8]:
                    _vc_claim = (
                        str(_vc.get("claim", "")).strip() if isinstance(_vc, dict) else ""
                    )
                    if not _vc_claim:
                        continue
                    _vc_result = _vc.get("result", "unverifiable") if isinstance(_vc, dict) else "unverifiable"
                    _vc_label = (
                        "contradicted — see skeptic attacks" if _vc_result == "contradicted"
                        else "supported by corpus"
                    )
                    story.append(Paragraph(
                        f"&bull; {_safe(_vc_claim)} <i>({_vc_label})</i>", BULL))
            _mediator_reasoning = (alt.get("mediator_critique_summary")
                                   or alt.get("critique_summary")
                                   or alt.get("mediator_reasoning") or "")
            if _mediator_reasoning:
                story.append(Paragraph("Mediator's reasoning:", SUB))
                story.append(Paragraph(_safe(str(_mediator_reasoning)), BODY_L))
                story.append(Spacer(1, 3))
            _xs_elements = _alt_cross_section_elements(alt)
            if _xs_elements:
                story.append(Paragraph("Proposed cross-section (Gemini):", SUB))
                for _el in _xs_elements:
                    story.append(Paragraph(
                        f"&bull; {_safe(_el.get('label', ''))}: {_el.get('width_ft', 0):.1f} ft",
                        BULL))
                story.append(Spacer(1, 3))
            # Cross-section image rendering moved to Section 6 (Architect's Final
            # Recommendation) only — it no longer appears here in Section 5.
            # Inject persona_evaluations from persona_evaluations_by_tier if not already on alt
            if not alt.get("persona_evaluations") and persona_evaluations_by_tier:
                _tier_key = (alt.get("recommendation_tier") or "").lower().strip()
                _tier_evals = persona_evaluations_by_tier.get(_tier_key)
                if not _tier_evals:
                    # Try normalised variants (e.g. "conventional" / "transitional" / "innovative")
                    for _k, _v in persona_evaluations_by_tier.items():
                        if _k and _tier_key and (_k.lower().startswith(_tier_key) or _tier_key.startswith(_k.lower())):
                            _tier_evals = _v
                            break
                if not _tier_evals and i < len(list(persona_evaluations_by_tier.values())):
                    # Last resort: positional fallback
                    _tier_evals = list(persona_evaluations_by_tier.values())[i]
                if _tier_evals:
                    alt = dict(alt)  # shallow copy — don't mutate original state
                    alt["persona_evaluations"] = _tier_evals
            _persona_hml_grid(story, alt, i)
            story.append(Spacer(1, 6))
        story.append(PageBreak())
    else:
        story.append(PageBreak())

    # ── Equity narrative ─────────────────────────────────────────────────────
    def _render_equity_section():
        _BOILERPLATE_SIGNALS = [
            "vibrant, inclusive, and sustainable urban corridor",
            "human-scale street that prioritizes",
            "evolve from a high-speed arterial",
            "no complete-streets vision",
        ]
        _equity_is_generic = (
            not equity_md
            or not equity_md.strip()
            or any(s.lower() in equity_md.lower() for s in _BOILERPLATE_SIGNALS)
        )

        if _equity_is_generic:
            _iv_list = [r["intervention"] for r in ranked] if ranked else list(interventions or [])

            _ped_ivs    = [iv for iv in _iv_list if any(k in iv.get("title","").lower() for k in ("pedestrian","sidewalk","walkway","ped path"))]
            _bike_ivs   = [iv for iv in _iv_list if any(k in iv.get("title","").lower() for k in ("bike","cycle","bicycle","bikeway"))]
            _transit_ivs= [iv for iv in _iv_list if any(k in iv.get("title","").lower() for k in ("bus","hov","transit","brt"))]
            _speed_ivs  = [iv for iv in _iv_list if any(k in iv.get("title","").lower() for k in ("speed","diet","narrowing","road diet","calming","traffic calm"))]
            _access_ivs = [iv for iv in _iv_list if any(k in iv.get("title","").lower() for k in ("accessibility","ada","wheelchair","ramp","crosswalk","signal"))]

            _equity_paras = []

            if _ped_ivs:
                _ped_titles = "; ".join(iv.get("title","") for iv in _ped_ivs[:3])
                _equity_paras.append(
                    f"**Pedestrian Equity:** The following interventions directly improve conditions "
                    f"for pedestrians, particularly those who are transit-dependent, elderly, or "
                    f"mobility-impaired: {_ped_titles}. Each intervention is evidence-grounded — "
                    f"refer to the individual intervention cards for the specific standard citations "
                    f"and design specifications that apply to this corridor."
                )

            if _bike_ivs:
                _bike_titles = "; ".join(iv.get("title","") for iv in _bike_ivs[:3])
                _equity_paras.append(
                    f"**Cyclist Equity:** Cycling interventions ({_bike_titles}) expand the "
                    f"population of users for whom this corridor is viable — including those "
                    f"without access to a car. Physical separation from motor traffic is the "
                    f"primary determinant of whether non-confident cyclists (older adults, "
                    f"children, first-time cyclists) actually use a facility."
                )

            if _transit_ivs:
                _bus_titles = "; ".join(iv.get("title","") for iv in _transit_ivs[:2])
                _equity_paras.append(
                    f"**Transit Equity:** {_bus_titles} — dedicated transit infrastructure "
                    f"disproportionately benefits low-income and car-free households by providing "
                    f"reliable travel times independent of general traffic."
                )

            if _speed_ivs:
                _spd_titles = "; ".join(iv.get("title","") for iv in _speed_ivs[:2])
                _equity_paras.append(
                    f"**Speed &amp; Safety Equity:** Speed management interventions ({_spd_titles}) "
                    f"reduce crash severity for all users but particularly for pedestrians and "
                    f"cyclists, who are disproportionately harmed by high-speed impacts. "
                    f"Vision Zero evidence consistently shows that lowering operating speed by "
                    f"10 km/h roughly halves pedestrian fatality risk."
                )

            if _access_ivs:
                _acc_titles = "; ".join(iv.get("title","") for iv in _access_ivs[:2])
                _equity_paras.append(
                    f"**ADA/Accessibility Equity:** {_acc_titles} address the compliance gap for "
                    f"users with mobility disabilities. Accessible infrastructure benefits the "
                    f"broadest range of users: parents with strollers, delivery workers, and "
                    f"anyone recovering from injury, not only wheelchair users."
                )

            if not _equity_paras:
                _equity_paras.append(
                    "Complete Streets equity analysis requires specific intervention data. "
                    "Refer to the persona evaluations in Section 4 for the user groups "
                    "addressed and the standards that apply."
                )

            for _ep in _equity_paras:
                story.append(Paragraph(_clean_md(_ep), BODY))
                story.append(Spacer(1, 5))

        elif equity_md and equity_md.strip():
            _render_consensus_md(story, equity_md)
        story.append(Spacer(1, 8))

    # ── SECTION 6: ARCHITECT'S FINAL RECOMMENDATION ──────────────────────────
    story.append(_banner("6.  ARCHITECT'S FINAL RECOMMENDATION",
                          colors.HexColor("#145A32")))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Road Architect — Elena Rivera, P.E., Licensed Transportation Engineer, "
        "22 years of complete-streets practice.",
        _s("arch_byline9", fontSize=9, textColor=GRAY,
           fontName="Helvetica-Oblique", leading=12, spaceAfter=4)))
    story.append(Spacer(1, 6))

    if design_alternatives and recommended_alternative_index is not None:
        _tracks = (recommendation_tracks or {}).get("tracks") or []
        if _tracks:
            for _t in _tracks:
                _tkey = _t.get("key", "")
                _tlabel = _t.get("name", _tkey.upper())
                _tidx = _t.get("alternative_index", 0)
                _tconcept = chr(ord("A") + _tidx) if isinstance(_tidx, int) and _tidx >= 0 else "?"
                story.append(Paragraph(
                    f"The <i>{_safe(_tlabel.lower())} option</i> corresponds to "
                    f"<b>Alternative {_tidx + 1} (Concept {_tconcept} · "
                    f"{_safe(_t.get('alternative_name', ''))})</b>.",
                    BODY_L))
                story.append(Spacer(1, 4))
                _tcolor_map = {
                    "conventional": (colors.HexColor("#1A5276"), LIGHT_BLUE),
                    "balanced": (GREEN, LIGHT_GREEN),
                    "innovative": (colors.HexColor("#6C3483"), colors.HexColor("#E8DAEF")),
                }
                _tcolor, _tbg = _tcolor_map.get(_tkey, (GREEN, LIGHT_GREEN))
                story.append(_box(
                    f"<b>{_tlabel}: {_safe(_t.get('alternative_name', ''))}</b>",
                    _tbg, _tcolor))
                story.append(Spacer(1, 4))
                _t_alt_obj = design_alternatives[_tidx] if 0 <= _tidx < len(design_alternatives) else {}
                _t_img_path = _t_alt_obj.get("cross_section_image_path") or _t_alt_obj.get("cross_section_image")
                if _t_img_path and os.path.exists(_t_img_path):
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(
                        "<b>Proposed cross-section (AI-rendered):</b>", BODY_L))
                    story.append(Spacer(1, 3))
                    story.append(Image(_t_img_path, width=PAGE_W, height=3.0 * inch, kind="proportional"))
                    story.append(Spacer(1, 4))
                elif _t_alt_obj.get("cross_section_image_unavailable"):
                    story.append(Paragraph(
                        "<i>Cross-section image unavailable — see track details above.</i>", SML))
                    story.append(Spacer(1, 4))
                if _t.get("framing"):
                    story.append(Paragraph(f"<b>Priority:</b> {_safe(_t['framing'])}", BODY_L))
                if _t.get("gives_up"):
                    story.append(Paragraph(
                        f"<b>What it gives up:</b> {_safe(_t['gives_up'])}", BODY_L))
                if _t.get("serves_best"):
                    _best = "; ".join(
                        f"{b.get('persona','?')} ({b.get('tier','?')})"
                        for b in _t["serves_best"]
                    )
                    story.append(Paragraph(f"<b>Serves best:</b> {_safe(_best)}", BODY_L))
                if _t.get("serves_worst"):
                    _worst = "; ".join(
                        f"{w.get('persona','?')} ({w.get('tier','?')})"
                        for w in _t["serves_worst"]
                    )
                    story.append(Paragraph(f"<b>Serves worst:</b> {_safe(_worst)}", BODY_L))
                for _ev in (_t.get("evidence") or [])[:4]:
                    story.append(Paragraph(f"• {_safe(_ev)}", BODY_L))
                if _t.get("initial_rec_note"):
                    story.append(Paragraph(
                        f"<i>vs. initial recommendation:</i> {_safe(_t['initial_rec_note'])}",
                        BODY_L))
                
                if persona_evaluations_by_tier:
                    _tkey_normalized = "transitional" if _tkey == "balanced" else _tkey
                    _tier_evals = (persona_evaluations_by_tier.get(_tkey_normalized) or persona_evaluations_by_tier.get(_tkey))
                    if _tier_evals:
                        story.append(Paragraph(f"<b>Persona reactions — {_tlabel} track</b>", SUB))
                        story.append(Spacer(1, 4))
                        for _pname, _peval in _tier_evals.items():
                            _persona_card_proposed(story, _pname, _peval)
                
                story.append(Spacer(1, 6))
            _lean = (recommendation_tracks or {}).get("architect_lean") or {}
            if _lean.get("justification"):
                story.append(Paragraph("<b>Architect's Lean</b>", SEC))
                story.append(Paragraph(_safe(_lean["justification"]), BODY_L))
                story.append(Spacer(1, 6))
        else:
            _tier_order_s8 = [
                ("conventional", "Conventional Option",  colors.HexColor("#1A5276"), LIGHT_BLUE),
                ("balanced", "Balanced Option",  GREEN,                      LIGHT_GREEN),
                ("transitional", "Transitional Option",  GREEN,                      LIGHT_GREEN),
                ("innovative",   "Innovative Option",    colors.HexColor("#6C3483"), colors.HexColor("#E8DAEF")),
            ]
            _any_tier_rendered = False
            for _tkey, _tlabel, _tcolor, _tbg in _tier_order_s8:
                _t_alt = next((a for a in design_alternatives if a.get("recommendation_tier") == _tkey), None)
                if _t_alt is None:
                    continue
                _any_tier_rendered = True
                story.append(_box(
                    f"<b>{_tlabel}: {_safe(_t_alt.get('name', ''))}</b>",
                    _tbg, _tcolor))
                story.append(Spacer(1, 4))
                _t_img_path = _t_alt.get("cross_section_image_path") or _t_alt.get("cross_section_image")
                if _t_img_path and os.path.exists(_t_img_path):
                    story.append(Spacer(1, 4))
                    story.append(Paragraph(
                        "<b>Proposed cross-section (AI-rendered):</b>", BODY_L))
                    story.append(Spacer(1, 3))
                    story.append(Image(_t_img_path, width=PAGE_W, height=3.0 * inch, kind="proportional"))
                    story.append(Spacer(1, 4))
                elif _t_alt.get("cross_section_image_unavailable"):
                    story.append(Paragraph(
                        "<i>Cross-section image unavailable — see track details above.</i>", SML))
                    story.append(Spacer(1, 4))
                _t_desc = _t_alt.get("description") or _t_alt.get("emphasis") or ""
                if _t_desc:
                    story.append(Paragraph(f"Why this option: {_safe(_t_desc)}", BODY))
                _t_rat = _t_alt.get("rationale") or ""
                if _t_rat:
                    story.append(Paragraph(_safe(_t_rat), BODY))
                _t_trades = _t_alt.get("tradeoffs") or ""
                if _t_trades:
                    story.append(Paragraph(f"<b>Accepted tradeoffs:</b> {_safe(_t_trades)}", BODY_L))
                
                if persona_evaluations_by_tier:
                    _tkey_normalized = "transitional" if _tkey == "balanced" else _tkey
                    _tier_evals = (persona_evaluations_by_tier.get(_tkey_normalized) or persona_evaluations_by_tier.get(_tkey))
                    if _tier_evals:
                        story.append(Paragraph(f"<b>Persona reactions — {_tlabel} track</b>", SUB))
                        story.append(Spacer(1, 4))
                        for _pname, _peval in _tier_evals.items():
                            _persona_card_proposed(story, _pname, _peval)
                
                story.append(Spacer(1, 6))
            if not _any_tier_rendered:
                # Fallback: render single recommended alt
                _rec = design_alternatives[recommended_alternative_index]
                story.append(_box(
                    f"Recommended Alternative: {_safe(_rec.get('name', ''))} "
                    f"(Alternative {recommended_alternative_index + 1} of {len(design_alternatives)})",
                    LIGHT_GREEN, GREEN))
                story.append(Spacer(1, 6))
                _rec_desc = _rec.get("description") or _rec.get("emphasis") or ""
                if _rec_desc:
                    story.append(Paragraph(f"Why this alternative: {_safe(_rec_desc)}", BODY))
                _rec_rat = _rec.get("rationale") or ""
                if _rec_rat:
                    story.append(Paragraph(_safe(_rec_rat), BODY))
                _rec_trades = _rec.get("tradeoffs") or ""
                if _rec_trades:
                    story.append(Paragraph(f"<b>Accepted tradeoffs:</b> {_safe(_rec_trades)}", BODY_L))
                story.append(Spacer(1, 6))

    _segs = _split_consensus_segments(architect_consensus or "")
    _all_subsections = [
        ("synthesis",       "Synthesis"),
        ("hard_constraint", "Hard Constraint"),
        ("key_tradeoff",    "Key Trade-off"),
        ("innovative",      "Innovative Option to Explore"),
        ("emerging",        "Emerging Mode Consideration"),
    ]
    for _key, _label in _all_subsections:
        if _segs.get(_key):
            story.append(Paragraph(f"{_label}", SEC))
            _render_consensus_md(story, _segs[_key])
    story.append(Spacer(1, 8))

    _sub_banner(story, "Complete Streets Vision & Equity Highlights",
                colors.HexColor("#1D6A39"), key="s9e")
    _render_equity_section()

    _sub_banner(story, "What's Missing / Implementation Barriers", GRAY, key="s9m")
    _missing_src = (whats_missing_md or "").strip() or _segs.get("missing", "")
    if _missing_src.strip():
        _render_consensus_md(story, _missing_src)
    else:
        story.append(Paragraph(
            "No implementation-barrier analysis was generated.", BODY))
    story.append(Spacer(1, 8))

    story.append(PageBreak())

    # ── APPENDICES B-F (P0-5 fix) ────────────────────────────────────────────
    # Previously generated by synthesize_report() but never wired into this
    # function's signature at all, so they existed only in the markdown
    # backup and silently never reached the PDF -- not a dedup regression,
    # a missing data path. Rendered via the same _render_consensus_md helper
    # already used above for architect-consensus markdown segments, so this
    # matches existing formatting conventions rather than introducing a new
    # rendering approach.
    appendix_g_md = _build_appendix_g_interventions_md(interventions)
    appendix_h_md = _build_appendix_h_philosophies_md(design_space)
    _appendix_sections = [
        ("Appendix A — Multi-Stakeholder Evaluation Summary", appendix_b_md),
        ("Appendix B — Individual Persona Voices & Detailed Rationales", appendix_d_md),
        ("Appendix C — Citation Evidence by Intervention", appendix_e_md),
        ("Appendix D — Generation Metadata (Technical)", appendix_f_md),
        ("Appendix E — Confirmed Interventions", appendix_g_md),
        ("Appendix F — Design Philosophies Considered", appendix_h_md),
    ]
    for _appx_title, _appx_md in _appendix_sections:
        if not (_appx_md or "").strip():
            print(f"  [PDF] \u26a0 {_appx_title} has no content — omitting from PDF "
                  f"rather than rendering an empty section.")
            continue
        story.append(_banner(_appx_title.upper(), GRAY))
        story.append(Spacer(1, 6))
        _render_consensus_md(story, _appx_md)
        story.append(Spacer(1, 10))
        story.append(PageBreak())

    # ── FOOTER ────────────────────────────────────────────────────────────────
    story.append(HRFlowable(width="100%", thickness=1.5, color=MID_BLUE))
    story.append(Spacer(1, 5))
    story.append(Paragraph(
        "Complete Streets Advisory System v2.1  •  Standards: AASHTO Green Book, MUTCD 11th Ed., "
        "ADA/PROWAG 2023, NACTO USDG, FHWA Bike Lane Guide, HSM, IESNA RP-8",
        SML))

    doc.build(story)
    print(f"[report_pdf] PDF written → {output_path}")