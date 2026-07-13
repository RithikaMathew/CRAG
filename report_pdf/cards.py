import re
import colorsys
from reportlab.lib import colors
from reportlab.platypus import Paragraph, Table, TableStyle, Spacer, KeepTogether, HRFlowable
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_JUSTIFY, TA_RIGHT
from reportlab.lib.units import inch

from .helpers import (
    PAGE_W, LIGHT_BLUE, ACCENT, MID_BLUE, DARK_BLUE, AMBER, LIGHT_AMBER,
    RED, GREEN, LIGHT_GREEN, PURPLE, LIGHT_PURPLE, GRAY, LIGHT_GRAY, WHITE,
    PERSONA_COLORS, PERSONA_EMOJI, _s, _banner, _box, _score_bar, _colored_badge,
    _wrap, _safe, _soft_wrap, TH, TC, TCL, BULL, BODY, BODY_L, SEC, SUB
)
from .data_helpers import _clean_md, _markdown_lines
from dual_persona_eval.evaluator import _FAILURE_MARKERS

try:
    from dual_report.helpers import clean_persona_field
except ImportError:
    def clean_persona_field(text: str) -> str:
        return str(text or "").strip()


def _scrub_persona_pdf_text(text: str) -> str:
    val = clean_persona_field(
        re.sub(
            r"[\[(]\s*(hitl|pipeline|system|debug|internal)[\s_-]*"
            r"(correction|note|flag|override|comment)?[^\])]*[\])]?",
            "",
            str(text or ""),
            flags=re.I,
        )
    )
    val = re.sub(r"\s+", " ", val).strip()
    if (
        "===" in val
        or re.search(r"\b\d+\s+lanes?\s+not\s+\d+\b", val, re.I)
        or re.search(r"\b(hitl|pipeline|system)\s*(correction|override|note)\b", val, re.I)
    ):
        return ""
    return val


def _persona_card_holistic(story: list, persona_name: str, persona_data: dict,
                            interventions: list, iv_id_to_title: dict,
                            vision_desc: str = ""):
    """Render one persona's narrative evaluation as a current-vs-proposed table."""
    bg, border = PERSONA_COLORS.get(persona_name, (LIGHT_BLUE, ACCENT))
    emoji   = PERSONA_EMOJI.get(persona_name, "*")
    display = persona_name.replace("_", " ")

    # Header
    hdr_st = _s(f"ph_{persona_name}", fontSize=11, textColor=WHITE,
                fontName="Helvetica-Bold", leading=15, alignment=TA_CENTER)
    hdr_tbl = Table([[Paragraph(f"{emoji}  {display}", hdr_st)]], colWidths=[PAGE_W])
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), border),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
    ]))

    key_c = _clean_md(_scrub_persona_pdf_text(persona_data.get("key_concern", "")))
    rec   = _clean_md(_scrub_persona_pdf_text(persona_data.get("recommendation", "")))

    body_st = _s(f"pb_{persona_name}", fontSize=9, textColor=DARK_BLUE,
                  leading=13, alignment=TA_JUSTIFY)

    def _cell(text, fallback=""):
        val = _scrub_persona_pdf_text(text or fallback or "")
        cleaned = _clean_md(val) or "—"
        if val and any(_marker in val for _marker in _FAILURE_MARKERS):
            cleaned = f"⚠ {cleaned}"
        return Paragraph(cleaned, TCL)

    # Three narrative criteria — current vs proposed
    crit_rows = [[
        Paragraph("<b>Criterion</b>", TH),
        Paragraph("<b>Current design</b>", TH),
        Paragraph("<b>Proposed design</b>", TH),
    ], [
        Paragraph("<b>Safety perception</b>", TCL),
        _cell(persona_data.get("current_safety")),
        _cell(persona_data.get("proposed_safety")),
    ], [
        Paragraph("<b>Comfort perception</b>", TCL),
        _cell(persona_data.get("current_comfort")),
        _cell(persona_data.get("proposed_comfort")),
    ], [
        Paragraph("<b>Willingness to use</b>", TCL),
        _cell(persona_data.get("current_willingness")),
        _cell(persona_data.get("proposed_willingness")),
    ]]
    crit_tbl = Table(crit_rows,
                     colWidths=[1.40*inch, 2.70*inch, 2.70*inch])
    crit_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), border),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#BDC3C7")),
        ("TOPPADDING",    (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("LEFTPADDING",   (0, 0), (-1, -1), 5),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 5),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(hdr_tbl)
    story.append(Spacer(1, 4))
    story.append(crit_tbl)
    story.append(Spacer(1, 6))
    story.append(Paragraph(f"<b>Key concern:</b> {key_c}", body_st))
    story.append(Spacer(1, 3))
    story.append(Paragraph(f"<b>Recommendation to architect:</b> {rec}", body_st))
    story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.7, color=border))
    story.append(Spacer(1, 10))


def _issue_card(story: list, issue: dict, idx: int, total: int):
    """Render one Section-3 issue card."""
    title = _clean_md(issue.get("title") or "Issue")
    body = _clean_md(issue.get("body") or "")
    category = (issue.get("category") or "street_operations").replace("_", " ").title()
    confidence = _safe(issue.get("confidence") or "Inferred")
    priority = (issue.get("priority") or "Medium").strip().title()
    _priority_colors = {"High": colors.HexColor("#C0392B"),
                         "Medium": colors.HexColor("#B7950B"),
                         "Low": colors.HexColor("#616A6B")}
    priority_color = _priority_colors.get(priority, colors.HexColor("#B7950B"))

    banner_st = _s(f"issue_banner_{idx}", fontSize=10.5, textColor=WHITE,
                   fontName="Helvetica-Bold", leading=14, leftIndent=8)
    story.append(_banner(f"#{idx}  {title}", DARK_BLUE, banner_st))

    badge_st = _s(f"issue_badge_{idx}", fontSize=8.5, textColor=GRAY,
                  fontName="Helvetica-Bold", leading=12, spaceBefore=2)
    priority_badge_st = _s(f"issue_priority_{idx}", fontSize=8.5, textColor=priority_color,
                            fontName="Helvetica-Bold", leading=12, spaceBefore=1)
    story.append(Paragraph(f"{category}  •  {confidence}", badge_st))
    story.append(Paragraph(f"PRIORITY: {priority}", priority_badge_st))
    story.append(Spacer(1, 4))

    if body:
        story.append(Paragraph(body, BODY))

    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#BDC3C7")))
    story.append(Spacer(1, 8))


def _intervention_summary(story: list, iv: dict, iv_index: int, total: int):
    """Compact summary of one intervention."""
    track = iv.get("track", "compliance")
    dim   = iv.get("design_dimension", "unknown")
    cite_status = iv.get("citation_status", "unverified")
    std   = _clean_md(iv.get("standard_cited", ""))
    desc  = _clean_md(iv.get("description", ""))
    skip  = _clean_md(iv.get("why_designers_skip", ""))
    title = _clean_md(iv.get("title", "Intervention"))
    causal_chain = _clean_md(iv.get("causal_chain", ""))
    quantitative_specs = iv.get("quantitative_specs") or {}

    banner_st = _s(f"iv_banner_{iv_index}", fontSize=11, textColor=WHITE,
                   fontName="Helvetica-Bold", leading=15, leftIndent=8)
    story.append(_banner(f"#{iv_index}  {title}", DARK_BLUE, banner_st))

    track_label = track.upper()
    badge_st = _s(f"badge_line_{iv_index}", fontSize=8.5, textColor=GRAY,
                  fontName="Helvetica-Bold", leading=12, spaceBefore=2)
    story.append(Paragraph(
        f"{track_label}  •  {dim.replace('_', ' ')}  •  Citation: {cite_status.replace('_', ' ')}",
        badge_st))
    story.append(Spacer(1, 4))

    story.append(Paragraph(f"<b>Description:</b> {desc}", BODY))
    
    if causal_chain and causal_chain.lower() != "n/a":
        story.append(Paragraph(f"<b>Root Cause Addressed:</b> {causal_chain}", BODY))
    
    if isinstance(quantitative_specs, dict) and quantitative_specs:
        speed_red = (quantitative_specs.get("speed_reduction") or "").strip()
        if speed_red and speed_red.lower() != "n/a":
            story.append(Paragraph(f"<b>Speed Reduction:</b> {_safe(speed_red)}", BODY))

        _SKIP_KEYS = {"speed_reduction", "before_after_widths"}
        specs_text = []
        for key, val in quantitative_specs.items():
            if key in _SKIP_KEYS:
                continue
            if val and str(val).lower() != "n/a":
                key_label = key.replace("_", " ").title()
                specs_text.append(f"{key_label}: {val}")
        if specs_text:
            story.append(Paragraph(f"<b>Design Specifications:</b> {' • '.join(specs_text)}", BODY))
    
    if std:
        story.append(Paragraph(f"<b>Standard / Guide:</b> {std}", BODY))
    if skip:
        story.append(Paragraph(f"<b>Why designers skip this:</b> {skip}", BODY))

    _persona_attribution_badges(story, iv, iv_index)

    story.append(HRFlowable(width="100%", thickness=0.5,
                             color=colors.HexColor("#BDC3C7")))
    story.append(Spacer(1, 8))


def _persona_attribution_badges(story: list, iv: dict, iv_index: int):
    """Render persona attribution badges on an intervention card."""
    influenced = iv.get("influenced_by_personas") or []
    rationale  = iv.get("persona_rationale") or {}
    if not influenced:
        return

    label_st = _s(f"pa_label_{iv_index}", fontSize=8.0, textColor=GRAY,
                  fontName="Helvetica-Bold", leading=11, spaceBefore=3)
    story.append(Paragraph("Influenced by personas:", label_st))
    story.append(Spacer(1, 2))

    badge_cells = []
    for pname in influenced:
        bg, fg = PERSONA_COLORS.get(pname, (LIGHT_GRAY, DARK_BLUE))
        emoji  = PERSONA_EMOJI.get(pname, "")
        display = f"{emoji} {pname.replace('_', ' ')}" if emoji else pname.replace('_', ' ')
        badge_cells.append(_colored_badge(display, bg, fg))

    if badge_cells:
        badge_row = Table([badge_cells],
                          colWidths=[0.95 * inch] * len(badge_cells))
        badge_row.setStyle(TableStyle([
            ("LEFTPADDING",   (0, 0), (-1, -1), 2),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 2),
            ("TOPPADDING",    (0, 0), (-1, -1), 0),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ("VALIGN",        (0, 0), (-1, -1), "MIDDLE"),
        ]))
        story.append(badge_row)

    rat_st = _s(f"pa_rat_{iv_index}", fontSize=8.0, textColor=GRAY,
                fontName="Helvetica-Oblique", leading=11, leftIndent=6,
                spaceBefore=2)
    for pname in influenced:
        rat = (rationale.get(pname) or "").strip()
        if rat:
            display = pname.replace('_', ' ')
            story.append(Paragraph(
                f"<i>{display}:</i> {_safe(rat[:180])}{'…' if len(rat) > 180 else ''}",
                rat_st))

    story.append(Spacer(1, 4))


def _suggestion_letter_match(html: str):
    return re.match(
        r"^(?:<b>)?([A-D])(?:</b>)?[\.\)]\s*(.*)", str(html or ""), re.DOTALL
    )


def _append_suggestion_card(story: list, tier_letter: str, rest: str):
    """Render a Section 5 suggestion title as a compact labeled block."""
    letter_colors = {
        "A": (colors.HexColor("#1A5276"), LIGHT_BLUE),
        "B": (colors.HexColor("#1D6A39"), LIGHT_GREEN),
        "C": (colors.HexColor("#6C3483"), LIGHT_PURPLE),
        "D": (colors.HexColor("#935116"), LIGHT_AMBER),
    }
    lbl_bg, lbl_light = letter_colors.get(tier_letter, (DARK_BLUE, LIGHT_GRAY))
    lbl_st = _s(f"sg_{tier_letter}_{id(rest)}", fontSize=9.5, textColor=WHITE,
                fontName="Helvetica-Bold", leading=13, leftIndent=6)
    lbl_tbl = Table([[Paragraph(f"Suggestion {tier_letter}", lbl_st)]],
                    colWidths=[PAGE_W])
    lbl_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), lbl_bg),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 10),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 10),
    ]))
    body_st = _s(f"sg_body_{tier_letter}_{id(rest)}", fontSize=9.5,
                 textColor=DARK_BLUE, leading=14, leftIndent=10,
                 alignment=TA_LEFT, backColor=lbl_light)
    story.append(Spacer(1, 6))
    story.append(lbl_tbl)
    if rest:
        story.append(Paragraph(rest.rstrip(":"), body_st))
    story.append(Spacer(1, 2))


def _append_suggestion_field(story: list, html: str) -> bool:
    """Render Track/Compliance/etc. lines in Section 5 as tidy indented fields."""
    m = re.match(
        r"^(?:<b>)?(Track|Design dimension|What|Why designers skip this|"
        r"Who benefits and who concedes|Cost estimate|Standards check|Compliance)"
        r"(?:</b>)?:\s*(.*)$",
        str(html or ""),
        flags=re.I | re.DOTALL,
    )
    if not m:
        return False
    label = m.group(1)
    value = m.group(2).strip()
    field_st = _s(f"sg_field_{id(html)}", fontSize=9.0,
                  textColor=colors.HexColor("#1C2833"), leading=12,
                  leftIndent=18, firstLineIndent=-8, alignment=TA_LEFT,
                  spaceBefore=1, spaceAfter=1)
    story.append(Paragraph(f"<b>{label}:</b> {value}", field_st))
    return True


def _sub_banner(story: list, text: str, fg_col=None, key: str = "subh"):
    """Append a small coloured sub-section banner."""
    fg_col = fg_col or colors.HexColor("#1A5276")
    sub_st = _s(f"{key}_{id(text)}", fontSize=10, textColor=WHITE,
                fontName="Helvetica-Bold", leading=14, leftIndent=8)
    tbl = Table([[Paragraph(text, sub_st)]], colWidths=[PAGE_W])
    tbl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), fg_col),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 12),
    ]))
    story.append(Spacer(1, 6))
    story.append(tbl)
    story.append(Spacer(1, 4))


def _render_consensus_md(story: list, md_text: str, suggestions_context: bool = False):
    """Render a markdown blob into the story."""
    _in_suggestions = suggestions_context
    for kind, html in _markdown_lines(md_text or ""):
        if kind == "space":
            story.append(Spacer(1, 4))
        elif kind == "heading":
            story.append(Paragraph(html, SEC))
        elif kind == "bullet":
            letter_match = _suggestion_letter_match(html) if _in_suggestions else None
            if letter_match:
                _append_suggestion_card(story, letter_match.group(1),
                                        letter_match.group(2).strip())
            elif _in_suggestions and _append_suggestion_field(story, html):
                pass
            else:
                story.append(Paragraph(f"<bullet>&bull;</bullet> {html}", BULL))
        elif kind == "quote":
            story.append(_box(html, LIGHT_AMBER, AMBER))
        else:
            letter_match = _suggestion_letter_match(html) if _in_suggestions else None
            if letter_match:
                _append_suggestion_card(story, letter_match.group(1),
                                        letter_match.group(2).strip())
            elif _in_suggestions and _append_suggestion_field(story, html):
                pass
            else:
                story.append(Paragraph(html, BODY))


def _citation_snippet_for_intervention(iv: dict, context_chunks: list, quote_chars: int = 250):
    if iv.get("citation_snippet") and iv.get("citation_status") in (
        "verified_local_rag", "verified_tavily"
    ):
        return iv.get("citation_source"), iv["citation_snippet"][:quote_chars]
    """Find the best evidence snippet for one intervention from retrieved chunks."""
    iid = iv.get("id")
    title = (iv.get("title") or "").lower()
    std = (iv.get("standard_cited") or "").lower()
    evidence = (iv.get("vision_evidence") or "").lower()
    query_words = {
        w for w in re.sub(r"[^a-z0-9]+", " ", " ".join([title, std, evidence])).split()
        if len(w) > 3
    }
    citation_source = (iv.get("citation_source") or "").lower()

    junk_rx = [
        re.compile(r"\.{4,}"),
        re.compile(r"\d{1,3}[-–]\d{1,3}\s+[a-zA-Z]"),
        re.compile(r"\brailroad dynamic envelope\b", re.I),
        re.compile(r"transverse rumble strips", re.I),
        re.compile(r"\b(?:see section|see chapter|continued on page)\b", re.I),
    ]
    junk_text = [
        "table of contents", "this page intentionally left blank",
        "see chapter", "see section", "list of figures", "list of tables",
    ]

    def _is_junk(txt: str) -> bool:
        tl = txt.lower()
        return (
            len(txt.split()) < 12
            or any(p in tl for p in junk_text)
            or any(rx.search(txt) for rx in junk_rx)
        )

    def _specificity(s: str) -> int:
        return (len(re.findall(r"\d+", s)) * 2
                + len(re.findall(r"\b(mm|cm|in|ft|%|mph|shall|must|minimum|maximum)\b", s, re.I)) * 3)

    candidates = []
    for c, score in context_chunks or []:
        txt = (c.page_content or "").strip()
        if not txt or _is_junk(txt):
            continue
        md = c.metadata or {}
        explicit = md.get("supports_intervention_id") == iid
        source_blob = " ".join([md.get("source", ""), md.get("url", "")]).lower()
        source_match = bool(citation_source and citation_source in source_blob)
        haystack = " ".join([
            txt,
            md.get("source", ""),
            md.get("url", ""),
            md.get("section_title", ""),
            md.get("supports_intervention_title", ""),
        ]).lower()
        overlap = len(query_words & set(re.sub(r"[^a-z0-9]+", " ", haystack).split()))
        if citation_source and not (explicit or source_match):
            continue
        if not explicit and not source_match and overlap < 3:
            continue
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", txt) if len(s.split()) >= 8]
        if not sentences:
            continue
        best = max(sentences, key=_specificity)
        if _is_junk(best):
            continue
        candidates.append(((12 if explicit else 0) + (8 if source_match else 0) + overlap + _specificity(best), c, best[:quote_chars]))

    if not candidates:
        return None
    _, c, snippet = max(candidates, key=lambda x: x[0])
    return c, snippet


def _persona_card_current(story: list, persona_name: str, persona_data: dict):
    """Render one persona's current conditions evaluation as a table with current safety/comfort/willingness."""
    bg, border = PERSONA_COLORS.get(persona_name, (LIGHT_BLUE, ACCENT))
    emoji   = PERSONA_EMOJI.get(persona_name, "*")
    display = persona_name.replace("_", " ")

    # Header
    hdr_st = _s(f"ph_curr_{persona_name}", fontSize=11, textColor=WHITE,
                fontName="Helvetica-Bold", leading=15, alignment=TA_CENTER)
    hdr_tbl = Table([[Paragraph(f"{emoji}  {display} (Current Conditions)", hdr_st)]], colWidths=[PAGE_W])
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), border),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
    ]))

    key_c = _clean_md(_scrub_persona_pdf_text(persona_data.get("key_concern") or persona_data.get("key_barrier_today") or ""))

    body_st = _s(f"pb_curr_{persona_name}", fontSize=9, textColor=DARK_BLUE,
                  leading=13, alignment=TA_JUSTIFY)

    def _cell(text, fallback=""):
        val = _scrub_persona_pdf_text(text or fallback or "")
        cleaned = _clean_md(val) or "—"
        if val and any(_marker in val for _marker in _FAILURE_MARKERS):
            cleaned = f"⚠ {cleaned}"
        return Paragraph(cleaned, TCL)

    # Three narrative criteria for current conditions only
    crit_rows = [[
        Paragraph("<b>Criterion</b>", TH),
        Paragraph("<b>Current Experience (Baseline Street)</b>", TH),
    ], [
        Paragraph("<b>Safety perception</b>", TCL),
        _cell(persona_data.get("current_safety")),
    ], [
        Paragraph("<b>Comfort perception</b>", TCL),
        _cell(persona_data.get("current_comfort")),
    ], [
        Paragraph("<b>Willingness to use</b>", TCL),
        _cell(persona_data.get("current_willingness")),
    ]]
    crit_tbl = Table(crit_rows,
                     colWidths=[1.80*inch, PAGE_W - 1.80*inch])
    crit_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), border),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#BDC3C7")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(hdr_tbl)
    story.append(Spacer(1, 4))
    story.append(crit_tbl)
    story.append(Spacer(1, 6))
    if key_c and key_c.lower() != "not assessed.":
        story.append(Paragraph(f"<b>Key barrier today:</b> {key_c}", body_st))
        story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.7, color=border))
    story.append(Spacer(1, 10))


def _persona_card_proposed(story: list, persona_name: str, persona_data: dict):
    """Render one persona's proposed track evaluation as a table with proposed safety/comfort/willingness."""
    bg, border = PERSONA_COLORS.get(persona_name, (LIGHT_BLUE, ACCENT))
    emoji   = PERSONA_EMOJI.get(persona_name, "*")
    display = persona_name.replace("_", " ")

    # Header
    hdr_st = _s(f"ph_prop_{persona_name}", fontSize=11, textColor=WHITE,
                fontName="Helvetica-Bold", leading=15, alignment=TA_CENTER)
    hdr_tbl = Table([[Paragraph(f"{emoji}  {display} (Proposed Impact)", hdr_st)]], colWidths=[PAGE_W])
    hdr_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, -1), border),
        ("TOPPADDING",    (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING",   (0, 0), (-1, -1), 12),
    ]))

    key_c = _clean_md(_scrub_persona_pdf_text(persona_data.get("key_concern") or persona_data.get("key_barrier_today") or ""))

    body_st = _s(f"pb_prop_{persona_name}", fontSize=9, textColor=DARK_BLUE,
                  leading=13, alignment=TA_JUSTIFY)

    def _cell(text, fallback=""):
        val = _scrub_persona_pdf_text(text or fallback or "")
        cleaned = _clean_md(val) or "—"
        if val and any(_marker in val for _marker in _FAILURE_MARKERS):
            cleaned = f"⚠ {cleaned}"
        return Paragraph(cleaned, TCL)

    # Three narrative criteria for proposed conditions
    crit_rows = [[
        Paragraph("<b>Criterion</b>", TH),
        Paragraph("<b>Proposed Design Reaction</b>", TH),
    ], [
        Paragraph("<b>Safety perception</b>", TCL),
        _cell(persona_data.get("proposed_safety")),
    ], [
        Paragraph("<b>Comfort perception</b>", TCL),
        _cell(persona_data.get("proposed_comfort")),
    ], [
        Paragraph("<b>Willingness to use</b>", TCL),
        _cell(persona_data.get("proposed_willingness")),
    ]]
    crit_tbl = Table(crit_rows,
                     colWidths=[1.80*inch, PAGE_W - 1.80*inch])
    crit_tbl.setStyle(TableStyle([
        ("BACKGROUND",    (0, 0), (-1, 0), border),
        ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
        ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#BDC3C7")),
        ("TOPPADDING",    (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING",   (0, 0), (-1, -1), 6),
        ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
        ("VALIGN",        (0, 0), (-1, -1), "TOP"),
    ]))

    story.append(hdr_tbl)
    story.append(Spacer(1, 4))
    story.append(crit_tbl)
    story.append(Spacer(1, 6))
    if key_c and key_c.lower() != "not assessed.":
        story.append(Paragraph(f"<b>Key concern:</b> {key_c}", body_st))
        story.append(Spacer(1, 6))
    story.append(HRFlowable(width="100%", thickness=0.7, color=border))
    story.append(Spacer(1, 10))


def _persona_hml_grid(story: list, alt: dict, alt_idx: int):
    """Render a table of each persona's synthesized reaction to this alternative.

    Formerly rendered an H/M/L dot grid (3 columns: Safety/Comfort/
    Willingness), sourced from proposed_*_hml fields. Those fields no longer
    exist — removed per explicit decision, since track scoring never
    consumed them and they added a letter-grade layer on top of evaluation
    that was already running per alternative. Replaced with a single
    "persona_thoughts" field (max 5 sentences) written in the same LLM call
    that used to also emit the H/M/L labels. Function name/signature kept
    unchanged since report_pdf/builder.py calls this by name.
    """
    alt_evals = alt.get("persona_evaluations") or {}

    personas = list(alt_evals.keys())
    if not personas:
        # Fallback default active personas
        personas = ["Child_Pedestrian", "Pedestrian", "Cyclist", "Disability_Elderly", "Driver", "Freight_Driver"]

    rows = []
    # Header row
    rows.append([
        Paragraph("<b>Persona</b>", TH),
        Paragraph("<b>Reaction to this alternative</b>", TH),
    ])

    def _get_thoughts(pname: str) -> str:
        pe = alt_evals.get(pname) or alt_evals.get(pname.lower()) or {}
        val = (pe.get("persona_thoughts") or "").strip()
        if not val or val == "Not assessed.":
            return '<font color="#566573">— n/a</font>'
        return val

    for pname in personas:
        emoji = PERSONA_EMOJI.get(pname, "")
        display = pname.replace("_", " ")
        p_label = f"{emoji} {display}" if emoji else display

        thoughts_val = _get_thoughts(pname)

        rows.append([
            Paragraph(p_label, TCL),
            Paragraph(thoughts_val, TCL),
        ])

    if len(rows) > 1:
        grid_tbl = Table(rows, colWidths=[2.0 * inch, 4.8 * inch])
        grid_tbl.setStyle(TableStyle([
            ("BACKGROUND",    (0, 0), (-1, 0), MID_BLUE),
            ("ROWBACKGROUNDS",(0, 1), (-1, -1), [LIGHT_GRAY, WHITE]),
            ("GRID",          (0, 0), (-1, -1), 0.3, colors.HexColor("#BDC3C7")),
            ("TOPPADDING",    (0, 0), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ("LEFTPADDING",   (0, 0), (-1, -1), 6),
            ("RIGHTPADDING",  (0, 0), (-1, -1), 6),
            ("VALIGN",        (0, 0), (-1, -1), "TOP"),
        ]))
        story.append(Spacer(1, 4))
        story.append(Paragraph("<b>Persona Reactions at a Glance</b>", SUB))
        story.append(Spacer(1, 3))
        story.append(grid_tbl)
        story.append(Spacer(1, 6))