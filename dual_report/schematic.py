import re
from persona_relevance import is_persona_relevant

from dual_report.helpers import clean_persona_field


_PIPELINE_NOTE_RE = re.compile(
    r"[\[(]\s*(hitl|pipeline|system|debug|internal)[\s_-]*"
    r"(correction|note|flag|override|comment)?[^\])]*[\])]?",
    re.I,
)


def _persona_cell(text):
    cleaned = clean_persona_field(_PIPELINE_NOTE_RE.sub("", str(text or "")))
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if (
        "===" in cleaned
        or re.search(r"\b\d+\s+lanes?\s+not\s+\d+\b", cleaned, re.I)
        or re.search(r"\b(hitl|pipeline|system)\s*(correction|override|note)\b", cleaned, re.I)
    ):
        return ""
    return cleaned.replace("|", "/")

def _split_consensus_segments(consensus_text):
    """Split the Road Architect consensus blob into its named subsections."""
    keys = [
        ("hard_constraint", re.compile(r"hard constraint", re.I)),
        ("key_tradeoff",    re.compile(r"key trade.?off", re.I)),
        ("innovative",      re.compile(r"innovative option", re.I)),
        ("emerging",        re.compile(r"emerging mode", re.I)),
        ("synthesis",       re.compile(r"synthesis", re.I)),
        ("agreements",     re.compile(r"agreements", re.I)),
        ("disagree",       re.compile(r"where personas disagree|personas disagree|disagree", re.I)),
        ("score_check",    re.compile(r"score vs", re.I)),
        ("suggestions",    re.compile(r"architect.?s design suggestions|design suggestions", re.I)),
        ("recommendation", re.compile(r"recommendation", re.I)),
        ("missing",        re.compile(r"what.?s missing|missing", re.I)),
    ]
    segs = {k: "" for k, _ in keys}
    segs["preamble"] = ""
    if not consensus_text or not consensus_text.strip():
        return segs

    current = "preamble"
    buf = []

    def _flush(target):
        if buf:
            segs[target] = ("\n".join(buf)).strip()

    for line in consensus_text.splitlines():
        hdr = re.match(r"^\s*#{1,4}\s+(.*\S)\s*$", line)
        if hdr:
            title = hdr.group(1)
            matched = None
            for k, pat in keys:
                if pat.search(title):
                    matched = k
                    break
            if matched:
                _flush(current)
                buf = []
                current = matched
                continue
        buf.append(line)
    _flush(current)
    return segs


def _extract_equity_block(report_body):
    """Pull equity block out of LLM body."""
    if not report_body:
        return "", report_body or ""
    m = re.search(
        r"(?ms)^\s*#{1,3}\s*(?:\d+\.\s*)?Complete Streets Vision\s*&?\s*Equity Highlights\s*\n(.*?)(?=^\s*#{1,3}\s+\S|\Z)",
        report_body,
    )
    if not m:
        return "", report_body
    equity = m.group(1).strip()
    body_wo = (report_body[:m.start()] + report_body[m.end():]).strip()
    return equity, body_wo


def _extract_whats_missing_block(report_body):
    """Pull missing block out of LLM body."""
    if not report_body:
        return "", report_body or ""
    m = re.search(
        r"(?ms)^\s*#{1,3}\s*(?:\d+\.\s*)?What.?s Missing[^\n]*\n(.*?)(?=^\s*#{1,3}\s+\S|\Z)",
        report_body,
    )
    if not m:
        return "", report_body
    missing = m.group(1).strip()
    body_wo = (report_body[:m.start()] + report_body[m.end():]).strip()
    return missing, body_wo


def _cross_section_unavailable_note():
    """Graceful section-8 placeholder.

    The text/table schematic (`_build_cross_section_schematic`) that used to
    live here has been removed per the CRAG Pipeline Change Plan Sec 2/3.
    Cross-section rendering is now Gemini-image-based (Stage 10) for the 3
    shortlisted alternatives only. `_build_section5_md` should normally
    receive a populated `cross_section_note` (image markdown + concept
    description, or a "[cross-section image unavailable]" note per the
    change plan's never-crash fallback chain). This function is the
    last-resort path for the rare case that note is empty too, and it must
    never raise -- the old function's HITL-elements branch raised
    ValueError on a >0.5 ft ROW mismatch with no caller-side try/except,
    which was the live crash source for Sections 7-9 of the report.
    """
    return (
        "_Cross-section diagram unavailable for this alternative. "
        "See the intervention table above and the concept description "
        "for the proposed geometry._"
    )




def _build_section5_md(architect_consensus, equity_md, post_persona_md,
                       cross_section_note="", interventions=None, ranked=None,
                       confirmed_row_ft=None, cross_section=None):
    segs = _split_consensus_segments(architect_consensus)
    out = []

    out.append("## 7. Updated Intervention Table\n")
    out.append("_All interventions are listed below. "
               "Rows highlighted with ★ were added after persona refinement._\n")

    ranked_ivs = [r["intervention"] for r in (ranked or [])]
    pd_ivs_s7  = [iv for iv in (interventions or []) if iv.get("persona_driven")]
    all_ivs    = ranked_ivs + pd_ivs_s7

    if all_ivs:
        out.append("| # | Title | Track | Design Dimension | Standard | Priority |")
        out.append("|---|---|---|---|---|---|")
        for n, iv in enumerate(all_ivs, 1):
            is_new   = iv.get("persona_driven", False)
            star     = " ★" if is_new else ""
            title    = (iv.get("title") or f"Intervention {n}").replace("|", "/") + star
            track    = (iv.get("track") or "?").capitalize()
            dim      = (iv.get("design_dimension") or "—").replace("_", " ").replace("|", "/")
            standard = (iv.get("standard_cited") or "—").replace("|", "/")
            priority = (iv.get("intervention_priority") or ("—" if not is_new else "New")).replace("|", "/")
            out.append(f"| {n} | {title} | {track} | {dim} | {standard} | {priority} |")
        out.append("")
        if pd_ivs_s7:
            out.append("_★ = Added after persona refinement (not scored)._\n")
    else:
        out.append("_No interventions available._")
    out.append("")

    out.append("## 8. Cross-Section Before & After\n")
    if cross_section_note and cross_section_note.strip():
        out.append(cross_section_note.strip())
    else:
        out.append(_cross_section_unavailable_note())
    out.append("")

    out.append("## 9. Architect Consensus + Trade-offs\n")
    block_order = [
        ("synthesis",       "Synthesis"),
        ("hard_constraint", "Hard Constraint"),
        ("key_tradeoff",    "Key Trade-off"),
        ("innovative",      "Innovative Option to Explore"),
        ("emerging",        "Emerging Mode Consideration"),
    ]
    any_block = False
    for key, label in block_order:
        if segs.get(key):
            out.append(f"### {label}\n\n{segs[key]}\n")
            any_block = True
    if not any_block:
        out.append(architect_consensus.strip() or "_No architect consensus was generated._")
    out.append("### Complete Streets Vision & Equity Highlights\n")
    out.append(equity_md.strip() if equity_md and equity_md.strip()
               else "_No complete-streets vision / equity highlights were generated._")
    out.append("")
    return "\n".join(out).strip()


def _green_intervention_exists(interventions):
    keywords = ["bioswale", "permeable", "tree", "canopy", "rain garden",
                "planter", "green"]
    for iv in (interventions or []):
        blob = " ".join([
            iv.get("title", ""), iv.get("description", ""),
            iv.get("design_dimension", ""),
        ]).lower()
        if any(k in blob for k in keywords):
            return True
    return False


def _build_consolidated_persona_matrix(persona_evaluations, interventions, ranked, iv_id_to_title):
    if not persona_evaluations:
        return "_No persona evaluation data._"

    header = "| Persona | Willingness (current → proposed) | Key concern |"
    separator = "|---|---|---|"

    def _short(text, n=160):
        text = (text or "").strip().replace("\n", " ")
        if len(text) <= n:
            return text or "—"
        truncated = text[:n]
        last_space = truncated.rfind(" ")
        if last_space > n // 2:
            truncated = truncated[:last_space]
        return truncated.rstrip(".,;:") + "…"

    rows = []
    for pname in sorted(persona_evaluations.keys()):
        if not is_persona_relevant(pname):
            continue
        ev = persona_evaluations[pname] or {}
        name = pname.replace("_", " ")
        cur = _short(_persona_cell(ev.get("current_willingness")), 90)
        prop = _short(_persona_cell(ev.get("proposed_willingness")), 90)
        kc = _short(_persona_cell(ev.get("key_concern")), 110)
        rows.append(f"| {name} | {cur} → {prop} | {kc} |")

    if not rows:
        return "_No persona evaluation data applicable for this facility._"

    footnote = ("\n\n_Personas give qualitative (current vs proposed) feedback; there are no "
                "numeric scores. Full narratives appear in the per-persona blocks below._")
    return header + "\n" + separator + "\n" + "\n".join(rows) + footnote


def _format_persona_voice_block(persona_name, persona_data,
                                  interventions=None, iv_id_to_title=None):
    name = persona_name.replace("_", " ")
    kc  = _persona_cell(persona_data.get("key_concern"))
    rec = _persona_cell(persona_data.get("recommendation"))

    def _g(field):
        return _persona_cell(persona_data.get(field)) or "_not assessed_"

    table = (
        "| Criterion | Current design | Proposed design |\n"
        "|---|---|---|\n"
        f"| **Safety perception** | {_g('current_safety')} | {_g('proposed_safety')} |\n"
        f"| **Comfort perception** | {_g('current_comfort')} | {_g('proposed_comfort')} |\n"
        f"| **Willingness to use** | {_g('current_willingness')} | {_g('proposed_willingness')} |"
    )

    return (
        f"### {name}\n\n"
        f"{table}\n\n"
        f"**Key concern:** {kc or '_none_'}\n\n"
        f"**Recommendation to architect:** {rec or '_none_'}"
    )