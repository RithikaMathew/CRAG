import re
from .helpers import _is_low_signal, _sentence_specificity, _LOW_SIGNAL_REGEXES

def extract_citations(context_chunks, max_quotes=5, quote_chars=280):
    cites, seen = [], set()
    for c, score in sorted(context_chunks, key=lambda x: x[1] or 0, reverse=True):
        if _is_low_signal(c):
            continue
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", c.page_content.strip())
                     if len(s.split()) >= 10]   # raised from 6 → 10 words
        if not sentences:
            continue
        best = max(sentences, key=_sentence_specificity)
        # Skip sentences that are themselves TOC/nav fragments
        if any(rx.search(best) for rx in _LOW_SIGNAL_REGEXES):
            continue
        if _sentence_specificity(best) < 2:     # skip zero-specificity generic sentences
            continue
        snippet = " ".join(best.split())[:quote_chars].strip()
        key = snippet[:80]
        if key in seen or not snippet:
            continue
        seen.add(key)
        cites.append({
            "source": c.metadata.get("source", "unknown"),
            "url": c.metadata.get("url", ""),
            "page": c.metadata.get("page", 0),
            "section": c.metadata.get("section_title", ""),
            "tier": c.metadata.get("tier", ""),
            "quote": snippet,
        })
        if len(cites) >= max_quotes:
            break
    return cites


def _best_citation_for_intervention(iv, context_chunks, quote_chars=260):
    """Return the best retrieved snippet for one intervention, if available.

    Prefers the snippet already confirmed at verification time
    (query_nodes.verify_intervention_citations sets iv["citation_snippet"]/
    iv["citation_source"] directly on the intervention when citation_status
    is verified_local_rag/verified_tavily). Falling straight to an
    independent re-match against context_chunks discarded that already-
    verified evidence and let a fragile heuristic re-derive (and sometimes
    fail to re-derive) something the pipeline already knew -- this was the
    root cause of P1 issue #7 (RAG citation display contradicting the
    pipeline's own retrieval confidence). Only fall back to the re-match
    below for interventions verified before this field existed.
    """
    _snippet = (iv.get("citation_snippet") or "").strip()
    if _snippet and iv.get("citation_status") in ("verified_local_rag", "verified_tavily"):
        return {
            "source": iv.get("citation_source", "unknown"),
            "url": iv.get("citation_source", "") if str(iv.get("citation_source", "")).startswith("http") else "",
            "page": 0,
            "section": "",
            "tier": "",
            "quote": _snippet[:quote_chars],
        }
    iid = iv.get("id")
    title = (iv.get("title") or "").lower()
    std = (iv.get("standard_cited") or "").lower()
    evidence = (iv.get("vision_evidence") or "").lower()
    query_words = {
        w for w in re.sub(r"[^a-z0-9]+", " ", " ".join([title, std, evidence])).split()
        if len(w) > 3
    }
    citation_source = (iv.get("citation_source") or "").lower()

    candidates = []
    for c, score in context_chunks:
        if _is_low_signal(c):
            continue
        md = c.metadata or {}
        explicit = md.get("supports_intervention_id") == iid
        source_blob = " ".join([md.get("source", ""), md.get("url", "")]).lower()
        source_match = bool(citation_source and citation_source in source_blob)
        text = c.page_content or ""
        haystack = " ".join([
            text,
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
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip())
                     if len(s.split()) >= 8]
        if not sentences:
            continue
        best = max(sentences, key=_sentence_specificity)
        if any(rx.search(best) for rx in _LOW_SIGNAL_REGEXES):
            continue
        rank_score = (12 if explicit else 0) + (8 if source_match else 0) + overlap + _sentence_specificity(best)
        candidates.append((rank_score, c, " ".join(best.split())[:quote_chars].strip()))

    if not candidates:
        return None
    _, c, quote = max(candidates, key=lambda x: x[0])
    md = c.metadata or {}
    return {
        "source": md.get("source", "unknown"),
        "url": md.get("url", ""),
        "page": md.get("page", 0),
        "section": md.get("section_title", ""),
        "tier": md.get("tier", ""),
        "quote": quote,
    }


def _render_intervention_detail_block(i, r):
    """Render one intervention's full detail block to markdown lines."""
    iv = r["intervention"]
    title        = iv.get("title") or f"Intervention {i}"
    track        = iv.get("track", "?").capitalize()
    priority     = r.get("intervention_priority", "?")
    standard     = iv.get("standard_cited", "") or "_No standard cited._"
    citation_st  = iv.get("citation_status", "unverified").replace("_", " ")
    dim          = iv.get("design_dimension", "")
    why          = (iv.get("why_needed") or "").strip()
    desc         = (iv.get("description") or "").strip()
    rag_detail   = (iv.get("rag_detail") or "").strip()
    feasibility  = (iv.get("feasibility_note") or "").strip()
    modal        = (iv.get("modal_priority") or "").strip()
    resp_party   = (iv.get("responsible_party") or "").strip()
    phasing      = (iv.get("phasing") or "").strip()
    coordination = (iv.get("coordination_required") or "").strip()
    vis_evidence = (iv.get("vision_evidence") or "").strip()
    design_spec  = iv.get("design_spec") if isinstance(iv.get("design_spec"), dict) else {}

    lines = []
    lines.append(f"### {i}. {title}")
    lines.append(f"| Field | Value |")
    lines.append(f"|---|---|")
    lines.append(f"| **Track** | {track} |")
    lines.append(f"| **Priority** | {priority} |")
    lines.append(f"| **Standard / guide** | {standard} |")
    lines.append(f"| **Citation status** | {citation_st} |")
    if dim:
        lines.append(f"| **Design dimension** | {dim} |")
    if modal:
        lines.append(f"| **Modal priority** | {modal} |")
    if resp_party:
        lines.append(f"| **Responsible party** | {resp_party} |")
    if phasing:
        lines.append(f"| **Phasing** | {phasing.replace('_', ' ').title()} |")
    lines.append("")

    if design_spec:
        spec_bits = [f"{k}: {v}" for k, v in design_spec.items() if str(v).strip()]
        if spec_bits:
            lines.append(f"**Design spec:** {' • '.join(spec_bits)}")
            lines.append("")
    if why:
        lines.append(f"**Why needed:** {why}")
        lines.append("")
    if desc and desc != why:
        lines.append(f"**Description:** {desc}")
        lines.append("")
    if vis_evidence:
        lines.append(f"**Vision evidence:** {vis_evidence}")
        lines.append("")
    if coordination:
        lines.append(f"**Coordination required:** {coordination}")
        lines.append("")
    if rag_detail:
        lines.append(f"**RAG detail:** {rag_detail}")
        lines.append("")
    if feasibility:
        lines.append(f"> ⚠ **Feasibility note:** {feasibility}")
        lines.append("")

    lines.append("")
    return lines


def _build_interventions_detail_section(ranked):
    if not ranked:
        return "_No interventions available._"

    main_lines, appendix_lines = [], []
    main_i, appendix_i = 0, 0
    for r in ranked:
        iv = r["intervention"]
        if iv.get("report_section") == "appendix":
            appendix_i += 1
            appendix_lines.extend(_render_intervention_detail_block(appendix_i, r))
        else:
            main_i += 1
            main_lines.extend(_render_intervention_detail_block(main_i, r))

    out = "\n".join(main_lines).strip() if main_lines else "_No main-track interventions._"
    if appendix_lines:
        out += (
            "\n\n---\n\n"
            "## Appendix: Lower-Priority / Deferred Items\n\n"
            "_These PROBABLE-track interventions scored below 3.5 across personas "
            "and have been moved out of the main recommendations. They are retained "
            "here for completeness and may be revisited if priorities shift._\n\n"
            + "\n".join(appendix_lines).strip()
        )
    return out.strip()


def _build_post_persona_section(interventions):
    pd_ivs = [iv for iv in (interventions or []) if iv.get("persona_driven")]
    if not pd_ivs:
        return ""

    lines = []
    lines.append("_Generated after persona evaluation based on persona feedback — "
                 "not scored._\n")

    # ── Table B ──────────────────────────────────────────────────────────────
    lines.append("#### Table B — Post-Persona Interventions\n")
    lines.append("| # | Title | Track | Standard | Citation Status |")
    lines.append("|---|---|---|---|---|")
    for n, iv in enumerate(pd_ivs, 1):
        title = (iv.get("title") or f"Intervention {n}").replace("|", "/")
        track = (iv.get("track") or "?").capitalize()
        standard = (iv.get("standard_cited") or "—").replace("|", "/")
        status = (iv.get("citation_status") or "unverified").replace("_", " ")
        lines.append(f"| {n} | {title} | {track} | {standard} | {status} |")
    lines.append("")

    # ── Full detail cards ─────────────────────────────────────────────────────
    for n, iv in enumerate(pd_ivs, 1):
        title       = iv.get("title") or f"Intervention {n}"
        track       = (iv.get("track") or "?").capitalize()
        standard    = iv.get("standard_cited", "") or "_No standard cited._"
        citation_st = (iv.get("citation_status") or "unverified").replace("_", " ")
        dim         = (iv.get("design_dimension") or "").strip()
        desc        = (iv.get("description") or "").strip()
        modal       = (iv.get("modal_priority") or "").strip()
        resp_party  = (iv.get("responsible_party") or "").strip()
        phasing     = (iv.get("phasing") or "").strip()
        coordination = (iv.get("coordination_required") or "").strip()
        vis_evidence = (iv.get("vision_evidence") or "").strip()
        feasibility = (iv.get("feasibility_note") or "").strip()
        design_spec = iv.get("design_spec") if isinstance(iv.get("design_spec"), dict) else {}

        lines.append(f"#### B{n}. {title}")
        lines.append("| Field | Value |")
        lines.append("|---|---|")
        lines.append(f"| **Track** | {track} |")
        lines.append("| **Persona-driven** | Yes — generated from persona feedback (not scored) |")
        lines.append(f"| **Standard / guide** | {standard} |")
        lines.append(f"| **Citation status** | {citation_st} |")
        if dim:
            lines.append(f"| **Design dimension** | {dim} |")
        if modal:
            lines.append(f"| **Modal priority** | {modal} |")
        if resp_party:
            lines.append(f"| **Responsible party** | {resp_party} |")
        if phasing:
            lines.append(f"| **Phasing** | {phasing.replace('_', ' ').title()} |")
        lines.append("")
        if design_spec:
            spec_bits = [f"{k}: {v}" for k, v in design_spec.items() if str(v).strip()]
            if spec_bits:
                lines.append(f"**Design spec:** {' • '.join(spec_bits)}")
                lines.append("")
        if desc:
            lines.append(f"**Description:** {desc}")
            lines.append("")
        if vis_evidence:
            lines.append(f"**Vision evidence:** {vis_evidence}")
            lines.append("")
        if coordination:
            lines.append(f"**Coordination required:** {coordination}")
            lines.append("")
        if feasibility:
            lines.append(f"> ⚠ **Feasibility note:** {feasibility}")
            lines.append("")
        lines.append("")

    return "\n".join(lines).strip()


def build_citation_evidence_by_intervention(ranked, context_chunks):
    lines = []
    i = 0
    for r in ranked:
        iv = r["intervention"]
        if iv.get("persona_driven"):
            continue
        i += 1
        title = iv.get("title", f"Intervention {i}")
        status = iv.get("citation_status", "unverified")
        standard = iv.get("standard_cited", "") or "_No standard cited._"
        source = iv.get("citation_source", "")
        evidence = _best_citation_for_intervention(iv, context_chunks)

        lines.append(f"### Intervention {i}: {title}")
        lines.append(f"- **Citation status:** {status.replace('_', ' ')}")
        lines.append(f"- **Standard / guide:** {standard}")
        if source:
            lines.append(f"- **Verified source:** {source}")

        if evidence and status in ("verified_local_rag", "verified_tavily"):
            meta = [evidence.get("source", "unknown")]
            if evidence.get("url") and evidence["url"] not in meta:
                meta.append(evidence["url"])
            if evidence.get("page"):
                meta.append(f"p.{evidence['page']}")
            if evidence.get("section"):
                meta.append(evidence["section"])
            if evidence.get("tier"):
                meta.append(f"Tier: {evidence['tier']}")
            lines.append(f"> _{evidence['quote']}_")
            lines.append(f"_Source: {' — '.join(meta)}_")
        elif status == "none":
            lines.append("_No citation was claimed for this intervention._")
        else:
            original = iv.get("standard_cited_original", "")
            if original:
                lines.append(f"- **Original unverified citation:** {original}")
            lines.append("_No verified source snippet found. Manual citation check required before relying on this section reference._")

        lines.append("")

    return "\n".join(lines).strip() if lines else "_No interventions available for citation evidence._"
