import re


def attach_rag_evidence_to_alternatives(alternatives: list, context_chunks: list) -> list:
    if not alternatives or not context_chunks:
        return alternatives

    _MIN_RELEVANCE = 0.12

    def _score_chunk(chunk, alt_text: str) -> float:
        text = getattr(chunk, "page_content", "") or ""
        alt_words = set(re.sub(r"[^a-z0-9]", " ", alt_text.lower()).split())
        chunk_words = set(re.sub(r"[^a-z0-9]", " ", text.lower()).split())
        if not alt_words or not chunk_words:
            return 0.0
        return len(alt_words & chunk_words) / max(len(alt_words), 1)

    for alt in alternatives:
        alt_text = " ".join(filter(None, [
            alt.get("name", ""),
            alt.get("emphasis", ""),
            alt.get("design_specs", ""),
            alt.get("rationale", ""),
        ]))
        scored = []
        for item in context_chunks:
            chunk = item[0] if isinstance(item, (list, tuple)) else item
            src = (getattr(chunk, "metadata", None) or {}).get("source", "")
            if not src:
                continue
            s = _score_chunk(chunk, alt_text)
            scored.append((s, src))
        scored.sort(key=lambda x: x[0], reverse=True)
        seen, sources = set(), []
        for s, src in scored:
            if s < _MIN_RELEVANCE:
                continue
            if src not in seen:
                seen.add(src)
                sources.append(src)
            if len(sources) >= 3:
                break
        alt["rag_sources"] = sources

    return alternatives


_NON_PHYSICAL = re.compile(
    r"\b(unchanged|existing|keep|retain|same|placeholder|n/?a)\b", re.I
)


def _cross_section_for_alternative(alternative: dict) -> list:
    """Return a usable cross-section list from all schemas the pipeline emits."""
    xs = [
        el for el in (alternative.get("cross_section") or [])
        if isinstance(el, dict) and el.get("label")
        and not _NON_PHYSICAL.search(el.get("label", ""))
    ]
    if xs:
        return xs

    extracted = []
    seen = set()

    def _add(label, width_m=None, width_ft=None):
        label = str(label or "").strip()
        if not label:
            return
        key = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if key in seen:
            return
        seen.add(key)
        el = {"label": label}
        if width_ft is not None:
            el["width_ft"] = width_ft
        elif width_m is not None:
            el["width_m"] = width_m
        extracted.append(el)

    for iv in alternative.get("interventions") or []:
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
                _add(el.get("label"), width_ft=width)
            else:
                _add(el.get("label"), width_m=width)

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
                    _add(label, width_m=width_m)

    return extracted


def _persona_fit_markdown(alternative: dict) -> list[str]:
    evals = alternative.get("persona_evaluations") or {}
    if not isinstance(evals, dict) or not evals:
        return []

    rows = ["**Persona Fit:**", "| Persona | Fit | Main reason |", "|---|---|---|"]
    for pname in sorted(evals.keys()):
        ev = evals.get(pname) or {}
        if not isinstance(ev, dict):
            continue
        text = " ".join(str(ev.get(k) or "") for k in (
            "proposed_safety", "proposed_comfort", "proposed_willingness",
            "key_concern", "recommendation",
        )).lower()
        if any(k in text for k in ("not assessed", "not applicable", "no specialist")):
            fit = "N/A"
        elif any(k in text for k in ("still concerned", "concern", "verify", "lacking", "limited")):
            fit = "Medium"
        else:
            fit = "High"
        reason = (
            ev.get("proposed_willingness")
            or ev.get("proposed_safety")
            or ev.get("key_concern")
            or "No narrative reason captured."
        )
        reason = re.sub(r"\s+", " ", str(reason)).strip()
        if len(reason) > 130:
            _cut = reason[:127].rstrip()
            _last_space = _cut.rfind(" ")
            if _last_space > 100:  # only back off to a word boundary if it does not gut the string
                _cut = _cut[:_last_space]
            reason = _cut.rstrip() + "..."
        rows.append(f"| {pname.replace('_', ' ')} | {fit} | {reason.replace('|', '/')} |")
    return rows + [""]


def format_alternatives_markdown(alternatives: list, recommended_index: int,
                                  tier_indices: dict = None) -> str:
    if not alternatives:
        return "_No design alternatives generated._"

    # Build tier label lookup from either tier_indices dict or recommendation_tier field
    _tier_label: dict = {}  # index → "Conventional" | "Transitional" | "Innovative"
    if tier_indices:
        for tier_name, idx in tier_indices.items():
            _tier_label[idx] = tier_name.capitalize()
    else:
        for i, alt in enumerate(alternatives):
            t = alt.get("recommendation_tier")
            if t:
                _tier_label[i] = t.capitalize()

    def _w_ft(el: dict) -> float:
        if "width_ft" in el:
            try:
                return float(el["width_ft"])
            except (TypeError, ValueError):
                pass
        if "width_m" in el:
            try:
                return float(el["width_m"]) * 3.28084
            except (TypeError, ValueError):
                pass
        return 0.0

    parts = [
        "# Design Alternatives\n",
        "The following design alternatives were developed to improve safety, "
        "accessibility, and vibrancy along the corridor while balancing the "
        "needs of all users.\n",
        "---\n",
    ]

    for i, alt in enumerate(alternatives):
        alt_num = i + 1
        concept_letter = chr(ord("A") + i)
        name = alt.get("name") or f"Option {alt_num}"
        tier = _tier_label.get(i)
        tier_badge = f"  〔{tier}〕" if tier else ""
        _is_conceptual = bool(alt.get("conceptual_only"))
        conceptual_badge = "  ⚠〔CONCEPTUAL〕" if _is_conceptual else ""

        parts.append(f"### Concept {concept_letter} · {name}{tier_badge}{conceptual_badge}\n")

        if _is_conceptual:
            parts.append(
                "> ⚠ **This alternative is presented for illustrative/aspirational "
                "purposes only and is not** part of the recommended set.\n"
            )

        description = (alt.get("description") or "").strip()
        if description:
            parts.append(f"**Description:** {description}\n")

        rationale = (alt.get("rationale") or "").strip()
        if rationale:
            parts.append(f"**Rationale:** {rationale}\n")

        tradeoffs = (alt.get("tradeoffs") or "").strip()
        if tradeoffs:
            parts.append(f"**Tradeoffs:** {tradeoffs}\n")

        core_tradeoff = (alt.get("core_tradeoff_oneliner") or "").strip()
        if core_tradeoff:
            parts.append(f"**Core Tradeoff:** {core_tradeoff}\n")

        emphasis = (alt.get("emphasis") or "").strip()
        if emphasis and emphasis != description and emphasis != rationale:
            parts.append(f"**Emphasis:** {emphasis}\n")

        xs = _cross_section_for_alternative(alt)
        design_specs_str = (alt.get("design_specs") or "").strip()
        spec_bullets = []

        xs_valid = [el for el in xs if isinstance(el, dict) and el.get("label")]
        _xs_label_keys = {
            re.sub(r"[^a-z0-9]", "", (el.get("label") or "").lower())
            for el in xs_valid
        }

        _GEOM_LINE_RE = re.compile(r":\s*-?\d+(\.\d+)?\s*(ft|feet|m|meters|metres)\b", re.I)
        if design_specs_str:
            for line in re.split(r"[;\n]", design_specs_str):
                line = line.strip().lstrip("-•*").strip()
                if len(line) <= 4:
                    continue
                line_key = re.sub(r"[^a-z0-9]", "", line.split(":")[0].lower())
                if line_key in _xs_label_keys:
                    continue
                if _GEOM_LINE_RE.search(line) and any(
                    k and k in line_key for k in _xs_label_keys
                ):
                    continue
                spec_bullets.append(line)

        if xs_valid:
            _total_ft = 0.0
            for el in xs_valid:
                w = _w_ft(el)
                _total_ft += w
                label = el.get("label", "?")
                if w > 0:
                    spec_bullets.append(f"{label}: {w:.0f} ft")
                else:
                    spec_bullets.append(label)
            if _total_ft > 0:
                spec_bullets.append(f"Total ROW: {_total_ft:.0f} ft")

        if spec_bullets:
            parts.append("**Design Specifications:**")
            for b in spec_bullets:
                parts.append(f"- {b}")
            parts.append("")

        rag_sources = alt.get("rag_sources") or []
        if rag_sources:
            parts.append(f"**RAG sources:** {', '.join(rag_sources[:5])}\n")

        if rationale:
            _blob = (alt.get("design_specs") or "") + rationale
            if re.search(r"\d{3}-\d{3}-\d{3}\s+traffic engineering manual", _blob, re.I):
                print(
                    f"  [RAGRender] WARN: alternative '{name}' may contain raw RAG chunk text "
                    f"in rationale/design_specs."
                )
            parts.append(f"**Why this is a good solution:** {rationale}\n")

        tradeoffs = (alt.get("tradeoffs") or "").strip()
        if tradeoffs:
            parts.append(f"**One-line tradeoff:** {tradeoffs}\n")

        parts.extend(_persona_fit_markdown(alt))

        attacks = alt.get("skeptic_attacks_on_this") or []
        if attacks:
            parts.append("**Skeptic attacks:**\n")
            for a in attacks:
                _a_text = (a.get("text", "").strip() if isinstance(a, dict) else str(a).strip())
                if not _a_text:
                    continue
                _a_source = a.get("source") if isinstance(a, dict) else None
                _a_suffix = f" *(source: {_a_source})*" if _a_source else ""
                parts.append(f"- {_a_text}{_a_suffix}")
            parts.append("")
        _verified = alt.get("verified_claims") or []
        if _verified:
            parts.append("**Standards checks performed:**\n")
            for _vc in _verified:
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
                parts.append(f"- {_vc_claim} *({_vc_label})*")
            parts.append("")

        image_path = alt.get("cross_section_image_path") or alt.get("cross_section_image")
        if image_path:
            parts.append("**Cross Section (AI-rendered):**\n")
            parts.append(f"![{name} cross section]({image_path})\n")
        elif alt.get("cross_section_image_unavailable"):
            parts.append(
                "_Cross-section image unavailable — see Design Specifications and "
                "Description above for this concept's geometry._\n"
            )
        # Alternatives outside the 3 shortlisted tracks never get a rendered
        # image (Stage 10 only runs for innovative/balanced/compliant), so no
        # placeholder is shown for those — the spec bullets above already
        # carry their geometry.

        parts.append("---\n")

    # ── 3-tier recommended alternatives comparison ─────────────────────────
    # NOTE: conceptual_only alternatives are never eligible to be surfaced as
    # "Recommended" — even if a stale tier_indices/recommendation_tier
    # assignment points at one (defensive guard).
    _tier_order = [("conventional", "Conventional"), ("transitional", "Transitional"), ("innovative", "Innovative")]
    _tier_alts = []
    for tier_key, tier_label in _tier_order:
        if tier_indices:
            idx = tier_indices.get(tier_key)
        else:
            idx = next((i for i, a in enumerate(alternatives)
                        if a.get("recommendation_tier") == tier_key), None)
        if idx is not None and 0 <= idx < len(alternatives):
            _cand = alternatives[idx]
            if _cand.get("conceptual_only"):
                continue
            _tier_alts.append((tier_label, idx, _cand))

    if _tier_alts:
        parts.append("## Recommended Alternatives\n")
        parts.append(
            "Three design options are recommended spanning the spectrum from "
            "compliance-first to most innovative, to inform decision-making and "
            "illustrate the full range of tradeoffs available.\n"
        )
        parts.append("---\n")
        for tier_label, idx, rec in _tier_alts:
            rec_name = rec.get("name") or f"Alternative {idx + 1}"
            rec_rationale = (rec.get("rationale") or rec.get("emphasis") or "").strip()
            rec_tradeoffs = (rec.get("tradeoffs") or "").strip()
            parts.append(f"### {tier_label}: Alternative {idx + 1} — {rec_name}\n")
            if rec_rationale:
                parts.append(f"{rec_rationale}\n")
            if rec_tradeoffs:
                parts.append(f"**Tradeoffs:** {rec_tradeoffs}\n")
            parts.append("")
        parts.append("---\n")
    elif (0 <= recommended_index < len(alternatives)
          and not alternatives[recommended_index].get("conceptual_only")):
        # Fallback: single recommended block for backward compat
        rec = alternatives[recommended_index]
        rec_num = recommended_index + 1
        rec_rationale = (rec.get("rationale") or rec.get("emphasis") or "").strip()
        parts.append("## Recommended Alternative\n")
        parts.append(
            f"**Alternative {rec_num}** is recommended as the Preferred Alternative. "
            f"It best achieves the project's safety, equity, and Complete Streets goals "
            f"while making efficient use of the existing right-of-way."
        )
        if rec_rationale:
            parts.append(f"\n{rec_rationale}")
        parts.append("\n---\n")

    # ── Conceptual / aspirational alternatives (excluded from Recommended) ─
    _conceptual_alts = [
        (i, a) for i, a in enumerate(alternatives)
        if a.get("conceptual_only")
    ]
    if _conceptual_alts:
        parts.append("## Conceptual / Aspirational Alternatives\n")
        parts.append(
            "The following alternative(s) are presented as conceptual/aspirational "
            "and are **not** recommended for implementation as designed. They are "
            "retained here for transparency and to illustrate what a more ambitious "
            "redesign could look like.\n"
        )
        parts.append("---\n")
        for idx, alt in _conceptual_alts:
            alt_name = alt.get("name") or f"Alternative {idx + 1}"
            parts.append(f"- **Alternative {idx + 1} — {alt_name}**: see full writeup above for details.")
        parts.append("\n---\n")

    return "\n".join(parts)