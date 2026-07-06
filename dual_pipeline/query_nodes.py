import os
import re
import json
from typing import List, Optional

from .state import (
    PipelineState,
    _rag_active,
    _tavily_active,
    get_confirmed_vision,
    get_confirmed_cross_section,
    get_confirmed_osm_data,
)
from .vision_nodes import _normalize_image_inputs
from dual_core import query_rewriter, full_crag_retrieve, llm, log_token_usage
from dual_agents import intersection_present_in_vision, route_specialist_agents, run_specialists_parallel
from prompt_logger import _log_prompt
from dual_directionality import resolve_oneway

try:
    from dual_retrieval import rerank_chunks
except Exception:
    def rerank_chunks(query, chunks, top_k=3):
        return list(chunks)[:top_k]


def _log_retrieved_chunks(label, chunks):
    """Print what actually made it into all_chunks for a retrieval call —
    including web-fallback chunks, which crag_evaluate never sees since
    they're appended after the judge already returned its verdict."""
    if not chunks:
        print(f"  [Retrieval:{label}] 0 chunks")
        return
    print(f"  [Retrieval:{label}] {len(chunks)} chunks")
    for c, score in chunks:
        src = (c.metadata or {}).get("source", "?")
        page = (c.metadata or {}).get("page", "?")
        tier = (c.metadata or {}).get("tier", "")
        snippet = (c.page_content or "").replace("\n", " ")[:120]
        score_label = "web" if score is None else f"{score:.3f}"
        print(f"    [{score_label}] {src} p.{page} {tier}: {snippet}...")
        

_SECTION_REF_RE = re.compile(
    r"(?:§\s*(?:R\d{3}(?:\.\d+)?|\d+[A-Z]?(?:\.\d+)?))|"
    r"(?:\bR\d{3}(?:\.\d+)?)|"
    r"(?:\b(?:Section|Chapter|Part|Table|Index)\s+\d+[A-Z]?(?:[.-]\d+)?)|"
    r"(?:\b\d+[A-Z]?\.\d+\b)",
    re.I,
)


def _dedupe_chunks(chunks, limit=18):
    seen, deduped = set(), []
    for c, score in chunks:
        md = getattr(c, "metadata", {}) or {}
        key = (md.get("source", ""), md.get("url", ""), c.page_content[:100])
        if key not in seen:
            seen.add(key)
            deduped.append((c, score))
        if len(deduped) >= limit:
            break
    return deduped


def _intervention_citation_query(iv):
    parts = [
        iv.get("title", ""),
        iv.get("image_evidence", ""),
        iv.get("standard_cited", ""),
        iv.get("description", "")[:160],
    ]
    raw = " ".join(p for p in parts if p).strip()
    return re.sub(r"\s+", " ", raw)[:280]


def _section_refs(text):
    refs = []
    for m in _SECTION_REF_RE.finditer(text or ""):
        ref = re.sub(r"\s+", " ", m.group(0).strip().lower())
        if len(ref) >= 2:
            refs.append(ref)
    return refs


def _norm_text(text):
    return re.sub(r"[^a-z0-9]+", " ", (text or "").lower())


def _citation_supported(iv, chunks):
    std = iv.get("standard_cited", "") or ""
    if not std.strip():
        return False, None

    std_norm = _norm_text(std)
    source_words = [w for w in std_norm.split() if len(w) > 3]
    refs = _section_refs(std)

    for c, score in chunks:
        md = getattr(c, "metadata", {}) or {}
        haystack = _norm_text(
            " ".join([
                c.page_content or "",
                md.get("source", ""),
                md.get("url", ""),
                md.get("section_title", ""),
            ])
        )
        has_source = any(w in haystack for w in source_words[:6]) if source_words else False
        if refs:
            compact_haystack = haystack.replace(" ", "")
            has_ref = any(_norm_text(r).replace(" ", "") in compact_haystack for r in refs)
            if has_source and has_ref:
                return True, c
        elif has_source:
            return True, c
    return False, None


def _downgrade_precise_standard(std):
    if not std:
        return std
    cleaned = _SECTION_REF_RE.sub("", std)
    cleaned = re.sub(r"\s*[;:,/–-]\s*$", "", cleaned).strip()
    cleaned = re.sub(r"\s{2,}", " ", cleaned)
    return (cleaned or "Standard/guidance document") + " — section needs verification"


def _tavily_verify_chunks(iv):
    if not _tavily_active():
        return []
    query = (
        f"{iv.get('title','')} {iv.get('standard_cited','')} "
        f"{iv.get('image_evidence','')} transportation standard"
    )
    query = re.sub(r"\s+", " ", query).strip()[:300]
    if not query:
        return []
    try:
        from langchain_community.tools.tavily_search import TavilySearchResults
        from langchain_core.documents import Document
        tavily_tool = TavilySearchResults(max_results=3)
        _log_prompt(f"tavily_citation_{iv.get('id','?')}", query)
        results = tavily_tool.invoke(query)
        chunks = []
        for r in (results or []):
            url = r.get("url", "")
            doc = Document(
                page_content=r.get("content", ""),
                metadata={
                    "source": url or "tavily_web",
                    "tier": "web_authoritative",
                    "chunk_level": "web",
                    "section_title": r.get("title", "web result"),
                    "page": 0,
                    "url": url,
                    "supports_intervention_id": iv.get("id"),
                    "supports_intervention_title": iv.get("title", ""),
                },
            )
            chunks.append((doc, 0.72))
        print(f"  [Tavily] citation check +{len(chunks)} chunks for: {iv.get('title','')[:55]}")
        return chunks
    except ImportError:
        print("  [Tavily] langchain_community not installed — targeted verification skipped.")
    except Exception as e:
        print(f"  [Tavily] citation check failed ({e}) — skipping.")
    return []


def verify_intervention_citations(interventions, base_chunks, vision_desc=""):
    verified_chunks = list(base_chunks or [])
    verdicts, gaps = [], []

    for iv in interventions:
        query = _intervention_citation_query(iv)
        if not query:
            iv["citation_status"] = "none"
            gaps.append(f"No citation query for intervention: {iv.get('title', '?')}")
            continue

        verdict, local_chunks, local_gaps = full_crag_retrieve(
            query,
            k=20,
            vision_desc=vision_desc,
            interventions=[iv],
            allow_web_fallback=False,
        )
        local_chunks = rerank_chunks(query, local_chunks, top_k=3)
        _log_retrieved_chunks(f"citation_local:{iv.get('title','')[:30]}", local_chunks)
        for c, _score in local_chunks:
            c.metadata = dict(c.metadata or {})
            c.metadata["supports_intervention_id"] = iv.get("id")
            c.metadata["supports_intervention_title"] = iv.get("title", "")
            c.metadata["verification_scope"] = "local_rag"
        verified_chunks.extend(local_chunks)
        local_ok, local_doc = _citation_supported(iv, local_chunks)
        local_snippet = (getattr(local_doc, "page_content", "") or "").strip() if local_ok else ""
        if local_ok and local_snippet:
            iv["citation_status"] = "verified_local_rag"
            iv["citation_source"] = local_doc.metadata.get("source", "local RAG")
            iv["citation_snippet"] = local_snippet[:280]
            verdicts.append(f"{iv.get('title','')[:40]}→local_verified")
            continue
        if local_ok and not local_snippet:
            verdicts.append(f"{iv.get('title','')[:40]}→local_match_no_snippet_downgraded")

        web_chunks = _tavily_verify_chunks(iv)
        verified_chunks.extend(web_chunks)
        _log_retrieved_chunks(f"citation_tavily:{iv.get('title','')[:30]}", web_chunks)
        web_ok, web_doc = _citation_supported(iv, web_chunks)
        web_snippet = (getattr(web_doc, "page_content", "") or "").strip() if web_ok else ""
        if web_ok and web_snippet:
            iv["citation_status"] = "verified_tavily"
            iv["citation_source"] = web_doc.metadata.get("url") or web_doc.metadata.get("source", "Tavily")
            iv["citation_snippet"] = web_snippet[:280]
            verdicts.append(f"{iv.get('title','')[:40]}→tavily_verified")
            continue

        iv["citation_status"] = "unverified"
        iv["standard_cited_original"] = iv.get("standard_cited", "")
        if _section_refs(iv.get("standard_cited", "")):
            iv["standard_cited"] = _downgrade_precise_standard(iv.get("standard_cited", ""))
        gaps.extend(local_gaps or [])
        gaps.append(f"Unverified citation for intervention: {iv.get('title', '?')}")
        verdicts.append(f"{iv.get('title','')[:40]}→citation_unverified")

    return interventions, _dedupe_chunks(verified_chunks, limit=24), verdicts, gaps


def node_router(state: PipelineState) -> PipelineState:
    print("\n[NODE] router")
    # Use confirmed_state snapshot (concerns.md fix)
    vision_desc = get_confirmed_vision(state) or ""
    typology = state.get("typology", "") or "UNDETERMINED"
    ix_present = intersection_present_in_vision(vision_desc)
    router_result = route_specialist_agents(typology, vision_desc, intersection_present=ix_present)
    run_log = dict(state.get("run_log") or {})
    run_log["router_fallback_used"] = router_result.get("fallback_used", False)
    return {**state, "router_result": router_result, "run_log": run_log}


def node_typology_classification(state: PipelineState) -> PipelineState:
    print("\n[NODE] typology_classification")
    # Use confirmed_state snapshot (concerns.md fix)
    vision_desc = get_confirmed_vision(state) or ""
    vision_error = state.get("vision_error", "") or ""

    vision_failed = bool(vision_error) and not vision_error.startswith("__VISION_WEAK__")

    if vision_failed:
        print("  (vision failed — typology UNDETERMINED; no site-specific downstream generation)")
        return {**state, "typology": "UNDETERMINED",
                "typology_confidence": "none", "typology_evidence": ""}

    if not vision_desc.strip():
        print("  (no vision — typology UNDETERMINED, text-only mode)")
        return {**state, "typology": "UNDETERMINED",
                "typology_confidence": "low", "typology_evidence": ""}

    prompt = (
        "You are a Complete Streets architect. From the vision description below, "
        "infer the STREET TYPOLOGY — do NOT pick from a fixed list; name the typology "
        "that best fits the land use, lane count, geometry, and context (e.g. "
        "'suburban commercial arterial', 'urban downtown main street', 'rural connector').\n\n"
        f"VISION DESCRIPTION:\n{vision_desc}\n\n"
        "Return ONLY valid JSON (no markdown fences):\n"
        '{"typology": "...", "confidence": "high|medium|low", '
        '"vision_evidence": "exact phrase(s) from the vision that justify this typology"}'
    )
    typology, confidence, evidence = "UNDETERMINED", "low", ""
    try:
        log_token_usage("typology_classification", prompt, max_context=120000)
        resp = llm.invoke(prompt)
        text = getattr(resp, "content", None) or str(resp)
        clean = text.strip().replace("```json", "").replace("```", "").strip()
        m = re.search(r"\{.*\}", clean, re.DOTALL)
        data = json.loads(m.group(0) if m else clean)
        typology = (data.get("typology") or "UNDETERMINED").strip()
        confidence = (data.get("confidence") or "low").strip()
        evidence = (data.get("vision_evidence") or "").strip()
        print(f"  Typology: {typology}  (confidence={confidence})")
        print(f"    Evidence: {evidence if evidence else '[MISSING]'}")
    except Exception as e:
        print(f"  ⚠ typology classification failed ({e}) — continuing UNDETERMINED.")

    return {**state, "typology": typology,
            "typology_confidence": confidence, "typology_evidence": evidence}


def _format_cross_section_text(cross_section: Optional[dict]) -> str:
    """Render the HITL-approved cross-section as a plain-text block for prompt
    injection. Text/numbers only — no image is ever passed here or downstream."""
    if not cross_section:
        return ""
    lines = []
    for k, v in cross_section.items():
        if v in (None, "", [], {}):
            continue
        lines.append(f"  - {k}: {v}")
    if not lines:
        return ""
    return "HITL-CONFIRMED CROSS-SECTION GEOMETRY (authoritative — treat as ground truth):\n" + "\n".join(lines)


def _build_transformation_queries(vision_desc: str, typology: str = "",
                                  corpus_sources: Optional[List[str]] = None,
                                  correction_memory: list = None,
                                  cross_section: Optional[dict] = None) -> List[str]:
    if not (vision_desc or "").strip():
        return []

    sources = "\n".join(f"  - {s}" for s in (corpus_sources or [])) or "  (source list unavailable)"
    from dual_hitl_issues import EVIDENCE_CONFIDENCE_BLOCK, build_hitl_exclusion_block

    exclusion = build_hitl_exclusion_block(vision_desc, correction_memory=correction_memory)
    cross_section_block = _format_cross_section_text(cross_section)
    cross_section_section = f"\n{cross_section_block}\n" if cross_section_block else ""
    prompt = (
        f"{exclusion}{EVIDENCE_CONFIDENCE_BLOCK}\n"
        "You are a retrieval-query writer for holistic Complete Streets redesign.\n"
        "The gap-based queries for this run already cover COMPLIANCE standards "
        "(e.g. MUTCD, ADA, local design manuals). Do NOT repeat those.\n\n"
        "Your job: write retrieval queries that surface INNOVATIVE, HOLISTIC redesign "
        "strategies from the corpus. Queries should be STRATEGY-FIRST — describe the "
        "design move, not the regulation:\n"
        "  Good: 'lane narrowing arterial speed reduction pedestrian safety'\n"
        "  Bad:  'MUTCD 3A.01 lane width requirements'\n\n"
        "Target strategies where the vision evidence warrants them:\n"
        "  • Road diet / cross-section reallocation / lane removal\n"
        "  • Protected bike lanes, cycle tracks, multimodal separation\n"
        "  • Pedestrian realm expansion, sidewalk widening\n"
        "  • Placemaking, street trees, green infrastructure\n"
        "  • Intersection geometry, raised crosswalks, pedestrian refuge\n"
        "  • Speed management, traffic calming, street narrowing\n"
        "  • Transit priority, bus lanes, freight curb management\n"
        "  • Before/after case studies and transformation examples\n\n"
        "Rules:\n"
        "- Write 6–10 queries, each targeting a distinct strategy.\n"
        "- Ground every query in something the vision audit actually observed "
        "(e.g. wide lanes → lane narrowing query; no bike facility → protected "
        "bike lane query). Do not invent facilities absent from the audit.\n"
        "- If HITL-confirmed cross-section geometry is provided below, prefer it "
        "over visual estimates when a query depends on exact widths/lane counts.\n"
        "- Do not name specific PDF files or hardcode document titles.\n"
        "- Return ONLY a valid JSON array of strings.\n\n"
        f"TYPOLOGY:\n{typology or 'UNDETERMINED'}\n"
        f"{cross_section_section}\n"
        f"AVAILABLE CORPUS SOURCES (for awareness only — do not anchor queries to filenames):\n"
        f"{sources}\n\n"
        f"VISION AUDIT:\n{vision_desc}\n"
    )
    try:
        log_token_usage("transformation_query_rewrite", prompt, max_context=120000)
        resp = llm.invoke(prompt)
        text = getattr(resp, "content", None) or str(resp)
        clean = text.strip().replace("```json", "").replace("```", "").strip()
        queries = json.loads(clean)
        if not isinstance(queries, list):
            return []
        result, seen = [], set()
        for q in queries:
            if not isinstance(q, str):
                continue
            q = re.sub(r"\s+", " ", q).strip()
            key = q[:60].lower()
            if q and key not in seen:
                seen.add(key)
                result.append(q)
        return result
    except Exception as e:
        print(f"  [TransformationRewrite] skipped ({e}).")
        return []


def node_query_rewrite(state: PipelineState) -> PipelineState:
    print("\n[NODE] query_rewrite")

    if not _rag_active():
        print("  [RAG] DISABLED — skipping query rewrite (no retrieval needed)")
        return {**state, "search_queries": []}

    vision_error = state.get("vision_error", "") or ""
    vision_failed = bool(vision_error) and not vision_error.startswith("__VISION_WEAK__")

    if vision_failed:
        print("  ⚠  Vision failed — skipping query rewrite; no evidence-grounded gaps available.")
        return {**state, "search_queries": []}

    # User query is passed as the retrieval seed — it contains domain context
    # (speed, road class, user priorities) not visible in the image, and also
    # serves as the fallback text_signal if issue-grounded gap extraction yields
    # nothing (see query_rewriter's generic LLM-rewrite fallback path).
    retrieval_seed = state.get("query") or ""

    # Pass confirmed identified issues through as structured data, not glued into
    # the seed string — gap extraction grounds directly on this list (see
    # dual_retrieval/core.py::_extract_gaps_with_llm) rather than re-deriving gaps
    # independently from raw vision text. Issues are HITL-confirmed before this
    # node runs.
    _issues = state.get("architect_obs") or []
    if _issues:
        print(f"  [QueryRewrite] grounding gap extraction in {len(_issues)} confirmed issue(s).")
    else:
        print("  [QueryRewrite] WARNING: no confirmed issues available — gap extraction "
              "will fall back to generic rewrite, not issue-grounded queries.")

    # Corridor context so the same issue text (e.g. "cracked pavement") resolves
    # to the right standards tier — a residential local road and an arterial
    # need different FDOT/NACTO guidance for the same defect. `direction` is not
    # a locked state field (no node currently writes state["direction"]); derived
    # here via the shared dual_directionality.resolve_oneway(), the single source
    # of truth used by every site that needs corridor directionality (persona_nodes,
    # agent_nodes, alternatives_nodes, dual_agents/loop.py). This replaced five
    # independent inline derivations that could silently disagree -- see audit P1
    # issue #6.
    _confirmed_cs = get_confirmed_cross_section(state) or {}
    _confirmed_osm = get_confirmed_osm_data(state) or {}
    _oneway = resolve_oneway(_confirmed_cs, _confirmed_osm)
    direction = "ONE_WAY" if _oneway else "TWO_WAY"
    road_classification = _confirmed_osm.get("road_classification", "") or ""
    typology = state.get("typology", "") or ""
    print(f"  [QueryRewrite] corridor context: typology={typology or 'UNDETERMINED'!r} "
          f"road_classification={road_classification or 'UNDETERMINED'!r} direction={direction}")

    queries = query_rewriter(
        retrieval_seed,
        get_confirmed_vision(state),
        corpus_sources=state.get("corpus_sources") or [],
        correction_memory=state.get("hitl_correction_memory") or [],
        identified_issues=_issues,
        typology=typology,
        road_classification=road_classification,
        direction=direction,
    )
    print(f"  Queries: {queries}")
    return {**state, "search_queries": queries}


def node_crag_retrieval(state: PipelineState) -> PipelineState:
    print("\n[NODE] crag_retrieval")
    all_chunks, verdicts, gaps = [], [], []
    vision_error = state.get("vision_error", "") or ""
    vision_failed = bool(vision_error) and not vision_error.startswith("__VISION_WEAK__")

    if vision_failed:
        print("  ⚠  Vision failed — skipping retrieval; no site-specific queries are legal.")
        return {**state, "all_chunks": [], "crag_verdicts": verdicts, "evidence_gaps": gaps}

    if not _rag_active():
        print("  [RAG] DISABLED — skipping local retrieval (vision-only mode)")
        if _tavily_active():
            print("  [Tavily] deferred — targeted citation checks run after interventions.")
        else:
            print("  [Tavily] disabled — local RAG only.")
        return {**state, "all_chunks": [], "crag_verdicts": verdicts, "evidence_gaps": gaps}

    if _tavily_active():
        print("  [Tavily] deferred — targeted citation checks run after interventions.")
    else:
        print("  [Tavily] disabled — local RAG only.")

    gap_chunks_all = []
    for sq in state["search_queries"]:
        # Use confirmed_state snapshot (concerns.md fix)
        confirmed_vision = get_confirmed_vision(state)

        verdict, chunks, g = full_crag_retrieve(
            sq,
            k=6,
            vision_desc=confirmed_vision,
            interventions=state.get("interventions"),
            allow_web_fallback=_tavily_active(),
        )
        # Rerank THIS query's chunks against ITS OWN query text before merging —
        # keeps the pool issue-specific instead of letting cross-encoder-blind
        # insertion order decide what survives the later global truncation.
        chunks = rerank_chunks(sq, chunks, top_k=3)
        for c, _score in chunks:
            c.metadata["retrieval_stage"] = "gap"
            c.metadata["retrieval_query"] = sq
        gap_chunks_all.extend(chunks)
        _log_retrieved_chunks(f"sq:{sq[:40]}", chunks)
        verdicts.append(f"{sq[:40]}→local_{verdict}")
        gaps.extend(g)
    all_chunks.extend(gap_chunks_all)
    
    # Use confirmed_state snapshot (concerns.md fix)
    confirmed_vision = get_confirmed_vision(state)

    # vision_semantic stage removed this session — redundant with gap-query
    # retrieval, since gap queries are derived from identified_issues, which
    # is itself derived from this same vision description. Kept as an empty
    # list (rather than deleting the variable) so the slot-cap merge below
    # doesn't need restructuring. Slots reallocated to gap/transformation.
    vision_chunks_all = []

    _transformation_queries = _build_transformation_queries(
        confirmed_vision,
        typology=state.get("typology", ""),
        corpus_sources=state.get("corpus_sources") or [],
        correction_memory=state.get("hitl_correction_memory") or [],
        # Text/numbers only, never the image — get_confirmed_cross_section
        # returns the HITL-approved dict (widths, lane counts, etc.), which
        # _format_cross_section_text renders as a plain-text block.
        cross_section=get_confirmed_cross_section(state),
    )
    if _transformation_queries:
        print(f"  [TransformationRewrite] {len(_transformation_queries)} vision-derived queries.")
        for i, tq in enumerate(_transformation_queries, 1):
            print(f"    {i:2d}. {tq}")
    transformation_chunks_all = []
    for tq in _transformation_queries:
        verdict_t, chunks_t, g_t = full_crag_retrieve(
            tq,
            k=3,
            vision_desc=confirmed_vision,
            interventions=state.get("interventions"),
            # Was hardcoded False — no cost/rate-limit basis for excluding
            # transformation queries from the same Tavily gate gap queries
            # already use (_tavily_active() is a single global toggle,
            # confirmed via dual_pipeline/state.py). Fixes asymmetry where an
            # "ambiguous"/"incorrect" transformation-stage query could never
            # reach web fallback even with Tavily enabled.
            allow_web_fallback=_tavily_active(),
        )
        chunks_t = rerank_chunks(tq, chunks_t, top_k=2)
        for c, _score in chunks_t:
            c.metadata["retrieval_stage"] = "transformation"
            c.metadata["retrieval_query"] = tq
        transformation_chunks_all.extend(chunks_t)
        _log_retrieved_chunks(f"transformation:{tq[:40]}", chunks_t)
        verdicts.append(f"transformation→local_{verdict_t}")
        gaps.extend(g_t)
    all_chunks.extend(transformation_chunks_all)

    # ── Per-stage dedup, BEFORE the slot cap ────────────────────────────────
    # Must dedup before slicing, not after: a duplicate chunk surviving inside
    # a stage's own list (e.g. the same page returned twice — once original
    # casing, once lowercased — by two near-identical query phrasings) eats a
    # cap slot that should go to a later query's genuinely distinct result.
    # Previously dedup ran only on the already-capped pool, so a duplicate
    # early in transformation_chunks_all could silently push an entire later
    # query's chunks (e.g. a 7.298-scoring intersection-geometry match) out
    # of consideration before dedup ever got a chance to remove the duplicate.
    def _dedup_stage(chunks):
        seen_stage, out = set(), []
        for c, score in chunks:
            key = c.page_content[:100].lower()
            if key not in seen_stage:
                seen_stage.add(key)
                out.append((c, score))
        return out

    gap_chunks_all = _dedup_stage(gap_chunks_all)
    vision_chunks_all = _dedup_stage(vision_chunks_all)
    transformation_chunks_all = _dedup_stage(transformation_chunks_all)

    # ── Reserved per-stage slots ────────────────────────────────────────────
    # Each stage is already reranked-and-sorted internally (best first per
    # query). Cap each stage's TOTAL contribution before the final merge so
    # gap queries (which fire most often, e.g. 8 queries x top_k=3 = up to 24
    # chunks) cannot fill all 20 slots before vision/transformation chunks —
    # which reliably verdict "correct" too — ever get a chance to be seen.
    _GAP_SLOT_CAP, _VISION_SLOT_CAP, _TRANSFORM_SLOT_CAP = 12, 0, 8  # sums to 20; vision stage removed, slots redistributed
    reserved_pool = (
        gap_chunks_all[:_GAP_SLOT_CAP]
        + vision_chunks_all[:_VISION_SLOT_CAP]
        + transformation_chunks_all[:_TRANSFORM_SLOT_CAP]
    )

    # Final cross-stage dedup — catches the rarer case of the same page
    # surfacing under both a gap query and a transformation query.
    seen, deduped = set(), []
    for c, score in reserved_pool:
        key = c.page_content[:100].lower()
        if key not in seen:
            seen.add(key)
            deduped.append((c, score))

    print(f"  [Provenance] {len(deduped)} deduped chunks — retrieval origin:")
    for c, score in deduped:
        stage = (c.metadata or {}).get("retrieval_stage", "?")
        rq = (c.metadata or {}).get("retrieval_query", "?")
        src = (c.metadata or {}).get("source", "?")
        page = (c.metadata or {}).get("page", "?")
        score_label = "web" if score is None else f"{score:.3f}"
        print(f"    [{score_label}] {src} p.{page} | stage={stage} | query={rq[:60]!r}")

    gap_queries = len(state.get("search_queries", []))
    transformation_count = len(_transformation_queries)
    print(f"  Retrieved: {gap_queries} gap-based + semantic vision + "
          f"{transformation_count} transformation queries = {len(deduped)} unique chunks")
    return {**state, "all_chunks": deduped, "crag_verdicts": verdicts, "evidence_gaps": gaps}