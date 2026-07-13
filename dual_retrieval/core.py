import re
import json
from typing import List, Tuple
from langchain_core.documents import Document

from .helpers import (
    _repair_json_array,
    _llm_text,
    _rrf_fusion,
    _get_cross_encoder,
    _is_structurally_noisy,
    _extract_json_payload,
    _RERANK_FALLBACK_NOTED
)
from .prompts import _GAP_EXTRACTION_PROMPT

# Per-run retrieval cache keyed on (normalized_query, vectorstore_id).
# Prevents redundant embed+search when multiple specialists issue near-identical
# queries in the same pipeline execution (e.g. "ADA curb ramps" vs "ADA curb ramp").
# Cache is module-level so it survives across node calls within one run;
# call clear_retrieval_cache() at the start of each new pipeline run.
_RETRIEVAL_CACHE: dict = {}



def _extract_hitl_exclusions(vision_desc: str) -> list:
    """Return topics the user confirmed exist (i.e. NOT gaps)."""
    from dual_hitl_issues import extract_hitl_exclusions
    return extract_hitl_exclusions(vision_desc)


def _normalize_query_key(query: str) -> str:
    """Lowercase, collapse whitespace, strip punctuation for cache key."""
    q = (query or "").lower().strip()
    q = re.sub(r"[^\w\s]", " ", q)
    q = re.sub(r"\s+", " ", q).strip()
    return q


def clear_retrieval_cache() -> None:
    """Call once at the start of each pipeline run to reset the cache."""
    global _RETRIEVAL_CACHE
    _RETRIEVAL_CACHE.clear()


def hybrid_retrieve(vectorstore, bm25_index, *args, k=8):
    if len(args) == 4:
        bm25_corpus, bm25_metadata, bm25_texts, query = args
    elif len(args) == 3:
        # Back-compat: caller hasn't been updated to pass bm25_texts yet.
        bm25_corpus, bm25_metadata, query = args
        bm25_texts = None
    elif len(args) == 1:
        bm25_corpus, bm25_metadata, bm25_texts, query = [], [], None, args[0]
    else:
        raise TypeError(
            f"hybrid_retrieve: unexpected positional args ({len(args)}). "
            "Expected (bm25_corpus, bm25_metadata, bm25_texts, query) or (query,)."
        )
    dense = vectorstore.similarity_search_with_relevance_scores(query, k=k)
    if bm25_index is None:
        return dense
    tokens = query.lower().split()
    scores = bm25_index.get_scores(tokens)
    top_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    if bm25_texts is None:
        raise RuntimeError(
            "hybrid_retrieve: bm25_texts not provided — caller is using the old "
            "3-arg call signature, which reconstructs page_content from lowercased "
            "BM25 tokens and causes duplicate casing-variant chunks downstream. "
            "Update the call site to pass bm25_texts."
        )
    sparse = [
        (Document(page_content=bm25_texts[i], metadata=bm25_metadata[i]),
         float(scores[i]))
        for i in top_idx if scores[i] > 0
    ]
    return _rrf_fusion(dense, sparse)


def rerank_chunks(query: str, chunks: list, top_k: int = 3, min_score: float = 0.0) -> list:
    global _RERANK_FALLBACK_NOTED
    import dual_retrieval.helpers as h

    def _fallback():
        if not h._RERANK_FALLBACK_NOTED:
            print("[Rerank] cross-encoder unavailable — passing through top-k by retrieval order")
            h._RERANK_FALLBACK_NOTED = True
        return chunks[:top_k]

    if not chunks:
        return []
    if len(chunks) <= top_k:
        return chunks[:top_k]

    model = _get_cross_encoder()
    if model is None:
        return _fallback()

    try:
        pairs = [(query, doc.page_content) for doc, _ in chunks]
        scores = model.predict(pairs)
        ranked = sorted(
            ((doc, float(score)) for (doc, _), score in zip(chunks, scores)),
            key=lambda x: x[1],
            reverse=True,
        )
        # ms-marco-MiniLM-L-6-v2: scores at/below 0 are empirically irrelevant pairs.
        # A query can now legitimately return fewer than top_k chunks (or zero) —
        # loud failure over silently padding with a bad match.
        return [r for r in ranked[:top_k] if r[1] >= min_score]
    except Exception:
        return _fallback()


# def crag_evaluate(llm, query, chunks):
#     if not chunks:
#         return "incorrect", []
#     preview = "\n\n".join(
#         f"[{c.metadata['source']} p{c.metadata['page']}]: {c.page_content}"
#         for c, _ in chunks[:5]
#     )
#     print(f"  [CRAG Judge] query: {query[:80]}")
#     for c, score in chunks[:5]:
#         src = (c.metadata or {}).get("source", "?")
#         page = (c.metadata or {}).get("page", "?")
#         snippet = (c.page_content or "").replace("\n", " ")[:120]
#         score_label = "web" if score is None else f"{score:.3f}"
#         print(f"    [{score_label}] {src} p.{page}: {snippet}...")
#     prompt = (
#         f"QUERY: {query}\n\nCHUNKS:\n{preview}\n\n"
#         "Judge whether these chunks, taken together, would let someone answer the "
#         "query with specific, actionable guidance — not just tangentially related "
#         "background.\n"
#         "  correct    = at least one chunk directly and specifically addresses the query\n"
#         "  ambiguous  = chunks are topically related but none directly answers the query\n"
#         "  incorrect  = chunks are off-topic or irrelevant to the query\n\n"
#         "Reply with ONLY ONE word: correct, ambiguous, or incorrect"
#     )
#     print(f"\n[PROMPT:crag_judge]\n{prompt}\n{'-'*60}\n")
#     v_raw = _llm_text(llm.invoke(prompt)).strip().lower()
#     print(f"  [CRAG Judge] verdict: {v_raw[:80]}")
#     # Whole-word match, not first-token equality — the LLM doesn't always
#     # reply with a bare single word, and a naive substring check would let
#     # "correct" match inside "incorrect". Check "incorrect" first since it's
#     # the more specific token; there's no ordering issue for "ambiguous".
#     if re.search(r"\bincorrect\b", v_raw):
#         return "incorrect", []
#     if re.search(r"\bambiguous\b", v_raw):
#         return "ambiguous", chunks
#     if re.search(r"\bcorrect\b", v_raw):
#         return "correct", chunks
#     print(f"  [CRAG Judge] WARNING: unrecognized verdict '{v_raw[:80]}' — no whole-word match, defaulting to incorrect (fail-safe, triggers web fallback)")
#     return "incorrect", []

def crag_evaluate(llm, query, chunks, verbose=False):
    if not chunks:
        return "incorrect", []
    preview = "\n\n".join(
        f"[{c.metadata['source']} p{c.metadata['page']}]: {c.page_content}"
        for c, _ in chunks[:5]
    )
    prompt = (
        f"QUERY: {query}\n\nCHUNKS:\n{preview}\n\n"
        "Judge whether these chunks, taken together, would let someone answer the "
        "query with specific, actionable guidance — not just tangentially related "
        "background.\n"
        "  correct    = at least one chunk directly and specifically addresses the query\n"
        "  ambiguous  = chunks are topically related but none directly answers the query\n"
        "  incorrect  = chunks are off-topic or irrelevant to the query\n\n"
        "Reply with ONLY ONE word: correct, ambiguous, or incorrect"
    )
    if verbose:
        print(f"  [CRAG Judge] query: {query[:80]}")
        for c, score in chunks[:5]:
            src = (c.metadata or {}).get("source", "?")
            page = (c.metadata or {}).get("page", "?")
            snippet = (c.page_content or "").replace("\n", " ")[:120]
            score_label = "web" if score is None else f"{score:.3f}"
            print(f"    [{score_label}] {src} p.{page}: {snippet}...")
        print(f"\n[PROMPT:crag_judge]\n{prompt}\n{'-'*60}\n")

    v_raw = _llm_text(llm.invoke(prompt)).strip().lower()

    # Whole-word match, not first-token equality — the LLM doesn't always
    # reply with a bare single word, and a naive substring check would let
    # "correct" match inside "incorrect". Check "incorrect" first since it's
    # the more specific token; there's no ordering issue for "ambiguous".
    if re.search(r"\bincorrect\b", v_raw):
        verdict, result_chunks = "incorrect", []
    elif re.search(r"\bambiguous\b", v_raw):
        verdict, result_chunks = "ambiguous", chunks
    elif re.search(r"\bcorrect\b", v_raw):
        verdict, result_chunks = "correct", chunks
    else:
        print(f"  [CRAG Judge] WARNING: unrecognized verdict '{v_raw[:80]}' — no whole-word match, defaulting to incorrect (fail-safe, triggers web fallback)")
        verdict, result_chunks = "incorrect", []

    if verbose:
        print(f"  [CRAG Judge] verdict: {v_raw[:80]}")
    else:
        print(f"\n[{verdict}] {query[:80]}")
        for c, score in chunks[:2]:
            src = (c.metadata or {}).get("source", "?")
            page = (c.metadata or {}).get("page", "?")
            snippet = (c.page_content or "").replace("\n", " ")[:150]
            score_label = "web" if score is None else f"{score:.3f}"
            print(f"  [{score_label}] {src} p.{page}: {snippet}…")

    return verdict, result_chunks

def web_search_fallback(tavily_key, query, interventions=None, vision_desc=""):
    if not tavily_key:
        return []
    
    search_query = query.strip() if query else ""
    if not search_query or len(search_query) < 5:
        if interventions:
            keywords = [iv.get("title", "")[:30] for iv in interventions[:2]]
            search_query = " ".join(kw for kw in keywords if kw)
        
        if not search_query and vision_desc:
            search_query = vision_desc[:200]
        
        if search_query:
            print(f"[Tavily] Query weak/empty, using fallback: {search_query[:50]}...")
    
    if not search_query:
        return []
    
    try:
        from tavily import TavilyClient
        resp = TavilyClient(api_key=tavily_key).search(
            query=search_query,
            search_depth="advanced",
            include_domains=[
                "fdot.gov", "fhwa.dot.gov", "dot.gov", "trb.org", "ada.gov",
                "aashto.org", "nacto.org", "ite.org",
                "sfplanning.org", "planning.org", "planning.la.gov",
                "ncbi.nlm.nih.gov", "scholar.google.com",
                "designforall.org", "pps.org",
            ],
            max_results=5,
        )
        return [
            {
                "text": r.get("content", ""),
                "source": r.get("url", "web"),
                "tier": "web_authoritative",
                "chunk_level": "web",
                "section_title": r.get("title", ""),
                "page": 0,
            }
            for r in resp.get("results", [])
        ]
    except Exception as e:
        print(f"  [Tavily] web-search error: {e}")
        return []


def full_crag_retrieve(vectorstore, bm25_index, *args, k=8, vision_desc="", interventions=None, allow_web_fallback=True):
    if len(args) == 6:
        bm25_corpus, bm25_metadata, bm25_texts, llm, tavily_key, query = args
    elif len(args) == 5:
        # Back-compat: caller hasn't been updated to pass bm25_texts yet.
        bm25_corpus, bm25_metadata, llm, tavily_key, query = args
        bm25_texts = None
    elif len(args) == 3:
        llm, tavily_key, query = args
        bm25_corpus, bm25_metadata, bm25_texts = [], [], None
    elif len(args) == 2:
        tavily_key, query = args
        raise TypeError("full_crag_retrieve: llm is required")
    else:
        raise TypeError(
            f"full_crag_retrieve: unexpected positional args ({len(args)}). "
            "Expected (bm25_corpus, bm25_metadata, llm, tavily_key, query) "
            "or (llm, tavily_key, query)."
        )

    # ── Cache lookup ──────────────────────────────────────────────────────────
    _cache_key = (_normalize_query_key(query), id(vectorstore), allow_web_fallback)
    if _cache_key in _RETRIEVAL_CACHE:
        print(f"  [RetrievalCache] HIT for query: '{query[:60]}'")
        return _RETRIEVAL_CACHE[_cache_key]
    # ─────────────────────────────────────────────────────────────────────────

    raw = hybrid_retrieve(vectorstore, bm25_index, bm25_corpus, bm25_metadata, bm25_texts, query, k=k)
    _SCORE_THRESHOLD = 0.005
    raw = [(doc, score) for doc, score in raw if score >= _SCORE_THRESHOLD] or raw[:3]

    _clean_raw = [(doc, score) for doc, score in raw
                   if not _is_structurally_noisy(doc.page_content)]
    raw = _clean_raw or raw

    verdict, chunks = crag_evaluate(llm, query, raw)
    gaps = []
    if verdict == "incorrect":
        web = web_search_fallback(tavily_key, query, interventions=interventions, vision_desc=vision_desc) if allow_web_fallback else []
        if web:
            chunks = [(Document(page_content=r["text"], metadata=r), None) for r in web]
            verdict = "web_fallback"
        else:
            gaps.append(f"No reliable source for: {query}")
            # Previously reverted to `chunks = raw` here — silently un-doing
            # crag_evaluate's own "incorrect" verdict and letting judged-bad
            # chunks through anyway. Keep chunks empty; the gap is already
            # recorded above. Loud failure over silent masking.
            chunks = []
    elif verdict == "ambiguous":
        web = web_search_fallback(tavily_key, query, interventions=interventions, vision_desc=vision_desc) if allow_web_fallback else []
        if web:
            chunks = chunks + [
                (Document(page_content=r["text"], metadata=r), None) for r in web
            ]
            verdict = "ambiguous+web"

    result = verdict, chunks, gaps
    _RETRIEVAL_CACHE[_cache_key] = result
    return result


def _extract_gaps_with_llm(llm, vision_description: str, infra: dict,
                           corpus_sources: list = None,
                           correction_memory: list = None,
                           identified_issues: list = None,
                           typology: str = "",
                           road_classification: str = "",
                           direction: str = "") -> List[str]:
    def _is_signal_value(value) -> bool:
        if value is None:
            return False
        if isinstance(value, str):
            return value.strip().lower() not in ("", "?", "unknown", "null", "not determinable")
        if isinstance(value, (list, tuple, set)):
            return any(_is_signal_value(v) for v in value)
        if isinstance(value, dict):
            return any(_is_signal_value(v) for v in value.values())
        return True

    def _flatten_signals(obj, prefix=""):
        rows = []
        if isinstance(obj, dict):
            for key, value in obj.items():
                path = f"{prefix}.{key}" if prefix else str(key)
                rows.extend(_flatten_signals(value, path))
        elif isinstance(obj, (list, tuple, set)):
            cleaned = [str(v).strip() for v in obj if _is_signal_value(v)]
            if cleaned:
                rows.append(f"{prefix}=[{', '.join(cleaned)}]")
        elif _is_signal_value(obj):
            rows.append(f"{prefix}={obj}")
        return rows

    from dual_hitl_issues import ensure_issue_ids

    issues_catalog = [
        {"id": it["id"], "title": it.get("title", ""), "body": (it.get("body") or "")[:280],
         "category": it.get("category", "")}
        for it in ensure_issue_ids(identified_issues or [])
    ]
    valid_issue_ids = {it["id"] for it in issues_catalog}

    if not issues_catalog:
        print(
            "  [QueryRewriter] WARNING: no identified_issues provided — gap extraction "
            "cannot ground queries in approved issues; skipping issue-grounded extraction "
            "(falls through to the generic LLM-rewrite fallback in query_rewriter)."
        )
        return []

    signals_parts = _flatten_signals(infra or {})
    signals_block = "\n".join(signals_parts) if signals_parts else "(JSON parse unavailable)"

    if corpus_sources:
        sources_block = "\n".join(f"  - {s}" for s in corpus_sources)
    else:
        sources_block = "  (corpus source list unavailable — use best-judgment standard names)"

    from dual_hitl_issues import build_hitl_exclusion_block, filter_gap_queries_against_hitl

    _exclusion_block = build_hitl_exclusion_block(
        vision_description, correction_memory=correction_memory,
    )

    corridor_context = (
        f"Road classification : {road_classification or 'UNDETERMINED'}\n"
        f"Corridor typology    : {typology or 'UNDETERMINED'}\n"
        f"Direction            : {direction or 'UNDETERMINED'}"
    )

    prompt = _exclusion_block + _GAP_EXTRACTION_PROMPT.format(
        identified_issues=json.dumps(issues_catalog, indent=2),
        corridor_context=corridor_context,
        corpus_sources=sources_block,
        signals=signals_block,
        vision_description=vision_description,
    )

    resp = _llm_text(llm.invoke(prompt))
    clean = resp.strip().replace("```json", "").replace("```", "").strip()

    try:
        gaps = _repair_json_array(clean)
        if not isinstance(gaps, list):
            raise ValueError(f"Expected a JSON array, got {type(gaps).__name__}")
    except Exception as e:
        _raw_preview = (clean[:2000] + ("…" if len(clean) > 2000 else "")) if clean else "(empty)"
        print(f"  [QueryRewriter] Gap extraction raw output: {_raw_preview}")
        print(f"  [QueryRewriter] Gap extraction JSON parse failed ({e}); "
              f"falling back to raw LLM rewrite.")
        return []

    queries = []
    seen_keys = set()
    _maintenance_keywords = [
        "illegal parking", "unauthorized parking",
        "litter", "debris", "trash", "rubbish",
        "loose gravel", "loose stones", "loose chips",
        "lack of enforcement", "policing",
        "temporary closure", "seasonal condition",
    ]
    
    for gap in gaps:
        if not isinstance(gap, dict):
            continue
        q = (gap.get("retrieval_query") or "").strip()
        gap_type = (gap.get("gap_type") or "").strip()
        evidence = (gap.get("evidence") or "").strip()
        issue_id = (gap.get("issue_id") or "").strip()
        likely_standard = (gap.get("likely_standard") or "").strip()
        if not q:
            continue

        if issue_id not in valid_issue_ids:
            print(
                f"  [QueryRewriter] SKIPPING gap with no matching identified issue: "
                f"gap={gap_type!r} issue_id={issue_id!r}"
            )
            continue

        combined_text = (gap_type + " " + q + " " + evidence).lower()
        if any(kw in combined_text for kw in _maintenance_keywords):
            print(f"  [QueryRewriter] SKIPPING maintenance gap: gap={gap_type!r}")
            continue

        relevance_score = float(gap.get("relevance_score") or 0.0)
        if relevance_score < 0.35:
            print(f"  [QueryRewriter] SKIPPING low-relevance gap: gap={gap_type!r} score={relevance_score:.2f}")
            continue

        key = q[:40].lower()
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if evidence:
            print(f"  [QueryRewriter] gap={gap_type!r} | issue={issue_id!r} | "
                  f"score={relevance_score:.2f} | evidence={evidence!r}")
            print(f"    query={q!r}" + (f" | likely_standard={likely_standard!r}" if likely_standard else ""))
        queries.append(q)

    queries = filter_gap_queries_against_hitl(
        queries, vision_description, correction_memory=correction_memory,
    )

    if not queries:
        _raw_preview = (resp[:2000] + ("…" if len(resp) > 2000 else "")) if resp else "(empty)"
        print(f"  [QueryRewriter] Gap extraction raw output: {_raw_preview}")

    return queries


def extract_road_name_hint(vision_desc: str = "", query: str = "") -> str:
    import re as _re

    _ROUTE_PATTERNS = [
        r'\b(?:US|SR|SH|CR|FM|I|Interstate|Route|Hwy|Hway)\s*[-–]?\s*\d[\w]*\b',
        r'\b(?:A\d[A-Z]?|[A-Z]{1,3}-?\d{1,4}[A-Z]?)\b',
    ]
    _STREET_PATTERNS = [
        r'\b(?:N\.?W\.?|S\.?W\.?|N\.?E\.?|S\.?E\.?)\s+\d+\w*\s+(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Way|Court|Ct|Place|Pl|Terrace|Ter|Trail|Trl|Parkway|Pkwy|Expressway|Expy)\b',
        r'\b(?:[A-Z][a-z]{4,}(?:\s+[A-Z][a-z]+)*|[A-Z][a-z]+\s+[A-Z][a-z]+)\s+(?:Street|St|Avenue|Ave|Boulevard|Blvd|Road|Rd|Drive|Dr|Lane|Ln|Way|Court|Ct|Place|Pl|Terrace|Ter|Trail|Trl|Parkway|Pkwy|Expressway|Expy)\b',
    ]

    for source in (vision_desc, query):
        if not source:
            continue
        for pat in _ROUTE_PATTERNS:
            m = _re.search(pat, source, _re.IGNORECASE)
            if m:
                hint = m.group(0).strip()
                print(f"  [OSM] Road name hint extracted: {hint!r} (from {'vision' if source is vision_desc else 'query'})")
                return hint
        for pat in _STREET_PATTERNS:
            m = _re.search(pat, source)
            if m:
                hint = m.group(0).strip()
                print(f"  [OSM] Road name hint extracted: {hint!r} (from {'vision' if source is vision_desc else 'query'})")
                return hint

    return ""


def attach_rag_evidence_to_alternatives(
    alternatives: list,
    context_chunks: list,
    snippet_chars: int = 280,
) -> list:
    if not alternatives or not context_chunks:
        return alternatives

    def _norm(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()

    _STD_TOKENS = re.compile(
        r"\b(?:NACTO|MUTCD|AASHTO|PROWAG|ADA|FDOT|FHWA|NCHRP|ITE|NFPA|ANSI"
        r"|Vision Zero|CPTED|Green Book|HSM|IESNA|RP-8)\b",
        re.I,
    )

    chunk_index = []
    for doc, score in context_chunks:
        content = (doc.page_content or "").strip()
        if not content or _is_structurally_noisy(content):
            continue
        md = getattr(doc, "metadata", {}) or {}
        source = md.get("source", "") or md.get("url", "") or ""
        haystack = _norm(content + " " + source + " " + md.get("section_title", ""))
        chunk_index.append((content, haystack, source, float(score or 0)))

    def _best_chunk_for(query_terms: list, used_snippets: set) -> tuple:
        if not query_terms:
            return None, None
        std_terms = [t for t in query_terms if _STD_TOKENS.match(t)]
        gen_terms = [t for t in query_terms if not _STD_TOKENS.match(t) and len(t) > 3]
        if not std_terms and not gen_terms:
            return None, None

        best_score   = 0.0
        best_content = None
        best_source  = None

        for content, haystack, source, retrieval_score in chunk_index:
            std_hits = sum(3 for t in std_terms if t.lower() in haystack)
            gen_hits = sum(1 for t in gen_terms if t in haystack)
            total    = std_hits + gen_hits
            denom    = max(len(std_terms) * 3 + len(gen_terms), 1)
            overlap  = total / denom
            min_ok   = (std_hits > 0) or (gen_terms and overlap >= 0.4)
            combined = overlap + retrieval_score * 0.1
            if combined > best_score and min_ok:
                sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", content)
                             if len(s.split()) >= 8]
                if sentences:
                    all_terms = std_terms + gen_terms
                    candidate = max(
                        sentences,
                        key=lambda s: sum(1 for t in all_terms if t in _norm(s))
                    )[:snippet_chars]
                else:
                    candidate = content[:snippet_chars]
                if candidate in used_snippets and best_content:
                    continue
                best_score = combined
                best_content = candidate
                best_source = source

        if best_content:
            used_snippets.add(best_content)
        return best_content, best_source

    def _intervention_query_terms(iv: dict) -> list:
        terms = []
        for field in ("standard_cited", "rag_sourced_detail", "title", "description", "design_dimension"):
            text = (iv.get(field) or "").strip()
            if not text or text.lower() in ("n/a", "none", ""):
                continue
            for token in re.split(r"[\s,;:]+", text):
                token = token.strip()
                if _STD_TOKENS.match(token):
                    terms.append(token)
                elif len(token) > 3:
                    terms.append(_norm(token))
        _iid = iv.get("id")
        if _iid is not None:
            terms.append(f"intervention_{_iid}")
        return list(dict.fromkeys(terms))

    for alt in alternatives:
        if not isinstance(alt, dict):
            continue

        interventions    = alt.get("interventions") or []
        evidence: dict   = {}
        matched_sources  = []
        used_snippets: set = set()

        for iv in interventions:
            if not isinstance(iv, dict):
                continue
            iv.pop("_rag_snippet", None)
            iv.pop("_rag_chunk_source", None)
            if iv.get("citation_snippet") and iv.get("citation_status") in (
                "verified_local_rag", "verified_tavily"
            ):
                iv_label = (iv.get("title") or iv.get("id") or "intervention")[:60]
                std      = (iv.get("standard_cited") or "").strip()
                std_tag  = f" [{std}]" if std and std.lower() not in ("n/a", "none", "") else ""
                key      = f"{iv_label}{std_tag}"
                evidence[key] = iv["citation_snippet"]
                matched_sources.append(iv.get("citation_source") or "verified")
                iv["_rag_chunk_source"] = iv.get("citation_source")
                iv["_rag_snippet"]      = iv["citation_snippet"]
                continue
            terms = _intervention_query_terms(iv)
            if not terms:
                iv["_rag_snippet"] = (
                    "[No specific passage retrieved — standard practitioner knowledge]"
                )
                continue
            snippet, source = _best_chunk_for(terms, used_snippets)
            iv_label = (iv.get("title") or iv.get("id") or "intervention")[:60]
            std      = (iv.get("standard_cited") or "").strip()
            std_tag  = f" [{std}]" if std and std.lower() not in ("n/a", "none", "") else ""
            key      = f"{iv_label}{std_tag}"

            if snippet and source:
                evidence[key] = snippet
                matched_sources.append(source)
                iv["_rag_chunk_source"] = source
                iv["_rag_snippet"]      = snippet
            else:
                std_match = _STD_TOKENS.search(" ".join(terms))
                std_name  = std_match.group(0) if std_match else iv_label
                fallback = (
                    "[No specific passage retrieved — standard practitioner knowledge]"
                )
                evidence[key] = fallback
                iv["_rag_snippet"] = fallback

        alt["rag_evidence"] = evidence

        seen_src, real_sources = set(), []
        for src in matched_sources:
            if src not in seen_src:
                seen_src.add(src)
                real_sources.append(src)
        alt["rag_sources"] = real_sources

        if evidence:
            matched = sum(1 for v in evidence.values() if not v.startswith("[Standard:"))
            alt["rag_confidence"] = round(matched / len(evidence), 3)
            print(f"  [RAGEvidence] alt '{alt.get('name','?')[:40]}': "
                  f"{matched}/{len(evidence)} interventions matched to corpus chunks "
                  f"(confidence={alt['rag_confidence']:.2f}).")
        else:
            alt["rag_confidence"] = 0.0

    return alternatives


def select_best_grounded_alternative(
    alternatives: list,
    recommended_index: int = 0,
    min_margin: float = 0.15,
) -> Tuple[int, str]:
    if not alternatives or not (0 <= recommended_index < len(alternatives)):
        return recommended_index, None

    current = alternatives[recommended_index]
    current_conf = current.get("rag_confidence")
    if current_conf is None:
        return recommended_index, None

    if current_conf >= 0.5:
        return recommended_index, None

    best_idx, best_conf = recommended_index, current_conf
    for i, alt in enumerate(alternatives):
        if i == recommended_index:
            continue
        conf = alt.get("rag_confidence")
        if conf is None:
            continue
        if conf > best_conf:
            best_idx, best_conf = i, conf

    if best_idx != recommended_index and (best_conf - current_conf) >= min_margin:
        reason = (
            f"Re-ranked recommendation from '{current.get('name','?')}' "
            f"(rag_confidence={current_conf:.2f}) to "
            f"'{alternatives[best_idx].get('name','?')}' "
            f"(rag_confidence={best_conf:.2f}) — the original recommendation's "
            f"design specs were mostly unsupported by retrieved standards chunks "
            f"(practitioner knowledge only), while this alternative is better "
            f"corpus-backed."
        )
        print(f"  [RAGEvidence] ⚠ {reason}")
        return best_idx, reason

    return recommended_index, None


def query_rewriter(llm, original_query: str, vision_description: str = "",
                   corpus_sources: list = None,
                   correction_memory: list = None,
                   identified_issues: list = None,
                   typology: str = "",
                   road_classification: str = "",
                   direction: str = "") -> List[str]:
    from dual_vision import extract_infrastructure_json

    text_signal    = (original_query or "").strip()
    raw_desc       = vision_description or ""
    is_error       = raw_desc.startswith("__VISION_ERROR__:")
    is_weak        = raw_desc.startswith("__VISION_WEAK__:")
    clean_desc     = raw_desc.replace("__VISION_WEAK__: ", "").replace("__VISION_WEAK__:", "").strip()
    clean_desc     = clean_desc.replace("__VISION_ERROR__: ", "").replace("__VISION_ERROR__:", "").strip()

    if is_error or (not clean_desc and not text_signal):
        raise RuntimeError(
            "[QueryRewriter] Cannot generate queries: vision failed or returned empty. "
            "Check vision model output before proceeding."
        )

    if is_weak:
        clean_desc = (
            "[NOTE: vision output was incomplete — only extract gaps with clear "
            "evidence in the text below; do NOT invent observations]\n\n" + clean_desc
        )

    infra = extract_infrastructure_json(raw_desc) if raw_desc else None
    queries = _extract_gaps_with_llm(
        llm, clean_desc or text_signal, infra,
        corpus_sources=corpus_sources,
        correction_memory=correction_memory,
        identified_issues=identified_issues,
        typology=typology,
        road_classification=road_classification,
        direction=direction,
    )

    if queries:
        quality_tag = "(weak vision — LLM gap extraction)" if is_weak else "(LLM gap extraction)"
        print(f"  [QueryRewriter] {len(queries)} queries via {quality_tag}")
        return queries

    raise RuntimeError(
        "[QueryRewriter] Gap extraction returned no queries. This means either: "
        "no identified_issues were provided, all extracted gaps scored below the "
        "0.35 relevance threshold, every gap was filtered as maintenance/enforcement "
        "or HITL-excluded, or the LLM's JSON response failed to parse. Check the "
        "'[QueryRewrite] Gap extraction raw output' log line above for the raw LLM "
        "response, and confirm identified_issues is non-empty for this corridor."
    )