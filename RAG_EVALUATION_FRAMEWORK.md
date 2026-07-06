# RAG Evaluation Framework — Complete Streets Advisory System

## Overview

The RAG (Retrieval-Augmented Generation) evaluation framework used in this pipeline is a **multi-stage, hybrid retrieval + CRAG grading** system designed for transportation standards documents. It combines dense/sparse retrieval, cross-encoder reranking, LLM-based graded relevance verification, content-quality filtering, and optional web search fallback.

The framework is implemented primarily in `dual_retrieval.py` and `dual_core.py`.

---

## 1. Retrieval Architecture

### 1.1 Dense Retrieval (Vector Search)

- **Backend:** Qdrant (on HiPerGator) or ChromaDB (local/Ollama)
- **Embedding model:** `BAAI/bge-m3` (HiPerGator) or `nomic-embed-text` (local)
- **Query:** Natural-language search string produced by the LLM-based query rewriter
- **Output:** Top-k `(Document, score)` tuples via `similarity_search_with_relevance_scores()`

### 1.2 Sparse Retrieval (BM25)

- **Index:** Pre-computed BM25 index from the corpus document collection
- **Query tokenization:** Lowercased, whitespace-split query terms
- **Scoring:** BM25 Okapi relevance scores against tokenized corpus
- **Hybrid fusion:** Reciprocal Rank Fusion (RRF) merges dense and sparse results at `k=60`

### 1.3 Hybrid Fusion (`_rrf_fusion`)

Both retrieval streams are fused via Reciprocal Rank Fusion:

```python
score = 1.0 / (k + rank + 1)   # k = 60
```

Each document gets one score contribution from its rank in the dense result set and one from its rank in the sparse result set. The final list is sorted descending by aggregate RRF score.

---

## 2. Cross-Encoder Reranking (`rerank_chunks`)

**Purpose:** Re-score the top-k candidate set with a lightweight cross-encoder to push the most relevant chunks to the top before CRAG grading.

- **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (lazy-loaded, cached per process)
- **Input:** `(query, Document.page_content)` pairs from the hybrid retrieval output
- **Scoring:** Model predicts relevance scores; results sorted descending
- **Fallback:** If the cross-encoder is unavailable (missing dependency, download failure), transparently passes through the original retrieval order (top-k by RRF score)
- **Threshold:** Only applied when `len(chunks) > top_k` — no re-ranking on small candidate sets

---

## 3. Content-Quality Filtering (`_is_structurally_noisy`)

**Purpose:** Reject PDF-extraction artifacts before they reach CRAG grading — preventing TOC dot-leaders, numeric table dumps, and header/footer fragments from being cited verbatim in report output.

**Filters applied:**

| Criterion | Threshold | Rationale |
|---|---|---|
| Minimum word count | `< 8 words` | Too short to be citable prose |
| Alpha character ratio | `< 0.4` | Table/numeric dumps dominate non-alpha chars |
| TOC dot-leader pattern | `(?:\.\s*){5,}` | Table-of-contents page listings |
| Numeric row pattern | `^[\s\d.,;:%$/-]{10,}$` | Bare numeric data rows |

If filtering would remove **all** chunks (e.g. a corpus that genuinely only has table-style content for a query), the unfiltered set is used as a fallback.

---

## 4. CRAG Grading (`crag_evaluate`)

**Purpose:** An LLM call judges whether the retrieved chunks actually answer the query.

### Grading Prompt

The LLM receives:
- The original retrieval query
- The top 5 chunks (source, page, first 300 chars of content)

It responds with one of three verdicts:

| Verdict | Meaning | Action |
|---|---|---|
| `correct` | Chunks answer the query | Return as-is |
| `ambiguous` | Partial match | Return chunks; trigger web fallback for supplementation |
| `incorrect` | No match | Discard chunks; trigger web fallback |

### `full_crag_retrieve` Pipeline

```
query → hybrid_retrieve → score threshold (0.005) → noise filter → crag_evaluate
                                                                        ↓
                ┌──────────────────────────────────────────────────────────┐
                │  incorrect → web_search_fallback                        │
                │  ambiguous → keep + web_search_fallback supplementation  │
                │  correct   → return chunks                              │
                └──────────────────────────────────────────────────────────┘
```

### Score Threshold

Chunks with RRF scores below `0.005` are pre-filtered before grading. This drops the long tail of low-relevance candidates that inflate grading cost and noise. If the threshold would eliminate everything, the top 3 raw chunks are kept.

---

## 5. Web Search Fallback (`web_search_fallback`)

**Purpose:** When local corpus retrieval fails (CRAG verdict: `incorrect` or `ambiguous`), fall back to web search via Tavily.

### Search strategy

1. **Primary:** Use the original retrieval query
2. **Fallback 1:** If query is empty/weak (<5 chars), extract keywords from intervention titles (first 2 interventions, first 30 chars each)
3. **Fallback 2:** Use the vision description (first 200 chars)

### Domain restrictions

Tavily search is restricted to authoritative transportation domains:

- `fdot.gov`, `fhwa.dot.gov`, `dot.gov`, `trb.org`, `ada.gov`
- `aashto.org`, `nacto.org`, `ite.org`
- `sfplanning.org`, `planning.org`
- `ncbi.nlm.nih.gov`, `scholar.google.com`
- `designforall.org`, `pps.org`

---

## 6. LLM-Driven Query Rewriting (`query_rewriter`)

**Purpose:** Convert the raw vision description into targeted retrieval queries for each observable design gap.

### Two-Path Architecture

**Path 1 — LLM Gap Extraction (primary):**
- An LLM reads the full vision audit and structured infrastructure JSON
- Extracts every distinct safety/accessibility/design gap with evidence
- Writes one targeted retrieval query per gap
- Maintenance/enforcement issues are explicitly filtered out
- Low-evidence gaps (`relevance_score < 0.35`) are excluded
- The structured JSON (parsed by `extract_infrastructure_json`) is passed as compact signals — the LLM *decides* what gaps exist, no hardcoded taxonomy

**Path 2 — LLM Rewrite Fallback:**
- Triggered only when Path 1 returns no queries
- The LLM rewrites the vision description into search queries directly
- One query per gap, no minimum or maximum

### Gap Filtering Rules

| Rule | Implementation |
|---|---|
| Maintenance/enforcement exclusion | Keyword match against ~12 patterns (litter, debris, illegal parking, etc.) |
| Relevance threshold | `relevance_score >= 0.35` (0–1 scale produced by LLM per gap) |
| Deduplication | First 40 chars of query string as a set key |
| Unknown condition rule | "not discernible" / "unclear" → treat as gap; "not visible in image" → do not extract |

---

## 7. Citation Verification & Grading (`verify_intervention_citations`)

**Purpose:** After interventions are generated, verify each one's standard citation against the retrieved corpus.

### Per-Intervention Retrieval

Each intervention gets its own targeted retrieval call:

```python
verdict, local_chunks, gaps = full_crag_retrieve(
    query=intervention_citation_query(iv),  # title + evidence + standard
    k=20,
    vision_desc=vision_desc,
    interventions=[iv],
    allow_web_fallback=False,  # local RAG only for citation check
)
```

The 20 retrieved chunks are then reranked with the cross-encoder to top 3 before CRAG grading.

### Citation Statuses

| Status | Meaning |
|---|---|
| `verified_local_rag` | Standard citation found in local corpus with matching snippet |
| `verified_tavily` | Local RAG failed → Tavily web search confirmed it |
| `verified_tavily_no_snippet` | Tavily matched but no usable snippet extracted |
| `unverified` | No matching chunk found in either source |

For unverified citations, the standard reference is downgraded (section numbers stripped, document name preserved) and flagged for field verification.

---

## 8. RAG Evidence Attachment for Alternatives (`attach_rag_evidence_to_alternatives`)

**Purpose:** Annotate each design alternative with actual corpus passages that support its design specs.

### Method

1. Extract all standards references from each alternative (citations, sources, design_specs containing known standard names like NACTO/MUTCD/AASHTO)
2. For each reference, find the best-matching chunk using word overlap + retrieval score
3. Store the matching passage verbatim under `alt["rag_evidence"]`
4. If no chunk matches, record an explicit `"[Standard: X — no exact passage retrieved; value is practitioner knowledge]"` note

### Re-Ranking by Evidence Strength (`select_best_grounded_alternative`)

After evidence attachment, the recommended alternative may be re-ranked if:
- The LLM's declared recommendation has `rag_confidence < 0.5`
- Another alternative has `rag_confidence >= 0.15` higher
- Only flips when the evidence gap is substantial — does not override design judgment for well-grounded recommendations

---

## 9. Evaluation Metrics Summary

| Stage | Metric | Implementation |
|---|---|---|
| **Retrieval** | RRF score | Hybrid dense/sparse fusion, threshold `>= 0.005` |
| **Reranking** | Cross-encoder score | `ms-marco-MiniLM-L-6-v2` reorders candidates |
| **Quality** | Structural noise flag | Word count, alpha ratio, TOC/numeric patterns |
| **Grading** | CRAG verdict | LLM classifies as `correct` / `ambiguous` / `incorrect` |
| **Gap relevance** | LLM-assigned score | `0.0–1.0` per gap; threshold at `0.35` |
| **Citation** | Verification status | `verified_local_rag` / `verified_tavily` / `unverified` |
| **Evidence** | RAG confidence | Fraction of standard references matched to corpus chunks (0–1) |

---

## 10. Key Design Decisions

1. **No hardcoded gap taxonomy** — The LLM discovers gap types from the vision description, making the system generalisable to unseen road contexts
2. **Two-stage citation check** — Local RAG first, Tavily only as fallback; minimises API costs
3. **Structural noise pre-filter** — Prevents PDF extraction artifacts from polluting report citations (TOC lines, page numbers, table dumps)
4. **Cross-encoder between retrieval and grading** — Lightweight re-ranking cleans up the candidate set before the expensive LLM grading call
5. **Score threshold on RRF** — Avoids sending dozens of low-quality candidates to the LLM grader
6. **Evidence confidence for alternatives** — Enables transparent trade-off between design quality and evidence strength