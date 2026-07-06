# Complete Streets Advisory System - Technical Report

**Date:** June 2026 | **Version:** v2.6
**Project:** Complete Streets Advisory Pipeline with Human-in-the-Loop Learning

---

## Table of Contents

1. [System Overview](#system-overview)
2. [Quick Start](#quick-start)
3. [Architecture](#architecture)
4. [File Structure & Components](#file-structure--components)
5. [Data Flow Pipeline](#data-flow-pipeline)
6. [Key Prompts & Injections](#key-prompts--injections)
7. [Example Workflow](#example-workflow)
8. [Human-in-the-Loop (HITL) Mechanism](#human-in-the-loop-hitl-mechanism)
9. [Feedback & Learning Loop](#feedback--learning-loop)
10. [Configuration & Toggles](#configuration--toggles)
11. [Limitations & Future Work](#limitations--future-work)
12. [Changelog](#changelog)
13. [Conclusion](#conclusion)
14. [Appendix: Key Files](#appendix-key-files)

---

## System Overview

An AI-powered road safety pipeline that generates evidence-based, multi-stakeholder road design recommendations. Components:

- **Vision analysis** — Gemini Flash 2.5 API (cloud, no local GPU)
- **Corrective RAG (CRAG)** — hybrid dense (BAAI/bge-m3) + sparse BM25 search with Reciprocal Rank Fusion
- **Multi-persona evaluation** — 6 vulnerable-user personas + 1 licensed engineer (architect)
- **Human-in-the-Loop (HITL)** review via Jupyter Notebook
- **LLM-as-Judge** quality control (Navigator/Nemotron default, GPT-4o alternative)
- **Persistent learning** — judge rules + synthetic feedback chunks injected into future runs
- **PDF report generation** with stakeholder recommendations and standards citations

### Infrastructure

- **Compute:** HiPerGator HPC, 1 GPU core (HGB200) + 128GB RAM
- **Main LLM:** Qwen 2.5 72B (GPTQ-Int4)
- **Vision:** Gemini Flash 2.5 API
- **Vectorstore:** Qdrant in-memory (disk-persistable for production)
- **Execution:** Jupyter Notebook for pauseable, interactive runs

### Latency (warm GPU)

| Node | Latency | Notes |
|---|---|---|
| Vision (Gemini) | ~200ms | API call |
| Query Rewrite | ~800ms | Qwen |
| Hybrid Retrieval | ~400ms | dense ~200ms + sparse ~150ms + RRF ~50ms |
| CRAG Evaluation | ~600ms | ~120ms per chunk |
| Ideation | ~2.5s | 500-800 tokens per intervention |
| HITL Review | 2-10 min | manual |
| LLM Judge | ~2.0s | rule extraction |
| Persona Eval (6 parallel) | ~3.5s | ~600ms per persona |
| Architect Consensus | ~500ms | Qwen synthesis |
| Report Synthesis | ~800ms | citations + faithfulness |
| **Total (excl. HITL)** | **~12.2s** | cold start adds ~8s for model load |

### Goals

1. Generate non-redundant, evidence-based interventions across design dimensions.
2. Evaluate proposals through multiple stakeholder perspectives.
3. Capture human domain expertise via HITL and persist it.
4. Improve quality through judge-extracted rules.
5. Produce authoritative, citable PDF reports.

---

## Quick Start

```python
from dual_pipeline import run_full_pipeline

result = run_full_pipeline(
    query="4-lane arterial, 40 mph, pothole near bus stop, no bike lane, slip lane",
    image_path="/data/road_sample_001.jpg",
    hitl_enabled=True,    # pause for human review (recommended)
    tavily_enabled=True,  # web-search fallback
    use_judge=True,       # apply learned rules from past HITL sessions
)
```

**Modes:** `hitl_enabled=False` for headless/auto-approve; `tavily_enabled=False` for local RAG only; `use_judge=False` to skip GPT-4o cost; `USE_SAMPLE_VISION=1` for canned vision (fastest, ~5s, dev/test).

**Output shape:**
```json
{
  "query": "...",
  "interventions": [
    {"title": "Pothole Repair (FDOT Index 304)", "track": "compliance",
     "citations": ["FDOT Design Manual §3.2.1"], "intervention_priority": "High"}
  ],
  "persona_evaluations": {
    "Pedestrian": {"current_safety": "...", "proposed_safety": "...",
                   "current_comfort": "...", "proposed_comfort": "...",
                   "current_willingness": "...", "proposed_willingness": "...",
                   "key_concern": "...", "recommendation": "..."}
  },
  "architect_consensus": "### Synthesis ... ### Hard Constraint ... ### Key Trade-off ...",
  "report_url": "/output/road_20260528_001_report.pdf"
}
```

---

## Architecture

```mermaid
graph TB
    subgraph Input
        Q["Road Query(text)"]
        IMG["Road Image(optional)"]
    end
    subgraph Vision
        VP["Vision Model(Gemini Flash)"]
        VD["Vision Description(structured audit)"]
    end
    subgraph Retrieval["RAG"]
        QR["Query Rewriter"]
        BR["Hybrid Retrieval(dense + BM25)"]
        FB["Feedback Chunks(past HITL edits)"]
        JR["Judge Rules"]
        CR["CRAG(web fallback)"]
    end
    subgraph Ideation["Ideation & HITL"]
        GI["Generate Interventions"]
        HITL["Human Review(pause)"]
        JUDGE["LLM Judge"]
    end
    subgraph Evaluation
        PE["Persona Eval(6 x 4 dims)"]
        AE["Architect Consensus"]
    end
    subgraph Output
        SR["Synthesize Report"]
        PDF["PDF + Markdown"]
        FB_STORE["Feedback Storage"]
    end
    Q --> VP
    IMG --> VP
    VP --> VD
    Q --> QR
    VD --> QR
    QR --> BR
    BR --> GI
    FB --> GI
    JR --> GI
    CR --> GI
    GI --> HITL
    HITL --> JUDGE
    JUDGE --> PE
    PE --> AE
    AE --> SR
    SR --> PDF
    PDF --> FB_STORE
    FB_STORE -.->|Next Run| FB
    FB_STORE -.->|Extract Rules| JR
```

---

## File Structure & Components

### Core modules

**`dual.py`** — Compatibility shim; re-exports the public API from split modules so notebooks can `import dual`.

**`dual_core.py`** — Environment detection, LLM/embeddings/vectorstore init, LangSmith setup, context-window monitoring, and the optional GPT-4o client.
- Functions: `query_rewriter()`, `full_crag_retrieve()`, `hybrid_retrieve()`, `describe_road_image()`, `count_tokens()`, `log_token_usage()`, `get_gpt_client()`, `gpt_complete()`
- Env vars: `ROAD_PIPELINE_ENV`, `MAIN_MODEL`, `VISION_PROVIDER`, `EMBED_MODEL`, `UFL_API_KEY` (GPT-4o proxy key — never hardcoded)
- Token monitoring logs per-node consumption (e.g. `[TOKEN] generate_interventions | Tokens: 2847 | Total: 2847 / 120000 (2.4%)`) to debug context usage; a typical run uses ~13% of the 120K window.

**`dual_ingest.py`** — PDF extraction and chunking.
- Functions: `extract_pdf_hierarchical()`, `classify_tier()`, `sliding_chunks()`, `load_all_chunks_from_dir()`, `extract_tables_from_page()` (pdfplumber), `extract_annotations_from_page()` (fitz)
- Chunk hierarchy: L1 document-level → L2 section-level → L3 sentence windows (600 chars, 120-char overlap). Tables and annotations are appended to page text before chunking; image-only pages are logged.

**`dual_osm.py`** (v2.6) — OpenStreetMap Overpass lookup for Section 2 "Current Knowledge".
- Functions: `fetch_osm_data(lat, lon, radius_m=200)`, `parse_osm_elements()`, `format_osm_for_context()`. Returns road class, lane count, speed limit, sidewalk/cycleway, crossing/signal counts. Optional — skipped when no coordinate is provided.

**`dual_persona_eval.py`** (v2.6) — Persona evaluation + Road Architect synthesis, split out of `dual_personas.py`.
- Functions: `evaluate_persona_holistic()`, `run_parallel_persona_evaluation()`, `persona_refinement_pass()`, `roadway_engineer_observe()`, `roadway_engineer_consensus()`. Imports shared data/helpers from `dual_personas` (one-directional; no circular import).

**Document tiers (trust levels):**

| Tier | Sources | Trust | When Used |
|------|---------|-------|-----------|
| L0 | FDOT Manual, MUTCD, PROWAG, AASHTO | Mandatory | Compliance interventions (must cite) |
| L1 | FHWA guidance, state DOTs | Authoritative | Engineering standards |
| L2 | NACTO, ITE, PPS | Best practice | Innovation ideas |
| L3 | Academic/TRB research | Evidence-based | Support claims, safety data |
| L4 | Blogs, opinion | Context only | Do NOT cite |

Compliance ideas prioritize L0 (legally grounded); innovation draws on L2-L3 (research-grounded).

**Corpus:** 24 authoritative PDFs, 33,137 chunks. Embeddings BAAI/bge-m3 (1024-dim, COSINE). Breakdown: 7 L0 (FDOT Design Manual, FDOT Traffic Engineering Manual, MUTCD 11th Ed, ADA 2010, PROWAG 2023, AASHTO Green Book, AASHTO Bicycle Facilities), 8 L1 (Florida Green Book, Broward CSDG, FHWA Bike/Ped Course, Global Street Design Guide, ITE Walkable Streets, 3× NACTO guides), 9 L2 (safety/research: Proven Safety Countermeasures, Human Factors Guidelines, bikesafe/pedsafe, separated bike lane PDG, speed management guide, green streets, demand estimation, FHWA research).

**`dual_vector.py`** — `init_vectorstore()` sets up dense embeddings + BM25. Qdrant (HPC, in-memory or persistent, CUDA) or ChromaDB (local, file-based). Embeddings: BAAI/bge-m3 with L2 normalization, or OllamaEmbeddings locally.

**`dual_retrieval.py`** — Hybrid retrieval, CRAG, and gap extraction.
- Functions: `hybrid_retrieve()` (RRF merge), `crag_evaluate()`, `full_crag_retrieve()`, `_extract_gaps_with_llm()`, `web_search_fallback()`
- **Gap filtering:** The LLM extracts ~9 candidate gaps from the vision description; maintenance/enforcement issues (parked vehicles, litter) are filtered out via a two-layer process — prompt-level exclusion (`_GAP_EXTRACTION_PROMPT`) plus a runtime keyword check (`parked`, `obstruct`, `litter`, `enforcement`). Result: ~7-8 design gaps reach RAG, preserving slots for critical standards. (See node detail below for how gaps drive intervention count.)

**Hybrid retrieval** combines three methods:
- **Dense** — 1024-dim embedding similarity; matches meaning ("curved slip lanes are dangerous" → "channelized right turns reduce sight lines") but misses exact regulation numbers.
- **Sparse BM25** — exact terms/section references (e.g. "MUTCD 4E.06") but misses synonyms.
- **RRF** — fuses both rankings; score = 1/(k + rank), k=60. Documents in both searches rank highest. Top 8 fused docs are used.

**CRAG vs plain RAG:** plain RAG retrieves and uses chunks without validation. CRAG has Qwen evaluate each chunk first:

| Verdict | Meaning | Action |
|---------|---------|--------|
| `correct` | Directly answers query | Inject into ideation |
| `ambiguous` | Related but off-point | Expand query, re-search |
| `incorrect` | Off-topic/contradictory | Discard; fall back to web search |

This matters because standards documents are dense and sometimes contradictory (AASHTO favors wider lanes; NACTO favors narrower) — CRAG ensures only relevant, consistent guidance reaches the model.

**Web fallback (Tavily):** triggered on `incorrect`/`ambiguous` verdicts. If the query is weak, derives keywords from generated interventions, then falls back to the vision description. Domain whitelist: fdot.gov, fhwa.dot.gov, dot.gov, trb.org, aashto.org, nacto.org, ite.org, ada.gov, planning.org, pps.org, ncbi.nlm.nih.gov.

**`dual_vision.py`** — Road image analysis via Gemini Flash (`gemini-2.5-flash-lite`); fallback chain → `gemini-2.5-flash` → `gemini-2.0-flash` on 429s. API-based vision frees the GPU for Qwen. Returns a structured audit with sections: ENVIRONMENT, PEDESTRIAN & ACCESSIBILITY AUDIT, VEHICLE OPERATIONS & CONFLICTS, SAFETY DEFICIENCIES, EXISTING PEDESTRIAN PATH, EXISTING SIGNAL INFRASTRUCTURE, PAVEMENT & CONDITION, SURROUNDING CONTEXT, and COMPLETE STREETS REDESIGN RECOMMENDATIONS. Site-specific output (vs generic "add a sidewalk") makes recommendations far more actionable.

**`dual_personas.py`** — Persona definitions, the ideation engine, and scoring. **6 personas** (concern / blind spot):
1. **Freight_Driver** (Carlos, 44) — turn radius, lanes, clearances / underrates how his truck feels to cyclists.
2. **Pedestrian** (Aisha, 29) — sidewalk continuity, crossing time, lighting / underrates own crossing time.
3. **Cyclist** (Devon, 34) — door-zone, pavement, separation / assumes drivers see hand signals.
4. **Older_Adult / Disability** (Mr. Kowalski, 72) — slope, ramps, detectable warnings / underrates need for tactile paving.
5. **Child_Pedestrian** (Jamie, 9) — speed judgment, curb visibility / can't see over parked cars.
6. **Driver** (James, 45) — lane clarity, sight distance, drainage / doesn't see how wide lanes feel unsafe.

Plus **Road_Architect** (Dr. Elena Rivera, PE, 22 yrs) — assesses whether the road is BROKEN (compliance) or FUNCTIONAL (innovation) and produces non-redundant suggestions.

**Scoring:** each persona scores every intervention 1-5 on `safety_impact`, `accessibility_compliance`, `practical_usability`, `evidence_strength` (1=Unacceptable, 3=Adequate/minimum, 5=Excellent/best practice).

**`generate_interventions()`** — the main ideation engine. A long structured prompt combining vision + RAG context + persona interests. Key behaviors: examples are softened (not hard limits); the user query is a clearly-marked second input stream; gap-coverage mandate (one intervention per design gap, ~7-8 expected); required quantitative specs (`width`, `surface_material`, `spacing_or_frequency`, `slope_constraints`, `treatment_type`); causal-chain reasoning; and dependency tracking (`depends_on`, `prerequisite_for`). Count is open-ended in v2.5 — validation warns if >10 (likely hallucination). See [Key Prompts](#key-prompts--injections) for the full structure.

**`dual_hitl.py`** — Human feedback capture, LLM-as-Judge, rule extraction. See [HITL Mechanism](#human-in-the-loop-hitl-mechanism) and [Feedback Loop](#feedback--learning-loop).
- Functions: `file_based_hitl()`, `llm_as_judge()`, `load_feedback_chunks()`, `_load_judge_rules()`, `configure_navigator_judge()`, `get_judge_config()`

The HITL+judge pair produces two artefacts per run:

| Artefact | File | Captures | Reuse |
|----------|------|----------|-------|
| Synthetic RAG chunks | `feedback_store.jsonl` | Verbatim approved/rejected interventions | Injected as "human approved/rejected this in similar context" |
| Judge rules | `judge_log.jsonl` | Generalized engineering principle behind each edit | Injected as structured constraints |

**Rule classification:** `general_rule` (all future roads, always injected) vs `image_specific` (only when next image is >70% similar by Jaccard). Priority: `high` (strict), `medium` (prefer), `low` (optional).

**Judge vs personas:** personas judge from the USER view ("will this help me?"); the judge from the ENGINEERING view (citation accuracy, physical feasibility, preconditions, dimension uniqueness, hallucination). The architect synthesizes both. The judge does NOT assess tone, culture, cost accuracy, or sentiment.

**Judge config (env / Python):**
```bash
export HITL_JUDGE_ENABLED=1                       # 0 disables (saves cost)
export JUDGE_MODEL=nemotron-3-super-120b-a12b     # default (Navigator via UFL proxy)
export JUDGE_MODEL=gpt-4o                          # alternative
export LITELLM_PROXY_URL=https://api.ai.it.ufl.edu
```
```python
from dual_hitl import enable_judge, disable_judge, judge_status, configure_navigator_judge, get_judge_config
configure_navigator_judge(api_key="...")  # one-call Navigator setup
```

**`dual_pipeline.py`** — LangGraph state machine with a pauseable HITL interrupt:
```
vision → query_rewrite → crag_retrieval → ideation
  → [HITL PAUSE] → persona_evaluation → architect → judge → synthesize_report → END
```
LangGraph provides state persistence (pause/inspect/resume mid-pipeline), interrupt points, conditional branches (reject → loop back), and parallel persona threads. Jupyter cells: load config → run to HITL pause → resume.
- Toggles: `HITL_AUTO_APPROVE`, `RAG_ENABLED`, `TAVILY_ENABLED`, `HITL_JUDGE_ENABLED`

**`dual_report.py`** — Report synthesis and citations.
- Functions: `synthesize_report()`, `save_report()`, `extract_citations()`, `score_report_faithfulness()`
- Citation criteria: not a TOC fragment; must contain specific numbers/standards/dimensions; prioritize "shall/must/minimum/maximum"; extract top 5 by specificity.

**`dual_io.py`** — Infrastructure: `_try_start_qdrant_server()` (Apptainer Qdrant on HPC), `_qdrant_health()`, `_find_free_port()`.

**`dual_langsmith.py`** — Observability. Traces every LLM call (prompt + response), latency, tokens/cost, retrieval quality, and HITL feedback links — providing an audit trail for road-safety decisions. Project: `crag-interventions`.

**`report_pdf.py`** — PDF rendering (ReportLab): executive summary, persona-specific recommendations, architect consensus, citations, vision description + image. `_draw_street_cross_section()` renders a side-by-side CURRENT → PROPOSED cross-section at 5.5 px/ft, pulling widths from each intervention's `quantitative_specs` (fallback to NACTO minimums: sidewalk 6ft, bike lane 5ft, buffer 2ft, travel lane 11ft). Legend: `SW=Sidewalk | B=Buffer | BK=Bike Lane | L=Travel Lane`.

---

## Data Flow Pipeline

```mermaid
sequenceDiagram
    participant User
    participant Vision
    participant RAG
    participant Ideation
    participant HITL
    participant Judge
    participant Personas
    participant Report
    User->>Vision: query + image_path
    Vision-->>RAG: vision_description
    RAG->>RAG: expand queries, retrieve chunks
    RAG->>Ideation: chunks + feedback + judge_rules
    Ideation-->>HITL: interventions
    User->>HITL: approve/reject/modify
    HITL->>Judge: compare(original, approved)
    Judge-->>Personas: scores + extracted rules
    Personas->>Report: per-intervention scores
    Report-->>User: report.pdf + report.md (+ jsonl logs)
```

**Node summary:**

1. **Vision** — in: `image_path`. Returns canned text if `USE_SAMPLE_VISION` or no image, else `vision_model.describe_road()`. Out: `vision_desc`.
2. **Query Rewrite** — in: `query` + `vision_desc`. Generates 3-5 query variations (safety / accessibility / geometry-capacity / optional innovation / signal / cycling). Out: `search_queries`.
3. **CRAG Retrieval** — for each query: `hybrid_retrieve(k=8)` → `crag_evaluate()` → correct (keep) / ambiguous (expand & retry) / incorrect (Tavily). Out: `all_chunks`, `crag_verdicts`, `evidence_gaps`.
4. **Ideation** — loads feedback chunks + judge rules, prepends them to `all_chunks`, then generates interventions. Each is tagged with track (compliance/innovation) and a unique design dimension (space_allocation, intersection_geometry, signal_timing, surface_quality, multimodal_separation, freight_accommodation, accessibility_beyond_ADA, placemaking_greening, speed_management, roadside_safety). Out: `interventions`.
5. **HITL Review** — prints interventions with `[COMPLIANCE]`/`[INNOVATION]` tags, pauses via LangGraph interrupt for approve/reject/modify/add, then calls `llm_as_judge()`. Out: `hitl_approved`, writes `feedback_store.jsonl` + `judge_log.jsonl`.
6. **Persona Evaluation** — 6 personas (parallel threads) give a **qualitative** current-vs-proposed assessment on three criteria — safety perception, comfort perception, willingness to use (NO numeric scores, v2.6). Out: `persona_evaluations` (narrative blocks keyed by persona). Intervention ordering is architect-driven (compliance → innovation → probable), not score-based.
7. **Architect Consensus** — synthesizes vision + scores into compliance gaps, innovation opportunities, and a ranked top-3-5 recommendation with trade-offs. Out: `architect_obs`, `architect_consensus`.
8. **Synthesize Report** — builds narrative (summary, context, audit, ranked interventions, persona feedback, citations, consensus), extracts top-5 citations, scores faithfulness (GPT-4o), saves `report_{ts}.md`, `report_{ts}.pdf`, `run_{ts}.json`. Out: `report_text`, `ranked`.

---

## Key Prompts & Injections

### 1. Vision Prompt (`dual_vision.py`)

Instructs the model to act as a Complete Streets engineer and reference only what is DIRECTLY VISIBLE, then fill the structured audit (ENVIRONMENT, PEDESTRIAN & ACCESSIBILITY AUDIT, VEHICLE OPERATIONS & CONFLICTS, SAFETY DEFICIENCIES, REDESIGN RECOMMENDATIONS). Each deficiency must state (a) what is missing/wrong, (b) exact location, (c) crash/injury risk. Recommendations cite applicable standards (MUTCD, PROWAG, NACTO, FHWA) and prioritize by injury-risk reduction.

*Sample output (excerpt):*
```
ENVIRONMENT: Private commercial access drive; IHOP, surface parking; one circulation lane.
ACCESSIBILITY: Tactile warning present but NO marked crosswalk; no advance yield markings.
CONFLICTS: Uncontrolled vehicle-pedestrian conflict at the tactile/sidewalk junction.
RECOMMENDATIONS: 1) Marked crosswalk (MUTCD 3B-1)  2) Raised crosswalk (NACTO)  3) W11-2 signs.
```

### 2. Query Rewriter Prompt

Given `query` + `vision_desc[:1000]`, returns 3-5 search variations, each highlighting a different aspect (safety, accessibility, geometry/capacity, optionally signal timing or cycling). Output is one query per line.

*Sample:* `protected bike lane safety intersection` / `ADA curb ramp accessible route` / `road diet arterial freight turn radius` / `pedestrian leading interval signal timing`.

### 3. Intervention Generation Prompt (`dual_personas.py`)

Structured in parts:

- **A — Compliance urgency (Tier 1→5, applied strictly):** 1 Active hazard (drop-offs, missing guardrail end treatment, sight obstruction, travel-lane failure) → 2 ADA/PROWAG (ramps, detectable warnings, slope) → 3 MUTCD (markings, signs, signal timing) → 4 FDOT geometric (lane/shoulder width, turn radius) → 5 Probable gaps (label "probable" if not visually confirmed). Advance tiers only when the current tier has no findings.
- **B — Precondition checks:** before curb ramps verify a sidewalk exists (else propose "Construct accessible route, PROWAG §R301"); before an LPI verify a signal exists (else HAWK/RRFB); before a bike lane state source vs target width; sidewalks where none exist are COMPLIANCE not innovation; every item's `image_evidence` must actually support it.
- **C — Track assignment:** COMPLIANCE = fixes a current mandatory-standard violation; INNOVATION = goes beyond minimums (NACTO/ITE/FHWA).
- **D — Design dimensions:** each intervention must target a different dimension (the 10 listed in Node 4).
- **E — Generation:** inputs are query, `vision_desc`, top-10 chunks, feedback chunks, and judge rules (plus optional OSM corridor data when a `lat`/`lon` is supplied). Output is a JSON array; each item has `id, title, description, track, design_dimension, image_evidence, standard_cited, why_designers_skip, quantitative_specs`. (No `cost_tier` as of v2.6.) When `use_gpt_interventions=True`, generation routes through GPT-4o via the UFL proxy instead of Qwen vLLM.

*Sample item:*
```json
{"id": 1, "title": "Install high-visibility marked crosswalk with advance yield",
 "track": "compliance", "design_dimension": "intersection_geometry",
 "image_evidence": "Tactile warning at junction with no crosswalk markings",
 "standard_cited": "MUTCD 3B-1, ADA PROWAG R304"}
```

### 4. Persona Evaluation Prompt (v2.6 — qualitative, no scores)

Each persona is given its profile, voice, and blind spot, then evaluates the **current vs proposed** design on three narrative criteria — **safety perception**, **comfort perception**, and **willingness to use** — and returns JSON keyed by persona name with `current_safety / proposed_safety`, `current_comfort / proposed_comfort`, `current_willingness / proposed_willingness`, plus `key_concern` and `recommendation`. There are no numeric scores, `per_intervention_scores`, or `top_pick_id`. The evaluation/architect functions now live in `dual_persona_eval.py` (split out from `dual_personas.py`).

### 5. LLM-as-Judge Prompt (`dual_hitl.py`)

Compares ORIGINAL vs APPROVED interventions and extracts the *rules* behind each change (not the changes themselves), classifying each as `general_rule` (systemic, applies broadly) or `image_specific` (a physical feature not inferrable in general; reused only on very similar images). Inputs: query, `vision_desc[:600]`, both intervention sets. Returns JSON with `overall_quality`, `consistency_score`, `specificity_score`, `hallucination_score`, `grounding_quality`, `improvements_made`, `issues_remaining`, `style_feedback`, `suggested_rules`, `rule_tiers`, `rule_priority`. (See Example Workflow Step 5 for output in context.)

---

## Example Workflow

**Scenario:** "4-lane arterial with striped bike lanes, cracked curb ramp, and pothole near bus stop." `thread_id = run_20260528_001`.

**Step 1 — Vision:** identifies a 4-lane ~40 mph arterial; cracked curb ramp with >1/4" vertical displacement (PROWAG violation); ~2" pothole at northbound bus stop; door-zone bike lanes with no buffer; faded crosswalk markings.

**Step 2 — Query Rewrite:** curb ramp ADA displacement; protected bike lane door-zone NACTO; pothole asphalt repair FDOT; pedestrian leading interval; 4→2 road diet.

**Step 3 — CRAG:** curb-ramp and bike-lane queries → `correct`. Road-diet query → `ambiguous` → retried with "4-lane arterial 2-lane center turn lane safety" → `correct` (FHWA study). ~40 chunks retained.

**Step 4 — Ideation:** augmented with prior feedback (approved: protected bike lanes with driver education; rejected: road diet without center turn lane) and a judge rule ("never propose speed management without approach geometry"). Generates 6 interventions:
```json
[
  {"id":1,"title":"Reconstruct curb ramp (PROWAG R305.1, 1:12 slope, truncated domes)","track":"compliance","design_dimension":"accessibility_beyond_ADA","cost_tier":"medium"},
  {"id":2,"title":"Hot-mix asphalt overlay on pothole (FDOT Index 304)","track":"compliance","design_dimension":"surface_quality","cost_tier":"low"},
  {"id":3,"title":"Add 3-ft buffer parking→bike lane (NACTO)","track":"innovation","design_dimension":"multimodal_separation","cost_tier":"low"},
  {"id":4,"title":"7-sec pedestrian leading interval (MUTCD 4E.06)","track":"innovation","design_dimension":"signal_timing","cost_tier":"low"},
  {"id":5,"title":"Restripe 4→2 lanes + center turn + protected bike lanes","track":"innovation","design_dimension":"space_allocation","cost_tier":"high"},
  {"id":6,"title":"High-mast LED lighting (IES RP-8)","track":"compliance","design_dimension":"roadside_safety","cost_tier":"high"}
]
```

**Step 5 — HITL Review:** human approves 1, 2, 3, 6; rejects 5 (too controversial without corridor data); modifies 4 (7-sec → 10-sec, adds NCHRP 552 citation for mixed-age crossings). Judge output:
```json
{"overall_quality":9,"grounding_quality":8,
 "improvements_made":["Extended LPI 7→10 sec w/ NCHRP 552","Rejected road diet (no corridor data)"],
 "style_feedback":"Prefers evidence-based decisions; rejects speculative items; cites research beyond FHWA minimums.",
 "suggested_rules":["For signal timing, cite NCHRP/FHWA walking speeds (not just MUTCD)",
                     "For parking-losing interventions, acknowledge impact and propose mitigation"],
 "rule_tiers":["general_rule","general_rule"],"rule_priority":["high","high"]}
```
Storage appends approved #4 and rejected #5 to `feedback_store.jsonl`, and the judgment to `judge_log.jsonl`.

**Step 6 — Persona Evaluation (5 approved × 6 personas):** averaged scores — #2 Pothole 4.7, #1 Curb Ramp 4.5, #4 LPI 4.9, #3 Buffer 3.8, #6 LED 3.6.

**Step 7 — Architect Consensus:**
```
MUST DO: Pothole overlay (~$5K) + Curb ramp (~$12K, phase with resurfacing)
SHOULD DO: LPI 10-sec (~$1-3K, software only, proven; NCHRP 552)
CONSIDER: Parking buffer (~$8-15K, contingent on occupancy study)
FUTURE: Road diet — revisit after 1 yr of post-improvement data
Implement 1+2+4 now (~$18-20K); defer buffer and road diet pending data.
```

**Step 8 — Report (excerpt):** ranks Tier 1 (Pothole #2 4.7, Curb Ramp #1 4.5), Tier 2 (LPI #4 4.9, flagged HITL EDIT), Tier 3 conditional (Buffer #3 3.8), Not Recommended (Road Diet #5, rejected). Includes a persona top-pick table and a phased next-steps timeline. Total Tiers 1-2 ≈ $18-26K.

---

## Human-in-the-Loop (HITL) Mechanism

A human review pause point in the LangGraph pipeline where a domain expert can approve, reject, modify, or add interventions before persona scoring. After edits, the LLM judge evaluates changes to extract reusable rules. (Judge vs persona roles are described in [`dual_personas.py`/`dual_hitl.py` above](#file-structure--components).)

```mermaid
graph TB
    GI["Generate Interventions"] --> PRINT["Console print(formatted)"]
    PRINT --> WAIT["Wait for human feedback"]
    WAIT --> DECISION["Approve / Reject / Modify"]
    DECISION -->|Approve/Modify| COMPARE["Compare original vs approved"]
    DECISION -->|Reject| STORE["judge_log"]
    COMPARE --> EXTRACT["Extract rules"]
    EXTRACT --> CLASSIFY["general_rule vs image_specific"]
    CLASSIFY --> STORE
    STORE --> FEEDBACK["feedback_store.jsonl"]
    FEEDBACK --> JUDGE_RULES["Inject judge_rules"]
    JUDGE_RULES -.->|Next Run| GI
    STORE --> PERSONAS["Persona Evaluation(approved only)"]
```

**LangGraph pause:**
```python
_compile_kwargs = {"interrupt_before": ["hitl_review"]} if _checkpointer else {}
pipeline_graph = _builder.compile(checkpointer=_checkpointer, **_compile_kwargs)

def run_full_pipeline(..., hitl_enabled=True, hitl_callback=None, use_judge=True):
    if hitl_callback is not None:
        approved = hitl_callback(state["interventions"])
    elif hitl_enabled:
        ...  # pauses; resume via stream.send(approved_list)
    else:
        approved = state["interventions"]
    if use_judge:
        judgment = llm_as_judge(original=initial, approved=approved, query=query, vision_desc=vision_desc)
        save_feedback_to_store(approved, ..., judgment)
```

**Storage formats:**
- `feedback_store.jsonl` — one record per intervention: `timestamp, thread_id, query, vision_desc_snippet, signal (human_approved|human_rejected), intervention{...}`.
- `judge_log.jsonl` — `timestamp, thread_id, image_key, judgment{overall_quality, suggested_rules[], rule_tiers[], rule_priority[]}`.

---

## Feedback & Learning Loop

```mermaid
graph TB
    Q1["Cycle N: query"] --> I1["6 interventions"] --> H1["Human review"] --> J1["Judge extracts rules"] --> S1["Save jsonl"]
    S1 --> FB["Approved/rejected stored"]
    S1 --> RULES["Rules stored"]
    FB -.->|Inject as RAG| INJECT["Inject feedback + rules"]
    RULES -.->|Inject as constraints| INJECT
    INJECT --> I2["Cycle N+1: interventions(biased by feedback)"] --> H2["Fewer edits needed"]
```

**Cold start:** with empty stores, interventions come from L0-L2 corpus only; baseline quality ~7.8/10. After 10-20 HITL runs, ~8.5/10 as rules/chunks accumulate. Plan for 5-10 calibration runs before reducing HITL frequency.

**Injection (in `node_ideation`):**
```python
feedback = load_feedback_chunks(query, vision_desc, max_chunks=5, image_key=image_key)
judge_rules = _load_judge_rules(max_rules=8, image_key=image_key)
augmented_context = feedback + judge_rules + all_chunks
interventions = generate_interventions(query, augmented_context, vision_desc, image_path)
```
- `load_feedback_chunks()` scores past records by vision keyword overlap and returns top approved + rejected as synthetic chunks ("DO / DO NOT propose interventions like this").
- `_load_judge_rules()` always injects `general_rule`s; injects `image_specific` rules only when Jaccard similarity of vision descriptions > 0.70; sorts by priority. In v2.5, rules are also scored by relevance to current query+vision and filtered if score ≤ 0.1.

**Deduplication:** `save_feedback_to_store()` compares each approved item to its original by id/title/description and saves only NEW or EDITED items, skipping unchanged ones to keep the store small.

**Quality progression:**

| Run | Injected context | Judge score | Human edits |
|-----|------------------|-------------|-------------|
| 1 | none (baseline) | 7.8/10 | 2 |
| 2 | 1 run | 8.9/10 | 1 |
| 4 | 3 runs | 9.6/10 | 0 |
| 10 | 9 runs | 9.85/10 | 0 |

Asymptotic ceiling ~9.8-9.9/10, reflecting irreducible site-specific variation. Judge feedback also drives developer prompt versioning (V1 generic → V2 added dimension + image_evidence constraints → V3 precondition checks + judge-rule injection).

---

## Configuration & Toggles

### Environment variables

```bash
# Models & environment
export ROAD_PIPELINE_ENV=hipergator                     # "hipergator" (HPC) or local
export MAIN_MODEL=Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4    # HPC; qwen2.5:7b for Ollama
export VISION_PROVIDER=gemini                            # default; GEMINI_API_KEY required
export EMBED_MODEL=BAAI/bge-m3                           # 1024-dim; nomic-embed-text locally

# Infrastructure
export CRAG_ROOT=/blue/xiangyan/rithika/CRAG            # HPC root (Colab: Drive path)
export QDRANT_URL=http://localhost:6333
export QDRANT_SIF=/path/qdrant.sif                       # Apptainer container
export AUTO_PULL_QDRANT=1
export VLLM_PORT=8765                                    # auto-finds free port

# Pipeline control
export HITL_AUTO_APPROVE=0     # 0 = pause for review (default), 1 = headless
export HITL_JUDGE_ENABLED=1    # 0 disables judge (saves cost)
export JUDGE_MODEL=gpt-4o      # or gpt-4o-mini / nemotron via proxy
export LITELLM_PROXY_URL=https://api.ai.it.ufl.edu      # cluster judge proxy
export TAVILY_ENABLED=1        # 0 = local RAG only
export USE_SAMPLE_VISION=0     # 1 = canned vision (testing)
export UFL_API_KEY=sk-...      # GPT-4o proxy key for use_gpt_interventions=True (v2.6)
export UFL_BASE_URL=https://api.ai.it.ufl.edu   # GPT-4o proxy base URL (default)

# Observability
export LANGSMITH_API_KEY=lsv2_pt_...
export LANGCHAIN_TRACING_V2=true
export LANGCHAIN_PROJECT=crag-interventions
```

### Python API

```python
from dual_pipeline import enable_rag, disable_rag, rag_status, enable_tavily, disable_tavily, tavily_status
from dual_hitl import enable_judge, disable_judge, judge_status, set_judge_proxy

disable_rag()      # vision-only (skip local retrieval)
disable_tavily()   # local RAG only
disable_judge()    # skip judge

result = run_full_pipeline(
    query="4-lane arterial with pothole", image_path="/path/road.jpg",
    thread_id="run_20260528_001", hitl_enabled=True, hitl_callback=my_review_fn,
    use_judge=True, rag_enabled=True, tavily_enabled=True, use_sample_vision=False,
    use_gpt_interventions=False,   # True → GPT-4o via UFL proxy (needs UFL_API_KEY); v2.6
    lat=None, lon=None,            # set both → OSM "Current Knowledge" lookup; v2.6
)
```

---

## Limitations & Future Work

1. **Image-only PDF pages** are still skipped during ingestion, but as of v2.6 they are **logged** (`[SKIP] image-only page N`) so missing diagram-only guidance is visible. Text tables (via pdfplumber) and PDF annotations (via fitz) are now extracted. *Future:* OCR + LayoutLM for diagram captions.
2. **Chunking imprecision** — sliding windows can split section references ("MUTCD §4E" | ".06"). *Future:* section-boundary-aware chunker.
3. **No design drawings** — vectorstore is text-only; cannot verify geometry against visual standards. *Future:* multimodal indexing.
4. **Hardware** — single GPU (HGB200); persona eval may serialize under memory pressure. *Future:* GPU clustering / A100.
5. **Web fallback quality** — Tavily can surface vendor/outdated content. *Future:* pre-injection fact-check.
6. **Persona consistency** — hand-crafted fixed preferences. *Future:* crowd-source refinement from real users.
7. **Cost estimation removed (v2.6)** — cost fields (`cost_estimate_usd`, `cost_tier`) were dropped from the schema, report tables, and prompts; the system no longer asserts costs it cannot validate. *Future:* reintroduce via a real cost database (e.g. RS Means) if validated estimates are needed.
8. **US-centric corpus** (FDOT/FHWA/AASHTO/NACTO); no international standards. *Future:* expand corpus.
9. **OSM dependency (v2.6)** — Section 2 "Current Knowledge" requires a `lat`/`lon` and a reachable Overpass API; without a coordinate it falls back to image-only inference. *Future:* geocode from the image/query.

---

## Changelog

### v2.6 — June 2026
- **Persona scoring removed** — the 4-dimension 1–5 scoring (`safety_impact`, `accessibility_compliance`, `practical_usability`, `evidence_strength`) and `composite_score` are gone. Personas now produce a qualitative **current-vs-proposed** assessment on three criteria (safety / comfort / willingness perception) plus `key_concern` and `recommendation`. — `dual_persona_eval.py`, `dual_report.py`, `report_pdf.py`
- **Architect-driven ordering** — interventions are ordered compliance → innovation → probable (then by id) instead of by persona score average. Priority is derived from track + safety keywords. — `dual_report.py`
- **Architect consensus restructured** — output is now labeled blocks: **Synthesis, Hard Constraint, Key Trade-off, Innovative Option to Explore, Emerging Mode Consideration**, plus Recommendation and What's Missing. — `dual_persona_eval.py`, `dual_report.py`, `report_pdf.py`
- **OpenStreetMap "Current Knowledge"** — new `dual_osm.py` (`fetch_osm_data`, `parse_osm_elements`); `run_full_pipeline(lat=, lon=)` injects Overpass corridor data into Section 2 and the ideation context; skipped when no coordinate. — `dual_osm.py`, `dual_pipeline.py`, `dual_personas.py`, `dual_report.py`
- **GPT-4o intervention path** — `run_full_pipeline(use_gpt_interventions=True)` routes ideation through GPT-4o via the UFL proxy; key read from the `UFL_API_KEY` env var (never hardcoded), with graceful fallback to Qwen vLLM. — `dual_core.py`, `dual_personas.py`, `dual_pipeline.py`
- **Cost fields removed** — `cost_estimate_usd` / `cost_tier` dropped from schema, report tables, cards, and prompts. — `dual_personas.py`, `dual_report.py`, `report_pdf.py`, `dual_pipeline.py`
- **PDF ingestion upgrade** — tables extracted with `pdfplumber` (`[TABLE ROW]`), PDF annotations with `fitz` (`[ANNOTATION]`); image-only pages logged. — `dual_ingest.py`
- **Report structure reordered** — Vision → Current Knowledge (OSM) → Identified Issues → Intervention Table → Detailed Interventions → Persona Evaluations → Updated Intervention Table → Cross-Section Before & After → Architect Consensus + Trade-offs → Citations. — `report_pdf.py`, `dual_report.py`
- **Cross-section data table** — Section 8 adds an Element | Existing | Proposed | Specification | Key Impact table sourced from `quantitative_specs.before_after_widths` (NACTO defaults fallback), each row linked to its intervention id. — `report_pdf.py`
- **Module split** — persona evaluation + architect synthesis moved out of `dual_personas.py` into `dual_persona_eval.py` (readability; `dual_personas.py` was >1000 lines). — `dual_persona_eval.py`
- **Notebook** — run cell exposes `use_gpt_interventions`, `lat`, `lon`; new RAG retrieval test cell (top-5 sources + grounded final answer). — `CRAGinteractive (12).ipynb`

### v2.5 — June 2026
- **RAG toggle** (`rag_enabled`, `RAG_ENABLED`, `enable_rag()/disable_rag()`): vision-only mode skips query rewrite, retrieval, and feedback injection. — `dual_pipeline.py`
- **Navigator/Nemotron default judge** (`nemotron-3-super-120b-a12b` via UFL LiteLLM proxy); `configure_navigator_judge()`, `get_judge_config()`; auto-selects Navigator when `NAVIGATOR_API_KEY`/`LITELLM_PROXY_URL` set. — `dual_hitl.py`
- **Relevance-scored judge rules**: scored by query+vision overlap (50/50); `image_specific` reused at >70% Jaccard; rules ≤0.1 filtered. — `dual_personas.py`
- **Pattern rules file** (`pattern_rules.json`): conditional rules matched by `road_class`/`speed_environment`. — `dual_personas.py`
- **Open-ended intervention count**: `n` deprecated; warns if >10. — `dual_personas.py`
- **Context-aware filtering (Checks 7 & 8)**: removes bioswale items without stormwater context and signal items without signals; swaps intersection-only treatments for mid-block equivalents when `geometry_type == mid_block`. — `dual_personas.py`
- **Vision prompt overhaul**: PART 0 forensic scan + PART 1 holistic + PART 2 audit; Gemini fallback chain; `maxOutputTokens` removed. — `dual_vision.py`
- **Report**: consolidated persona matrix (Appendix B); inline `[SOURCE: ...]` citation resolution to footnotes; new Appendix G (generation metadata); `_normalize_cost_tier()`. — `dual_report.py`

### v2.4 — May 31, 2026
- **Context-window monitoring**: `count_tokens()`, `log_token_usage()`; per-node `[TOKEN]` logging (~13% of 120K typical). — `dual_core.py`
- **Softened prompt anchoring**: examples labeled non-binding; query marked as second input stream. — `dual_personas.py`
- **Maintenance gap filtering**: two-layer (prompt + runtime keyword) removes ~2-3 non-design gaps per run → ~7-8 design gaps reach RAG.
- **Clarified gap-coverage mandate (STEP 2.5)**: ~7-8 interventions expected (vs 5).
- **PDF cross-section**: before/after layout at 5.5 px/ft; widths from `quantitative_specs` with NACTO fallback.

---

## Conclusion

The system combines multimodal vision, hybrid CRAG retrieval, multi-stakeholder persona evaluation, HITL feedback capture, and LLM-as-judge quality control into one pipeline that improves with every run. From a ~7.8/10 baseline, it converges toward 9.8-9.9/10 as judge rules and approved interventions accumulate, reducing human editorial effort to near zero while keeping an expert in the loop for high-stakes decisions.

---

## Appendix: Key Files

| File | Purpose | Key Functions |
|------|---------|---------------|
| `dual.py` | Compatibility shim | Re-exports public API |
| `dual_core.py` | Environment & LLM setup | `query_rewriter()`, `full_crag_retrieve()`, `count_tokens()` |
| `dual_ingest.py` | PDF processing | `extract_pdf_hierarchical()`, `load_all_chunks_from_dir()` |
| `dual_vector.py` | Vectorstore init | `init_vectorstore()` |
| `dual_retrieval.py` | Hybrid search & CRAG | `hybrid_retrieve()`, `crag_evaluate()` |
| `dual_vision.py` | Road image analysis | `describe_road_image()`, vision prompts |
| `dual_personas.py` | Multi-stakeholder eval | Persona defs, `generate_interventions()`, judge-rule loading |
| `dual_hitl.py` | HITL & judge | `file_based_hitl()`, `llm_as_judge()`, feedback storage |
| `dual_pipeline.py` | LangGraph orchestration | `run_full_pipeline()`, node definitions |
| `dual_report.py` | Report synthesis | `synthesize_report()`, `extract_citations()` |
| `dual_io.py` | Infrastructure | Qdrant management, port allocation |
| `dual_langsmith.py` | Observability | LangSmith tracing |
| `report_pdf.py` | PDF rendering | `_draw_street_cross_section()` (ReportLab) |

---

**End of Report**
