---
title: CRAG Pipeline — Master Orchestration Prompt

---

# CRAG Pipeline — Master Orchestration Reference

> **Usage:** Stage prompts, I/O specs, and implementation mapping for the CRAG LangGraph pipeline. Each section corresponds to a node or node-group. Last reconciled against code: 2026-07-01 (post ROW-enforcement-removal + H/M/L-removal audit + Stage-10 ROW-flag relocation + Pass-A reorder + RAG-citation wiring).

---


## Stage 0 — `node_user_query_intake` (no LLM call)

**Purpose:** Capture the user's planning intent at the start. Threaded into alternatives generation and cross-section rendering as a priority signal.

**Input:** Free-text user query.

**Output → State:** `user_query: str`

---

## Stage 1 — `node_vision_analysis` (Gemini)

**Input:** `images: List[bytes]`

**Output → State:**
- `vision_description: str`
- `direction: Literal["ONE_WAY", "TWO_WAY"]`

---

## Stage 2 — `node_osm_enrichment` (no LLM call)

Appends OSM attributes to the vision description string. Pure data join, no model call.

**Output → State:** `vision_description_with_osm: str`

---

## Stage 3 — `node_cross_section_parse` + `node_hitl_gate`

Parses a numerical cross-section inventory from the enriched vision description, then gates it for human review/correction.

**Output → State:**
- `hitl_approved: bool`
- `hitl_corrections: Optional[str]`
- `confirmed_vision_description: str` — authoritative post-HITL
- `confirmed_cross_section: dict` — authoritative post-HITL

> **Convention:** every downstream stage reads confirmed state through the `get_confirmed_*(state)` accessor functions (e.g. `get_confirmed_vision`, `get_confirmed_cross_section`, `get_confirmed_osm_data`) — never by re-deriving from raw vision/OSM output. This was tightened this session: an earlier bug had HITL vision corrections failing to propagate into `node_query_rewrite` because it read raw state instead of the accessor; fixed by switching it to `get_confirmed_vision(state)`.

---

## Stage 4 — `node_road_type_lock` + `node_issue_identification`

Locks `road_classification` and `direction` as typed state fields (never re-inferred later), then identifies 5–10 evidence-based corridor issues.

**Output → State:** `road_classification: str`, `direction`, `identified_issues: List[dict]`, `issue_summary: str`

> **Graph ordering change (this session):** Pass A (`node_persona_evaluation_current`) now runs immediately after `cross_section_hitl` and **before** `node_issue_identification` — previously it ran after `identified_issues_hitl`, i.e. after issues were already generated and human-approved, so its output could never influence issue identification. `node_issue_identification`'s `roadway_engineer_observe` call now takes a new `persona_evaluations_current` param and folds each persona's `key_concern` in as corroborating evidence (skipping fallback/failure-placeholder text) — see §9a for the fuller Pass A description.

---

## Stage 5 — `node_rag_query_generation` + CRAG Retrieval

Local-vector-store-first retrieval (NACTO/MUTCD/PROWAG/FDOT/Broward docs) with Tavily web-search fallback when coverage is thin.

**Output → State:** `retrieved_chunks: List[dict]`

> RAG chunk objects (LangChain `Document`s) are serialized/deserialized through `_serialize_chunks`/`_deserialize_chunks` helpers before/after LangGraph's SqliteSaver checkpoint boundary — without this they were silently dropped from checkpoints on resume. Any new stage that persists chunks into state needs to route through these helpers.

---

## Stage 6 — `node_intervention_generation`

Specialist agents run standards-corpus RAG (NACTO/MUTCD/GSDG) to produce a vetted intervention menu, grouped by theme (Safety, Active Transportation, Transit, Freight, Greening, ADA).

**Output → State:** `intervention_menu: List[dict]`, `specialist_outputs: list`

> **RAG-source citation wiring (this session):** each `specialist_outputs` entry (`so`) now carries `rag_sources: List[str]`, captured in `dual_agents/specialist.py`'s tool-execution loop from the RAG tool's `(text, sources)` return (previously the RAG tool in `dual_agents/meta.py` returned plain text only, with the source baked unrecoverably into the string). This closes a real dead-code path: `gemini_loop.py`'s `_summarize_specialist_recommendations` has always checked `iv.get("citation")`/`"source"`/`"standard_ref"`/`"rag_source"` and rendered `[source: ...]` when present, but nothing upstream ever populated any of those keys, so the check never fired. See the `dual_agents/loop.py` file-map row below for how sources reach `active_ivs`.

---

## Stage 7 — `node_persona_generation`

Defines 4–6 stakeholder personas specific to this corridor's classification and land use, with exclusion rules (e.g. no child-pedestrian persona on a highway frontage road).

**Output → State:** `personas: List[dict]`

---

## Stage 8 — Alternatives generation loop (`gemini_loop.py`, `run_gemini_design_alternatives_loop`)

**This replaces the old single-prompt "generate 5 alternatives" design.** Runs 5 rounds; each round is interleaved, not batched:

```
for round in 1..5:
    1. Gemini generates ONE concept (_generate_concept_via_gemini), grounded in:
         - confirmed vision + cross-section (existing conditions)
         - identified issues
         - specialist intervention recommendations (specialist_recs_txt —
           added this session; previously the concept prompt only saw bare
           issue titles, not the specialists' RAG-grounded interventions)
         - prior rounds' names / core trade-offs / critique summaries, so
           the concept is explicitly required to differ from what's already
           been generated (anti-convergence — DiversityGuard downstream is
           a backstop, not the primary mechanism)
         - the corridor's active personas (personas — added this session;
           see "Persona-driven reallocation priority," below), used to pick
           what to maximize each round instead of a fixed example checklist
         - typology-branched hybrid axis system: 5 anchor reallocation axes
           (bike space, pedestrian realm, curbside access, transit, green
           infrastructure) + up to 2 LLM-proposed new axes
    2. Concept converted to Schema-A intervention shape (_concept_to_intervention)
       and built into a full alternative (_alternative_from_interventions).
    3. Persona evaluation runs on this alternative (loop-time persona_thoughts
       synthesis — see Stage 9a/9b).
    4. Skeptic critique runs (run_expert_critique, expert.py), receiving:
         - this alternative, specialist outputs, persona evaluations
         - resolved_attacks_history — attacks the mediator CLAIMED to fix in
           prior rounds; skeptic verifies whether the fix actually holds
           against THIS alternative and re-raises verbatim if not
           (convergence verification)
         - prior_round_attacks — the immediately preceding round's attack
           list, to suppress near-duplicate restatement unless the same
           issue is still genuinely unaddressed
       Client-side dedup (Jaccard word-overlap > 0.70) backstops the prompt
       instruction against near-identical restatements from either list.
    5. Mediator responds to the skeptic's attacks (run_mediator_critique).
       Claimed resolutions feed resolved_attacks_history for the NEXT round;
       history entries the skeptic just verified as actually-fixed are
       pruned so they stop being re-checked once genuinely resolved.
    6. ROW-infeasible-but-interesting concepts are captured into
       near_miss_concepts rather than discarded, and surfaced in the report
       separately from the 5 main alternatives.
```

No feasibility gating or width rescaling happens anywhere in this loop — cross-section numbers from Gemini's concept pass through as generated. **ROW validate-and-flag does not run here** — it's scoped to the 3 finalists at Stage 10 only (see "ROW handling," below).

**Output → State:** `design_alternatives: List[dict]`, `near_miss_concepts: List[dict]`

### 8a — Concept prompt (`_build_concept_prompt`, `gemini_loop.py`) — literal template

**Inputs:** `round_num`, `vision_desc`, `query`, `xsec_context`, `identified_issues`, `row_ft`, `oneway`, `prior_names`, `prior_tradeoffs`, `prior_critiques`, `typology`, `specialist_recs_txt`, `personas` (added this session — see below). Plus, if a `role: "cross_section"` image was resolved from the HITL-confirmed cross-section, it's sent as an inline base64 image part alongside the text prompt (multimodal when available, text-only otherwise).

**Prompt (assembled, section order as in code):**
```
You are a senior Complete Streets designer generating design alternative concept #{round_num} of 5 for this corridor.

USER'S PLANNING GOAL: {query}
CORRIDOR TYPOLOGY: {typology}                      # only if typology set

EXISTING CONDITIONS (from vision + OSM):
{vision_desc}
{xsec_context}

IDENTIFIED ISSUES:
  - {issue title}
  ...

SPECIALIST-RECOMMENDED INTERVENTIONS (already grounded against NACTO/MUTCD/GSDG
by the specialist agents — treat these as your primary design vocabulary; you
may combine, prioritize, or omit them based on the planning goal, but any
omission should be a deliberate trade-off you can defend, not an oversight):
{specialist_recs_txt}                                # only if specialist recs exist

Total right-of-way is fixed at {row_ft:.1f} ft — do NOT widen or narrow the
overall envelope. Every proposal is a REALLOCATION of that same width.
This corridor is ONE-WAY. Do not propose medians, refuge islands, counter-flow
bike lanes, or any element assuming bidirectional travel.
    -- OR, if the corridor is two-way (fixed this session — previously this
       line was omitted entirely when oneway=False, i.e. the model got no
       directionality guidance at all in the two-way case):
This corridor is TWO-WAY. Medians, refuge islands, and other elements that
assume bidirectional travel are permitted where otherwise justified by the
issues above.

CONCEPTS ALREADY GENERATED THIS SESSION — your concept MUST be a genuinely
different allocation choice, not a refinement of any of these:
  1. "{name}" — core trade-off: {trade} | critique it drew: {critique}
  ...
Do not repeat the core trade-off of any concept above. Pick a different
element to maximize this round — {persona priority line, see below} — and
hasn't been used yet in a prior concept above.               # only from round 2 on

Reallocate the fixed right-of-way to maximize ONE clear priority — {persona
priority line, see below}. The classic pattern is: hold total width constant,
decide what wins and what gives up space to fund it. Every element's width
must sum to the fixed ROW.

Respond with ONLY a JSON object, no markdown fences, no preamble:
{
  "name": "<short concept name>",
  "description": "<what changes vs existing conditions, 2-4 sentences>",
  "rationale": "<why this allocation, referencing the issues above>",
  "tradeoffs": "<what is gained and what is lost>",
  "core_tradeoff_oneliner": "<one sentence capturing THE central trade-off of
    this concept, used to keep later concepts distinct>",
  "design_specs": "<free-text notes, optional>",
  "cross_section": [ {"label": "<element name>", "width_ft": <number>}, ... ]
}
The cross_section widths must sum to the fixed ROW above. Use short
plain-English labels (sidewalk, bike lane, travel lane, parking lane, buffer,
median, bus lane, flex zone) — not compound snake_case.
```

> **Persona-driven reallocation priority (this session, `_persona_priority_line`)** — both instances of the reallocation-priority guidance above previously used a hardcoded example list ("protected bike space, pedestrian realm, curbside/loading access, transit priority, or green infrastructure/stormwater") regardless of what personas were actually active for this corridor — e.g. it would keep suggesting pedestrian-realm framing even on a highway frontage road with no pedestrian persona in scope. Both sites now call `_persona_priority_line(personas)`, which renders the corridor's actual active personas (threaded from `state["active_personas"]` in `alternatives_nodes.py`, through `run_gemini_design_alternatives_loop` → `_generate_concept_via_gemini` → `_build_concept_prompt`) and asks the model to reason from their needs directly, rather than from a memorized checklist. If `personas` isn't supplied by a caller (back-compat for any call site not yet updated), it falls back to the old generic phrasing rather than raising.
>
> The "widths must sum to ROW" instruction above is **prompt-level only** — nothing downstream in the loop validates or enforces it during the 5-round exploration (see "ROW handling").

---

## Stage 9 — Track selection (`dual_agents/recommendation_tracks.py`)

**This replaces the old single-LLM-JSON-proposal + HITL-swap design.** Tracks are **Innovative / Conventional / Transitional** (not Innovative/Balanced/Compliant) and are selected by scoring functions (`_score_innovative`, `_score_balanced`, `_score_conventional`) applied to the 5 round-generated alternatives, not a single categorization prompt.

**Eligibility gate:** `_eligible_for_recommendation` — an alternative is excluded only if `skeptic_blocked` is set (unresolved skeptic attacks). `row_infeasible` is **not** checked; the flag no longer exists as a gate (removed this session — it hadn't been set by any production code path for some time, the check was dead). `row_flag` (the new Stage-10 validate-and-flag stamp) is also **not** checked here — it's applied after tier/finalist selection, not before, so it cannot affect which alternative wins a tier.

**Output → State:** `selected_three: dict` — `{innovative, conventional, transitional}`, each with the winning `alternative_id` and supporting evidence.

### 9a — Persona evaluation, Pass A / loop-time / Pass B

Persona evaluation is **three-part**, not the old single-pass-on-shortlist design:

- **Pass A** — runs once against current/existing conditions, establishing each persona's baseline before any alternative exists. **As of this session, Pass A runs before `node_issue_identification`, not after** (see Stage 4), and its output (`persona_evaluations_current`) now feeds into issue identification as corroborating evidence rather than being generated too late to matter.
- **Loop-time evaluation** — runs on *every* alternative generated during the Stage 8 loop (all 5, not just the 3 selected), producing full current_*/proposed_* narrative fields plus (as of this session) a `persona_thoughts` synthesis — see 9b.
- **Pass B** — narrative expansion, runs only on the 3 selected tracks after Stage 9, producing the fuller per-persona verdicts that appear in the final report.

> Architect initial-recommendation node was removed; report sections were renumbered accordingly. If you're matching against an older PDF/markdown output for section numbers, expect drift — check `report_pdf/builder.py` / `dual_report/` directly rather than assuming old section numbers still apply.

### 9b — Persona synthesis (loop-time) — H/M/L removed this session, replaced with `persona_thoughts`

**H/M/L bucketing was removed.** The prior design computed a per-metric (Safety/Comfort/Willingness) H/M/L letter grade per persona per alternative during the Stage 8 loop, via two different mechanisms depending on whether `specialist_outputs` existed — a deterministic string heuristic (`_hml_from_resolution`/`_item_addressed`) in `dual_pipeline/alternatives_nodes.py`, or an LLM-emitted label (`emit_hml=True`) in `dual_persona_eval/evaluator.py`. Both were removed on explicit decision: track scoring (`_score_innovative`/`_score_balanced` in `recommendation_tracks.py`) never read either — it independently re-derives its own tier from narrative text via `_willingness_tier()` (a regex classifier), completely bypassing whatever H/M/L was computed. The only real consumer was `_persona_best_worst()`'s preference for `proposed_willingness_hml`, which is now just the text-tier fallback (widened to also check `persona_thoughts`).

**Replacement — `persona_thoughts`:** computed in the same combined LLM call as the narrative text (still one call, not a new classification pass — same design principle as the old H/M/L). Instead of three letter grades, the model writes one synthesized reaction (**max 5 sentences**, defensively truncated on parse rather than trusted blindly) to the proposed design as a whole — biggest improvement, what's still unresolved, and whether the persona would actually use the street after the change. Function/param naming: `evaluator.py`'s `emit_hml` param is now `emit_persona_thoughts`; every call site across `alternatives_nodes.py` and `persona_nodes.py` (loop-time, supervisor-forced redo, Pass B) was updated to match.

The no-`specialist_outputs` branch in `alternatives_nodes.py` (no LLM call available, pure string templating from specialist objections/edits) similarly no longer computes `_hml_from_resolution`; it composes a `persona_thoughts` string directly from the same `proposed_safety`/`proposed_comfort`/`proposed_willingness` text it was already building.

**Skeptic wiring (this session, real gap found and fixed):** `dual_agents/expert.py`'s `run_expert_critique` builds a persona-signal block for its prompt from `persona_evals`, but previously only ever read an `objections` key — which **only exists in the specialist-outputs branch** of `persona_eval_fn`. The Gemini/evaluator branch's persona_evals items never had `objections` at all, so the skeptic was silently getting **zero persona signal** whenever `specialist_outputs` was empty (the outer `if persona_evals:` truthiness check masked this — the dict was non-empty, just missing the field the code looked for). Fixed: the block now prefers `objections` → falls back to `persona_thoughts` → falls back to `key_concern`, so the skeptic gets signal from either branch of `persona_eval_fn`.

**Display layer (this session):** the H/M/L dot-grid tables in `dual_report/builder.py` (§5, markdown) and `report_pdf/cards.py`'s `_persona_hml_grid` (PDF) both read `proposed_*_hml` fields that no longer exist — previously would have silently rendered "— n/a" in every cell. Both replaced with a one-column persona-thoughts table. `_persona_hml_grid`'s function name/signature was kept unchanged (only its internals were rewritten) since `report_pdf/builder.py` calls it by name and wasn't part of this patch pass — confirmed via direct read that no other H/M/L-specific text (captions, headers) exists in that file, so the unchanged call site is safe.

---

## Stage 10 — Cross-section image render (`cross_section_render.py`)

**Runs in a degraded mode relative to the original design — flag this to UF Research Computing before relying on it in production.**

- Target: `gpt-image-1` via UF's OpenAI-compatible proxy (`https://api.ai.it.ufl.edu`).
- `images.edit` (image-in/image-out, the original design's image-to-image anchor) is currently **broken** on this proxy — confirmed via a bare curl repro, consistent 500 from the LiteLLM→Azure multipart routing layer.
- Falls back to `images.generate` (text-only prompt, no reference image). Existing geometry is therefore a **prose description** (`_describe_existing_geometry`), not an attached photo — the model has to infer from text what the original design intended it to see directly.
- **Proposed geometry is now injected as literal `label: width_ft` pairs** (this session's fix, `_describe_proposed_geometry`) — pulled from, in order: the alternative's direct `cross_section` list, then per-intervention `before_after_widths`/`cross_section` (checking `proposed_m`/`width_m`/`width_ft` keys), then `quantitative_specs.before_after_widths` (dict-shaped). This mirrors `report_pdf/builder.py`'s own `_alt_cross_section_elements` extraction exactly, so the image prompt and the PDF's fallback table can't disagree about which widths exist for a given alternative. Previously the model only saw prose `description`/`rationale` and had to infer widths itself.
- Runs only for the **3 selected tracks** (conventional / transitional / innovative — tier keys, not display labels), never all 5. Called from `node_design_alternatives` (`alternatives_nodes.py`) via `render_shortlisted_alternatives`, after `_tier_indices` is finalized post-rerank.
- **ROW validate-and-flag runs immediately before this render call, scoped to the same 3 tier indices** — see "ROW handling," below. This is new this session and corrects an earlier misplacement (the flag pass was initially implemented at Stage 8, against all 5 alternatives, before this doc's scope split was available to check against).
- Failures are non-fatal by design: `render_alternative_cross_section` (or `render_shortlisted_alternatives`, its caller) never raises out of the pipeline; a failed alternative gets `cross_section_image_unavailable = True` instead of taking down the report.

**Output → State (stamped per alternative, not a separate top-level dict):** `cross_section_image_path: str` or `cross_section_image_unavailable: bool`; `row_flag: bool` / `row_flag_reason: str` (new — see "ROW handling").

> Swap back to `images.edit` once the proxy is fixed — this restores true image-to-image geometry anchoring instead of the current prose-description workaround.

### 10a — Render prompt (`render_alternative_cross_section`, `cross_section_render.py`) — literal template

**Inputs:** `alternative` (name, description, rationale, cross_section/interventions), `confirmed_cross_section` (HITL-confirmed existing geometry: `confirmed_row_ft`, `elements`, `oneway`), `user_query`, `road_classification`, `direction`.

**Prompt (assembled):**
```
A clean, labeled engineering-style road cross-section diagram (horizontal cut,
head-on view down the road) for a Complete Streets design alternative called
"{name}".

Existing conditions being redesigned: {geometry_summary}.        # from _describe_existing_geometry — prose, no reference image
Road classification: {road_classification}, direction: {direction}.

Planning goal: {user_query}.

What changes in this alternative: {alternative.description}
Design rationale: {alternative.rationale}

Use these EXACT proposed widths (already ROW-balanced and feasibility-checked
— render to these numbers, do not infer or round differently): {label: width_ft
pairs}.                                                            # from _describe_proposed_geometry, this session's fix — omitted entirely if no source has data

Rendering requirements: label each cross-section element with its name and
width; color-code travel lanes gray, bike facilities green, sidewalks light
tan, parking blue-gray, medians/green space olive green, furniture/utility
zone light yellow; include a scale bar and the title "{name}"; clean
technical illustration style suitable for a planning report; highlight what
is new or changed versus existing conditions with a subtle callout.
```

Called via `images.generate` (`gpt-image-1`, `1536x1024`) — text-only, no reference image, since `images.edit` is the broken endpoint. The prompt's "already ROW-balanced and feasibility-checked" phrasing is now **conditional**: it's only asserted when `alternative.get("row_flag")` is falsy. When a finalist is flagged, that claim is suppressed and replaced with an explicit ROW-mismatch caveat block instructing the model to add a visible in-image callout (e.g. "⚠ Does not fit confirmed ROW — see report") — this closes Option A's "surface a loud caveat" behavior. **Design decision made this session:** the caveat path was chosen over "refuse to render" (the other option Option A allowed) — a flagged finalist still gets an image, just with the mismatch made visible on the image itself and logged to console, rather than losing the visual entirely. This matches the pipeline's existing "loud failure over silent masking" philosophy elsewhere. If refuse-to-render is preferred instead, this is a small, isolated change in `render_alternative_cross_section`.

---

## Stage 11 — `node_final_summary` (Road Architect Synthesis)

Synthesizes the 3 selected tracks + their Pass B persona evaluations into narrative summary, comparison table, key tensions, and next steps. Does **not** declare a winner — all three tracks are presented as valid, differently-weighted options.

**Output → State:** `final_summary: str`, `comparison_table: str`

---

## ROW handling — current behavior (read this before touching anything ROW-related)

- There is **no live code path** that sets `alt["row_infeasible"] = True` or otherwise clamps/rescales an alternative's geometry to fit the corridor's ROW budget, anywhere in the pipeline, at any stage. This was removed across a multi-session refactor spanning `feasibility.py`, `normalization.py`, `loop.py`, `alternatives_nodes.py`, `formatter.py`, `recommendation_tracks.py`, `persona_nodes.py`, `report_pdf/builder.py`, and `report_pdf/cross_section.py`.
- `feasibility.py`'s own docstring confirms: ROW budget enforcement has been removed; feasibility checks always report `feasible=True`. ROW math is computed and surfaced, not enforced, during the 5-round exploratory loop (Stage 8).
- The last remaining dead reference to `row_infeasible` as a gating condition (`_eligible_for_recommendation` in `recommendation_tracks.py`, and an orphaned repair function `regenerate_cross_sections_only` in `alternatives_nodes.py` that silently re-clamped geometry) were both removed this session — confirmed via repo-wide grep, zero other callers.
- **`test_row_regression.py` — resolved.** Its old module docstring asserted "ROW-infeasible alternatives are stamped `row_infeasible=True`, not recommended" as a regression contract, and `TestCorridorInvariants` asserted `oneway_blocked`/`symmetry_blocked`, which never existed in production (they were defined only inside the test file's own local `_run_gates` reimplementation). **Decision: deleted**, not rewritten — the file is now `test_persona_validation.py`, keeping only the one still-valid unit test (`_validate_persona_evals` field cleaning), which has no ROW coupling. A future ROW-flag regression suite, if wanted, should be written fresh against the real `row_flag`/`row_flag_reason` contract below, not adapted from the deleted gate-based tests.
- The one still-live gate is `skeptic_blocked` (set/cleared in `dual_agents/loop.py`, read in `loop.py`, `persona_nodes.py`, and `recommendation_tracks.py`) — unrelated to ROW, don't confuse the two when reading gate logic.
- **Intentional scope split (confirmed):** loose ROW adherence during the 5-round exploratory generation loop (Stage 8) is fine — the concept is what matters there (road diet, roundabout, etc.), not exact geometry. **Stage 10 (cross-section render for the 3 finalists) is where ROW must actually be enforced.**
- **Implemented this session — validate-and-flag (Option A), correctly scoped:** `node_design_alternatives` (`alternatives_nodes.py`) stamps `row_flag: bool` / `row_flag_reason: str` on each of the **3 tier-selected finalists only** (`_tier_indices` — conventional/transitional/innovative), immediately before the Stage 10 `render_shortlisted_alternatives` call. A finalist is flagged when its `cross_section` width total exceeds `confirmed_row_ft` by more than 2 ft. This is purely informational — it does not gate `_eligible_for_recommendation`, tier/finalist selection, or whether rendering is attempted; it runs strictly after those decisions are already final. (An earlier pass had this logic at Stage 8 against all 5 round-loop alternatives — moved to Stage 10 / finalists-only this session once the documented scope split was available to check against.)
  - **Confirmed this session:** `cross_section_render.py`'s `render_alternative_cross_section` reads `alternative["row_flag"]`/`["row_flag_reason"]` directly off the alternative dict (no signature change needed — the flag is already stamped by `alternatives_nodes.py` before this function is called). When set, it suppresses the prompt's "already ROW-balanced" claim and injects a caveat instructing the image model to add a visible in-image callout, plus logs a console warning. It renders anyway rather than refusing — a deliberate choice of the two options Option A allowed; see Stage 10a for the reasoning and how to flip it if refuse-to-render is preferred instead.

---

## Implementation file map

| Stage / concern | File(s) |
|---|---|
| Vision, OSM, HITL gates, road-type lock, issues; Pass A now wired into issue identification (`persona_evaluations_current` param) | `dual_pipeline/` (`hitl_nodes.py`, `persona_nodes.py`), `dual_persona_eval/roadway_engineer.py` |
| RAG retrieval, chunk serialization | `dual_retrieval/`, `dual_core/` |
| Specialist intervention generation; RAG-source capture (`so["rag_sources"]`) | `dual_agents/specialist.py`, `dual_agents/meta.py` |
| Persona generation & Pass A/B/loop-time eval | `dual_personas/`, `dual_persona_eval/`, `dual_pipeline/persona_nodes.py` |
| Alternatives generation loop; persona-driven priority guidance | `dual_agents/gemini_loop.py` |
| Concept→intervention conversion, ROW math (pass-through) | `dual_agents/feasibility.py` |
| Skeptic critique; persona-signal wiring (`objections`/`persona_thoughts`/`key_concern` fallback chain) | `dual_agents/expert.py` |
| Mediator | `dual_agents/mediator.py` |
| Main agentic loop, skeptic gating, `_init_loop_variables` (RAG-source aggregation onto `active_ivs`) | `dual_agents/loop.py` |
| Track selection & scoring; `_persona_best_worst` (H/M/L preference removed) | `dual_agents/recommendation_tracks.py` |
| Cross-section image generation; Stage-10 ROW validate-and-flag call site + in-image caveat rendering | `alternatives_nodes.py` (flag pass + render call), `cross_section_render.py` (render + row_flag caveat consumption) |
| Corridor directionality resolution (`_resolve_oneway`) | `report_pdf/cross_section.py` |
| PDF report assembly, cross-section element extraction fallback | `report_pdf/builder.py` |
| PDF persona cards; persona-thoughts table (formerly H/M/L grid) | `report_pdf/cards.py` |
| Markdown formatting | `dual_agents/formatter.py` (formerly also housed `row_self_check_alternatives` and `_alternative_cross_section_diagram` — both removed) |
| Markdown report assembly; persona-thoughts table (formerly H/M/L grid) | `dual_report/builder.py` |
| Loop-time persona eval schema, H/M/L → persona_thoughts swap | `dual_persona_eval/evaluator.py` |
| Node graph wiring for alternatives stage; heuristic persona_thoughts (no-specialist-outputs branch); Stage-10 ROW validate-and-flag | `dual_pipeline/alternatives_nodes.py` |
| Graph edges — Pass A reordered before `identified_issues` | `dual_pipeline/runner.py` |
| Persona-validation unit test (formerly ROW regression tests — those were deleted, see "ROW handling") | `test_persona_validation.py` |
| General pipeline behavior tests | `test_concerns2.py` |

---

## Pipeline State Schema (current)

```python
class CRAGState(TypedDict):
    # Stage 0
    user_query: str

    # Stage 1
    images: List[bytes]
    vision_description: str

    # Stage 2
    osm_data: dict
    vision_description_with_osm: str

    # Stage 3
    parsed_cross_section: dict
    hitl_approved: bool
    hitl_corrections: Optional[str]
    confirmed_vision_description: str        # read via get_confirmed_vision(state)
    confirmed_cross_section: dict            # read via get_confirmed_cross_section(state)
    confirmed_osm_data: dict                 # read via get_confirmed_osm_data(state)

    # Stage 4
    road_classification: str                 # locked here, never re-inferred
    direction: Literal["ONE_WAY", "TWO_WAY"] # locked here, never re-inferred
    identified_issues: List[dict]            # now informed by persona_evaluations_current
                                              #   (Pass A runs before this stage as of this
                                              #   session — see Stage 4 note above)
    issue_summary: str

    # Stage 5
    rag_query: dict
    retrieved_chunks: List[dict]             # serialized via _serialize_chunks across checkpoints

    # Stage 6
    intervention_menu: List[dict]
    specialist_outputs: list                 # each entry now carries rag_sources: List[str]
                                              #   (this session — see Stage 6 note above)

    # Stage 7
    personas: List[dict]
    active_personas: List[str]               # also threaded into gemini_loop.py's
                                              #   concept prompt this session, to
                                              #   replace a hardcoded reallocation-
                                              #   priority example list (see 8a)

    # Stage 8 — alternatives generation loop
    design_alternatives: List[dict]          # each stamped with:
                                              #   skeptic_attacks_on_this: List[str]
                                              #   attacks_resolved: List[str]
                                              #   accepted_tradeoffs: List[str]
                                              #   persona_evaluations: dict (loop-time
                                              #     persona_thoughts synthesis — H/M/L
                                              #     removed this session, see §9b)
                                              #   rag_source: List[str] (aggregated from
                                              #     primary specialists — see Stage 6 note;
                                              #     only on active_ivs, not all 5 loop alts)
    near_miss_concepts: List[dict]           # ROW-infeasible-but-interesting, not discarded

    # Stage 9 — track selection
    selected_three: dict                     # {innovative, conventional, transitional}

    # Stage 10 — cross-section render (per selected alternative, not a separate dict)
    #   alt["cross_section_image_path"]      OR
    #   alt["cross_section_image_unavailable"] = True
    #   alt["row_flag"]: bool                # new this session — 3 finalists only, see
    #   alt["row_flag_reason"]: str          #   "ROW handling"; informational, non-gating

    # Stage 11
    final_summary: str
    comparison_table: str
```

> **Removed from the schema:** `five_alternatives` (superseded by the round-loop's `design_alternatives`), `hitl_selection_approved`/HITL-swap fields for track selection (selection is now scoring-based, not an LLM-JSON-then-HITL-override step — confirm this is still accurate if you've since added a review gate back in), `rendered_cross_sections` as a top-level `{innovative,balanced,compliant}` dict (images are now stamped per-alternative under `cross_section_image_path`, and tiers are named conventional/transitional/innovative). Per-persona `proposed_safety_hml`/`proposed_comfort_hml`/`proposed_willingness_hml` fields (removed this session, see §9b) — replaced by a single `persona_thoughts` field. `row_infeasible` (removed this session, see "ROW handling") — replaced by the narrower, non-gating `row_flag`/`row_flag_reason` at Stage 10 only.

---

*CRAG Pipeline — Complete Streets Advisory System*
*Flow: User Query → Vision → OSM → HITL (vision + cross-section) → Road Type Lock → Pass A (current-conditions persona eval) → Issues (Pass-A-informed) → CRAG RAG (local-first, Tavily fallback) → Specialist Interventions (RAG-source-tagged) → Personas → Alternatives Generation Loop (5 rounds, Gemini concept + persona eval + skeptic + mediator, interleaved) → Track Selection (Innovative/Conventional/Transitional, scoring-based) → ROW Validate-and-Flag (3 finalists) + Cross-Section Image Render (degraded text-only mode) → Pass B Persona Narrative Expansion → Road Architect Synthesis*