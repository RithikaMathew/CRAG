════════════════════════════════════════════════════════════════
PHASE 1 — VISION & SITE UNDERSTANDING
════════════════════════════════════════════════════════════════

[vision]
  input:  image(s) + query string
  does:   Gemini Flash analyzes street-level imagery
  output: vision_desc (prose), vision_error if weak/failed
            → hedging pass applied (replaces overconfident
              statements with audit-defensible language)

[vision_clarification]
  input:  vision_desc
  does:   if vision is weak/ambiguous, runs a follow-up
          clarification pass to fill gaps
  output: updated vision_desc

[vision_hitl]  ◄ HUMAN PAUSE #1
  input:  vision_desc
  does:   human confirms or corrects the vision description
          corrections update both prose AND structured
          cross-section fields if parseable
  output: corrected vision_desc → state["hitl_correction_memory"]

[cross_section_hitl]  ◄ HUMAN PAUSE #2
  input:  vision_desc + OSM data (lanes, widths, speed)
  does:   human confirms ROW, lane count, element widths
          OSM is authoritative over vision;
          HITL is authoritative over both
          supports freeform prose or key=value corrections
  output: state["cross_section"] = {
            confirmed_row_ft,
            elements: [{label, width_ft}, ...],
          }
          state["hitl_corrected_lane_count"]

════════════════════════════════════════════════════════════════
PHASE 2 — ISSUE IDENTIFICATION
════════════════════════════════════════════════════════════════

[identified_issues]
  input:  vision_desc + cross_section + OSM data
  does:   roadway_engineer_observe() generates structured
          issue cards from vision + geometry
  output: state["architect_obs"] = [
            {title, body, category, confidence},
            ...
          ]
          categories: pedestrian safety, cyclist safety,
          vehicle operations, accessibility, curb & ops,
          resilience, etc.
          confidence: confirmed / inferred
          source: GSV / OSM / lane width / program

[identified_issues_hitl]  ◄ HUMAN PAUSE #3
  input:  architect_obs issue cards
  does:   human reviews issues via freeform note
          e.g. "add roundabout, fix crosswalk finding"
          LLM parses note into structured add/edit/delete ops
  output: state["identified_issues_approved"] = True
          state["architect_obs"] updated with corrections

════════════════════════════════════════════════════════════════
PHASE 3 — PERSONA EVALUATION: CURRENT CONDITIONS  ◄ MOVED UP
════════════════════════════════════════════════════════════════
  NOTE: this is "Pass A" from the old single persona-eval node.
  It now runs immediately after issues are HITL-approved and
  BEFORE typology/retrieval/ideation — i.e. before any
  alternative or intervention exists. This was confirmed as the
  intended sequencing: personas react to TODAY's street only.

[persona_evaluation_current]  (Pass A)
  input:  vision_desc (HITL-corrected, from vision_hitl)
          cross_section (HITL-confirmed, from cross_section_hitl)
          architect_obs (HITL-approved, from identified_issues_hitl)
          interventions = []  (explicitly empty — no design yet)
  does:   run_persona_evaluation_with_negotiation()
          called with an empty intervention list so each
          persona's narrative is grounded ONLY in the confirmed
          current-conditions geometry + issues, not in any
          proposed change
          ⚠ OPEN ITEM: confirm this function has a real
          "no interventions" code path (different prompt
          template) rather than silently running the normal
          prompt with an empty list substituted in — the latter
          risks degenerate/boilerplate output. Needs verification
          against the actual function body before wiring this in.
          each persona reacts with:
            current_safety (text), current_comfort (text),
            current_willingness (text), key_barrier_today
  output: state["persona_evaluations_current"]
  → renders as §05 summary table in report (full narrative,
    current conditions only — no H/M/L bucketing here, this
    section is pre-design)

════════════════════════════════════════════════════════════════
PHASE 4 — RETRIEVAL SETUP
════════════════════════════════════════════════════════════════

[typology]
  input:  vision_desc
  does:   LLM infers corridor typology freely — no fixed list
          e.g. "urban commercial arterial",
               "residential collector",
               "downtown entertainment district"
  output: state["typology"]
          state["typology_confidence"] (high/medium/low)
          state["typology_evidence"] (exact vision phrases)

[router]
  input:  typology + vision_desc
  does:   route_specialist_agents() decides which design
          dimensions to emphasize based on typology
          e.g. high-ped typology → emphasize ped realm,
               curb management, slow speeds
  output: state["router_result"] = {
            agent priorities, design emphasis axes,
            fallback_used flag
          }

[query_rewrite]
  input:  query + confirmed issue titles from architect_obs
          + typology + corpus_sources list
  does:   query_rewriter() generates targeted retrieval
          queries informed by typology + confirmed issues
          e.g. "protected bike lane arterial NACTO"
               "curb extension crossing distance PROWAG"
  output: state["search_queries"] = [3-6 targeted queries]

[crag_retrieval]
  input:  search_queries + vision_desc
  does:   full_crag_retrieve() per query against local
          Qdrant vector store (NACTO, MUTCD, PROWAG,
          AASHTO, FDOT, ITE corpus — 39 PDFs)
          cross-encoder reranking + RRF fusion
          CRAG verdicts classify each chunk:
            correct / incorrect / ambiguous
          evidence_gaps logged for unresolved citations
  output: state["all_chunks"] (ranked, deduped, ≤30)
          state["crag_verdicts"]
          state["evidence_gaps"]

════════════════════════════════════════════════════════════════
PHASE 5 — IDEATION
════════════════════════════════════════════════════════════════

[ideation]
  input:  identified issues + all_chunks + typology
          + router_result + cross_section + OSM data
  does:   LLM seeds initial intervention list from
          issues × corpus evidence
          each intervention gets:
            title, description, standard_cited,
            vision_evidence, persona_attribution,
            citation_status (verified_local_rag /
                             verified_tavily /
                             citation_unverified)
          one-way incompatible elements stripped if needed
  output: state["interventions"] = [{...}, ...]

[hitl_review]  ◄ HUMAN PAUSE #4
  input:  interventions
  does:   human confirms intervention set
          can add/edit/remove interventions
          corrections stored in hitl_correction_memory
  output: state["hitl_approved"] = True
          state["interventions"] updated

[persona_hitl]  ◄ HUMAN PAUSE #5
  input:  default active persona list
  does:   human confirms which personas to evaluate
          can add (+School_Parent) or remove (-Cyclist)
          default: Child_Pedestrian, Pedestrian, Cyclist,
                   Older_Disabled, Driver
  output: state["active_personas"] confirmed
          state["persona_hitl_confirmed"] = True

════════════════════════════════════════════════════════════════
PHASE 6 — SPECIALIST AGENTS (runs once, before loop)
════════════════════════════════════════════════════════════════

[specialist_agents]
  input:  interventions + vision_desc + typology
          + all_chunks + router_result
  does:   parallel specialist critique per domain:
            roadway engineer, cyclist, pedestrian,
            transit, freight, accessibility, etc.
          each specialist produces:
            objections: ["concern 1", "concern 2"]
            edits: ["suggested change 1", ...]
            relevance: primary / secondary
  output: state["specialist_outputs"] = [{
            agent_id, objections, edits, relevance
          }, ...]
  NOTE:   static — computed once, never updated during loop

════════════════════════════════════════════════════════════════
PHASE 7 — ALTERNATIVES LOOP (inside node_design_alternatives)
════════════════════════════════════════════════════════════════

SETUP:
  option_a = _alternative_from_interventions(
               "Compliance-First Safety Package",
               ALL interventions,
               cross_section normalized to confirmed_row_ft
             )
  alternatives = [option_a]
  current = option_a
  resolved_attacks_history = []
  _HARD_CEILING = 8 (env MAX_ALTERNATIVES)
  _MIN_ALTERNATIVES = 3 (env MIN_ALTERNATIVES)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━
EACH ITERATION (while idx < 8):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━

STEP 1 — ROW pre-normalization
  _pre_score_norm(current, row_ft, xsec_elements)
  ensures current alt cross-section sums to confirmed_row_ft
  before scoring

STEP 2 — persona_eval_fn(current)   [LOOP-TIME, CHEAP]
  takes specialist_outputs (static)
  filters per current alt:
    checks which objections are still unaddressed
    in current alt's intervention text
  e.g. if current has bike lane:
    cyclist objection "no bike facility" → filtered out
    older adult objection "long crossing" → stays if
    no curb extension present
  does (UPDATED): single LLM call now produces BOTH the text
    narrative AND the H/M/L label per metric in one shot —
    this replaces the old two-pass design (eval, then a
    separate classifier call over that text). Saves one full
    LLM call per persona per alt, since the same call already
    has the reasoning needed to bucket itself; asking a second
    model call to re-derive H/M/L from text it didn't generate
    was strictly redundant.
  output: persona_evals = {
    persona_name: {
      remaining_objections, remaining_edits,
      current_safety/comfort/willingness (TEXT),
      proposed_safety/comfort/willingness (TEXT),
      proposed_safety_hml / proposed_comfort_hml /
        proposed_willingness_hml ("H"|"M"|"L" — NEW,
        produced in the same call as the text above,
        not a separate pass),
      key_concern, recommendation
    }
  }
  → text fields feed skeptic
  → text fields ALSO stored on the alt as
    alt["persona_evaluations"] — this is what Pass B will
    reuse/expand for the 3 selected tiers (see PHASE 8)
  → _hml fields stored as alt["persona_hml"], feed §06 dots
    directly — no separate classification phase needed

STEP 3 — skeptic (run_expert_critique)
  inputs:
    current alt (full cross-section + interventions)
    persona_evals (filtered remaining concerns)
    specialist_outputs (raw domain critiques)
    prior_round_attacks (what skeptic said last round)
    resolved_attacks_history (full audit trail, ≤12)
    oneway flag, row_ft
  does:
    LLM critiques current alt
    checks if claimed resolutions actually hold
    raises new attacks or declares satisfied
  output: {
    satisfied: bool,
    attacks: ["attack 1", "attack 2"],
    unresolved_from_history: [...]
  }

  STALL CHECK (Jaccard):
    if last 3 attack sets are >50% similar
    → force convergence (attacks going in circles)

  CONVERGENCE CHECK:
    if satisfied AND accepted_count >= MIN_ALTERNATIVES
    → converge, stop loop

  if satisfied but not enough alternatives yet:
    → force mediator to continue with artificial attack:
      "generate spatially distinct alternative"

STEP 4 — mediator (run_mediator)
  inputs:
    current alt + skeptic attacks
    specialist_outputs + persona_evals
    clarification_answers (HITL memory)
    vision_desc + typology
    xsec_context + concept_context (design space concept
      for this iteration — rotates through 5 concepts)
    row_ft + oneway
    prior_names (to avoid duplicate names)
  does:
    LLM produces next_alt resolving skeptic attacks
    next_alt has: name, interventions (subset/remix),
    cross_section, rationale, attacks_resolved,
    accepted_tradeoffs
    _retrieve_rag_sources_for_alternative(next_alt)
      → targeted RAG query for this specific design
      → populates next_alt["rag_sources"]
    ROW feasibility check:
      if cross-section violates ROW → mark row_infeasible
    one-way constraint: strip incompatible elements
    diversity check (policy fingerprint):
      if new alt has same fingerprint as existing alt
      → mark skeptic_blocked, skip
  output: next_alt appended to alternatives pool

STEP 5 — structural change detection
  if next_alt geometry differs significantly from current:
    _revalidate_specialists_for_alternative()
    re-runs relevant specialist agents on new geometry
    if fails → alt["specialist_revalidation_skipped"]

STEP 6 — idx += 1, current = next_alt, repeat

POST-LOOP:
  ROW repair pass:
    _repair_alternative_geometry() on all alternatives
    tolerance: 1.0 ft (unified)
  post-ideation RAG retrieval:
    per-intervention full_crag_retrieve for any
    intervention not yet citation-verified
    tops up all_chunks
  attach_rag_evidence_to_alternatives()
    assigns corpus citations to each intervention
  row_self_check_alternatives()
    final ROW conservation audit
  rag_sources basename normalization

TIER SELECTION from pool:
  CONVENTIONAL  = highest RAG-grounded alt
                  (most corpus citations, most
                   standards-aligned)
  TRANSITIONAL  = Jaccard distance midpoint from
                  option_a cross-section
  INNOVATIVE    = most vulnerable-user persona
                  coverage (child ped, older/disabled,
                  cyclist scores)
  stored as: recommended_tier_indices = {
    "conventional": idx,
    "transitional": idx,
    "innovative": idx
  }
  ⚠ NOTE: these 3 indices are picked by CRITERIA, not by
  generation order — "last 3 generated" is NOT the same set
  and should not be used as a substitute selection rule.

════════════════════════════════════════════════════════════════
PHASE 8 — PERSONA EVALUATION: PROPOSED CHANGES (Pass B)
════════════════════════════════════════════════════════════════
  Runs AFTER tier selection. Confirmed scope: full LLM
  narrative persona eval runs ONLY for the 3 selected tier
  alternatives — NOT for all alts in the pool. The other
  alts (up to 5 more) get §06 H/M/L dots only (from Step 2,
  already attached as alt["persona_hml"]), never a Pass B
  narrative. This keeps cost bounded at exactly 3 narrative
  upgrade calls per report, regardless of pool size.

  does (UPDATED — reuse, not restart): Pass B no longer calls
  run_parallel_persona_evaluation() from scratch. Each of the
  3 tier alts already carries alt["persona_evaluations"] text
  from whichever loop iteration produced it (Step 2, Phase 7).
  Pass B takes that existing text as a starting point and
  expands/polishes it — the LLM call is now "deepen this
  narrative given the final selected design, add anything the
  cheap filtered pass skipped" rather than "evaluate this
  alternative as if for the first time." Reasoning: the
  loop-time text was already grounded in this alt's actual
  interventions and cross-section (nothing about being
  "selected as a tier" changes the design itself), so
  discarding it and re-evaluating from zero was pure waste.

  for each of conventional / transitional / innovative
  (using recommended_tier_indices from tier selection):
    input: THAT tier's alternative
           (cross-section + interventions)
           alt["persona_evaluations"] (EXISTING loop-time text
             — passed in as context to expand, not discarded)
           vision_desc, all_chunks, active_personas
    does:  run_parallel_persona_evaluation() — UPDATED to
           accept prior loop-time text as a seed/context
           argument rather than always generating fresh
           full LLM narrative eval against this specific
           alternative's design, building on the seed text
           proposed_safety, proposed_comfort,
           proposed_willingness per persona (full text,
           expanded from the loop-time version)
    output: state["persona_evaluations_by_tier"] = {
              "conventional": {persona: {...}, ...},
              "transitional": {persona: {...}, ...},
              "innovative":   {persona: {...}, ...},
            }
  → full narratives render in §07 per track
  ⚠ OPEN ITEM (needs real code): run_parallel_persona_evaluation()
  needs a new code path that accepts seed text and instructs the
  model to expand/polish rather than re-derive from scratch.
  Can't write this against real signatures until that function's
  current implementation is visible — flagging the shape of the
  change, not the diff itself.

════════════════════════════════════════════════════════════════
PHASE 9 — SUPERVISOR (quality gate)
════════════════════════════════════════════════════════════════

[supervisor]
  input:  persona_evaluations_current, persona_evaluations_by_tier,
          evidence_gaps, typology_confidence, design_alternatives,
          supervisor_log (history), known_gaps
          supervisor_hops counter
  does:   LLM decides: proceed or retry
  available actions (with hard caps):
    retry_retrieval    (max 3 times)
      → adds supervisor_extra_queries to search_queries
      → re-runs: crag_retrieval → ideation →
                 specialist_agents → design_alternatives
                 → persona_evaluation (Pass B only — Pass A
                   is upstream of retrieval and does not re-run)
    retry_typology     (max 2 times)
      → re-runs: typology → router → query_rewrite →
                 crag_retrieval → ideation →
                 specialist_agents → design_alternatives
                 → persona_evaluation (Pass B only, same
                   reasoning as above)
                 (query_rewrite + crag_retrieval added
                  by our fix — previously missing)
    retry_alternatives (max 2 times)
      → carries persona_dissatisfaction_notes into
         clarification_log
      → re-runs: design_alternatives → persona_evaluation
        (Pass B only)
    proceed
  stall detection:
    if persona dissatisfaction notes unchanged across
    retry_alternatives → promote to known_gaps, proceed
  hard ceiling:
    supervisor_hops >= 10 → force proceed regardless
  ⚠ NOTE: Pass A (current-conditions persona eval) never
  re-runs under any supervisor retry path — it has no
  dependency on retrieval, typology, or alternatives, so
  there is nothing about a retry that would change its input.

════════════════════════════════════════════════════════════════
PHASE 10 — ARCHITECT CONSENSUS
════════════════════════════════════════════════════════════════

[architect]
  input:  architect_obs (HITL-approved issues)
          interventions + all_chunks
          persona_evaluations_by_tier + vision_desc
  does:
    roadway_engineer_consensus()
    → discusses trade-offs across all three tracks
    → no single pick
  output: state["architect_consensus"]

  ⚠ STILL OPEN — NOT YET DECIDED:
  roadway_engineer_initial_recommendation() / §04 /
  state["architect_initial_recommendation"]. The original plan
  said "remove" but also "or keep but stop using in report" —
  those are different outcomes with different risk. Before
  picking either, run:
      grep -rn "architect_initial_recommendation" .
  across the repo. If anything outside builder.py's §04
  template reads this field (supervisor logging, a different
  report path, tests), deleting it outright breaks that
  consumer silently. If nothing else reads it, safe to delete
  the field AND the node call, not just stop rendering it.
  Do not resolve this by guessing — check first.

════════════════════════════════════════════════════════════════
PHASE 11 — REPORT SYNTHESIS
════════════════════════════════════════════════════════════════

[synthesize_report]
  input:  all state fields
  does:
    build_recommendation_tracks() → selects 3 tracks,
      formats markdown per track
    synthesize_report() → full report text
    _strip_internal_markers() → removes pipeline
      plumbing strings from output
    save_report() → writes PDF + Markdown

REPORT SECTIONS:

§03  Identified issues
     ← architect_obs issue cards
     title / category / confidence / source

§05  Persona evaluations — CURRENT CONDITIONS
     ← persona_evaluations_current (Pass A)
     table: persona × safety / comfort /
            willingness / key barrier today
     full text narrative, no alternative involved,
     no H/M/L bucketing (this section predates any design)

§06  Design alternatives (all 3–8 from pool)  — STAYS NEUTRAL
     ← each alt's cross-section diagram
     ← compact H/M/L dots per persona PER METRIC
        (Safety / Comfort / Willingness — 3 dots, not 1)
        from alt["persona_hml"] (produced in Step 2 of the
        loop, same call as the text narrative — see Phase 7)
     NO recommended marker on any alt — confirmed intentional,
     §06 is a neutral menu, tier badges appear only in §07

§07  Three recommended tracks  — ONLY place tiers are highlighted
     ├── CONVENTIONAL
     │     cross-section diagram
     │     trade-offs + RAG citations
     │     full persona narratives (text, not H/M/L)
     │     ← persona_evaluations_by_tier["conventional"]
     │
     ├── TRANSITIONAL
     │     cross-section diagram
     │     trade-offs + RAG citations
     │     full persona narratives
     │     ← persona_evaluations_by_tier["transitional"]
     │
     └── INNOVATIVE
           cross-section diagram
           trade-offs + RAG citations
           full persona narratives
           ← persona_evaluations_by_tier["innovative"]

§08  Architect consensus
     ← architect_consensus
     discusses trade-offs across all three tracks
     no single pick
     (§04 architect_initial_recommendation removed pending
      the grep check above — see Phase 10)

════════════════════════════════════════════════════════════════
CHANGES FROM PREVIOUS VERSION — SUMMARY
════════════════════════════════════════════════════════════════

1. Pass A (persona_evaluation_current) MOVED to immediately
   after identified_issues_hitl, BEFORE typology/retrieval/
   ideation — not just "split out" but resequenced earlier in
   the pipeline, since it has no dependency on anything design-
   related.

2. H/M/L is TEXT-DERIVED, produced in the SAME LLM call as the
   narrative text — not a separate classification pass over
   already-generated text, and not numeric thresholding. The
   earlier two-pass design (eval, then classify) and the
   `_score_to_hml(float)` idea are both discarded. One call,
   per persona, per alt, produces text + H/M/L together.

3. H/M/L is PER METRIC (Safety, Comfort, Willingness — 3
   independent labels per persona), not one overall label.

4. Pass B runs on EXACTLY the 3 criteria-selected tier alts —
   never on "last 3 generated" and never on the full pool.

5. Pass B REUSES the existing loop-time narrative text for
   those 3 alts as a seed, and expands/polishes it, rather than
   re-running persona evaluation from scratch. Avoids discarding
   work that's already grounded in the alt's actual design.

6. §06 confirmed neutral (no tier badges); §07 is the only
   section where conventional/transitional/innovative are
   visually distinguished. This was explicit user direction,
   not inferred.

7. architect_initial_recommendation / §04 remains UNRESOLVED
   pending a repo-wide grep — do not delete or keep based on
   guesswork.

════════════════════════════════════════════════════════════════
FILES TO CHANGE (updated)
════════════════════════════════════════════════════════════════

1. persona_nodes.py
   - new node: persona_evaluation_current (Pass A), wired in
     right after identified_issues_hitl, before typology
   - existing persona-eval node becomes Pass B, wired in after
     tier selection, looped 3x (conventional/transitional/
     innovative) using recommended_tier_indices
   - Pass B must pass each tier alt's existing
     alt["persona_evaluations"] text in as seed/context,
     not call a from-scratch eval
   - node_architect: remove initial_recommendation call
     (pending grep confirmation — Phase 10)

2. dual_agents (file TBD — wherever persona_eval_fn lives)
   - persona_eval_fn: extend the single LLM call to also emit
     proposed_safety_hml / proposed_comfort_hml /
     proposed_willingness_hml alongside the existing text
     fields, in the same response — no second call
   - this replaces the standalone classifier function idea
     entirely; nothing new to write once persona_eval_fn's
     prompt/output schema is visible

3. state.py
   - add: persona_evaluations_current: Dict[str, Any]
   - add: persona_evaluations_by_tier: Dict[str, Any]
   - alt["persona_hml"] lives on the alternative dict itself
     (set during the loop, Step 2) — likely no new top-level
     state field needed, just confirm alt schema includes it
   - resolve: architect_initial_recommendation (remove or
     keep-but-unused — pending grep)

4. run_parallel_persona_evaluation() (file TBD)
   - needs a new parameter/path to accept seed text from
     alt["persona_evaluations"] and expand it, rather than
     always generating a fresh narrative — this is the one
     piece of actual new logic Pass B needs

5. dual_report/builder.py  (need to upload)
   - §05: render from persona_evaluations_current (full text)
   - §06: 3 H/M/L dots per persona from alt["persona_hml"]
   - §07: 3 track sections each with
          persona_evaluations_by_tier[tier] (full text)
   - remove §04 (pending grep)

6. report_pdf/cards.py  (need to upload)
   - render persona_evaluations_current card set (§05)
   - render H/M/L dot grid per alt (§06)
   - render 3 full persona narrative card sets (§07)
════════════════════════════════════════════════════════════════