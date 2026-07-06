# Complete Streets Advisory RAG Pipeline

This repository contains the codebase for the **Complete Streets Advisory RAG (Retrieval-Augmented Generation) Pipeline**, which analyzes street-level imagery and OpenStreetMap (OSM) metadata to generate evidence-based, jurisdiction-correct, and safety-compliant roadway design alternatives.

To maintain modularity and high maintainability, large monolithic files have been refactored into structured package directories, ensuring no single Python file exceeds 500 lines.

---

## Workspace Structure

The workspace is organized into modular packages and helper files:

### Orchestration and Root Files
- **`dual.py`**: The main execution entrypoint that invokes `run_full_pipeline` with customizable parameters.
- **`dual_core.py`**: Core LLM client initialization, token usage counters, and base prompting wrappers.
- **`dual_langsmith.py`**: Integration helpers for LangSmith tracing and observability.
- **`test_row_regression.py`**: The regression test suite carrying synthetic corridor corridor fixtures to verify pipeline outputs and invariants.

### Modular Packages (Refactored to < 500 lines per file)

#### 1. `dual_pipeline/` (Orchestration Engine)
Contains the LangGraph-based state machine that coordinates vision analysis, retrieval, ideation, human review, agent loops, supervisor redirects, and report generation:
- **`__init__.py`**: Re-exports public runner APIs (`run_full_pipeline`, `resume_pipeline`, `pipeline_graph`) and state toggles for seamless backward compatibility.
- **`runner.py`**: Compiles the LangGraph pipeline with SqliteSaver checkpointers and implements the entrypoints.
- **`state.py`**: Defines the `PipelineState` dictionary schema and RAG/Tavily/HITL runtime toggles.
- **`vision_nodes.py`**: Implements the vision observation nodes and clarification loops.
- **`hitl_nodes.py`**: Implements the human-in-the-loop (HITL) review points for vision and cross-section configurations.
- **`query_nodes.py`**: Formulates search queries, retrieves relevant standards from the local vector database, and classifies typology.
- **`agent_nodes.py`**: Orchestrates initial ideation and routes specialized critique loops.
- **`alternatives_nodes.py`**: Manages the generation of design alternatives, in-place ROW normalizations, and one-way directional element filtering.
- **`persona_nodes.py`**: Implements supervisor redirects, retry redo nodes, consensus generation, and report synthesis orchestration.
- **`persona_validation.py`**: Cleans and validates persona UX fields to remove economic leaks, column reversals, and motorist operations concern leaks.
- **`hedges.py`**: Applies regex rules to replace over-confident statements in vision descriptions with hedged, audit-defensible findings.

#### 2. `dual_agents/` (Specialists & Mediator)
Coordinates critique and feasibility reviews across different user perspectives:
- **`meta.py`**: Configures specialist agent metadata and tool execution.
- **`specialist.py`**: Runs individual specialized personas to generate objections/edits.
- **`expert.py`**: Specialist critique loops.
- **`mediator.py`**: Resolves conflicts between competing designs.
- **`feasibility.py`**: Normalizes and enforces design widths.
- **`loop.py`**: Coordinates the alternatives selection loop.
- **`formatter.py`**: Markdown and diagram layout builders.

#### 3. `dual_personas/` (User Experiences)
Defines user archetypes and handles their feedback validation:
- **`definition.py`**: Maps personas, design dimensions, and feedback rules.
- **`generation.py`**: Generates structured critique inputs.
- **`normalization.py`**: Performs width/travel space normalization.
- **`validation.py`**: Validates interventions.
- **`rules.py`** & **`prompts.py`**: Prompts and validation rules.

#### 4. `dual_persona_eval/` (Evaluation Pass)
Implements supervisor consensus and negotiation protocols:
- **`evaluator.py`**: Orchestrates holistic persona evaluation.
- **`roadway_engineer.py`**: Evaluates roadway safety concerns and consensus.
- **`helpers.py`**: Leaks detection and validation helpers.

#### 5. `dual_retrieval/` (CRAG & Tavily Search)
Manages hybrid retrieval from the local corpus and the web:
- **`core.py`**: Implements hybrid retrieval, cross-encoder reranking, and web search fallbacks.
- **`helpers.py`**: JSON repair utilities and RRF fusion functions.
- **`prompts.py`**: LLM prompts for gap extractions.

#### 6. `dual_report/` (Synthesis)
Compiles final markdown reports:
- **`builder.py`**: Orchestrates faithfulness scoring and report generation.
- **`citations.py`**: Renders verified citations.
- **`schematic.py`**: Formats cross-section design alternatives tables.
- **`helpers.py`**: Cleans report strings.

#### 7. `report_pdf/` (PDF Export)
Compiles markdown reports into presentation-ready PDF files:
- **`builder.py`**: Formats the final PDF.
- **`cross_section.py`**: Draws custom visual cross-sections.
- **`cards.py`**: Lays out persona cards.
- **`data_helpers.py`** & **`helpers.py`**: Styling and text rendering.

### Utility Modules
- **`dual_osm.py`**: Connects to the Overpass API to fetch authoritative road attributes (lanes, speed limits, surface type). Includes expanded natural-language cross-section parsing (`parse_nl_cross_section_geometry`) for HITL review.
- **`dual_vision.py`**: Interacts with multimodal LLMs to analyze street layouts.
- **`dual_hitl.py`** / **`dual_hitl_issues.py`**: Pauses execution for human review; identified-issues corrections use freeform natural-language notes parsed into structured add/edit/delete operations.
- **`dual_vector.py`**: Indexes PDF guidelines into the ChromaDB vector database.
- **`dual_ingest.py`**: Ingests files into the vector database.
- **`dual_io.py`**: Standardized file reader utilities.

### Human-in-the-Loop (HITL) Review Points
The pipeline pauses **before** these nodes for interactive notebook review:
1. **Vision** (`vision_hitl`) — confirm or correct the vision description; corrections update both prose and structured cross-section fields when parseable.
2. **Cross-section** (`cross_section_hitl`) — seeded from vision-parsed geometry when available; supports freeform prose or `key=value` corrections.
3. **Identified issues** (`identified_issues_hitl`) — freeform correction note (e.g. "add roundabout, fix crosswalk finding") applied via LLM-structured operations.

ROW feasibility uses the **HITL-confirmed** `cross_section.confirmed_row_ft` as the authoritative anchor (not raw OSM estimates when human confirmation exists).

### Three-Track Final Recommendation
At report synthesis, the pipeline selects three distinct recommendation tracks from existing alternatives:
- **INNOVATIVE** — prioritizes vulnerable/underserved personas
- **BALANCED** — maximizes persona willingness coverage
- **CONVENTIONAL** — most standards-aligned / corpus-backed

Each track includes trade-offs, persona fit, upstream evidence, and cross-section geometry pulled from the selected alternative. An **Architect's Lean** paragraph names a preferred track without superseding the other two.

---

## Verifying Code Compliance

To verify the imports and ensure no changes broken pipeline flow:
```bash
python3 -m pytest test_row_regression.py test_session_cd.py test_concerns2.py
```
To check line count compliance across the package:
```bash
wc -l dual_pipeline/*.py
```
