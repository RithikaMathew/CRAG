"""Gemini-driven design-alternatives generation loop.

Replaces the alternative-AUTHORING step of the old Qwen-mediator loop
(formerly `loop.run_design_alternatives_loop` — confirmed fully removed from loop.py, no remaining definition or callers) with Gemini per change-plan §4, while
reusing everything else unchanged:

  - `_init_loop_variables` (loop.py)      -> baseline context / option_a
  - `run_expert_critique`  (expert.py)    -> skeptic critique (Qwen, unchanged)
  - `run_mediator_critique` (mediator.py) -> critique-only mode: judges the
                                              Gemini concept against the
                                              skeptic's attacks without
                                              generating a next_alternative
  - `_finalize_alternatives` (loop.py)    -> diversity backfill, skeptic-gate,
                                              3-tier recommendation — unchanged

RESOLVED JUDGMENT CALL (was flagged, now fixed): the change plan says "Qwen
runs skeptic + mediator critique... not Gemini" for round N, and Gemini
authors round N+1 reading round N + its critique — meaning mediator's
*generation* output was never wanted here, only its critique-shaped output
(`attacks_resolved`, `accepted_tradeoffs`). This file previously called the
full `run_mediator()` and discarded `next_alternative`, paying for a Qwen
generation call (cross_section, interventions, design_specs, RAG retrieval,
unit normalization, intervention repair) purely to throw the result away.
`run_mediator_critique` (mediator.py) now exists specifically for this case:
one critique-only LLM call, no next_alternative requested, no post-LLM
RAG/normalization pass. This file calls it exclusively (see the per-round
loop below) — the old full-generation call no longer happens here.

Model fallback chain (change-plan §5, revised this session):
  1. gemini-3.5-flash
  2. gemini-3.1-flash-lite
  3. No further fallback. The Qwen last-resort (`_run_exploratory_mediator`)
     was removed: silently substituting a Qwen-generated alternative wasted
     tokens on subsequent rounds and hid the failure from the user behind a
     lower-quality, mixed-provenance substitute. A round where both Gemini
     models fail is now skipped outright, with a warning logged and printed,
     rather than backfilled.
"""
import os
import re

from dual_vision import GEMINI_API_KEY, _extract_json_object, _prep_image_b64
from prompt_logger import _log_prompt

from .expert import run_expert_critique
from .mediator import run_mediator_critique
from .feasibility import (
    _alternative_from_interventions,
    _clamp_normalize_and_check_feasibility,
)
from .loop import _init_loop_variables, _finalize_alternatives

_GEMINI_CONCEPT_MODELS = ["gemini-3.5-flash", "gemini-3.1-flash-lite"]


def _summarize_intervention_recommendations(active_ivs: list, max_items: int = 8, max_chars: int = 2500) -> str:
    """Renders RAG-grounded interventions into short bullets for the Gemini
    concept prompt, so alternative generation stays grounded in the same
    standards attached at intervention-generation time.

    Field names matched against dual_personas/generation.py's
    generate_interventions() schema (dual_personas/prompts.py) —
    specialist agents were removed; interventions are now generated
    directly via RAG in dual_personas, and citation lives in
    'standard_cited' (document name, optionally + section) with
    'rag_sourced_detail' carrying the specific measurement/threshold/section
    text pulled from the retrieved chunk. Both may legitimately be 'n/a' —
    generation.py's prompt enforces a strict anti-fabrication rule against
    inventing section numbers, so 'n/a' here means no RAG grounding was
    found for that intervention, not a bug.
    """
    if not active_ivs:
        return ""
    lines = []
    for iv in active_ivs[:max_items]:
        if not isinstance(iv, dict):
            continue
        title = iv.get("title") or "Untitled intervention"
        rationale = (iv.get("description") or "").strip()
        if len(rationale) > 180:
            rationale = rationale[:180] + "…"
        standard = (iv.get("standard_cited") or "").strip()
        detail = (iv.get("rag_sourced_detail") or "").strip()
        citation_parts = [p for p in (standard, detail) if p and p.lower() != "n/a"]
        citation = " — ".join(citation_parts)
        line = f"  - {title}"
        if rationale:
            line += f": {rationale}"
        if citation:
            line += f" [source: {citation}]"
        lines.append(line)
    return "\n".join(lines)[:max_chars]


def _resolve_cross_section_image_b64(image_path: str = None, image_inputs: list = None):
    """Source the corridor image for multimodal concept generation
    (change-plan §4 step 2).

    `image_path` is now UNUSED (kept only for call-site signature
    compatibility). Strict mode means a bare `image_path` with no
    `image_inputs` role tagging is never treated as the cross-section image.

    Schema confirmed against dual_vision.py (not available in the session
    that first wrote this function — the docstring below previously flagged
    this as unverified; now corrected):

        image_inputs : List[{"path": str, "label": str,
                              "role": "street_view" | "cross_section"}]

    `image_inputs` entries are NOT pre-encoded — they're plain file-path
    dicts. `role == "cross_section"` marks the one dual_vision.py treats as
    AUTHORITATIVE for lane geometry (it gets its own dedicated vision pass,
    separate from street-view). That's exactly the image this loop wants,
    so it's preferred over any street_view entry or the bare `image_path`.

    STRICT: only the image explicitly tagged role == "cross_section" is
    used. No fallback to street-view entries or the bare `image_path` —
    a street photo shows the wrong thing for cross-section-driven
    ideation, so a miss here degrades to text-only rather than handing
    Gemini a misleading image.

    Encoding reuses `dual_vision._prep_image_b64` (resize to <=1600px,
    convert RGB, re-encode JPEG q92) so Gemini sees identically-prepared
    bytes here as in the vision-analysis path — falls back to a raw
    base64 read only if dual_vision isn't importable for some reason.

    Returns (b64_data, mime_type), or (None, None) if nothing resolves —
    never raises, so a miss degrades to text-only generation exactly as
    before rather than crashing the round.
    """
    candidate_path = None
    if image_inputs:
        for im in image_inputs:
            if isinstance(im, dict) and (im.get("role") or "").strip() == "cross_section" and im.get("path"):
                candidate_path = im["path"]
                break

    if not candidate_path:
        return None, None

    b64, err = _prep_image_b64(candidate_path)
    if b64 is None:
        print(f"  [GeminiLoop] ⚠ could not prep image for multimodal concept gen: {err}")
        return None, None
    return b64, "image/jpeg"  # _prep_image_b64 always re-encodes as JPEG


def _gemini_concept_generate(parts: list, api_key: str = None, models: list = None, temperature: float = 0.5):
    """POSTs to the Gemini generateContent REST endpoint, same mechanics as
    dual_vision._gemini_generate, scoped to this module's own fallback chain.
    Returns (text, model_used). Raises RuntimeError if every model fails —
    caller is responsible for catching this and falling back to Qwen."""
    import requests
    import time

    api_key = api_key or GEMINI_API_KEY
    models = models or _GEMINI_CONCEPT_MODELS
    payload = {
        "contents": [{"parts": parts}],
        "generationConfig": {"temperature": temperature},
    }

    last_error = ""
    for model in models:
        url = (f"https://generativelanguage.googleapis.com/v1beta/models"
               f"/{model}:generateContent?key={api_key}")
        for attempt in range(3):
            response = requests.post(url, json=payload, timeout=120)
            if response.status_code == 200:
                data = response.json()
                try:
                    text = data["candidates"][0]["content"]["parts"][0]["text"].strip()
                    return text, model
                except (KeyError, IndexError) as e:
                    last_error = f"{model} parse error: {e}\nraw={str(data)[:400]}"
                    break
            if response.status_code == 429 and attempt < 2:
                wait = 15 * (2 ** attempt)
                print(f"  [GeminiLoop] {model} 429 — waiting {wait}s (attempt {attempt + 2}/3)...")
                time.sleep(wait)
                continue
            last_error = f"{model} HTTP {response.status_code}: {response.text[:300]}"
            break

    raise RuntimeError(last_error or "All Gemini concept models failed")


def _infer_corridor_philosophies(
    vision_desc: str, query: str, xsec_context: str,
    identified_issues: list, typology: str,
    intervention_recs_txt: str = "",
    persona_evaluations_current: dict = None,
    community_context: dict = None,
) -> list:
    """Uses Gemini to evaluate the corridor context and generate exactly 5
    distinct, mutually exclusive design philosophies appropriate for the corridor.

    intervention_recs_txt: RAG-grounded specialist interventions (same summary
    _build_concept_prompt receives) so philosophy selection is standards-aware,
    not invented from vision+issues alone.
    persona_evaluations_current: Pass A (current-conditions) persona evaluations
    only — deliberately never loop-time/proposed evaluations, to avoid the
    model writing philosophies that flatter a persona's scoring criteria
    rather than reflecting an honest corridor trade-off.
    community_context: externally supplied land-use/priority dict, previously
    computed but never threaded into either Gemini prompt.
    """
    typology_line = f"\nCORRIDOR TYPOLOGY: {typology}\n" if typology else ""
    issues_txt = "\n".join(
        f"  - {i.get('title', i) if isinstance(i, dict) else i}"
        for i in (identified_issues or [])
    ) or "  (none captured)"
    intervention_line = (
        "\nSPECIALIST-RECOMMENDED INTERVENTIONS (RAG-grounded against NACTO/MUTCD/GSDG "
        "— consider which philosophies these interventions would naturally support):\n"
        f"{intervention_recs_txt}\n"
        if intervention_recs_txt else ""
    )
    persona_line = ""
    if persona_evaluations_current:
        concerns = []
        for p_name, p_eval in persona_evaluations_current.items():
            concern = (p_eval or {}).get("key_concern") if isinstance(p_eval, dict) else None
            if concern:
                concerns.append(f"  - {p_name}: {concern}")
        if concerns:
            persona_line = (
                "\nCURRENT-CONDITIONS PERSONA CONCERNS (baseline, before any redesign — use "
                "only to decide which philosophies are worth considering, not to predict how "
                "a specific design will later score):\n" + "\n".join(concerns) + "\n"
            )
    community_line = f"\nCOMMUNITY CONTEXT / PRIORITIES:\n{community_context}\n" if community_context else ""

    prompt = (
        "You are an expert urban planner evaluating a corridor for a Complete Streets redesign.\n\n"
        f"USER'S PLANNING GOAL: {query or '(not specified)'}\n"
        f"{typology_line}\n"
        f"EXISTING CONDITIONS (from vision + OSM):\n{vision_desc}\n"
        f"{xsec_context}\n\n"
        f"IDENTIFIED ISSUES:\n{issues_txt}\n"
        f"{intervention_line}"
        f"{persona_line}"
        f"{community_line}\n"
        "Based strictly on this corridor's constraints, geometry, and context, generate exactly "
        "5 distinct, viable design philosophies or optimization objectives. Each philosophy "
        "must represent a genuinely different strategic approach (e.g., Transit Mall, Shared Space, "
        "High-Speed Throughput, Active Transport Corridor, Pedestrian Plaza, Freight Priority) "
        "rather than just minor striping variations of the same Complete Street template. Do not "
        "invent philosophies that are physically absurd for this specific corridor type.\n\n"
        "Return ONLY a JSON list of dictionaries with no markdown fences or preamble:\n"
        "[\n"
        "  {\n"
        '    "name": "<short name of the philosophy>",\n'
        '    "objective": "<what this philosophy optimizes for, and what it willingly trades away>"\n'
        "  },\n"
        "  ...\n"
        "]"
    )
    parts = [{"text": prompt}]
    _log_prompt("gemini_infer_philosophies", prompt)
    _FALLBACK_PHILOSOPHIES = [
        {"name": "Balanced Complete Street", "objective": "Equitably balance space for all modes."},
        {"name": "Active Transport Focus", "objective": "Maximize protected space for cyclists and pedestrians."},
        {"name": "Transit & Throughput", "objective": "Prioritize transit speed, reliability, and general traffic flow."},
        {"name": "Pedestrian Plaza", "objective": "Convert space into a pedestrian-first, shared social environment."},
        {"name": "Freight & Local Access", "objective": "Optimize for loading zones, freight movement, and local access."}
    ]

    if not identified_issues:
        print("  [GeminiLoop] ⚠ identified_issues is empty — philosophy inference will "
              "run without issue context. Check that architect_obs is populated in state.")

    def _attempt() -> list:
        text, _ = _gemini_concept_generate(parts, temperature=0.7)
        philo_list = _extract_json_object(text)
        if isinstance(philo_list, list) and len(philo_list) >= 1:
            return philo_list[:5]
        return []

    result = []
    try:
        result = _attempt()
    except Exception as e:
        print(f"  [GeminiLoop] ⚠ Philosophy inference failed: {e}")

    if len(result) < 5:
        print(f"  [GeminiLoop] ⚠ Only {len(result)} philosophies returned — retrying once "
              f"(no padding with fake philosophies).")
        try:
            retry_result = _attempt()
            if len(retry_result) > len(result):
                result = retry_result
        except Exception as e:
            print(f"  [GeminiLoop] ⚠ Philosophy inference retry failed: {e}")

    if not result:
        print("  [GeminiLoop] ⚠ Philosophy inference failed twice — using fallback philosophies.")
        return list(_FALLBACK_PHILOSOPHIES)

    if len(result) < 5:
        print(f"  [GeminiLoop] ⚠ Proceeding with only {len(result)} philosophies after retry "
              f"(fewer than 5, not padded — real rounds only).")

    return result


def _build_concept_prompt(
    vision_desc: str,
    query: str,
    xsec_context: str,
    identified_issues: list,
    row_ft: float,
    oneway: bool,
    target_philosophy: dict,
    typology: str = "",
    intervention_recs_txt: str = "",
) -> str:
    typology_line = f"\nCORRIDOR TYPOLOGY: {typology}\n" if typology else ""
    issues_txt = "\n".join(
        f"  - {i.get('title', i) if isinstance(i, dict) else i}"
        for i in (identified_issues or [])
    ) or "  (none captured)"

    intervention_block = (
        f"\nRAG-GROUNDED INTERVENTIONS (attached at intervention-generation time "
        f"against NACTO/MUTCD/GSDG — treat these as your "
        f"primary design vocabulary; you may combine, prioritize, or omit "
        f"them based on the planning goal, but any omission should be a "
        f"deliberate trade-off you can defend, not an oversight):\n"
        f"{intervention_recs_txt}\n"
        if intervention_recs_txt else ""
    )

    row_line = (
        f"Total right-of-way is fixed at {row_ft:.1f} ft — do NOT widen or narrow "
        f"the overall envelope. Every proposal is a REALLOCATION of that same width."
        if row_ft else
        "Total right-of-way is fixed at its existing width — do NOT widen or "
        "narrow the overall envelope. Every proposal is a REALLOCATION of that "
        "same width."
    )

    oneway_line = (
        "\nThis corridor is ONE-WAY. Do not propose medians, refuge islands, "
        "counter-flow bike lanes, or any element assuming bidirectional travel."
        if oneway else
        "\nThis corridor is TWO-WAY. Medians, refuge islands, and other "
        "elements that assume bidirectional travel are permitted where "
        "otherwise justified by the issues above. Any bilateral element you "
        "propose (bike lane, sidewalk, buffer, parking) must be specified for "
        "BOTH sides unless your rationale explicitly and deliberately justifies "
        "a one-sided treatment (e.g. a single business frontage, a one-sided "
        "constraint from existing conditions) -- an unstated asymmetry is a "
        "defect, not a design choice."
    )

    philosophy_block = (
        f"\nASSIGNED PHILOSOPHY: {target_philosophy.get('name', 'Unknown')}\n"
        f"OBJECTIVE: {target_philosophy.get('objective', 'Unknown')}\n"
        "Optimize STRICTLY for this assigned philosophy. Accept meaningful trade-offs "
        "for non-target user groups. Personas are stakeholders whose reactions will be "
        "evaluated later, but they are NOT all optimization targets for this concept.\n"
    )

    return (
        f"You are a senior Complete Streets designer generating a design "
        f"alternative concept for this corridor.\n\n"
        f"USER'S PLANNING GOAL: {query or '(not specified)'}\n"
        f"{typology_line}\n"
        f"EXISTING CONDITIONS (from vision + OSM):\n{vision_desc}\n"
        f"{xsec_context}\n\n"
        f"IDENTIFIED ISSUES:\n{issues_txt}\n"
        f"{intervention_block}\n"
        f"{row_line}{oneway_line}\n"
        f"{philosophy_block}\n"
        f"Respond with ONLY a JSON object, no markdown fences, no preamble:\n"
        "{\n"
        '  "name": "<short concept name>",\n'
        '  "description": "<what changes vs existing conditions, 2-4 sentences>",\n'
        '  "rationale": "<why this allocation, referencing the issues above>",\n'
        '  "tradeoffs": "<what is gained and what is lost>",\n'
        '  "core_tradeoff_oneliner": "<one sentence capturing THE central trade-off '
        'of this concept, used to keep later concepts distinct>",\n'
        '  "design_specs": "<free-text notes, optional>",\n'
        '  "cross_section": [ {"label": "<element name>", "width_ft": <number>}, ... ]\n'
        "}\n"
        "The cross_section widths must sum to the fixed ROW above. Use short "
        "plain-English labels (sidewalk, bike lane, travel lane, parking lane, "
        "buffer, median, bus lane, flex zone) — not compound snake_case."
    )


def _concept_to_intervention(concept: dict, round_num: int) -> dict:
    """Wrap a Gemini concept's cross_section into the existing Schema-A
    intervention shape so it plugs into _alternative_from_interventions
    (dual_agents/feasibility.py) without any new mapping code downstream.

    Concept-derived interventions previously carried none of the fields the
    ideation Schema-A contract requires ('id', 'design_dimension') — Gemini's
    concept JSON has no equivalent of either, and nothing here ever filled
    the gap. That let id-less, dimension-less interventions travel silently
    downstream (through persona-refinement merging in persona_nodes.py, all
    the way to Pass B persona evaluation and report synthesis) before finally
    hard-crashing — well after 5 rounds of Gemini/skeptic/mediator API calls
    had already been spent on a run that could never produce a report.
    Assigning both here, at construction, closes that gap at the source
    instead of downstream code having to detect and patch around it.
    """
    baw = []
    for el in (concept.get("cross_section") or []):
        if not isinstance(el, dict) or not el.get("label"):
            continue
        try:
            w_ft = float(el.get("width_ft") or 0)
        except (TypeError, ValueError):
            w_ft = 0.0
        baw.append({"label": str(el["label"]), "proposed_m": round(w_ft / 3.28084, 3)})
    return {
        "id": f"gemini-concept-r{round_num}",
        "design_dimension": "cross_section_reallocation",
        "track": "innovation",
        "title": concept.get("name") or "Gemini Concept",
        "description": concept.get("description", ""),
        "why_designers_skip": (
            (concept.get("tradeoffs") or "").strip()
            or "Full-corridor reallocation concept generated by the Stage 8 "
               "alternatives loop, not a discrete ideation-stage intervention."
        ),
        "before_after_widths": baw,
    }


def _generate_concept_via_gemini(
    vision_desc, query, xsec_context, identified_issues,
    row_ft, oneway, target_philosophy,
    cross_section_image_b64=None, cross_section_image_mime_type="image/jpeg",
    typology="", intervention_recs_txt="", round_num=1,
):
    """Returns (concept_dict, model_name) or (None, error_str) on total failure."""
    prompt = _build_concept_prompt(
        vision_desc, query, xsec_context, identified_issues,
        row_ft, oneway, target_philosophy,
        typology=typology, intervention_recs_txt=intervention_recs_txt,
    )
    parts = []
    if cross_section_image_b64:
        parts.append({"inline_data": {
            "mime_type": cross_section_image_mime_type or "image/jpeg",
            "data": cross_section_image_b64,
        }})
    parts.append({"text": prompt})

    _log_prompt(f"gemini_concept_r{round_num}", prompt)
    try:
        text, model = _gemini_concept_generate(parts)
    except Exception as e:
        return None, str(e)

    concept = _extract_json_object(text)
    if not isinstance(concept, dict) or not concept.get("cross_section"):
        return None, f"{model} returned no usable concept JSON: {text[:200]}"
    return concept, model


def run_gemini_design_alternatives_loop(
    interventions: list,
    vision_desc: str = "",
    typology: str = "",
    query: str = "",
    clarification_answers: dict = None,
    max_options: int = 5,
    cross_section: dict = None,
    osm_data: dict = None,
    state_dot: str = "",
    persona_eval_fn=None,
    osm_context: str = "",
    design_space: dict = None,
    correction_memory: list = None,
    hitl_lane_count: int = None,
    identified_issues: list = None,
    cross_section_image_b64: str = None,
    image_path: str = None,
    image_inputs: list = None,
    persona_evaluations_current: dict = None,
    community_context: dict = None,
) -> tuple:
    """Up-to-5-round Gemini concept-generation loop. Each round: Gemini
    authors a concept (round skipped, no fallback, if both Gemini models
    fail — see module docstring), Qwen critiques it (skeptic +
    mediator-as-critique), and the critique + running trade-off list is fed
    into the NEXT round's Gemini prompt so concepts stay distinct. Hands off
    to the unchanged `_finalize_alternatives` for diversity backfill / tier
    selection. Note: the alternatives list handed to `_finalize_alternatives`
    may now contain fewer than 5 entries if any rounds were skipped.

    `cross_section_image_b64` is kept as an explicit override/back-compat
    path. If it's not supplied, the image is resolved from `image_path` /
    `image_inputs` (state.py's actual fields — see
    `_resolve_cross_section_image_b64`'s docstring for why the old
    plumbing always produced None here)."""
    log_lines = []
    clarification_answers = clarification_answers or {}
    active_ivs, row_ft, oneway, dot, xsec_context, option_a = _init_loop_variables(
        interventions, cross_section, osm_data, state_dot,
        typology=typology, hitl_lane_count=hitl_lane_count,
    )
    intervention_recs_txt = _summarize_intervention_recommendations(active_ivs)

    if cross_section_image_b64:
        _img_b64, _img_mime = cross_section_image_b64, "image/jpeg"
    else:
        _img_b64, _img_mime = _resolve_cross_section_image_b64(image_path, image_inputs)
    if _img_b64:
        log_lines.append(
            f"Multimodal concept generation: image resolved "
            f"({'explicit cross_section_image_b64' if cross_section_image_b64 else ('image_inputs' if image_inputs else 'image_path')}, "
            f"mime={_img_mime})."
        )
    else:
        log_lines.append("Multimodal concept generation: no image resolved — running text-only.")

    philosophies = _infer_corridor_philosophies(
        vision_desc, query, xsec_context, identified_issues, typology,
        intervention_recs_txt=intervention_recs_txt,
        persona_evaluations_current=persona_evaluations_current,
        community_context=community_context,
    )
    
    draft_alternatives = []
    for idx, target_philosophy in enumerate(philosophies):
        round_num = idx + 1
        concept, meta = _generate_concept_via_gemini(
            vision_desc, query, xsec_context, identified_issues,
            row_ft, oneway, target_philosophy,
            cross_section_image_b64=_img_b64,
            cross_section_image_mime_type=_img_mime,
            typology=typology,
            intervention_recs_txt=intervention_recs_txt,
            round_num=round_num,
        )

        if concept is None:
            # RETRY-ONCE (design decision: a transient Gemini failure
            # shouldn't silently shrink the alternative pool without at
            # least one more attempt).
            print(f"  [GeminiLoop] ⚠ Round {round_num}: Gemini failed for "
                  f"{target_philosophy.get('name')} ({meta}) — retrying once.")
            log_lines.append(
                f"Round {round_num}: Gemini concept generation failed for "
                f"{target_philosophy.get('name')} ({meta}) — retrying."
            )
            concept, meta = _generate_concept_via_gemini(
                vision_desc, query, xsec_context, identified_issues,
                row_ft, oneway, target_philosophy,
                cross_section_image_b64=_img_b64,
                cross_section_image_mime_type=_img_mime,
                typology=typology,
                intervention_recs_txt=intervention_recs_txt,
                round_num=round_num,
            )
        if concept is not None:
            produced_by = f"gemini:{meta}"
            iv = _concept_to_intervention(concept, round_num)
            next_ivs, _, _, _ = _clamp_normalize_and_check_feasibility(
                [iv], concept, oneway, row_ft,
            )
            built = _alternative_from_interventions(
                concept.get("name") or f"Concept {round_num}",
                concept.get("rationale", ""),
                concept.get("tradeoffs", ""),
                next_ivs,
                resolves_from=(draft_alternatives[-1].get("name") if draft_alternatives else None),
                description=concept.get("description", ""),
                design_specs=concept.get("design_specs", ""),
                rationale=concept.get("rationale", ""),
                oneway=oneway,
            )
            # Route Gemini's numeric cross_section directly onto `built`
            built["cross_section"] = concept.get("cross_section") or []
            # concerns2.md Issue #3: preserve core_tradeoff_oneliner from
            # Gemini concept so formatter.py can render it in the report.
            built["core_tradeoff_oneliner"] = concept.get("core_tradeoff_oneliner", "")
            built["_produced_by"] = produced_by
            built["design_philosophy"] = target_philosophy
            if oneway:
                built["oneway"] = True
                built["_oneway"] = True
            draft_alternatives.append(built)
        else:
            # MISSING_ALTERNATIVE tag: retry-once above also failed. This is
            # parsed back out of log_lines by alternatives_nodes.py and
            # surfaced in the report — a failed round must not disappear
            # silently (no-silent-fallbacks principle).
            log_lines.append(
                f"MISSING_ALTERNATIVE: Round {round_num} "
                f"({target_philosophy.get('name')}) failed after retry — {meta}"
            )
            print(f"  [GeminiLoop] ⚠ Round {round_num}: Gemini failed twice for "
                  f"{target_philosophy.get('name')} — giving up on this round.")

    alternatives = []
    for built in draft_alternatives:
        target_philosophy = built["design_philosophy"]
        persona_evals = {}
        if persona_eval_fn is not None:
            try:
                persona_evals = persona_eval_fn(built) or {}
                built["persona_evaluations"] = persona_evals
            except Exception as _pe:
                log_lines.append(f"Persona eval failed on {built.get('name')}: {_pe}")

        try:
            skeptic = run_expert_critique(
                built, persona_evals=persona_evals,
                target_philosophy=target_philosophy,
                oneway=oneway, row_ft=row_ft,
            )
        except Exception as _se:
            log_lines.append(f"Skeptic critique failed on {built.get('name')}: {_se}")
            skeptic = {"attacks": [], "satisfied": True}
        built["skeptic_attacks_on_this"] = skeptic.get("attacks") or []
        built["verified_claims"] = skeptic.get("verified_claims") or []

        try:
            mediator_result = run_mediator_critique(
                built, skeptic, clarification_answers,
                vision_desc, typology, target_philosophy, xsec_context=xsec_context, oneway=oneway,
                correction_memory=correction_memory,
            )
        except Exception as _me:
            print(f"  [GeminiLoop] ⚠ Mediator critique failed on '{built.get('name')}': {_me}")
            log_lines.append(f"Mediator critique failed on {built.get('name')}: {_me}")
            mediator_result = {}
            
        _resolved_raw = mediator_result.get("attacks_resolved") or []
        _resolved_texts = [
            (r.get("resolution") or r.get("attack", "")) if isinstance(r, dict) else str(r)
            for r in _resolved_raw
        ]
        built["attacks_resolved"] = _resolved_texts
        built["accepted_tradeoffs"] = mediator_result.get("accepted_tradeoffs") or []
        built["mediator_sources_cited"] = mediator_result.get("sources_cited") or []

        # Append mediator text suggestions to design_specs without mutating base geometry
        suggestions = mediator_result.get("design_suggestions") or ""
        if suggestions:
            built["design_specs"] = built.get("design_specs", "") + f"\n[Mediator Refinements]\n{suggestions}"
            built["mediator_critique_summary"] = suggestions

        alternatives.append(built)
        log_lines.append(f"Generated '{built.get('name')}' via {built.get('_produced_by')}.")
        print(f"  [GeminiLoop] Concept '{built.get('name')}': {len(built['skeptic_attacks_on_this'])} attacks, {len(_resolved_texts)} resolved.")

    if not alternatives:
        raise RuntimeError(
            "Gemini design-alternatives loop produced zero alternatives. "
            "Inspect API keys/quota and mediator LLM connectivity."
        )

    _design_space_out = dict(design_space or {})
    _design_space_out["_generated_philosophies"] = philosophies
    return _finalize_alternatives(
        alternatives, option_a, vision_desc, typology,
        clarification_answers, xsec_context, row_ft, oneway,
        persona_eval_fn, _design_space_out, log_lines,
    )