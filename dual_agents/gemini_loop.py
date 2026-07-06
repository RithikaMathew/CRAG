"""Gemini-driven design-alternatives generation loop.

Replaces the alternative-AUTHORING step of the old Qwen-mediator loop
(`loop.run_design_alternatives_loop`) with Gemini per change-plan §4, while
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


def _summarize_specialist_recommendations(active_ivs: list, max_items: int = 8, max_chars: int = 2500) -> str:
    """Renders specialist-produced interventions (already RAG-grounded against
    NACTO/MUTCD/GSDG by the specialist agents) into short bullets for the
    Gemini concept prompt, so alternative generation is grounded in the same
    standards the specialists already retrieved — rather than running a
    second, possibly-divergent RAG pass inside this loop.

    Field names are defensive/best-guess since the intervention schema lives
    in feasibility.py / loop.py (not available in this session) — check the
    .get() keys below against your actual `active_ivs` items and adjust if
    your schema uses different field names (e.g. if citations live under a
    different key than tried here).
    """
    if not active_ivs:
        return ""
    lines = []
    for iv in active_ivs[:max_items]:
        if not isinstance(iv, dict):
            continue
        title = iv.get("title") or iv.get("name") or "Untitled intervention"
        rationale = (iv.get("rationale") or iv.get("description") or "").strip()
        if len(rationale) > 180:
            rationale = rationale[:180] + "…"
        citation = (
            iv.get("citation") or iv.get("source") or iv.get("standard_ref")
            or iv.get("rag_source") or ""
        )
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


def _gemini_concept_generate(parts: list, api_key: str = None, models: list = None):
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
        "generationConfig": {"temperature": 0.4},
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


def _persona_priority_line(personas: list) -> str:
    """Builds the 'what to maximize' guidance from the corridor's actual
    active personas, instead of a fixed bike/pedestrian/curbside/transit/
    green checklist repeated regardless of typology. If no persona list is
    available (e.g. an older call site that hasn't been updated to pass one),
    falls back to the prior generic phrasing rather than raising, so this is
    non-breaking for any caller that doesn't yet supply `personas`.

    Deliberately does not hardcode a persona->design-element mapping (e.g.
    "Cyclist -> bike space") — that mapping doesn't live in this file and
    guessing it here would just reintroduce a different memorized list. The
    model is given the actual persona names and asked to reason from their
    needs directly.
    """
    if not personas:
        return (
            "protected bike space, pedestrian realm, curbside/loading access, "
            "transit priority, or green infrastructure/stormwater"
        )
    readable = ", ".join(str(p).replace("_", " ") for p in personas)
    return (
        f"whichever allocation best serves the corridor's actual active "
        f"personas ({readable}) — not a generic checklist item that may not "
        f"apply to this corridor"
    )


def _build_concept_prompt(
    round_num: int,
    vision_desc: str,
    query: str,
    xsec_context: str,
    identified_issues: list,
    row_ft: float,
    oneway: bool,
    prior_names: list,
    prior_tradeoffs: list,
    prior_critiques: list,
    typology: str = "",
    specialist_recs_txt: str = "",
    personas: list = None,
) -> str:
    typology_line = f"\nCORRIDOR TYPOLOGY: {typology}\n" if typology else ""
    issues_txt = "\n".join(
        f"  - {i.get('title', i) if isinstance(i, dict) else i}"
        for i in (identified_issues or [])
    ) or "  (none captured)"

    specialist_block = (
        f"\nSPECIALIST-RECOMMENDED INTERVENTIONS (already grounded against "
        f"NACTO/MUTCD/GSDG by the specialist agents — treat these as your "
        f"primary design vocabulary; you may combine, prioritize, or omit "
        f"them based on the planning goal, but any omission should be a "
        f"deliberate trade-off you can defend, not an oversight):\n"
        f"{specialist_recs_txt}\n"
        if specialist_recs_txt else ""
    )

    row_line = (
        f"Total right-of-way is fixed at {row_ft:.1f} ft — do NOT widen or narrow "
        f"the overall envelope. Every proposal is a REALLOCATION of that same width."
        if row_ft else
        "Total right-of-way is fixed at its existing width — do NOT widen or "
        "narrow the overall envelope. Every proposal is a REALLOCATION of that "
        "same width."
    )

    history = ""
    if prior_names:
        pairs = "\n".join(
            f"  {i+1}. \"{n}\" — core trade-off: {t or '(not captured)'} | "
            f"critique it drew: {c or '(none)'}"
            for i, (n, t, c) in enumerate(zip(prior_names, prior_tradeoffs, prior_critiques))
        )
        history = (
            f"\n\nCONCEPTS ALREADY GENERATED THIS SESSION — your concept MUST be a "
            f"genuinely different allocation choice, not a refinement of any of these:\n"
            f"{pairs}\n"
            f"Do not repeat the core trade-off of any concept above. Pick a different "
            f"element to maximize this round — {_persona_priority_line(personas)}, "
            f"and hasn't been used yet in a prior concept above."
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

    return (
        f"You are a senior Complete Streets designer generating design "
        f"alternative concept #{round_num} of 5 for this corridor.\n\n"
        f"USER'S PLANNING GOAL: {query or '(not specified)'}\n"
        f"{typology_line}\n"
        f"EXISTING CONDITIONS (from vision + OSM):\n{vision_desc}\n"
        f"{xsec_context}\n\n"
        f"IDENTIFIED ISSUES:\n{issues_txt}\n"
        f"{specialist_block}\n"
        f"{row_line}{oneway_line}{history}\n\n"
        f"Reallocate the fixed right-of-way to maximize ONE clear priority — "
        f"{_persona_priority_line(personas)}. The classic pattern is: hold "
        f"total width constant, decide what wins and what gives up space to "
        f"fund it. Every element's width must sum to the fixed ROW.\n\n"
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
    round_num, vision_desc, query, xsec_context, identified_issues,
    row_ft, oneway, prior_names, prior_tradeoffs, prior_critiques,
    cross_section_image_b64=None, cross_section_image_mime_type="image/jpeg",
    typology="", specialist_recs_txt="", personas=None,
):
    """Returns (concept_dict, model_name) or (None, error_str) on total failure."""
    prompt = _build_concept_prompt(
        round_num, vision_desc, query, xsec_context, identified_issues,
        row_ft, oneway, prior_names, prior_tradeoffs, prior_critiques,
        typology=typology, specialist_recs_txt=specialist_recs_txt,
        personas=personas,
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
    specialist_outputs: list,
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
    personas: list = None,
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
        interventions, specialist_outputs, cross_section, osm_data, state_dot,
        typology=typology, hitl_lane_count=hitl_lane_count,
    )
    specialist_recs_txt = _summarize_specialist_recommendations(active_ivs)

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

    alternatives: list = []
    prior_names: list = []
    prior_tradeoffs: list = []
    prior_critiques: list = []
    # Real cross-round skeptic memory (previously hardcoded to [] every call,
    # so the skeptic re-attacked every alternative cold with no memory of
    # what it already raised or what the mediator already claimed to fix).
    resolved_attacks_history: list = []  # [{"attack","alternative","claimed_resolution"}, ...]
    prior_round_attacks: list = []       # verbatim attacks list from the immediately preceding round

    num_rounds = min(max(1, max_options), 5)

    for round_num in range(1, num_rounds + 1):
        concept, meta = _generate_concept_via_gemini(
            round_num, vision_desc, query, xsec_context, identified_issues,
            row_ft, oneway, prior_names, prior_tradeoffs, prior_critiques,
            cross_section_image_b64=_img_b64,
            cross_section_image_mime_type=_img_mime,
            typology=typology,
            specialist_recs_txt=specialist_recs_txt,
            personas=personas,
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
                resolves_from=(alternatives[-1].get("name") if alternatives else None),
                description=concept.get("description", ""),
                design_specs=concept.get("design_specs", ""),
                rationale=concept.get("rationale", ""),
                oneway=oneway,
            )
            # Route Gemini's numeric cross_section directly onto `built`, overwriting
            # whatever _alternative_from_interventions set from the (always-empty, for
            # Gemini-sourced interventions) cross_section_changes path. Previously the
            # numeric widths only reached `built["interventions"][0]["before_after_widths"]`
            # via _concept_to_intervention and were never promoted to top-level
            # `cross_section` until the post-loop _repair_alternative_geometry pass —
            # meaning run_expert_critique (called a few lines below, every round) always
            # saw an empty cross_section for every Gemini-generated alternative. This
            # closes that gap: the skeptic now sees real proposed geometry mid-loop.
            built["cross_section"] = concept.get("cross_section") or []
        else:
            # Qwen fallback removed (this session, explicit decision): silently
            # substituting a Qwen-generated alternative on Gemini failure wasted
            # tokens on subsequent rounds and hid the failure from the user behind
            # a lower-quality substitute. Fail loud instead — skip the round and
            # surface a clear warning so the user sees Gemini failed rather than
            # unknowingly getting a mixed-provenance alternative set.
            log_lines.append(f"Round {round_num}: Gemini concept generation failed ({meta}) — round skipped, no fallback.")
            print(f"  [GeminiLoop] ⚠ Round {round_num}: Gemini failed ({meta}) — skipping round (no Qwen fallback).")
            continue

        built["_produced_by"] = produced_by
        if oneway:
            built["oneway"] = True
            built["_oneway"] = True

        persona_evals = {}
        if persona_eval_fn is not None:
            try:
                persona_evals = persona_eval_fn(built) or {}
                built["persona_evaluations"] = persona_evals
            except Exception as _pe:
                log_lines.append(f"Persona eval failed on {built.get('name')}: {_pe}")

        if persona_evals:
            persona_evals_history.append({
                "round": idx,
                "alternative": built.get("name"),
                "evals": persona_evals,
            })

        try:
            skeptic = run_expert_critique(
                built, specialist_outputs, persona_evals=persona_evals,
                persona_evals_history=persona_evals_history,
                resolved_attacks_history=resolved_attacks_history,
                prior_round_attacks=prior_round_attacks,
                oneway=oneway, row_ft=row_ft,
            )
        except Exception as _se:
            log_lines.append(f"Skeptic critique failed on {built.get('name')}: {_se}")
            skeptic = {"attacks": [], "satisfied": True, "unresolved_from_history": []}
        built["skeptic_attacks_on_this"] = skeptic.get("attacks") or []

        # Convergence check: drop history entries the skeptic just verified
        # actually held (i.e. NOT in unresolved_from_history) — no need to
        # keep re-checking a fix that's confirmed good. Entries the skeptic
        # re-raised (present in unresolved_from_history) stay in history so
        # they keep getting checked until genuinely resolved.
        _unresolved_now = {
            u.lower().strip() for u in (skeptic.get("unresolved_from_history") or [])
        }
        resolved_attacks_history = [
            entry for entry in resolved_attacks_history
            if entry.get("attack", "").lower().strip() in _unresolved_now
        ]

        try:
            mediator_result = run_mediator_critique(
                built, skeptic, specialist_outputs, clarification_answers,
                vision_desc, typology, xsec_context=xsec_context, oneway=oneway,
                correction_memory=correction_memory,
            )

        except Exception as _me:
            print(f"  [GeminiLoop] ⚠ Mediator critique failed on '{built.get('name')}' "
                  f"(Round {round_num}) — continuing with empty critique: {_me}")
            log_lines.append(f"Mediator critique failed on {built.get('name')}: {_me}")
            mediator_result = {}
            
        # run_mediator_critique never requests/produces next_alternative —
        # there is nothing to discard here, unlike the old full run_mediator()
        # call this replaced (see module docstring).
        _resolved_raw = mediator_result.get("attacks_resolved") or []
        _resolved_texts = [
            (r.get("resolution") or r.get("attack", "")) if isinstance(r, dict) else str(r)
            for r in _resolved_raw
        ]
        built["attacks_resolved"] = _resolved_texts
        built["accepted_tradeoffs"] = mediator_result.get("accepted_tradeoffs") or []

        # Feed this round's claimed fixes into history for the NEXT round's
        # skeptic call to verify against.
        for r in _resolved_raw:
            if isinstance(r, dict) and r.get("attack"):
                resolved_attacks_history.append({
                    "attack": r["attack"],
                    "alternative": built.get("name", ""),
                    "claimed_resolution": r.get("resolution", ""),
                })
        # This round's final (merged/deduped) attack list becomes next
        # round's "don't repeat these verbatim" list.
        prior_round_attacks = built["skeptic_attacks_on_this"]

        critique_summary = "; ".join((built["skeptic_attacks_on_this"][:3] + _resolved_texts[:2])) \
            or "No major objections raised."
        prior_critiques.append(critique_summary)
        prior_tradeoffs.append(concept.get("core_tradeoff_oneliner", "") if concept else built.get("tradeoffs", ""))
        prior_names.append(built.get("name", ""))

        alternatives.append(built)
        log_lines.append(f"Round {round_num}: generated '{built.get('name')}' via {produced_by}.")
        print(f"  [GeminiLoop] Round {round_num}: '{built.get('name')}' via {produced_by}")

    if not alternatives:
        raise RuntimeError(
            "Gemini design-alternatives loop produced zero alternatives across "
            f"{num_rounds} round(s) — both Gemini and the Qwen fallback failed "
            "every round. Inspect API keys/quota and mediator LLM connectivity."
        )

    return _finalize_alternatives(
        alternatives, option_a, specialist_outputs, vision_desc, typology,
        clarification_answers, xsec_context, row_ft, oneway,
        persona_eval_fn, design_space or {}, log_lines,
    )