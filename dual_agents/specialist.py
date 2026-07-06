import concurrent.futures
import copy
import hashlib
import json
import os
from typing import Any, Dict, List, Optional

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text
from dual_personas import PERSONAS
from prompt_logger import _log_prompt

from .meta import (
    _call_agent_tool,
    AGENT_TO_PERSONA,
    ALL_SPECIALIST_IDS,
    AGENT_TOOLS,
    AGENT_PERSONA_META,
)
from persona_relevance import is_persona_agent

# ── remove the old _log_prompt block that was here ──

_SPECIALIST_RESULT_CACHE: Dict[str, Dict[str, Any]] = {}


def clear_specialist_caches() -> None:
    """Reset per-run specialist and tool caches (call at pipeline start)."""
    _SPECIALIST_RESULT_CACHE.clear()
    from dual_agents.meta import clear_agent_tool_cache
    clear_agent_tool_cache()


def _stable_specialist_cache_key(
    agent_id: str,
    interventions: list,
    vision_desc: str,
    typology: str,
    query: str,
    clarification_answers: dict = None,
    round_num: int = 0,
    osm_context: str = "",
    correction_memory: list = None,
) -> str:
    compact_ivs = [
        {
            "id": iv.get("id"),
            "title": iv.get("title"),
            "description": iv.get("description"),
            "design_dimension": iv.get("design_dimension"),
            "track": iv.get("track"),
            "quantitative_specs": iv.get("quantitative_specs"),
        }
        for iv in (interventions or [])
        if isinstance(iv, dict)
    ]
    payload = {
        "agent_id": agent_id,
        "interventions": compact_ivs,
        "vision_desc": vision_desc or "",
        "typology": typology or "",
        "query": query or "",
        "clarification_answers": clarification_answers or {},
        "osm_context": osm_context or "",
        "correction_memory": correction_memory or [],
    }
    raw = json.dumps(payload, sort_keys=True, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()

def route_specialist_agents(
    typology: str,
    vision_summary: str,
    intersection_present: bool = False,
) -> dict:
    """Router LLM call — returns {"agents": List[str], "fallback_used": bool}.

    Raises RuntimeError if routing fails — no silent fallback to all agents.
    """
    agent_list = ", ".join(ALL_SPECIALIST_IDS)
    prompt = (
        "You are a Complete Streets pipeline router. Given the street typology and "
        "vision summary, select which specialist agents should evaluate this corridor.\n\n"
        f"Available agents (user personas only — do NOT invent other agent ids): {agent_list}\n\n"
        f"TYPOLOGY: {typology or 'UNDETERMINED'}\n"
        f"VISION SUMMARY:\n{vision_summary or ''}\n\n"
        f"INTERSECTION FLAGGED IN VISION: {intersection_present}\n\n"
        "Return ONLY valid JSON:\n"
        '{"agents": ["freight_driver", "pedestrian", ...], "fallback_used": false}'
    )
    try:
        log_token_usage("agent_router", prompt, max_context=120000)
        _log_prompt("agent_router", prompt)
        resp = llm.invoke(prompt)
        parsed = _extract_json_payload(_llm_text(resp))
        if not isinstance(parsed, dict):
            raise ValueError("router response is not a JSON object")
        raw = parsed.get("agents") or []
        agents = [a for a in raw if isinstance(a, str)]
    except Exception as e:
        raise RuntimeError(
            f"Specialist router failed: {e}. Fix typology/vision input and re-run."
        ) from e

    agents = [a for a in agents if a in ALL_SPECIALIST_IDS and is_persona_agent(a)]
    if not agents:
        raise RuntimeError(
            "Specialist router returned no valid persona agents. "
            f"Expected subset of: {ALL_SPECIALIST_IDS}. "
            "Check router LLM response in logs."
        )

    print(f"  [Router] selected {len(agents)} agent(s): {agents}")
    return {"agents": agents, "fallback_used": False}


def _interventions_block(interventions: list) -> str:
    if not interventions:
        return "(no interventions yet)"
    return "\n".join(
        f"  [{iv.get('id', '?')}] {iv.get('title', '(untitled)')}: {iv.get('description', '')}"
        for iv in interventions
    )


def run_specialist_agent(
    agent_id: str,
    interventions: list,
    vision_desc: str,
    typology: str,
    query: str,
    clarification_answers: dict = None,
    round_num: int = 0,
    lat: float = None,
    lon: float = None,
    osm_context: str = "",
    correction_memory: list = None,
) -> dict:
    """Two-phase specialist agent: the agent first selects which tools it needs,
    then those tools are executed and their results are injected into a second
    LLM call that produces the final structured assessment.

    Phase 1 — tool selection:
        The LLM sees vision + interventions and returns a JSON list of
        {"tool": "rag"|"tavily"|"osm", "query": "..."}  calls it wants to make.
        Only tools listed in AGENT_TOOLS[agent_id] are permitted.

    Phase 2 — assessment with tool results:
        Tool outputs are appended to the context, then the LLM produces the
        same structured JSON output as before (edits / objections / relevance).
    """
    cache_key = _stable_specialist_cache_key(
        agent_id, interventions, vision_desc, typology, query,
        clarification_answers=clarification_answers,
        round_num=round_num,
        osm_context=osm_context,
        correction_memory=correction_memory,
    )
    if cache_key in _SPECIALIST_RESULT_CACHE:
        print(f"  [Specialist:{agent_id}] cache hit — reusing prior assessment.")
        return copy.deepcopy(_SPECIALIST_RESULT_CACHE[cache_key])

    meta = AGENT_PERSONA_META.get(agent_id, {})
    persona_key = AGENT_TO_PERSONA.get(agent_id)
    persona_info = PERSONAS.get(persona_key, {}) if persona_key else {}

    profile = persona_info.get("profile", meta.get("domain", ""))
    blind_spot = persona_info.get("blind_spot", meta.get("blind_spot", ""))
    voice = persona_info.get("voice", "")

    allowed_tools = AGENT_TOOLS.get(agent_id, [])
    clar_block = ""
    if clarification_answers:
        clar_block = "USER CLARIFICATIONS:\n" + json.dumps(clarification_answers, indent=2) + "\n\n"

    _osm_block = f"OSM DATA (authoritative — do not re-query):\n{osm_context}\n\n" if osm_context else ""
    _facts_block = ""
    if correction_memory:
        _facts_block = (
            "CONFIRMED FACTS (human-verified — treat as ground truth,\n"
            "do not contradict these under any circumstances):\n"
            + "\n".join(f"  • {m}" for m in correction_memory)
            + "\n\n"
        )
    shared_context = (
        f"You are specialist agent '{agent_id}'. Stay in character.\n"
        f"DOMAIN: {meta.get('domain', profile)}\n"
        f"BLIND SPOT (acknowledge honestly): {blind_spot}\n"
        f"VOICE: {voice}\n\n"
        f"USER QUERY: {query or '(empty)'}\n"
        f"TYPOLOGY: {typology or 'UNDETERMINED'}\n\n"
        f"{_facts_block}"
        f"VISION:\n{(vision_desc or '')}\n\n"
        f"{_osm_block}"
        f"{clar_block}"
        f"PROPOSED INTERVENTIONS:\n{_interventions_block(interventions)}\n\n"
    )
    phase1_context = (
        f"You are specialist agent '{agent_id}'. Stay in character.\n"
        f"DOMAIN: {meta.get('domain', profile)}\n"
        f"BLIND SPOT (acknowledge honestly): {blind_spot}\n"
        f"VOICE: {voice}\n\n"
        f"USER QUERY: {query or '(empty)'}\n"
        f"TYPOLOGY: {typology or 'UNDETERMINED'}\n\n"
        f"{_facts_block}"
        f"VISION:\n{vision_desc or ''}\n\n"
        f"{_osm_block}"
        f"{clar_block}"
    )

    default = {
        "agent_id": agent_id,
        "relevance": "secondary",
        "relevance_justification": "Assessment unavailable.",
        "edits": [],
        "objections": [],
        "clarification_needed": False,
        "question": None,
        "blocking": False,
    }

    # ── Phase 1: tool selection ─────────────────────────────────────────────
    tool_results_block = ""
    _collected_sources = []
    if allowed_tools:
        tool_select_prompt = (
            phase1_context
            + f"Your domain is: {meta.get('domain', '')}. Form queries based on what you "
            + "observe about the corridor — not on any proposed interventions. "
            + "Ignore design proposals at this stage.\n\n"
            + f"AVAILABLE TOOLS: {allowed_tools}\n"
            + "Based on the vision description, typology, and OSM data above, "
            + "decide which tools — if any — would give you ADDITIONAL evidence "
            + "specific to your domain that is NOT already present in the vision text.\n"
            + "Rules:\n"
            + "  - Only request a tool if the vision text genuinely lacks the information it would provide.\n"
            + "  - 'rag': use when you need a specific standard, guide, or case study for your domain.\n"
            + "  - 'tavily': use only when the claimed standard is not in common knowledge and needs web verification.\n"
            + "  - 'osm': use when you need authoritative lane count, road classification, or speed data.\n"
            + "  - Return an empty list [] if the vision text is sufficient.\n"
            + "  - Each query MUST include a domain-specific relevance_reason; if you cannot "
            + "supply one, return [].\n\n"
            + "Return ONLY a valid JSON array (no markdown):\n"
            + '[{"tool": "rag", "query": "specific search query", '
            + '"relevance_reason": "one sentence for your domain"}, ...]'
        )
        log_token_usage(f"specialist_{agent_id}_toolselect", tool_select_prompt, max_context=120000)
        _log_prompt(f"specialist_{agent_id}_toolselect", tool_select_prompt)
        tool_calls: List[Dict] = []
        try:
            ts_resp = _llm_text(llm.invoke(tool_select_prompt))
            parsed_tools = _extract_json_payload(ts_resp)
            if isinstance(parsed_tools, list):
                _seen_tools: set = set()
                for tc in parsed_tools:
                    if not isinstance(tc, dict) or tc.get("tool") not in allowed_tools:
                        continue
                    reason = (tc.get("relevance_reason") or "").strip()
                    if not reason:
                        print(
                            f"  [Specialist:{agent_id}] Skipping tool call without "
                            f"relevance_reason: {tc!r}"
                        )
                        continue
                    if tc["tool"] not in _seen_tools:
                        tool_calls.append(tc)
                        _seen_tools.add(tc["tool"])
        except Exception as e:
            print(f"  [Specialist:{agent_id}] tool-selection parse failed ({e}) — skipping tools.")

        # Execute each selected tool and collect results
        if tool_calls:
            print(f"  [Specialist:{agent_id}] selected {len(tool_calls)} tool(s): "
                  f"{[tc['tool'] for tc in tool_calls]}")
            tool_outputs = []
            for tc in tool_calls:
                tool_name = tc["tool"]
                tool_query = tc.get("query", query or vision_desc[:200])
                rel_reason = tc.get("relevance_reason", "")
                print(
                    f'  [Specialist:{agent_id}] RAG query: "{tool_query}" '
                    f"(reason: {rel_reason})"
                    if tool_name == "rag"
                    else f"  [Specialist:{agent_id}] {tool_name} query: "
                    f'"{tool_query}" (reason: {rel_reason})'
                )
                result = _call_agent_tool(
                    tool_name, tool_query,
                    vision_desc=vision_desc, lat=lat, lon=lon,
                )
                if isinstance(result, tuple):
                    result_text, result_sources = result
                    for _s in result_sources:
                        if _s not in _collected_sources:
                            _collected_sources.append(_s)
                else:
                    result_text = result
                tool_outputs.append(f"[TOOL:{tool_name} query={tool_query!r}]\n{result_text}")
            tool_results_block = (
                "\nTOOL RESULTS (use these to ground your edits and objections):\n"
                + "\n\n".join(tool_outputs)
                + "\n"
            )
        else:
            print(f"  [Specialist:{agent_id}] no tools requested.")

    # ── Phase 2: final structured assessment ──────────────────────────────
    assessment_prompt = (
        shared_context
        + tool_results_block
        + "Assess relevance to this corridor and return ONLY valid JSON:\n"
        + "{\n"
        + '  "agent_id": "' + agent_id + '",\n'
        + '  "relevance": "primary" | "secondary" | "not_applicable",\n'
        + '  "relevance_justification": "one sentence",\n'
        + '  "edits": ["specific design edits grounded in tool results where available"],\n'
        + '  "objections": ["specific objections grounded in tool results where available"],\n'
        + '  "tools_used": ' + json.dumps([tc["tool"] for tc in tool_calls] if tool_calls else []) + ',\n'
        + '  "clarification_needed": false,\n'
        + '  "question": null,\n'
        + '  "blocking": false\n'
        + "}"
    )
    log_token_usage(f"specialist_{agent_id}", assessment_prompt, max_context=120000)
    _log_prompt(f"specialist_{agent_id}", assessment_prompt)
    try:
        resp = llm.invoke(assessment_prompt)
        parsed = _extract_json_payload(_llm_text(resp))
        if isinstance(parsed, dict):
            default.update({k: parsed.get(k, default.get(k)) for k in default})
            default["agent_id"] = agent_id
            # Preserve tools_used even if not in default schema
            if "tools_used" in parsed:
                default["tools_used"] = parsed["tools_used"]
    except Exception as e:
        print(f"  [Specialist] {agent_id} failed ({e})")
        default["objections"] = [f"Agent error: {e}"]

    if round_num >= 2:
        default["clarification_needed"] = False
        default["question"] = None

    if _collected_sources:
        default["rag_sources"] = _collected_sources

    _SPECIALIST_RESULT_CACHE[cache_key] = copy.deepcopy(default)
    return default


def run_specialists_parallel(
    agent_ids: list,
    interventions: list,
    vision_desc: str,
    typology: str,
    query: str,
    clarification_answers: dict = None,
    round_num: int = 0,
    lat: float = None,
    lon: float = None,
    osm_context: str = "",
    correction_memory: list = None,
) -> list:
    results = []
    # Previously max_workers=max(2, len(agent_ids)) scaled 1:1 with the number of
    # specialists — unbounded concurrency against a single local vLLM engine
    # (base_url is localhost, not a remote proxy). Under a full specialist roster
    # this could saturate the engine's request queue, surfacing as connection
    # errors rather than queued/retried requests. Capped and tunable via env var
    # so it can be raised again once vLLM's own concurrency headroom is confirmed.
    _max_concurrent_specialists = int(os.environ.get("SPECIALIST_MAX_WORKERS", "3"))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(2, min(len(agent_ids), _max_concurrent_specialists))
    ) as ex:
        futs = {
            ex.submit(
                run_specialist_agent, aid, interventions, vision_desc,
                typology, query, clarification_answers, round_num, lat, lon,
                osm_context, correction_memory,
            ): aid for aid in agent_ids
        }
        for fut in concurrent.futures.as_completed(futs):
            try:
                results.append(fut.result())
            except Exception as e:
                aid = futs[fut]
                results.append({
                    "agent_id": aid, "relevance": "not_applicable",
                    "relevance_justification": str(e),
                    "edits": [], "objections": [str(e)],
                    "clarification_needed": False, "question": None, "blocking": False,
                })
    return results


def specialist_outputs_to_persona_evaluations(specialist_outputs: list) -> dict:
    """Map specialist JSON outputs to legacy persona_evaluations shape for report.

    Produces first-person narrative sentences rather than semicolon-joined lists
    so the output passes _field_leaks_interventions validation in dual_persona_eval.
    Each field is capped at one concrete sentence drawn from the specialist's own
    objection/edit text — not a dump of the full list.
    """
    out = {}
    for so in specialist_outputs:
        if so.get("relevance") == "not_applicable":
            continue
        agent_id = so.get("agent_id", "")
        persona_key = AGENT_TO_PERSONA.get(agent_id)
        if persona_key is None:
            # agent_id has no user persona equivalent (e.g. intersection_geometry) — skip
            print(f"  [SpecialistToPersona] Skipping non-persona agent: '{agent_id}'")
            continue
        edits = so.get("edits") or []
        objections = so.get("objections") or []
        justification = (so.get("relevance_justification") or "").strip()

        # Build single-sentence narratives — NOT semicolon-joined dumps.
        # proposed_safety: the top safety objection as a first-person concern.
        _top_obj = objections[0].strip() if objections else ""
        proposed_safety = (
            f"I'm concerned that {_top_obj[0].lower()}{_top_obj[1:]}"
            if _top_obj and not _top_obj.lower().startswith("i ")
            else _top_obj or "No specific safety concern raised."
        )

        # proposed_comfort: the top design edit expressed as an experience need.
        _top_edit = edits[0].strip() if edits else ""
        proposed_comfort = (
            f"For comfort, the design should address: {_top_edit}"
            if _top_edit
            else justification or "No specific comfort edit raised."
        )

        # proposed_willingness: relevance justification (already a sentence).
        proposed_willingness = justification or "Willingness not assessed."

        out[persona_key] = {
            "persona": persona_key,
            "proposed_safety": proposed_safety,
            "proposed_comfort": proposed_comfort,
            "proposed_willingness": proposed_willingness,
            "key_concern": _top_obj or "No key concern flagged.",
            "recommendation": _top_edit or "No specific recommendation.",
            "agent_id": so.get("agent_id"),
            "relevance": so.get("relevance"),
            # Carry full lists for downstream consumers that want them
            "objections": objections,
            "edits": edits,
        }
    return out