import os
import json
import re
from typing import Any, Dict, List, Optional
from dual_core import full_crag_retrieve
from dual_personas import PERSONAS
from prompt_logger import _log_prompt

# agent_id (spec) → PERSONAS key (legacy dict)
AGENT_TO_PERSONA = {
    "freight_driver": "Freight_Driver",
    "pedestrian": "Pedestrian",
    "cyclist": "Cyclist",
    "older_adult": "Older_Adult_Person_with_Disability",
    "child_pedestrian": "Child_Pedestrian",
    "driver": "Driver",
}

ALL_SPECIALIST_IDS = list(AGENT_TO_PERSONA.keys())

# NOTE: child_pedestrian is intentionally scoped to ["rag"] only, unlike every
# other specialist. Its domain (child-specific pedestrian safety: school zones,
# sight lines, crossing supervision) is narrowly standards-bound — NACTO/MUTCD/
# ADA coverage is sufficient and consistent, so a Tavily web-search fallback
# adds noise/inconsistency risk without adding real domain evidence. All other
# specialists retain web-search fallback because their domains more often need
# claims that are not fully covered by the local standards corpus. Confirmed
# with R (P3-#15) — not an oversight, do not "fix" by adding tavily back.
AGENT_TOOLS: Dict[str, List[str]] = {
    "freight_driver":    ["rag", "tavily"],
    "pedestrian":        ["rag", "tavily"],
    "cyclist":           ["rag", "tavily"],
    "older_adult":       ["rag", "tavily"],
    "child_pedestrian":  ["rag"],
    "driver":            ["rag", "tavily"],
}

_RAG_TOOL_CACHE: Dict[str, str] = {}


def clear_agent_tool_cache() -> None:
    _RAG_TOOL_CACHE.clear()


def _call_agent_tool(
    tool_name: str,
    query: str,
    vision_desc: str = "",
    lat: float = None,
    lon: float = None,
):
    """Execute one tool and return a plain-text result string.

    Exception: the "rag" branch returns (text, sources) — a tuple of the
    plain-text result and a list of source names — so callers can capture
    citations without re-parsing the "[source] snippet" text. tavily/osm
    branches still return a plain string; update them the same way if you
    need citations from those tools too."""
    if tool_name == "rag":
        cache_key = f"rag::{query.strip().lower()[:240]}"
        if cache_key in _RAG_TOOL_CACHE:
            return _RAG_TOOL_CACHE[cache_key]
        try:
            _rag_on = os.environ.get("RAG_ENABLED", "1").strip() == "1"
            if not _rag_on:
                return ("[RAG disabled for this run]", [])
            _, chunks, _ = full_crag_retrieve(
                query, k=4, vision_desc=vision_desc, allow_web_fallback=False
            )
            print(f"  [Retrieval:MetaTool:{query[:40]}] {len(chunks or [])} chunks")
            for c, _score in (chunks or [])[:4]:
                _src = (c.metadata or {}).get("source", "?")
                _page = (c.metadata or {}).get("page", "?")
                _snip = (c.page_content or "").replace("\n", " ")[:120]
                print(f"    [{_score:.3f}] {_src} p.{_page}: {_snip}...")
            if not chunks:
                return ("[RAG: no relevant chunks found]", [])
            snippets = []
            sources = []
            for c, _score in chunks[:3]:
                src = (c.metadata or {}).get("source", "unknown")
                snippets.append(f"[{src}] {c.page_content.strip()}")
                if src not in sources:
                    sources.append(src)
            result = "\n---\n".join(snippets)
            _RAG_TOOL_CACHE[cache_key] = (result, sources)
            return (result, sources)
        except Exception as e:
            return (f"[RAG error: {e}]", [])

    elif tool_name == "tavily":
        try:
            _tav_on = os.environ.get("TAVILY_ENABLED", "1").strip() == "1"
            if not _tav_on:
                return "[Tavily disabled for this run]"
            from langchain_community.tools.tavily_search import TavilySearchResults
            tool = TavilySearchResults(max_results=2)
            results = tool.invoke(query) or []
            if not results:
                return "[Tavily: no results]"
            snippets = []
            for r in results[:2]:
                snippets.append(f"[{r.get('url','')}] {str(r.get('content','')).strip()}")
            return "\n---\n".join(snippets)
        except Exception as e:
            return f"[Tavily error: {e}]"

    elif tool_name == "osm":
        try:
            if lat is None or lon is None:
                return "[OSM: no coordinates available for this run]"
            from dual_osm import fetch_osm_data, format_osm_for_context
            osm_raw = fetch_osm_data(lat, lon)
            return format_osm_for_context(osm_raw) or "[OSM: no data returned]"
        except Exception as e:
            return f"[OSM error: {e}]"

    return f"[unknown tool: {tool_name}]"


AGENT_PERSONA_META = {
    "freight_driver": {
        "age": 44,
        "domain": "Turn radius, loading zones, clearances, signal timing",
    },
    "pedestrian": {
        "age": 29,
        "domain": "Sidewalk continuity, crossing time, lighting",
    },
    "cyclist": {
        "age": 34,
        "domain": "Door-zone, pavement, separation",
    },
    "older_adult": {
        "age": 72,
        "domain": "Slope, ramps, detectable warnings, crossing duration",
    },
    "child_pedestrian": {
        "age": 9,
        "domain": "Speed judgment, curb visibility, refuge islands",
    },
    "driver": {
        "age": 45,
        "domain": "Lane clarity, sight distance, drainage",
    },
}


def handle_clarifications(stage_output: list, stage_name: str, interactive: bool = True) -> list:
    """Pause for user input when an agent flags insufficient confidence."""
    for item in stage_output:
        if not item.get("clarification_needed"):
            continue
        question = item.get("question") or "Need clarification."
        if interactive:
            print(f"\n[{stage_name}] {question}")
            try:
                item["user_answer"] = input("Your answer: ").strip()
            except EOFError:
                item["user_answer"] = ""
        else:
            item["user_answer"] = ""
        item["clarification_needed"] = False
    return stage_output


def vision_needs_clarification(vision_desc: str, vision_error: str) -> Optional[dict]:
    """Return a clarification item if vision output is weak or ambiguous."""
    if vision_error == "__VISION_WEAK__":
        return {
            "clarification_needed": True,
            "question": "Vision output was incomplete. Any missing context (time of day, recent changes, temporary obstructions)?",
            "blocking": False,
        }
    if not (vision_desc or "").strip() and not vision_error:
        return {
            "clarification_needed": True,
            "question": "No image analysis available. Describe the road segment in one sentence (lanes, speed, key users).",
            "blocking": True,
        }
    return None


def intersection_present_in_vision(vision_desc: str) -> bool:
    t = (vision_desc or "").lower()
    return any(k in t for k in (
        "intersection", "cross street", "junction", "corner",
        "slip lane", "turning movement", "signalized intersection",
    ))