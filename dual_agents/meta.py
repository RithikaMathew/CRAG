import os
from typing import Any, Dict, List, Optional
from dual_core import full_crag_retrieve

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


def handle_clarifications(stage_output: list, stage_name: str, interactive: bool = True) -> list:
    """Pause for user input when an agent flags insufficient confidence."""
    for item in stage_output:
        if not item.get("clarification_needed"):
            continue
        question = item.get("question") or "Need clarification."
        if interactive:
            print(f"\n[{stage_name}] {question}")
            try:
                from dual_hitl import _prompt_user_note
                item["user_answer"] = _prompt_user_note("Your answer: ").strip()
            except (ImportError, Exception):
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
