import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

from langchain_openai import ChatOpenAI

from dual_core import ROOT
from dual_retrieval import _extract_json_payload

# ── Change 2: Cross-section HITL helpers ─────────────────────────────────────

def apply_hitl_corrections(cross_section: dict, osm_data: dict, corrections: dict) -> dict:
    """
    Apply user-supplied corrections to the confirmed cross-section.

    Supported correction keys (all optional):
      lanes         — total through lane count (int)
      oneway        — yes/no
      lane_width    — width in feet for all travel lanes (float)
      sidewalk      — sidewalk width ft (applied to both sides)
      parking       — parking lane width ft (applied to both sides if present; 0 to remove)
      median        — median width ft (0 to remove)

    After applying, rebuilds the elements list from scratch using the corrected
    values and marks every element source as "hitl".  The cross_section dict is
    mutated in-place and returned.

    Change 6 note: ROW conservation is the caller's responsibility — this function
    faithfully reflects what the human typed; the pipeline asserts conservation
    downstream.
    """
    if "lanes" in corrections:
        # Store under BOTH field names so downstream code using either key picks it up.
        # OSM raw data uses "lanes"; the processed osm_data dict uses "lane_count".
        lane_int = int(corrections["lanes"])
        osm_data["lanes"] = lane_int
        osm_data["lane_count"] = lane_int
    if "oneway" in corrections:
        osm_data["oneway"] = corrections["oneway"]

    elements = cross_section.get("elements", [])

    def _existing_width(keyword: str, default: float) -> float:
        return next(
            (e["width_ft"] for e in elements if keyword in e.get("label", "").lower()),
            default,
        )

    # Read lane_count from EITHER canonical field ("lane_count" preferred, "lanes" fallback).
    _raw_lanes = osm_data.get("lane_count") or osm_data.get("lanes") or 4
    lane_count  = int(_raw_lanes)
    lane_width  = float(corrections.get("lane_width",  _existing_width("lane", 10.5)))
    sw_width    = float(corrections.get("sidewalk",    _existing_width("sidewalk", 11.0)))
    pk_width    = float(corrections.get("parking",     _existing_width("parking", 0.0)))
    median_w    = float(corrections.get("median",      _existing_width("median", 0.0)))

    new_elements = []
    new_elements.append({"label": "Left Sidewalk",  "width_ft": sw_width,   "source": "hitl"})
    if pk_width > 0:
        new_elements.append({"label": "Left Parking",   "width_ft": pk_width,   "source": "hitl"})
    for i in range(lane_count):
        new_elements.append({"label": f"Travel Lane {i + 1}", "width_ft": lane_width, "source": "hitl"})
    if median_w > 0:
        new_elements.append({"label": "Median",         "width_ft": median_w,   "source": "hitl"})
    if pk_width > 0:
        new_elements.append({"label": "Right Parking",  "width_ft": pk_width,   "source": "hitl"})
    new_elements.append({"label": "Right Sidewalk", "width_ft": sw_width,   "source": "hitl"})

    cross_section["elements"] = new_elements
    cross_section["source"] = "hitl_confirmed"
    return cross_section


def confirm_cross_section_hitl(cross_section: dict, osm_data: dict,
                                interactive: bool = True) -> dict:
    """
    Change 2: Print the parsed cross-section as a human-readable table, ask the
    user to confirm or correct it, block execution until Enter is pressed, and
    return the (possibly corrected) cross_section dict.

    Pass interactive=False in non-interactive/CI environments — the function
    will print the table, log a confirmation, and return immediately without
    calling input().

    Typical usage in the notebook (between cross-section extraction and alternative
    generation cells):

        cross_section = confirm_cross_section_hitl(cross_section, osm_data)
    """
    elements = cross_section.get("elements", [])
    osm = osm_data or {}
    row_total = sum(float(e.get("width_ft", 0)) for e in elements)
    oneway_label = "ONE-WAY" if str(osm.get("oneway", "")).lower() == "yes" else "TWO-WAY"

    print("\n" + "=" * 70)
    print("  CROSS-SECTION REVIEW — CONFIRM BEFORE ALTERNATIVES ARE GENERATED")
    print("=" * 70)
    print(
        f"\n  Road: {osm.get('name', 'Unknown')}  |  "
        f"Directionality: {oneway_label}  |  "
        f"OSM lane count: {osm.get('lanes', 'unknown')}"
    )
    print()
    print(f"  {'Element':<25} {'Width (ft)':>10}  {'Source'}")
    print(f"  {'-' * 25} {'-' * 10}  {'-' * 20}")
    for elem in elements:
        print(
            f"  {elem.get('label', '?'):<25} "
            f"{float(elem.get('width_ft', 0)):>10.1f}  "
            f"{elem.get('source', 'unknown')}"
        )
    print()
    print(f"  ROW total: {row_total:.1f} ft")
    print()

    if not interactive or os.environ.get("HITL_NONINTERACTIVE") == "1":
        print("  ✓ Cross-section auto-confirmed (non-interactive mode).")
        print("=" * 70 + "\n")
        cross_section.setdefault("source", "hitl_confirmed")
        return cross_section

    print("  If this is CORRECT: press Enter to continue.")
    print("  If WRONG: type corrections in this format and press Enter:")
    print("    e.g.  lanes=4  oneway=yes  sidewalk=11  parking=8  lane_width=10.5")
    print()

    try:
        user_input = input("  Your input (or Enter to confirm): ").strip()
    except EOFError:
        user_input = ""

    if user_input:
        corrections: dict = {}
        for token in user_input.split():
            if "=" in token:
                k, v = token.split("=", 1)
                corrections[k.strip()] = v.strip()
        cross_section = apply_hitl_corrections(cross_section, osm_data, corrections)
        new_total = sum(float(e.get("width_ft", 0)) for e in cross_section.get("elements", []))
        print(f"\n  ✓ Corrections applied. New ROW total: {new_total:.1f} ft")
    else:
        cross_section.setdefault("source", "hitl_confirmed")
        print("\n  ✓ Cross-section confirmed.")

    print("=" * 70 + "\n")
    return cross_section


# ─────────────────────────────────────────────────────────────────────────────


# ── Feedback store ────────────────────────────────────────────────────────────
# Approved HITL interventions are written to feedback_store.jsonl.
# On the next run, load_feedback_chunks() reads them back and injects them as
# high-priority synthetic RAG chunks so Qwen sees your past preferences.

def _feedback_store_path():
    return Path(ROOT) / "outputs" / "feedback_store.jsonl"


def save_feedback_to_store(approved_interventions, query, vision_desc, thread_id,
                            deleted_interventions=None, original_interventions=None):
    """
    Append feedback records for NEW or CHANGED interventions only (delta vs original).

    - new/edited approved -> signal="human_approved"  (propose again in similar contexts)
    - deleted             -> signal="human_rejected"   (avoid in similar contexts)
    - unchanged approved  -> skipped (already in store from a previous run)

    Pass original_interventions to enable delta mode. Without it, all approved
    are written (legacy fallback for first run when no original exists).
    """
    store_path = _feedback_store_path()
    store_path.parent.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).isoformat()

    # Compute delta: only write interventions that are genuinely new or edited.
    # New     = ID not in the original set.
    # Edited  = same ID but title/description/track changed.
    # Unchanged = identical to original -> skip to avoid store bloat.
    if original_interventions is not None:
        orig_by_id = {iv.get("id"): iv for iv in (_normalize_interventions(original_interventions))}
        to_save_approved = []
        n_unchanged = 0
        for iv in (approved_interventions or []):
            iid = iv.get("id")
            orig = orig_by_id.get(iid)
            if orig is None:
                to_save_approved.append(iv)   # genuinely new
            elif (iv.get("title") != orig.get("title") or
                  iv.get("description") != orig.get("description") or
                  iv.get("track") != orig.get("track")):
                to_save_approved.append(iv)   # meaningfully edited
            else:
                n_unchanged += 1              # unchanged, skip
    else:
        # No original provided (first run) — save everything
        to_save_approved = list(approved_interventions or [])
        n_unchanged = 0

    def _write(interventions, signal):
        for iv in (interventions or []):
            record = {
                "timestamp": ts,
                "thread_id": thread_id,
                "query": query,
                "vision_desc_snippet": (vision_desc or "")[:300],
                "signal": signal,
                "intervention": iv,
            }
            with open(store_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n---\n")

    _write(to_save_approved, "human_approved")
    _write(deleted_interventions, "human_rejected")

    n_new = len(to_save_approved)
    n_rejected = len(deleted_interventions or [])
    skip_note = f" ({n_unchanged} unchanged skipped)" if n_unchanged else ""
    print(f"[Feedback] Saved {n_new} new/edited approved + {n_rejected} rejected to feedback store{skip_note}.")


def _load_judge_rules(image_key=None, max_rules=8):
    """
    Load extracted judge rules from judge_log.jsonl.

    Two-tier filtering:
      - "general_rule"  → always injected (applies to all images of this road type).
      - "image_specific" → injected ONLY when image_key matches the logged record.

    Returns a list of (rule_text, priority) tuples, highest priority first.
    """
    from langchain_core.documents import Document

    log_path = Path(ROOT) / "outputs" / "judge_log.jsonl"
    if not log_path.exists():
        return []

    records = []
    try:
        with open(log_path, encoding="utf-8") as fh:
            raw = fh.read()
        blocks = [b.strip() for b in raw.split("---") if b.strip()]
        for block in blocks:
            try:
                records.append(json.loads(block))
            except Exception:
                continue
    except Exception as e:
        print(f"[JudgeRules] Could not read judge_log.jsonl: {e}")
        return []

    priority_order = {"high": 0, "medium": 1, "low": 2}
    collected = []
    for rec in records:
        judgment = rec.get("judgment", {})
        rules    = judgment.get("suggested_rules", [])
        tiers    = judgment.get("rule_tiers", [])
        prios    = judgment.get("rule_priority", [])
        rec_image_key = rec.get("image_key")

        for i, rule in enumerate(rules):
            tier = tiers[i] if i < len(tiers) else "general_rule"
            prio = prios[i] if i < len(prios) else "medium"

            # image_specific rules: only inject when the image key matches
            if tier == "image_specific":
                if image_key is None or rec_image_key != image_key:
                    continue

            collected.append((rule, tier, prio))

    # Deduplicate by rule text (first 80 chars), keep highest priority copy
    seen_rules = {}
    for rule, tier, prio in collected:
        key = rule[:80]
        if key not in seen_rules or priority_order.get(prio, 1) < priority_order.get(seen_rules[key][1], 1):
            seen_rules[key] = (rule, tier, prio)

    sorted_rules = sorted(seen_rules.values(), key=lambda x: priority_order.get(x[2], 1))[:max_rules]

    chunks = []
    for rule, tier, prio in sorted_rules:
        scope = "THIS IMAGE ONLY" if tier == "image_specific" else "ALL SIMILAR IMAGES"
        text = (
            f"[JUDGE RULE — {scope}]\n"
            f"Priority: {prio.upper()} | Scope: {tier}\n"
            f"Rule: {rule}\n"
        )
        doc = Document(
            page_content=text,
            metadata={
                "source": "judge_log",
                "tier": f"judge_{tier}",
                "chunk_level": "L2",
                "section_title": f"Judge rule ({tier}): {rule[:60]}",
                "page": 0,
            },
        )
        chunks.append((doc, 1.0 if prio == "high" else 0.85 if prio == "medium" else 0.7))

    n_general = sum(1 for _, tier, _ in sorted_rules if tier == "general_rule")
    n_specific = sum(1 for _, tier, _ in sorted_rules if tier == "image_specific")
    print(f"[JudgeRules] Injecting {n_general} general + {n_specific} image-specific rules from judge_log.jsonl.")
    return chunks


def load_feedback_chunks(query, vision_desc, max_chunks=5, image_key=None):
    """
    Load past approved/rejected interventions (from feedback_store.jsonl) AND
    judge-extracted rules (from judge_log.jsonl) as synthetic RAG chunks for ideation.

    Two sources, two files:
      1. feedback_store.jsonl  — human edits: approved/rejected interventions
         (what to propose or avoid in similar road contexts)
      2. judge_log.jsonl       — LLM-as-judge rules: extracted behavioural rules
         - general_rule   → injected for all images
         - image_specific → injected ONLY when image_key matches

    Scoring: prefer records whose vision_desc_snippet shares keywords with the
    current vision_desc (simple overlap — no embedding needed).
    Both signals get equal max_chunks budget (total budget = 2 × max_chunks).
    """
    from langchain_core.documents import Document

    store_path = _feedback_store_path()
    if not store_path.exists():
        judge_chunks = _load_judge_rules(image_key=image_key)
        if judge_chunks:
            return judge_chunks
        return []

    current_words = set((vision_desc or "").lower().split())
    all_records = []
    try:
        with open(store_path, encoding="utf-8") as fh:
            raw = fh.read()
        # Support both old format (one JSON per line) and new pretty-printed
        # format (multi-line JSON blocks separated by "---" lines).
        blocks = [b.strip() for b in raw.split("---") if b.strip()]
        for block in blocks:
            try:
                all_records.append(json.loads(block))
            except Exception:
                # Fall back: try parsing each line individually (old format)
                for line in block.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        all_records.append(json.loads(line))
                    except Exception:
                        continue
    except Exception as e:
        print(f"[Feedback] Could not read feedback_store.jsonl: {e}")
        return []

    if not all_records:
        return []

    def _overlap(rec):
        snippet_words = set(rec.get("vision_desc_snippet", "").lower().split())
        if not snippet_words:
            return 0.0
        return len(current_words & snippet_words) / max(len(snippet_words), 1)

    # Separate approved vs rejected — backwards-compat: records without "signal" are approved
    approved_records = [r for r in all_records if r.get("signal", "human_approved") == "human_approved"]
    rejected_records = [r for r in all_records if r.get("signal") == "human_rejected"]

    top_approved = sorted(approved_records, key=_overlap, reverse=True)[:max_chunks]
    top_rejected = sorted(rejected_records, key=_overlap, reverse=True)[:max_chunks]

    chunks = []

    for rec in top_approved:
        iv = rec.get("intervention", {})
        text = (
            f"[HUMAN-APPROVED INTERVENTION — past HITL edit]\n"
            f"INSTRUCTION: In similar road contexts, DO propose interventions like this one.\n"
            f"Road context: {rec.get('vision_desc_snippet', '(none)')}\n"
            f"Title: {iv.get('title', '?')}\n"
            f"Track: {iv.get('track', '?')} | Dimension: {iv.get('design_dimension', '?')}\n"
            f"Description: {iv.get('description', '?')}\n"
            f"Image evidence: {iv.get('image_evidence', '?')}\n"
            f"Standard cited: {iv.get('standard_cited', '?')}\n"
            f"Why designers skip: {iv.get('why_designers_skip', '?')}\n"
        )
        doc = Document(
            page_content=text,
            metadata={
                "source": "feedback_store",
                "tier": "human_approved",
                "chunk_level": "L2",
                "section_title": f"HITL edit approved: {iv.get('title', '?')}",
                "page": 0,
            },
        )
        chunks.append((doc, _overlap(rec)))

    for rec in top_rejected:
        iv = rec.get("intervention", {})
        text = (
            f"[HUMAN-REJECTED INTERVENTION — past HITL edit]\n"
            f"INSTRUCTION: In similar road contexts, DO NOT propose interventions like this one. "
            f"The human reviewer explicitly removed it.\n"
            f"Road context: {rec.get('vision_desc_snippet', '(none)')}\n"
            f"Title: {iv.get('title', '?')}\n"
            f"Track: {iv.get('track', '?')} | Dimension: {iv.get('design_dimension', '?')}\n"
            f"Description: {iv.get('description', '?')}\n"
            f"Rejection reason inferred: Not appropriate for this road type or context.\n"
        )
        doc = Document(
            page_content=text,
            metadata={
                "source": "feedback_store",
                "tier": "human_rejected",
                "chunk_level": "L2",
                "section_title": f"HITL edit rejected: {iv.get('title', '?')}",
                "page": 0,
            },
        )
        # Give rejected chunks a high relevance score so they're visible, but slightly
        # below approved so approved examples come first in the injected context.
        chunks.append((doc, max(0.0, _overlap(rec) - 0.05)))

    # Deduplicate chunks by (title, design_dimension) so repeated runs that
    # approved the same interventions don't inject them multiple times into
    # the ideation prompt. Keep the highest-scoring copy of each duplicate.
    seen_keys = set()
    deduped_chunks = []
    for doc, score in sorted(chunks, key=lambda x: x[1], reverse=True):
        iv_title = doc.metadata.get("section_title", "")
        # Extract a stable key from the text block
        lines = doc.page_content.splitlines()
        title_line = next((l for l in lines if l.startswith("Title:")), iv_title)
        dim_line   = next((l for l in lines if l.startswith("Track:")), "")
        key = (title_line[:80], dim_line[:60])
        if key not in seen_keys:
            seen_keys.add(key)
            deduped_chunks.append((doc, score))

    n_deduped = len(chunks) - len(deduped_chunks)
    n_app = sum(1 for d, _ in deduped_chunks if d.metadata.get("tier") == "human_approved")
    n_rej = sum(1 for d, _ in deduped_chunks if d.metadata.get("tier") == "human_rejected")
    dedup_note = f" ({n_deduped} duplicates removed)" if n_deduped else ""
    print(f"[Feedback] Injecting {n_app} approved + {n_rej} rejected past interventions from feedback_store.jsonl{dedup_note}.")

    # Also inject judge-extracted rules (general + image-specific filtered by image_key)
    judge_chunks = _load_judge_rules(image_key=image_key)
    return deduped_chunks + judge_chunks


DEFAULT_NAVIGATOR_MODEL = "nemotron-3-super-120b-a12b"
DEFAULT_NAVIGATOR_PROXY_URL = "https://api.ai.it.ufl.edu"
DEFAULT_JUDGE_API_KEY = "sk-Fu0lPWrh90j8d14ElfmgbA"  # Hardcoded nemotron API key
JUDGE_MODEL = os.environ.get("JUDGE_MODEL", DEFAULT_NAVIGATOR_MODEL)
JUDGE_ALIAS = "judge"
# Note: JUDGE_API_KEY and LITELLM_PROXY_URL are read fresh in _get_judge_llm(),
# not cached at module load time, so they can be set at runtime.
# LiteLLM proxy — used on clusters that route all LLM calls through a local proxy
# (e.g. api.ai.it.ufl.edu).  When LITELLM_PROXY_URL is set the judge will POST to
# that base URL instead of api.openai.com.  Leave unset to use OpenAI directly.
# Set at runtime: os.environ["LITELLM_PROXY_URL"] = "https://api.ai.it.ufl.edu"
# Set HITL_JUDGE_ENABLED=0 to skip the LLM-as-judge call (saves cost/time).
# Default is enabled (1).  Toggle at runtime:
#   os.environ["HITL_JUDGE_ENABLED"] = "0"  # disable
#   os.environ["HITL_JUDGE_ENABLED"] = "1"  # enable
HITL_JUDGE_ENABLED: bool = os.environ.get("HITL_JUDGE_ENABLED", "1").strip() == "1"
JUDGE_MIN_INTERVAL_SEC = 0.6
_LAST_JUDGE_CALL = 0.0


def _get_judge_llm():
    # Read environment variables fresh each time (not cached at module load)
    navigator_key = os.environ.get("NAVIGATOR_API_KEY", "").strip()
    proxy_url = (
        os.environ.get("LITELLM_PROXY_URL", "").strip()
        or os.environ.get("NAVIGATOR_BASE_URL", "").strip()
        or (DEFAULT_NAVIGATOR_PROXY_URL if navigator_key else "")
        or None
    )
    judge_api_key = (
        os.environ.get("JUDGE_API_KEY", "").strip()
        or navigator_key
        or DEFAULT_JUDGE_API_KEY
        or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    judge_model = os.environ.get("JUDGE_MODEL", "").strip() or (
        DEFAULT_NAVIGATOR_MODEL if (navigator_key or proxy_url) else "gpt-4o"
    )
    
    # Debug: show what we're using
    if proxy_url:
        print(f"[Judge] Using LiteLLM proxy: {proxy_url}")
    else:
        print(f"[Judge] No LITELLM_PROXY_URL set. Using direct OpenAI with key: {('*' + judge_api_key[-8:]) if judge_api_key else 'MISSING'}")
    
    # Prefer the LiteLLM proxy when available (cluster deployments).
    # Fall back to direct OpenAI only when no proxy URL is configured.
    if proxy_url:
        # LiteLLM exposes an OpenAI-compatible /v1 endpoint — ChatOpenAI works
        # out of the box; we just override base_url and supply whatever key the
        # proxy expects (LITELLM_API_KEY, else fall back to JUDGE_API_KEY).
        litellm_key = (
            os.environ.get("LITELLM_API_KEY", "").strip()
            or judge_api_key
            or "no-key-needed"
        )
        base_url = proxy_url.rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = base_url + "/v1"
        print(f"[Judge] Connecting to {base_url}")
        return ChatOpenAI(
            model=judge_model,
            temperature=0.0,
            api_key=litellm_key,
            base_url=base_url,
        )
    
    # Direct OpenAI path (local dev / machines outside the UFL cluster).
    if not judge_api_key:
        raise RuntimeError(
            "No LiteLLM proxy configured (LITELLM_PROXY_URL not set) and no API key found.\n"
            "Set LITELLM_PROXY_URL=https://api.ai.it.ufl.edu for cluster use, OR\n"
            "set JUDGE_API_KEY / OPENAI_API_KEY for direct OpenAI access."
        )
    return ChatOpenAI(
        model=judge_model,
        temperature=0.0,
        api_key=judge_api_key,
    )


def _throttle_judge_calls():
    global _LAST_JUDGE_CALL
    elapsed = time.time() - _LAST_JUDGE_CALL
    if elapsed < JUDGE_MIN_INTERVAL_SEC:
        time.sleep(JUDGE_MIN_INTERVAL_SEC - elapsed)
    _LAST_JUDGE_CALL = time.time()


def _normalize_interventions(interventions):
    normalized = []
    for index, item in enumerate(interventions or [], start=1):
        if not isinstance(item, dict):
            continue
        clone = dict(item)
        clone.setdefault("id", index)
        normalized.append(clone)
    return normalized


def _id_set(interventions):
    return {item.get("id") for item in _normalize_interventions(interventions) if item.get("id") is not None}


def enable_judge():
    """Enable the LLM-as-judge step for subsequent HITL runs."""
    os.environ["HITL_JUDGE_ENABLED"] = "1"
    print("[Judge] LLM-as-judge ENABLED.")


def disable_judge():
    """Disable the LLM-as-judge step for subsequent HITL runs (saves cost/time)."""
    os.environ["HITL_JUDGE_ENABLED"] = "0"
    print("[Judge] LLM-as-judge DISABLED.")


def judge_status() -> str:
    enabled = os.environ.get("HITL_JUDGE_ENABLED", "1").strip() == "1"
    status = "ENABLED" if enabled else "DISABLED"
    print(f"[Judge] LLM-as-judge is currently {status}.")
    return status


def set_judge_proxy(proxy_url: str):
    """Set the LiteLLM proxy URL at runtime."""
    os.environ["LITELLM_PROXY_URL"] = proxy_url
    print(f"[Judge] Proxy URL set to: {proxy_url}")


def configure_navigator_judge(api_key: str = None,
                              proxy_url: str = DEFAULT_NAVIGATOR_PROXY_URL,
                              model: str = DEFAULT_NAVIGATOR_MODEL):
    """Configure the HITL judge to use the Navigator/LiteLLM OpenAI-compatible endpoint."""
    if api_key:
        os.environ["NAVIGATOR_API_KEY"] = api_key
        os.environ["JUDGE_API_KEY"] = api_key
        os.environ["LITELLM_API_KEY"] = api_key
    os.environ["LITELLM_PROXY_URL"] = proxy_url
    os.environ["JUDGE_MODEL"] = model
    os.environ["HITL_JUDGE_ENABLED"] = "1"
    print(f"[Judge] Navigator judge configured: model={model}, proxy={proxy_url}")


def get_judge_config() -> dict:
    """Show current judge configuration."""
    proxy = os.environ.get("LITELLM_PROXY_URL", "").strip() or "Not set"
    api_key = (
        os.environ.get("JUDGE_API_KEY")
        or os.environ.get("NAVIGATOR_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or "Not set"
    )
    model = os.environ.get("JUDGE_MODEL", DEFAULT_NAVIGATOR_MODEL)
    enabled = os.environ.get("HITL_JUDGE_ENABLED", "1").strip() == "1"
    
    config = {
        "enabled": enabled,
        "model": model,
        "proxy_url": proxy,
        "api_key": f"*{api_key[-8:]}" if api_key != "Not set" else api_key,
    }
    
    print("[Judge] Current configuration:")
    for k, v in config.items():
        print(f"  {k}: {v}")
    
    return config


def llm_as_judge(original_interventions, approved_interventions, query, vision_desc):
    _throttle_judge_calls()
    try:
        judge = _get_judge_llm()
    except RuntimeError as e:
        print(f"[Judge] ✗ Failed to initialize judge: {e}")
        fallback = {
            "overall_quality": 5,
            "consistency_score": 5,
            "specificity_score": 5,
            "hallucination_score": 5,
            "grounding_quality": 5,
            "improvements_made": [],
            "issues_remaining": [f"Judge initialization failed: {str(e)}"],
            "style_feedback": "Prefer concise, physically grounded edits tied directly to the image.",
            "suggested_rules": ["Keep changes grounded in the vision description."],
            "rule_tiers": ["general_rule"],
            "rule_priority": ["high"],
        }
        return fallback

    prompt = f"""
You are a strict judge for a road intervention HITL workflow.

Task:
Compare the ORIGINAL interventions against the APPROVED (human-edited) interventions.
Extract the RULES that explain WHY the human made each change — not what they changed.

IMPORTANT — Two-tier rule classification:
Every rule you extract must be labeled as one of:
  - "general_rule": applies to ALL future images of this road type
    (e.g. "Never propose protected bike lanes without stating the source width")
  - "image_specific": only applies when this EXACT road scene is reused
    (e.g. "This image has no parking lane — do not propose bike lane conversion")

How to decide:
  - If the correction is about a physical feature that CANNOT be inferred from general road
    knowledge (e.g. "there is no parking lane here"), it is image_specific.
  - If the correction reflects a systemic model error that would repeat on OTHER images
    (e.g. "always state lane width before proposing a road diet"), it is general_rule.
  - When in doubt, classify as general_rule — it is safer to inject broadly.

Grounding rules:
- Strongly penalize hallucinations or edits not grounded in the vision description.
- Reward edits that improve specificity, physical feasibility, and traceability to the road scene.
- Be deterministic and concise.

Change 8 — Persona table synthesis rule:
When generating or evaluating persona evaluation cells, the "current design" column MUST contain
a synthesized, first-person 1–2 sentence description of the lived experience of using the road
as it exists today, drawn from the vision audit findings. The persona must speak in their own
voice. Forbidden: raw vision prompt text, truncated strings ending in "…", and the phrase
"Based on visible street conditions: [...]". Example of correct output:
  Cyclist: "I avoid this street entirely — four wide lanes with no shoulder means I'm riding
  with cars doing 35+ mph with nowhere to go if a door opens."
If you see a persona cell that violates this rule, flag it in issues_remaining.

Query:
{query}

Vision description (first 600 chars):
{(vision_desc or '')[:600]}

Original interventions:
{json.dumps(_normalize_interventions(original_interventions), ensure_ascii=False, indent=2)}

Approved interventions:
{json.dumps(_normalize_interventions(approved_interventions), ensure_ascii=False, indent=2)}

Return ONLY valid JSON with this exact structure:
{{
  "overall_quality": 1-10,
  "consistency_score": 1-10,
  "specificity_score": 1-10,
  "hallucination_score": 1-10,
  "grounding_quality": 1-10,
  "improvements_made": ["list of positive changes the human made"],
  "issues_remaining": ["remaining problems after the human edit"],
  "style_feedback": "one sentence describing user's preferred editing style",
  "suggested_rules": ["rule text 1", "rule text 2"],
  "rule_tiers": ["general_rule", "image_specific"],
  "rule_priority": ["high", "medium", "low"]
}}

Notes:
- suggested_rules[i], rule_tiers[i], and rule_priority[i] must correspond to the same rule.
- Write rules as actionable imperatives: "Never ...", "Always state ...", "Do not propose ... without ..."
- rule_tiers must have the same length as suggested_rules.
""".strip()

    # Make the API call with error handling
    try:
        response = judge.invoke(prompt)
    except Exception as e:
        error_msg = str(e)
        print(f"[Judge] ✗ API call failed: {error_msg}")
        if "401" in error_msg or "Incorrect API key" in error_msg:
            print("[Judge] ℹ Hint: Set LITELLM_PROXY_URL=https://api.ai.it.ufl.edu for cluster use,")
            print("[Judge] ℹ or set JUDGE_API_KEY / OPENAI_API_KEY for direct OpenAI access.")
        fallback = {
            "overall_quality": 5,
            "consistency_score": 5,
            "specificity_score": 5,
            "hallucination_score": 5,
            "grounding_quality": 5,
            "improvements_made": [],
            "issues_remaining": [f"Judge API call failed: {error_msg}"],
            "style_feedback": "Prefer concise, physically grounded edits tied directly to the image.",
            "suggested_rules": ["Keep changes grounded in the vision description."],
            "rule_tiers": ["general_rule"],
            "rule_priority": ["high"],
        }
        return fallback
    
    parsed = None
    try:
        parsed = _extract_json_payload(response.content if hasattr(response, "content") else str(response))
    except Exception:
        parsed = None

    fallback = {
        "overall_quality": 5,
        "consistency_score": 5,
        "specificity_score": 5,
        "hallucination_score": 5,
        "grounding_quality": 5,
        "improvements_made": [],
        "issues_remaining": ["Judge output could not be parsed cleanly."],
        "style_feedback": "Prefer concise, physically grounded edits tied directly to the image.",
        "suggested_rules": ["Keep changes grounded in the vision description."],
        "rule_tiers": ["general_rule"],
        "rule_priority": ["high"],
    }

    if not isinstance(parsed, dict):
        return fallback

    for key in ["overall_quality", "consistency_score", "specificity_score",
                "hallucination_score", "grounding_quality"]:
        try:
            parsed[key] = max(1, min(10, int(parsed.get(key, fallback[key]))))
        except Exception:
            parsed[key] = fallback[key]

    for key in ["improvements_made", "issues_remaining", "suggested_rules",
                "rule_tiers", "rule_priority"]:
        value = parsed.get(key)
        if not isinstance(value, list):
            parsed[key] = fallback[key]

    # Ensure rule_tiers length matches suggested_rules (pad with general_rule if short)
    n_rules = len(parsed["suggested_rules"])
    tiers = parsed.get("rule_tiers", [])
    if len(tiers) < n_rules:
        tiers += ["general_rule"] * (n_rules - len(tiers))
    parsed["rule_tiers"] = tiers[:n_rules]

    if not isinstance(parsed.get("style_feedback"), str):
        parsed["style_feedback"] = fallback["style_feedback"]

    return parsed


def log_hitl_decision(original, approved, query, vision_desc, thread_id, use_judge=True,
                       image_path=None):
    original = _normalize_interventions(original)
    approved = _normalize_interventions(approved)

    original_ids = _id_set(original)
    approved_ids = _id_set(approved)
    deleted_ids = original_ids - approved_ids

    # Resolve full intervention dicts for deleted IDs (not just the IDs)
    deleted_interventions = [iv for iv in original if iv.get("id") in deleted_ids]

    # ── LLM-as-judge (toggle via use_judge param or HITL_JUDGE_ENABLED env var) ─
    judge_enabled = use_judge and os.environ.get("HITL_JUDGE_ENABLED", "1").strip() == "1"
    if judge_enabled:
        judgment = llm_as_judge(original, approved, query, vision_desc)
        print("[Judge] LLM-as-judge complete.")
    else:
        reason = "use_judge=False" if not use_judge else "HITL_JUDGE_ENABLED=0"
        judgment = {"overall_quality": None, "skipped": True, "reason": reason}
        print(f"[Judge] Skipped ({reason}).")

    # Compute image fingerprint for two-tier rule matching
    image_key = None
    if image_path:
        try:
            import hashlib as _hashlib
            with open(image_path, "rb") as _f:
                image_key = _hashlib.md5(_f.read(8192)).hexdigest()[:16]
        except Exception:
            image_key = os.path.basename(str(image_path))[:40].lower()

    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "thread_id": thread_id,
        "query": query,
        "vision_desc": vision_desc,
        "image_key": image_key,
        "original": original,
        "approved": approved,
        "deleted": sorted(list(deleted_ids), key=lambda x: str(x)),
        "added": sorted(list(approved_ids - original_ids), key=lambda x: str(x)),
        "judgment": judgment,
    }

    outputs_dir = Path(ROOT) / "outputs"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    log_path = outputs_dir / "judge_log.jsonl"
    with open(log_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, indent=2) + "\n---\n")

    # Persist approved AND rejected interventions for bidirectional future RAG injection.
    # Pass original so save_feedback_to_store can compute the delta and skip unchanged items.
    save_feedback_to_store(approved, query, vision_desc, thread_id,
                           deleted_interventions=deleted_interventions,
                           original_interventions=original)

    return record


def file_based_hitl(original_interventions, query, vision_desc, thread_id="run",
                     use_judge=True, image_path=None):
    fp = Path(ROOT) / "outputs" / f"hitl_edit_{thread_id}.json"
    fp.parent.mkdir(parents=True, exist_ok=True)

    original_interventions = _normalize_interventions(original_interventions)
    with open(fp, "w", encoding="utf-8") as handle:
        json.dump(original_interventions, handle, indent=2, ensure_ascii=False)

    print("\n" + "═" * 64)
    print("  HITL PAUSE — edit the interventions, then press ENTER here")
    print("═" * 64)
    print(f"  Edit file    : {fp}   ← open this, edit, save")

    if os.environ.get("HITL_NONINTERACTIVE") != "1":
        try:
            input("[press ENTER when done editing] > ")
        except EOFError as exc:
            raise RuntimeError(
                "Interactive HITL requested, but stdin is not available. Open/edit the HITL JSON and call resume_pipeline(...), or set HITL_NONINTERACTIVE=1 to continue automatically."
            ) from exc
        except KeyboardInterrupt:
            print("\n[HITL] Interrupted by user.")
            raise

    try:
        with open(fp, encoding="utf-8") as handle:
            approved = json.load(handle)
    except Exception as exc:
        print(f"[HITL] ✗ Could not re-read {fp}: {exc}")
        approved = original_interventions

    if not isinstance(approved, list):
        print(f"[HITL] ✗ {fp} did not contain a JSON list. Falling back.")
        approved = original_interventions

    approved = _normalize_interventions(approved)
    deleted = sorted(list(_id_set(original_interventions) - _id_set(approved)), key=lambda x: str(x))
    added = sorted(list(_id_set(approved) - _id_set(original_interventions)), key=lambda x: str(x))

    print(f"[HITL] ✓ Re-read {len(approved)} interventions from {fp}")
    print(f"[HITL] Deleted IDs: {deleted or '[]'}")
    print(f"[HITL] Added IDs  : {added or '[]'}")

    log_hitl_decision(original_interventions, approved, query, vision_desc, thread_id,
                      use_judge=use_judge, image_path=image_path)
    return approved


# ── Identified Issues HITL (Section 3 — notebook-friendly file-based review) ──

class HitlPipelinePause(Exception):
    """Raised when the pipeline stops for human review (Jupyter / non-TTY)."""

    def __init__(self, stage: str, thread_id: str, file_path: str, message: str = ""):
        self.stage = stage
        self.thread_id = thread_id
        self.file_path = file_path
        self.message = message or f"Pipeline paused at {stage} HITL."
        super().__init__(self.message)


def identified_issues_hitl_path(thread_id: str) -> Path:
    return Path(ROOT) / "outputs" / f"identified_issues_{thread_id}.json"


from dual_hitl_issues import (
    normalize_identified_issues as _normalize_identified_issues,
    ensure_issue_ids as _ensure_issue_ids,
    apply_identified_issue_operations,
)


def print_identified_issues_table(issues: list, title: str = "IDENTIFIED ISSUES") -> None:
    """Pretty-print issues as a readable table for notebook confirmation."""
    rows = _ensure_issue_ids(issues)
    print("\n" + "═" * 72)
    print(f"  {title}")
    print("═" * 72)
    if not rows:
        print("  (no issues)")
        print("═" * 72 + "\n")
        return
    print(f"  {'ID':<10} {'Category':<22} {'Title'}")
    print("  " + "─" * 68)
    for row in rows:
        print(f"  {row['id']:<10} {row['category'][:20]:<22} {row['title'][:34]}")
    print("  " + "─" * 68)
    for row in rows:
        print(f"\n  [{row['id']}] {row['title']}")
        print(f"      Category   : {row['category']}")
        print(f"      Confidence : {row['confidence']}")
        print(f"      Body       : {row['body']}")
    print("\n" + "═" * 72 + "\n")


def _parse_issue_operations_llm(note: str, issues: list) -> list[dict]:
    """Use the LLM to convert a freeform correction note into structured ops."""
    from dual_core import llm, log_token_usage
    from dual_retrieval import _extract_json_payload, _llm_text

    catalog = [
        {"id": it["id"], "title": it["title"], "body": it["body"][:240],
         "category": it["category"]}
        for it in _ensure_issue_ids(issues)
    ]
    prompt = (
        "You are applying human corrections to a list of identified street issues.\n\n"
        f"CURRENT ISSUES (JSON):\n{json.dumps(catalog, indent=2)}\n\n"
        f"HUMAN NOTE:\n{note}\n\n"
        "Return JSON ONLY — a list of operations, each object exactly:\n"
        '{"op": "add"|"edit"|"delete", "id": "<issue-id>", "fields": {...}, '
        '"match_reason": "<why this issue was chosen for edit/delete>"}\n\n'
        "Rules:\n"
        "- op=add: id may be omitted; fields must include title, body; category optional.\n"
        "- op=edit: id must reference an existing issue; fields contains ONLY changed keys.\n"
        "- op=delete: id must reference an existing issue.\n"
        "- If the note is ambiguous between two issues, pick the best match and explain in match_reason.\n"
        "- If the user AFFIRMS a feature EXISTS (e.g. 'there are crosswalks', 'we have curb ramps'), "
        "do NOT edit issues to downgrade to 'unmarked', 'partial', or 'insufficient' versions — "
        "prefer op=delete on conflicting deficiency findings or op=add with the user's affirmative wording.\n"
        "- Do NOT return a full rewritten issues list — operations only.\n"
        'Example: [{"op":"add","fields":{"title":"Roundabout needed","body":"..."}},'
        '{"op":"edit","id":"issue-2","fields":{"body":"..."},"match_reason":"crosswalk issue"}]'
    )
    log_token_usage("identified_issues_hitl_ops", prompt, max_context=60000)
    resp = _llm_text(llm.invoke(prompt))
    parsed = _extract_json_payload(resp)
    if isinstance(parsed, dict) and "operations" in parsed:
        parsed = parsed["operations"]
    if not isinstance(parsed, list):
        raise ValueError("LLM did not return a JSON list of operations.")
    return [op for op in parsed if isinstance(op, dict)]


def _parse_clarification_operations_llm(note: str, questions: list, issues: list) -> list[dict]:
    """Use the LLM to resolve a freeform clarification-question answer against the
    current issues list.

    Unlike a correction note (which is answered after issues already exist and can
    be matched against them directly), a clarification answer is given in response
    to a BATCH of questions shown all at once — there is no structural 1:1 link
    between the note and any single question. The full question list is therefore
    passed alongside the note so the LLM can judge for itself which question(s),
    if any, the answer resolves, and what that implies for the issue catalog.
    """
    from dual_core import llm, log_token_usage
    from dual_retrieval import _extract_json_payload, _llm_text

    catalog = [
        {"id": it["id"], "title": it["title"], "body": it["body"][:240],
         "category": it["category"]}
        for it in _ensure_issue_ids(issues)
    ]
    questions_block = "\n".join(f"  {i}. {q}" for i, q in enumerate(questions, 1)) or "(none)"
    prompt = (
        "You are resolving a human's freeform answer to vision-clarification questions "
        "against a list of identified street issues.\n\n"
        f"CLARIFYING QUESTIONS THE HUMAN WAS SHOWN (answered together, not one-by-one):\n"
        f"{questions_block}\n\n"
        f"HUMAN'S FREEFORM ANSWER (may address one, several, or none of the questions "
        f"above — do not assume a fixed mapping):\n{note}\n\n"
        f"CURRENT ISSUES (JSON):\n{json.dumps(catalog, indent=2)}\n\n"
        "Return JSON ONLY — a list of operations, each object exactly:\n"
        '{"op": "add"|"edit"|"delete", "id": "<issue-id>", "fields": {...}, '
        '"match_reason": "<why this issue was chosen, and which question if any it answers>"}\n\n'
        "Rules:\n"
        "- Only emit an operation where the answer actually affirms, contradicts, or adds "
        "information relevant to an existing or a new issue — do not force a match for every "
        "question if the answer doesn't speak to it.\n"
        "- op=add: id may be omitted; fields must include title, body; category optional.\n"
        "- op=edit: id must reference an existing issue; fields contains ONLY changed keys.\n"
        "- op=delete: id must reference an existing issue.\n"
        "- If the human AFFIRMS a feature EXISTS (e.g. 'there are crosswalks', 'we have curb "
        "ramps'), do NOT edit issues to downgrade to 'unmarked', 'partial', or 'insufficient' "
        "versions — prefer op=delete on conflicting deficiency findings or op=add with the "
        "human's affirmative wording.\n"
        "- Do NOT return a full rewritten issues list — operations only. Return an empty list "
        "if the answer doesn't warrant any change.\n"
        'Example: [{"op":"delete","id":"issue-3","match_reason":"Q2 — human confirmed crosswalk '
        'exists"}]'
    )
    log_token_usage("clarification_note_ops", prompt, max_context=60000)
    resp = _llm_text(llm.invoke(prompt))
    parsed = _extract_json_payload(resp)
    if isinstance(parsed, dict) and "operations" in parsed:
        parsed = parsed["operations"]
    if not isinstance(parsed, list):
        raise ValueError("LLM did not return a JSON list of operations.")
    return [op for op in parsed if isinstance(op, dict)]


def _prompt_user_note(prompt: str) -> str:
    """Notebook-safe prompt: prefer IPython kernel.input (Jupyter often EOFs on stdlib input())."""
    import sys
    sys.stdout.flush()
    sys.stderr.flush()
    try:
        from IPython import get_ipython
        ip = get_ipython()
        if ip is not None and getattr(ip, "kernel", None) is not None:
            return ip.kernel.input(prompt)
    except Exception:
        pass
    try:
        return input(prompt)
    except EOFError:
        try:
            from IPython import get_ipython
            ip = get_ipython()
            if ip is not None and getattr(ip, "kernel", None) is not None:
                return ip.kernel.input(prompt)
        except Exception:
            pass
        raise


def _prompt_clarifying_questions(questions: list, thread_id: str) -> str:
    """Ask user to resolve vision uncertainty before Section 3 issue review."""
    if not questions:
        return ""
    print("\n" + "═" * 72)
    print("  VISION CLARIFICATION — please answer before reviewing identified issues")
    print("═" * 72)
    for i, q in enumerate(questions, 1):
        print(f"  {i}. {q}")
    print("═" * 72)
    if os.environ.get("HITL_NONINTERACTIVE") == "1":
        return ""
    try:
        return _prompt_user_note(
            "\nAnswer the questions above (e.g. 'yes curb ramps exist', 'no marked crosswalks'), "
            "or press Enter to skip:\n> "
        ).strip()
    except EOFError as exc:
        raise HitlPipelinePause(
            stage="identified_issues",
            thread_id=thread_id,
            file_path="",
            message="Vision clarification paused — re-run cell to answer clarifying questions.",
        ) from exc


def nl_identified_issues_hitl(issues: list, thread_id: str,
                              clarifying_questions: list | None = None) -> tuple:
    """Notebook HITL: freeform natural-language corrections instead of hand-editing JSON.

    Returns (approved_issues, applied_note) where applied_note is non-empty when
    the user supplied clarifications or corrections.
    """
    clarifying_questions = clarifying_questions or []
    applied_notes: list[str] = []
    clarification_note = _prompt_clarifying_questions(clarifying_questions, thread_id)
    if clarification_note:
        try:
            operations = _parse_clarification_operations_llm(
                clarification_note, clarifying_questions, issues
            )
            issues, warnings = apply_identified_issue_operations(issues, operations)
            for w in warnings:
                print(f"  [IssuesHITL] ⚠ {w}")
        except Exception as exc:
            print(
                f"[HITL] ⚠ WARNING: LLM-based clarification resolution failed ({exc}) — "
                f"falling back to keyword-based affirmation matching. This fallback uses a "
                f"fixed vocabulary and may miss phrasing the LLM path would have understood."
            )
            from dual_hitl_issues import apply_user_affirmation_to_issues
            issues = apply_user_affirmation_to_issues(clarification_note, issues)
        applied_notes.append(clarification_note)

    issues = _ensure_issue_ids(issues)
    print_identified_issues_table(issues, title="IDENTIFIED ISSUES — HUMAN REVIEW REQUIRED (Section 3)")

    if os.environ.get("HITL_NONINTERACTIVE") == "1":
        print("[HITL] HITL_NONINTERACTIVE=1 — approving issues as-is.")
        return issues, "; ".join(applied_notes)

    try:
        note = _prompt_user_note(
            "\nDescribe any corrections (e.g. 'add a roundabout, fix the crosswalk finding — "
            "there is already a crosswalk there'), or press Enter to approve as-is:\n> "
        ).strip()
    except EOFError as exc:
        fp = write_identified_issues_for_review(issues, thread_id)
        raise HitlPipelinePause(
            stage="identified_issues",
            thread_id=thread_id,
            file_path=str(fp),
            message=(
                f"Identified-issues review paused. Re-run this cell and enter a correction note, "
                f"or edit {fp} then call resume_pipeline('{thread_id}')."
            ),
        ) from exc

    if not note:
        print("[HITL] ✓ No changes — identified issues approved as-is.")
        return issues, "; ".join(applied_notes)

    from dual_hitl_issues import looks_like_geometry_correction
    if looks_like_geometry_correction(note):
        print(
            "[HITL] Geometry/cross-section correction detected during issue review — "
            "leaving issue cards unchanged and forwarding note to structured HITL memory."
        )
        applied_notes.append(note)
        return issues, "; ".join(applied_notes)

    approved = list(issues)
    try:
        operations = _parse_issue_operations_llm(note, issues)
        approved, warnings = apply_identified_issue_operations(issues, operations)
        for w in warnings:
            print(f"  [IssuesHITL] ⚠ {w}")
        print(f"[HITL] ✓ Applied {len(operations)} operation(s) from your note.")
    except Exception as exc:
        print(f"[HITL] ⚠ Could not parse/apply note via LLM ({exc}). Issues unchanged.")
        approved = issues

    print_identified_issues_table(approved, title="CORRECTED IDENTIFIED ISSUES (confirm below)")
    applied_notes.append(note)
    return approved, "; ".join(applied_notes)


def write_identified_issues_for_review(issues: list, thread_id: str) -> Path:
    """Write identified issues to a JSON file for notebook editing."""
    fp = identified_issues_hitl_path(thread_id)
    fp.parent.mkdir(parents=True, exist_ok=True)
    payload = _normalize_identified_issues(issues)
    with open(fp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
    return fp


def load_identified_issues_from_file(thread_id: str) -> list:
    fp = identified_issues_hitl_path(thread_id)
    if not fp.exists():
        raise FileNotFoundError(
            f"No identified-issues HITL file at {fp}. "
            f"Run the pipeline first — it writes this file when pausing for review."
        )
    with open(fp, encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list):
        raise ValueError(f"{fp} must contain a JSON array of issue objects.")
    cleaned = _normalize_identified_issues(raw)
    if not cleaned:
        raise ValueError(f"{fp} has no valid issue objects (need title + body on each).")
    return cleaned


def print_identified_issues_for_review(issues: list, file_path: Path, thread_id: str) -> None:
    """Print a notebook-visible review block (stdout + markdown-friendly)."""
    print("\n" + "═" * 72)
    print("  IDENTIFIED ISSUES — HUMAN REVIEW REQUIRED (Section 3)")
    print("═" * 72)
    print(f"  Thread ID  : {thread_id}")
    print(f"  Edit file  : {file_path}")
    print("  Each issue: {title, body, category, confidence}")
    print("─" * 72)
    for i, item in enumerate(_normalize_identified_issues(issues), start=1):
        print(f"\n  Issue {i}: {item.get('title', '(untitled)')}")
        print(f"    Category   : {item.get('category', '?')}")
        print(f"    Confidence : {item.get('confidence', '?')}")
        print(f"    Body       : {item.get('body', '')}")
    print("\n" + "─" * 72)
    print("  NEXT STEPS (in notebook):")
    print("    Enter a freeform correction note when prompted, or press Enter to approve.")
    print(f"    Fallback file (resume): {file_path}")
    print(f"    Resume: resume_pipeline('{thread_id}')")
    print("═" * 72 + "\n")


def file_based_identified_issues_hitl(issues: list, thread_id: str) -> list:
    """Notebook-safe HITL: freeform NL note (preferred) with JSON file fallback on pause."""
    return nl_identified_issues_hitl(issues, thread_id)