import re
import json
import os
from typing import Any, Dict, List, Optional

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text
from dual_personas import PERSONAS
from prompt_logger import _log_prompt

from .meta import _call_agent_tool

def run_expert_critique(
    alternative: dict,
    blind_spots: dict = None,
    persona_evals: dict = None,
    target_philosophy: dict = None,
    oneway: bool = False,
    row_ft: float = None,
    persona_evals_history: list = None,
    resolved_attacks_history: list = None,
    prior_round_attacks: list = None,
) -> dict:
    """Expert critique — identifies weaknesses without proposing improvements.

    persona_evals: optional dict of per-persona evaluation results from
        the alternatives-generation loop (formerly run_design_alternatives_loop,
        deleted — now run_gemini_design_alternatives_loop). Objections /
        persona_thoughts from each
        persona are injected into the prompt as pre-surfaced attack vectors so
        the skeptic can amplify them into precise attacks.
    """
    alt_name = alternative.get("name", "Option")
    iv_titles = [iv.get("title", "") for iv in alternative.get("interventions", [])]
    # Blind spots from PERSONAS (or caller override) — structural critique, not
    # a specialist-agent middle layer.
    _bs_source = blind_spots or {
        pk: {"blind_spot": pdata.get("blind_spot", "")}
        for pk, pdata in PERSONAS.items()
        if isinstance(pdata, dict) and pdata.get("blind_spot")
    }
    blind_blob = json.dumps(_bs_source, indent=2)

    # Build a compact geometry summary for this alternative so the skeptic
    # can reason about specific elements rather than generic concerns.
    _xs = alternative.get("cross_section") or []
    _xs_lines = ", ".join(
        f"{el.get('label','?')} {el.get('width_ft') or round((el.get('width_m') or 0)*3.28084,1)}ft"
        for el in _xs if isinstance(el, dict)
    )
    _design_specs = (alternative.get("design_specs") or "").strip()
    _description = (alternative.get("description") or "").strip()
    _alt_geometry_block = (
        f"CROSS-SECTION (left→right): {_xs_lines or '(none)'}\n"
        f"DESIGN SPECS: {_design_specs or '(none)'}\n"
        f"DESCRIPTION: {_description or '(none)'}\n"
    )

    _philosophy_block = ""
    if target_philosophy:
        _philosophy_block = (
            f"\nASSIGNED PHILOSOPHY: {target_philosophy.get('name', 'Unknown')}\n"
            f"OBJECTIVE: {target_philosophy.get('objective', 'Unknown')}\n"
            "Evaluate this alternative against its ASSIGNED PHILOSOPHY. "
            "Distinguish between intentional trade-offs and actual design flaws. "
            "If a trade-off is consistent with the assigned philosophy (e.g., removing parking for a Transit Mall), "
            "do not attack the trade-off itself. DO attack it if it creates a genuine engineering, "
            "operational, or safety problem (e.g., failing to provide alternative loading zones).\n"
        )

    _persona_block = ""
    if persona_evals:
        _lines = []
        for pname, pdata in persona_evals.items():
            if not isinstance(pdata, dict):
                continue
            # Prefer objections when present (attack-shaped); fall back to
            # persona_thoughts, then key_concern.
            _objs = (pdata.get("objections") or [])[:2]
            if _objs:
                for obj in _objs:
                    _lines.append(f"  [{pname}] {obj}")
                continue
            _thoughts = (pdata.get("persona_thoughts") or "").strip()
            if _thoughts and _thoughts != "Not assessed.":
                _lines.append(f"  [{pname}] {_thoughts}")
                continue
            _concern = (pdata.get("key_concern") or "").strip()
            if _concern and _concern != "Not assessed.":
                _lines.append(f"  [{pname}] {_concern}")
        if _lines:
            _persona_block = (
                "\nPERSONA REACTIONS (treat each as a potential attack vector):\n"
                + "\n".join(_lines) + "\n"
            )



    _oneway_block = ""
    if oneway:
        _xs_blob = json.dumps(alternative.get("cross_section") or [], indent=2)
        _oneway_block = (
            "\n⛔ ONE-WAY ROAD CHECK: this corridor is ONE-WAY. Examine this alternative's "
            "cross_section, description, and design_specs. If it contains a centre median, "
            "refuge island, or any element implying opposing/two-way traffic, this is a "
            "HARD VIOLATION — raise it as an attack (e.g. \"Proposes a central median/refuge "
            "island, which is incompatible with this road's one-way operation\") regardless "
            "of other findings.\n"
            f"CROSS-SECTION TO CHECK:\n{_xs_blob}\n"
        )

    # Attacks already claimed-resolved in a prior round — the skeptic should
    # only re-raise one of these if the underlying condition is still present
    # in THIS alternative's current geometry/design_specs, not just because
    # the topic is similar.
    _resolved_history_block = ""
    if resolved_attacks_history:
        _rh_lines = [
            f"  - \"{r.get('attack','')}\" (claimed resolved in '{r.get('alternative','?')}': "
            f"{r.get('claimed_resolution','')})"
            for r in resolved_attacks_history[-8:] if isinstance(r, dict)
        ]
        if _rh_lines:
            _resolved_history_block = (
                "\nPREVIOUSLY RESOLVED ATTACKS (do not re-raise these unless the specific "
                "condition still exists in THIS alternative's geometry/design_specs above):\n"
                + "\n".join(_rh_lines) + "\n"
            )

    # Prior round's attacks on the immediately preceding alternative — used to
    # avoid restating the same attack verbatim (feeds the caller's stall
    # detection); a genuinely unresolved issue should be rephrased with new
    # specificity, not copy-pasted.
    _prior_round_block = ""
    if prior_round_attacks:
        _pr_texts = [
            (a.get("text", "") if isinstance(a, dict) else str(a))
            for a in prior_round_attacks
        ]
        _pr_texts = [t for t in _pr_texts if t.strip()]
        if _pr_texts:
            _prior_round_block = (
                "\nPRIOR ROUND'S ATTACKS ON THE PREVIOUS ALTERNATIVE (if a similar issue "
                "persists here, restate it with new specificity to THIS alternative's "
                "geometry rather than repeating verbatim):\n"
                + "\n".join(f"  - {t}" for t in _pr_texts) + "\n"
            )

    # ── Phase 1: on-demand RAG verification ────────────────────────────────
    # Re-check the alternative's claims against RAG evidence, independent of
    # grounding attached at intervention-generation time.
    _tool_results_block = ""
    _verify_prompt = (
        f"{_alt_geometry_block}\n"
        "Before critiquing, list any SPECIFIC, CHECKABLE factual claims in the geometry or "
        "design specs above that are worth verifying against a standards corpus (e.g. a "
        "stated width, a claimed minimum/maximum, a 'meets NACTO/MUTCD/PROWAG' assertion). "
        "Only list a claim if verifying it would change whether it's a valid attack. "
        "Return an empty list [] if nothing here is worth checking.\n\n"
        "Return ONLY a valid JSON array (no markdown):\n"
        '[{"claim": "the specific claim", "query": "natural-language retrieval query, '
        'no document names or standard codes"}, ...]'
    )
    log_token_usage("skeptic_verify_select", _verify_prompt, max_context=120000)
    _log_prompt("skeptic_verify_select", _verify_prompt)
    _claims: List[Dict] = []
    try:
        _vs_resp = _llm_text(llm.invoke(_verify_prompt))
        _parsed_claims = _extract_json_payload(_vs_resp)
        if isinstance(_parsed_claims, list):
            _claims = [c for c in _parsed_claims if isinstance(c, dict) and c.get("query")]
    except Exception as e:
        print(f"  [Skeptic] claim-selection parse failed ({e}).")

    # GUARANTEED VERIFICATION (design decision: RAG grounding must not be
    # skippable). The claim-selection LLM call is allowed to under-select or
    # fail — an empty/failed selection previously meant zero verification for
    # this alternative, silently. If checkable signal exists in the geometry
    # (a standards-body keyword or an explicit measurement) but no claim was
    # selected, force one generic verification query rather than proceeding
    # unverified.
    _MAX_VERIFY_CLAIMS = 5
    if len(_claims) > _MAX_VERIFY_CLAIMS:
        print(f"  [Skeptic] capping verification claims: {len(_claims)} → {_MAX_VERIFY_CLAIMS}.")
        _claims = _claims[:_MAX_VERIFY_CLAIMS]
    if not _claims:
        _has_checkable_signal = bool(re.search(
            r"NACTO|MUTCD|PROWAG|AASHTO|\b\d+\s*(ft|feet|'|in|inches)\b",
            _alt_geometry_block, re.IGNORECASE,
        ))
        if _has_checkable_signal:
            print("  [Skeptic] claim-selection returned nothing but geometry contains "
                  "checkable signal — forcing one generic verification query.")
            _claims = [{
                "claim": "This alternative's geometry against applicable design standards",
                "query": f"design standards for {alt_name} cross-section elements",
            }]

    _verified_claims_raw: List[Dict] = []
    if _claims:
        print(f"  [Skeptic] verifying {len(_claims)} claim(s) against corpus.")
        _verify_outputs = []
        for c in _claims:
            _q = c.get("query", "")
            _result = _call_agent_tool("rag", _q, vision_desc=_description)
            _rtext, _rsources = _result if isinstance(_result, tuple) else (_result, [])
            _verify_outputs.append(f"[CLAIM: {c.get('claim','')!r} | query={_q!r}]\n{_rtext}")
            _verified_claims_raw.append({
                "claim": c.get("claim", ""),
                "query": _q,
                "sources": _rsources or [],
            })
        _tool_results_block = (
            "\nCLAIM VERIFICATION RESULTS (use these to decide whether a claim is "
            "supported, contradicted, or unverifiable — an unsupported or contradicted "
            "claim is itself a valid attack):\n"
            + "\n\n".join(_verify_outputs)
            + "\n"
        )
    else:
        print("  [Skeptic] no claims selected for verification.")

    prompt = (
        "You are an expert Complete Streets critique reviewer. Identify issues — do NOT propose improvements.\n"
        "What could go wrong? What stakeholder will resist? What physical or regulatory "
        "constraint is ignored? Did this alternative cover the identified corridor issues?\n\n"
        f"ALTERNATIVE: {alt_name}\n"
        f"EMPHASIS: {alternative.get('emphasis', '')}\n"
        f"INTERVENTIONS: {', '.join(iv_titles) or 'none'}\n"
        f"{_alt_geometry_block}\n"
        f"PERSONA BLIND SPOTS:\n{blind_blob}\n"
        f"{_persona_block}"
        f"{_philosophy_block}"
        f"{_oneway_block}\n"
        f"{_resolved_history_block}"
        f"{_prior_round_block}"
        f"{_tool_results_block}"
        "MANDATORY DIFF STEP — do this before writing any attack:\n"
        "1. Read the CROSS-SECTION and DESIGN SPECS above. Every attack MUST reference a "
        "specific element label or dimension from THIS alternative's geometry (e.g. "
        "'the 6ft bike lane', 'the 11ft travel lane', 'the loading zone'). \n"
        "2. An attack that does not name a specific element from THIS alternative's "
        "CROSS-SECTION or DESIGN SPECS is invalid — do not include it.\n"
        "3. An attack that could apply word-for-word to a different alternative with "
        "different geometry is not specific enough — rewrite or drop it.\n"
        "4. Do not reference dimensions, facilities, or lane types that do not appear "
        "in THIS alternative's CROSS-SECTION or DESIGN SPECS.\n\n"
        "Return ONLY valid JSON. Each attack is an object with 'text' (the attack itself) "
        "and 'source' (the exact standard/document name from CLAIM VERIFICATION RESULTS "
        "above if this specific attack is grounded in a verified claim, otherwise null — "
        "never cite decoratively):\n"
        '{"satisfied": false, "attacks": [{"text": "...", "source": null}], '
        '"blind_spots_exploited": ["persona key"]}'
    )
    log_token_usage("skeptic_agent", prompt, max_context=120000)
    _log_prompt("skeptic_agent", prompt)
    default = {"satisfied": True, "attacks": [], "blind_spots_exploited": []}
    try:
        parsed = _extract_json_payload(_llm_text(llm.invoke(prompt)))
        if isinstance(parsed, dict):
            default.update(parsed)
            # Normalize attacks to {"text": str, "source": Optional[str]} dicts.
            # Prompted shape is a dict; a plain string is still accepted and
            # treated as a sourceless attack for resilience against LLM drift.
            _norm_attacks = []
            for atk in default.get("attacks", []):
                if isinstance(atk, dict):
                    _text = str(atk.get("text", "")).strip()
                    _source = atk.get("source")
                    _source = str(_source).strip() if _source else None
                else:
                    _text = str(atk).strip()
                    _source = None
                if _text:
                    _norm_attacks.append({"text": _text, "source": _source})
            default["attacks"] = _norm_attacks
            if not default.get("attacks"):
                default["satisfied"] = True
    except Exception as e:
        print(f"  [Skeptic] failed ({e})")

    # POSITIVE AUDIT TRAIL: previously a claim that passed verification left no
    # record at all — only contradicted claims (via attacks) were visible
    # downstream. Classify each verified claim as contradicted (an attack cited
    # a matching source) or supported (checked, no contradiction found), and
    # surface both, not just failures.
    _verified_claims: List[Dict] = []
    for _vc in _verified_claims_raw:
        _vc_sources_lower = [str(s).lower() for s in (_vc.get("sources") or [])]
        _contradicted = False
        _matched_source = None
        for _atk in default.get("attacks", []):
            _atk_source = str(_atk.get("source") or "").strip().lower()
            if _atk_source and any(
                _atk_source in _s or _s in _atk_source for _s in _vc_sources_lower
            ):
                _contradicted = True
                _matched_source = _atk.get("source")
                break
        _verified_claims.append({
            "claim": _vc.get("claim", ""),
            "query": _vc.get("query", ""),
            "result": "contradicted" if _contradicted else "supported",
            "source": _matched_source or (_vc.get("sources") or [None])[0],
        })
    default["verified_claims"] = _verified_claims
    return default
