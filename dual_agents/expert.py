import json
import os
from typing import Any, Dict, List, Optional

from dual_core import llm, log_token_usage
from dual_retrieval import _extract_json_payload, _llm_text
from dual_personas import PERSONAS
from prompt_logger import _log_prompt

from .meta import AGENT_TO_PERSONA

def run_expert_critique(
    alternative: dict,
    specialist_outputs: list,
    blind_spots: dict = None,
    persona_evals: dict = None,
    persona_evals_history: list = None,
    resolved_attacks_history: list = None,
    prior_round_attacks: list = None,
    oneway: bool = False,
    row_ft: float = None,
) -> dict:
    """Expert critique — identifies weaknesses without proposing improvements.

    persona_evals: optional dict of per-persona evaluation results from
        run_design_alternatives_loop. Objections from each persona are
        injected into the prompt as pre-surfaced attack vectors so the
        skeptic can amplify them into precise attacks.

    resolved_attacks_history: list of {"attack": str, "alternative": str,
        "claimed_resolution": str} dicts from prior rounds — attacks the
        mediator CLAIMED to resolve. The skeptic checks whether the current
        alternative actually fixes these, not just whether new issues exist
        (Change 2 — convergence verification). Attacks that are still
        present are re-raised; attacks genuinely fixed are dropped from
        future history.

    prior_round_attacks: verbatim attack list raised on the PREVIOUS
        alternative (regardless of whether the mediator claimed to resolve
        them). Used to suppress near-duplicate restatements — the skeptic is
        told not to repeat these unless the underlying issue genuinely still
        applies AND is not adequately covered by resolved_attacks_history
        (Fix 2).
    """
    alt_name = alternative.get("name", "Option")
    iv_titles = [iv.get("title", "") for iv in alternative.get("interventions", [])]
    specialist_blob = json.dumps(specialist_outputs, indent=2)
    # Build blind-spot summary from the richer PERSONAS descriptions
    _bs_source = blind_spots or {
        aid: {"blind_spot": PERSONAS.get(pk, {}).get("blind_spot", "")}
        for aid, pk in AGENT_TO_PERSONA.items()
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

    _persona_history_block = ""
    if persona_evals_history:
        _hist_lines = []
        for entry in persona_evals_history:
            _round = entry.get("round", "?")
            _alt = entry.get("alternative", "?")
            for pname, pdata in (entry.get("evals") or {}).items():
                if not isinstance(pdata, dict):
                    continue
                _concern = pdata.get("objections") or pdata.get("persona_thoughts") or ""
                if isinstance(_concern, list):
                    _concern = "; ".join(str(c) for c in _concern[:2])
                if _concern:
                    _hist_lines.append(
                        f"  [Round {_round} — {_alt} — {pname}] {_concern}"
                    )
        if _hist_lines:
            _persona_history_block = (
                "\nPRIOR-ROUND PERSONA REACTIONS (from earlier alternatives — "
                "check whether this alternative repeats or resolves these):\n"
                + "\n".join(_hist_lines) + "\n"
            )

    _persona_block = ""
    if persona_evals:
        _lines = []
        for pname, pdata in persona_evals.items():
            if not isinstance(pdata, dict):
                continue
            # Two shapes of persona_evals reach this function depending on
            # which branch of persona_eval_fn produced them (alternatives_nodes.py):
            #   - specialist-outputs branch: has "objections" (a list)
            #   - Gemini/evaluator branch: has "persona_thoughts" (a short
            #     synthesized string, added to replace the old per-metric
            #     H/M/L labels) but NO "objections" key at all.
            # Previously this block only checked "objections", so the second
            # branch fed the skeptic nothing — silently, since persona_evals
            # was still truthy overall even when individual entries had no
            # objections list. Prefer objections when present (pre-surfaced,
            # more attack-shaped); fall back to persona_thoughts, then
            # key_concern, so the skeptic gets signal from either branch.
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

    _convergence_block = ""
    if resolved_attacks_history:
        _lines = []
        for entry in resolved_attacks_history:
            _lines.append(
                f"  - Attack: \"{entry.get('attack','')}\" "
                f"| Claimed fix (in {entry.get('alternative','?')}): "
                f"\"{entry.get('claimed_resolution','')}\""
            )
        _convergence_block = (
            "\nCONVERGENCE CHECK — previously raised attacks and their claimed fixes:\n"
            + "\n".join(_lines)
            + "\nFor EACH item above, verify against THIS alternative's interventions/"
            "cross-section whether the claimed fix actually holds. If a claimed fix "
            "does NOT hold for this alternative, re-raise that attack VERBATIM (same "
            "wording) so it can be tracked as still-open. Do not silently drop it.\n"
        )

    _no_repeat_block = ""
    if prior_round_attacks:
        _lines = "\n".join(f"  - \"{a}\"" for a in prior_round_attacks)
        _no_repeat_block = (
            "\nATTACKS RAISED ON THE PREVIOUS ALTERNATIVE (do not restate these "
            "verbatim or as close paraphrases unless the SAME underlying issue is "
            "STILL unaddressed in THIS alternative AND is not already covered by "
            "the CONVERGENCE CHECK above — find NEW issues specific to THIS "
            "alternative's changes instead):\n"
            + _lines + "\n"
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

    prompt = (
        "You are an expert Complete Streets critique reviewer. Identify issues — do NOT propose improvements.\n"
        "What could go wrong? Which specialist's blind spot does this proposal fall into? "
        "What stakeholder will resist? What physical or regulatory constraint is ignored?\n\n"
        f"ALTERNATIVE: {alt_name}\n"
        f"EMPHASIS: {alternative.get('emphasis', '')}\n"
        f"INTERVENTIONS: {', '.join(iv_titles) or 'none'}\n"
        f"{_alt_geometry_block}\n"
        f"SPECIALIST OUTPUTS:\n{specialist_blob}\n\n"
        f"PERSONA BLIND SPOTS:\n{blind_blob}\n"
        f"{_persona_block}"
        f"{_persona_history_block}"
        f"{_convergence_block}"
        f"{_no_repeat_block}"
        f"{_oneway_block}\n"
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
        "Return ONLY valid JSON:\n"
        '{"satisfied": false, "attacks": ["..."], "blind_spots_exploited": ["agent_id or persona"], '
        '"unresolved_from_history": ["verbatim attacks from CONVERGENCE CHECK that still apply"]}'
    )
    log_token_usage("skeptic_agent", prompt, max_context=120000)
    _log_prompt("skeptic_agent", prompt)
    default = {"satisfied": True, "attacks": [], "blind_spots_exploited": [], "unresolved_from_history": []}
    try:
        parsed = _extract_json_payload(_llm_text(llm.invoke(prompt)))
        if isinstance(parsed, dict):
            default.update(parsed)
            # Merge unresolved historical attacks into the active attack list
            # so they're surfaced to the mediator again, deduped against new attacks.
            _unresolved = default.get("unresolved_from_history") or []
            _attacks = default.get("attacks") or []
            for u in _unresolved:
                if u not in _attacks:
                    _attacks.append(u)
            # Fix 2: client-side dedup — drop any attack whose text has >70%
            # word overlap with a *claimed-resolved* attack in history, UNLESS
            # that attack also appears in unresolved_from_history (meaning the
            # skeptic verified the fix didn't hold — keep it).
            _resolved_texts_set = {
                entry.get("attack", "").lower().strip()
                for entry in (resolved_attacks_history or [])
            }
            _unresolved_set = {u.lower().strip() for u in _unresolved}

            # Cross-round dedup — drop any attack whose text has >70% word
            # overlap with an attack raised verbatim on the PREVIOUS alternative
            # (prior_round_attacks), UNLESS the skeptic explicitly flagged it as
            # still-unresolved. This is a code-side backstop for the
            # _no_repeat_block prompt instruction, which the LLM can ignore —
            # without this, a near-identical restatement of a prior-round
            # attack would pass through unchanged.
            _prior_round_texts_set = {
                a.lower().strip() for a in (prior_round_attacks or [])
            }

            def _jaccard_words(a: str, b: str) -> float:
                sa = set(a.lower().split())
                sb = set(b.lower().split())
                if not sa or not sb:
                    return 0.0
                return len(sa & sb) / len(sa | sb)

            _deduped = []
            for atk in _attacks:
                atk_lower = atk.lower().strip()
                # If the skeptic explicitly flagged it as still-unresolved, always keep
                if atk_lower in _unresolved_set:
                    _deduped.append(atk)
                    continue
                # Drop if it closely matches a claimed-resolved attack
                _drop_resolved = any(
                    _jaccard_words(atk_lower, r) > 0.70
                    for r in _resolved_texts_set
                )
                # Drop if it closely matches an attack already raised last round
                _drop_prior_round = any(
                    _jaccard_words(atk_lower, p) > 0.70
                    for p in _prior_round_texts_set
                )
                if _drop_resolved or _drop_prior_round:
                    continue
                _deduped.append(atk)
            default["attacks"] = _deduped
            if not default.get("attacks"):
                default["satisfied"] = True
    except Exception as e:
        print(f"  [Skeptic] failed ({e})")
    return default