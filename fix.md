# Current Tasks — CRAG Pipeline

Last updated: 2026-07-06, mid-session. This supersedes the "on the horizon" width-authorship item in memory — that item has now been fully scoped down to two concrete pieces, one of which is already confirmed done.

---

## Active: Fix Gemini-loop geometry visibility + symmetry (Task C dropped — design corrected)

**DESIGN CORRECTION (this session, reverses the earlier plan below):** Gemini's `cross_section` output stays **numeric** — full proposed widths, computed by Gemini itself. There is no separate deterministic width-reconciliation step. Rithika's explicit calls:
1. Each alternative gives full proposed widths directly; no code-side interpretation of "narrow"/"widen" magnitudes needed.
2. Allocation-order-under-contention is Gemini's responsibility, not a schema/code concern.
3. ROW fit is trusted to Gemini; the existing non-blocking `row_flag`/`row_flag_reason` mechanism stays as the safety net, unchanged.
4. **No Qwen fallback when Gemini fails** — silent fallback wastes tokens and hides failure from the user; a failed round should surface a loud warning instead of silently substituting lower-quality output.

~~Original Task C (deterministic width-reconciliation function) — DROPPED, no longer needed.~~
~~Original Task B (structural anti-convergence signature) — status below is now informational only; `_cross_section_signature` operates on label+action and was built for the qualitative-only design that's no longer the target. May need revisiting once Task A lands, since Gemini's `cross_section` will be numeric again, not qualitative — check whether diversity-checking still works correctly against numeric data or needs points back to a width-based comparison.~~

### Task A — Fix key-routing so numeric geometry reaches the skeptic + `built["cross_section"]` [DONE — code-patched, ast-verified, awaiting live-run confirmation]
Confirmed mechanism (traced end to end against a live log showing `CROSS-SECTION (left→right): (none)` at skeptic-critique time):
- Gemini's concept JSON includes numeric `cross_section: [{label, width_ft}]`.
- `_concept_to_intervention` (`gemini_loop.py`) wraps this into `before_after_widths` on a synthetic intervention — the Qwen/specialist Schema-A contract, used purely as a compatibility shim.
- `_alternative_from_interventions` (`feasibility.py`) builds `alt["cross_section"]` exclusively from `_iv_changes(iv)`, which reads `iv.get("cross_section_changes")` — a different key `_concept_to_intervention` never sets.
- Result: `built["cross_section"]` was `[]` when `run_expert_critique` ran (`gemini_loop.py:504`) — the skeptic never saw proposed geometry for any Gemini round. Also: numeric widths only reappeared post-loop via `_repair_alternative_geometry`'s retroactive mining of `before_after_widths` — by which point all critique had already happened blind.

**Fix applied:** `dual_agents/gemini_loop.py` — immediately after `built = _alternative_from_interventions(...)` returns (success path only), `built["cross_section"] = concept.get("cross_section") or []` now overwrites the empty structural-path result with Gemini's actual numeric geometry, before `run_expert_critique` is called a few lines later. The skeptic now sees real proposed geometry mid-loop for every round.

### Task B — Left/right symmetry for bilateral elements [PROMPT FIX DONE — code-patched, ast-verified, awaiting live-run confirmation]
Prompt-level fix applied to `_build_concept_prompt`'s two-way `oneway_line` branch: bilateral elements (bike lane, sidewalk, buffer, parking) must now be specified for both sides unless the concept explicitly justifies a one-sided treatment. Patched and ast-verified against the live file (grep confirms "unstated asymmetry" present, `ast.parse` clean).
No code-side symmetry check exists yet on top of this. Still deliberately open whether one is needed: with Task A surfacing real geometry to the skeptic mid-loop and this prompt tightening in place, the skeptic may catch remaining cases on its own — worth checking a live run before adding a dedicated check (similar to `row_flag`).

### Task C — Remove Qwen fallback path [DONE — code-patched, ast-verified, awaiting live-run confirmation]
`_run_exploratory_mediator` (the Qwen fallback triggered when Gemini concept generation fails) is no longer called from `gemini_loop.py`'s round loop. On Gemini failure, the round now logs and prints a clear warning and `continue`s to the next round — no silent substitution, no extra tokens spent on a lower-quality alternative.

**Two follow-ups flagged, not yet checked — need verification before calling this fully closed:**
1. `option_a` and the `_run_exploratory_mediator` import may now be unused in `gemini_loop.py` if nothing else in the file references them (they were previously only reached via the removed fallback branch). Not a functional problem, but worth `grep -n "_run_exploratory_mediator\|option_a" dual_agents/gemini_loop.py` to confirm — if `option_a` is still used as the pre-round-1 seed, it stays; if it's now dead, flag for cleanup.
2. **CONFIRMED SAFE — Track selection with fewer than 5 alternatives.** Read `build_recommendation_tracks` and `_pick_top` directly in `recommendation_tracks.py`: the empty-candidates case returns an explicit empty-tracks dict rather than crashing; the sub-3-alternatives case is handled by an explicit reuse-fallback block (re-picks ignoring the `used` set, falls back to `_all_idxs[0]` if a scorer returns nothing); and `_pick_top` itself guards the empty/exhausted case (`if not candidates: return None`) before ever sorting, so it cannot raise. No fix needed — confirmed by reading the code, not assumed.

---

## SUPERSEDED — original width-authorship redesign plan (kept for history, no longer the target)

The original plan below assumed ideation-stage qualitative-only output (`cross_section_changes`, no widths) with a separate deterministic reconciliation step at Stage 10. This is no longer the design — see correction above. Kept here so the reasoning trail isn't lost, not as active guidance.

**Original target design (superseded):**
1. HITL-confirmed cross section (real widths, real ROW total, oneway/twoway flag) is the baseline fed into alternatives generation.
2. All generation stages emit qualitative structural changes only.
3. A deterministic reconciliation step at Stage 10 combines baseline + changes + ROW + oneway flag → numeric geometry.
4. Renderer consumes reconciled output.

**Original Task B (anti-convergence signature) — this part's finding still stands as a fact, just no longer load-bearing for the current plan:** `_cross_section_signature`/`_cross_section_structurally_different` in `dual_agents/mediator.py` operate purely on canonical label+action pairs, confirmed by reading the function body directly. Whether this is still the right diversity signal once Gemini's `cross_section` goes back to numeric is an open question — flagged above as part of new Task A/B follow-up.

---

## Other open items (from prior audit, unrelated to width-authorship)

### #7 — Section numbering violates its own prompt contract [BLOCKED — needs a live run]
No reproducible static-code path (`## 7`/`## 8` construction doesn't exist anywhere in `dual_report/builder.py` or `report_pdf/builder.py`, and the prompt already forbids it). Cannot make further progress without a real generated report to grep against. If it reproduces, the fix is a deterministic post-processing renumber pass, not another prompt tweak.

### Live-run confirmation backlog
Per `fix.md`: #3/#19 (HITL direction-conflict bypass) and #4/#11 (zero-variance persona scoring) are both code-complete and traced this session, but — like everything else on that list except #4/#11's data-flow trace — unconfirmed against a real pipeline execution. The screenshot/log shared tonight was from an older run predating some of these patches, so it doesn't count as that confirmation.

---

## Suggested next step
Task A, Task C (including both follow-ups), and Task B's prompt-level fix are all code-complete, ast-verified where applicable, and — for the two code-reading checks — confirmed safe by direct inspection rather than assumption. Nothing further is fixable blind. The remaining open items (Task B's code-side check, #7 section numbering, and the full live-run confirmation backlog for Task A/B/C) all require an actual pipeline execution to make further progress. A live corridor run is the natural next move.