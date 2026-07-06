Context: Section 3 / "IDENTIFIED ISSUES — HUMAN REVIEW REQUIRED" in the report is
currently corrected by hand-editing a JSON file directly (per the existing Phase 1→2
HITL flow, likely involving outputs/identified_issues_{thread}.json and
file_based_identified_issues_hitl in dual_hitl.py — confirm this from the prior
investigation before assuming). I want to replace hand-editing with a freeform
natural-language note.

Investigate first:
1. Find exactly where identified issues currently pause for human review — which
   function, which file gets written/read, and how resume_pipeline currently expects
   that file to look when it picks back up.
2. Find any existing natural-language-correction parsing already in the codebase —
   the prior investigation mentioned _parse_nl_corrections in dual_osm.py handling
   things like "4 lanes not 5" for cross-section fields. Check whether that function
   (or something like it) is reusable here, or whether identified-issues corrections
   need different parsing because they're add/edit/delete operations on a list of
   findings rather than single-field corrections.

Report back, then implement:

GOAL: At the identified-issues HITL pause point, instead of (or in addition to,
your call based on what's cleanest) writing/expecting a hand-edited JSON file:
1. Prompt the user in the notebook for a single freeform text note describing what
   they want changed — e.g. "add the need for a roundabout, also fix the crosswalk
   finding — there's already a crosswalk there." Use a blocking input() (or whatever
   the existing file-based HITL pause mechanism uses for consistency — match the
   existing pattern, don't introduce a third different pause style).
2. Send that freeform note, plus the current in-memory identified-issues list (with
   stable IDs per issue if they don't already have them — add simple ones if needed),
   to the LLM with a prompt instructing it to return STRUCTURED add/edit/delete
   operations only — e.g. a small JSON list of {"op": "add"|"edit"|"delete",
   "id": ..., "fields": {...}} — not a full rewritten issues list. Constrain the
   output format tightly enough that you can parse it reliably (use the same
   structured-output discipline as elsewhere in this codebase — check how interventions
   or other structured LLM outputs are currently parsed/validated, and follow the same
   pattern).
3. Apply the parsed operations to the in-memory identified-issues list:
   - "add": append a new issue with the given fields
   - "edit": find the issue by id and update only the specified fields, leaving
     everything else on that issue untouched
   - "delete": remove the issue by id
   Validate each operation before applying it (e.g. an "edit"/"delete" referencing a
   nonexistent id should be reported as a warning, not silently dropped or crashed on).
4. Pretty-print the resulting fixed identified-issues list directly in the notebook
   cell output (a clean readable table or formatted list, not raw JSON) so the human
   can visually confirm the corrections landed before the pipeline resumes. No separate
   file write is required for this step — keep it in-memory — UNLESS the existing
   resume_pipeline mechanism specifically requires a file on disk to resume correctly,
   in which case write the corrected in-memory list back to whatever file path
   resume_pipeline already expects, so the rest of the pipeline doesn't need to change.
5. Make sure this correction is fully visible downstream — i.e. confirm that whatever
   reads identified issues after this point (report generation, persona evaluation if
   it references identified issues) sees the corrected list, not a stale pre-correction
   copy. This is the same class of bug Session B fixed for cross-section corrections —
   don't reintroduce a parallel "corrected in one place, read from another" split here.

EDGE CASES to handle explicitly:
- What happens if the user just presses Enter with no note (should mean "no changes,
  proceed as-is" — confirm this matches existing behavior elsewhere in the HITL flow).
- What happens if the LLM returns an operation that doesn't parse cleanly (warn and
  skip that operation, don't crash the whole pipeline run).
- What happens if the user's note references something ambiguous (e.g. "fix the
  crosswalk finding" when there are two crosswalk-related issues) — at minimum, log
  a warning showing which issue it matched and why, so a wrong match is visible to
  the user rather than silent.

VERIFY: simulate a note like "add the need for a roundabout, also fix the crosswalk
finding — there's already a crosswalk there" against a sample identified-issues list,
confirm it produces one add + one edit operation, applies cleanly, prints a readable
result, and that the correction survives into whatever later pipeline stage reads
identified issues next.