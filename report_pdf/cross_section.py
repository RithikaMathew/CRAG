import re

# ─────────────────────────────────────────────────────────────────────────
# Cross-section rendering removed (see CRAG Pipeline Change Plan §3).
#
# This module previously built a ReportLab `Drawing` (before/after bar
# chart) plus its full geometry-derivation pipeline: `_parse_lanes_from_vision`
# (LLM-based existing-geometry extraction), `_proposed_from_interventions`
# (existing -> proposed geometry diffing), `_assert_cross_section_row`
# (the 0.5 ft ROW-balance guard — this one was already caught by the
# try/except in `_draw_street_cross_section`, unlike its twin in
# `dual_report/schematic.py`), `_elements_to_segments`, and
# `_draw_street_cross_section` itself.
#
# All of that fed one thing: the PDF cross-section bar diagram. That
# diagram is being replaced by Gemini-generated cross-section images
# (Stage 10, `cross_section_render.py`) for the 3 shortlisted alternatives,
# so the whole derivation chain is dead weight now. Removed rather than
# stubbed, since every one of those functions had zero callers left once
# `_draw_street_cross_section` goes away (confirmed by grepping this file --
# see caveat below).
#
# _resolve_oneway removed: full-repo grep confirmed zero external callers
# (previously only this file and schematic.py had been checked). Corridor
# directionality is now sourced exclusively from dual_directionality.resolve_oneway()
# -- see audit P1 issue #6.