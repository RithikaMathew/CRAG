"""
tests/test_persona_validation.py — unit tests for persona-eval field cleaning.

Formerly test_row_regression.py. The ROW-gating tests (TestCorridorInvariants,
TestROWConservationUnit) were removed because they encoded the old hard-gate/
regenerate ROW contract (row_infeasible / _normalize_baw), which no longer
exists post ROW-removal-campaign: current alternatives generation uses a
validate-and-flag pass (row_flag / row_flag_reason in
dual_pipeline/alternatives_nodes.py) that never blocks selection or triggers
regeneration, so the old assertions ("must not be recommended", "must not
exceed ROW") no longer describe real pipeline behavior.

If/when Stage-10-adjacent ROW-flag behavior needs its own regression coverage,
write a new suite against the actual row_flag/row_flag_reason contract rather
than adapting this one — the semantics (flag vs. gate) are different enough
that adapting old assertions would just encode the wrong invariant.

Run with:  python3 -m pytest tests/test_persona_validation.py -v
"""

import os

# ── Allow import from the parent directory without installing the package ──────
current_dir = ""


class TestPersonaValidationUnit:

    def test_raw_correction_text_becomes_human_review_warning(self):
        """Raw HITL text should be removed without crashing persona evaluation."""
        import importlib.util
        val_path = os.path.join(current_dir, "dual_pipeline", "persona_validation.py")
        spec = importlib.util.spec_from_file_location("persona_validation_under_test", val_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        raw = "=== HITL correction === 2 lanes not 4"
        cleaned = mod._validate_persona_evals({
            "Cyclist": {
                "current_safety": raw,
                "proposed_safety": raw,
                "key_concern": raw,
                "recommendation": "",
                "objections": [raw],
                "edits": [],
            }
        }, vision_desc="Street image shows a corridor with lanes and sidewalks.")

        cyclist = cleaned["Cyclist"]
        assert "HITL correction" not in cyclist["key_concern"]
        assert "Human review required" in cyclist["key_concern"]
        assert "Human review required" in cyclist["recommendation"]
        assert cyclist.get("validation_warnings")