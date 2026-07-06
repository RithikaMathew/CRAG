"""Regression tests for concerns2.md fixes."""
import pytest


class TestHitlSanitization:
    def test_strip_hitl_correction_leaks(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent / "dual_report" / "helpers.py"
        spec = importlib.util.spec_from_file_location("report_helpers", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        strip = mod.strip_hitl_correction_leaks

        raw = (
            "[HITL CORRECTION — AUTHORITATIVE] your calculation is wrong Total right-of-way width: is 80 feet not 70\n\n"
            "Vision body text about the corridor.\n\n"
            "[USER CORRECTION] your calculation is wrong"
        )
        cleaned = strip(raw)
        assert "your calculation is wrong" not in cleaned
        assert "Vision body text" in cleaned


class TestNlCrossSectionParser:
    def test_parses_bulleted_prose_geometry(self):
        from dual_osm import parse_nl_cross_section_geometry

        note = """
        Total right-of-way width: 80 ft
        - Left Sidewalk 6 ft
        - Left Parking 8 ft
        - Travel Lane 10 ft
        - Travel Lane 10 ft
        - Travel Lane 10 ft
        - Travel Lane 10 ft
        - Right Parking 8 ft
        - Right Sidewalk 6 ft
        """
        result = parse_nl_cross_section_geometry(note)
        assert result and result.get("elements")
        assert len(result["elements"]) >= 6
        assert result.get("lane_count") == 4
        # Parser sums element widths; stated total used when within tolerance.
        assert result["confirmed_row_ft"] > 0

    def test_infers_lane_count(self):
        from dual_osm import parse_nl_cross_section_geometry

        note = "sidewalk 5 ft\nlane 10 ft\nlane 10 ft\nlane 10 ft\nsidewalk 5 ft"
        result = parse_nl_cross_section_geometry(note)
        assert result.get("lane_count") == 3

    def test_parses_row_and_lane_count_correction(self):
        from dual_osm import _parse_nl_corrections, apply_hitl_corrections

        base = {
            "elements": [
                {"label": "Left Sidewalk", "width_ft": 11.0},
                {"label": "Travel Lane 1", "width_ft": 10.5},
                {"label": "Travel Lane 2", "width_ft": 10.5},
                {"label": "Right Sidewalk", "width_ft": 11.0},
            ]
        }
        osm = {"lane_count": "2"}
        corrections = _parse_nl_corrections(
            "Total ROW 80 ft. Parking 8 ft. 4 travel lanes. Sidewalk 11 ft."
        )
        assert corrections["row_ft"] == "80.0"
        assert corrections["lanes"] == "4"
        out = apply_hitl_corrections(base, osm, corrections)
        assert out["lane_count"] == 4
        assert osm["lane_count"] == "4"
        assert abs(out["confirmed_row_ft"] - 80.0) < 0.1

    def test_vision_parser_expands_multiplied_lanes(self):
        from dual_osm import parse_cross_section_from_vision

        vision = """
        [CROSS-SECTION EXTRACTION — AUTHORITATIVE FOR LANE GEOMETRY & MEDIAN]
        Total right-of-way width: 80 ft
        sidewalk 11'
        parking 8'
        4 x 10.5' travel lanes
        parking 8'
        sidewalk 11'
        [NEXT SECTION]
        """
        result = parse_cross_section_from_vision(vision)
        assert result["lane_count"] == 4
        assert len(result["elements"]) == 8
        assert abs(result["confirmed_row_ft"] - 80.0) < 0.1

    def test_vision_parser_handles_markdown_bullets(self):
        from dual_osm import parse_cross_section_from_vision
        from dual_vision import SAMPLE_VISION

        result = parse_cross_section_from_vision(SAMPLE_VISION)
        assert len(result["elements"]) == 8
        assert result["lane_count"] == 4
        assert abs(result["confirmed_row_ft"] - 80.0) < 0.1
        labels = [e["label"] for e in result["elements"]]
        assert labels[0].startswith("Left Sidewalk")
        assert labels[-1].startswith("Right Sidewalk")
        assert sum(1 for lb in labels if "Travel Lane" in lb) == 4

    def test_standalone_width_list_hitl_input(self):
        from dual_osm import parse_nl_cross_section_geometry

        note = """Total ROW = 80'
11'
8'
10.5'
10.5'
10.5'
10.5'
8'
11'"""
        result = parse_nl_cross_section_geometry(note)
        assert result and len(result["elements"]) == 8
        assert result["confirmed_row_ft"] == 80.0
        lanes = [e for e in result["elements"] if "Travel Lane" in e["label"]]
        assert len(lanes) == 4
        assert all(e["width_ft"] == 10.5 for e in lanes)
        assert any("Parking" in e["label"] for e in result["elements"])

    def test_lane_width_regex_does_not_cross_lines(self):
        from dual_osm import _parse_nl_corrections

        text = "Parking 8'\n10.5'\n10.5'\n4 travel lanes"
        corrections = _parse_nl_corrections(text)
        assert corrections.get("parking") == "8"
        assert corrections.get("lane_width") != "8"
        assert corrections.get("lanes") == "4"

    def test_apply_hitl_preserves_vision_lane_count_over_osm(self):
        from dual_osm import apply_hitl_corrections

        base = {
            "elements": [
                {"label": "Left Sidewalk", "width_ft": 11.0},
                {"label": "Left Parking", "width_ft": 8.0},
                {"label": "Travel Lane 1", "width_ft": 10.5},
                {"label": "Travel Lane 2", "width_ft": 10.5},
                {"label": "Travel Lane 3", "width_ft": 10.5},
                {"label": "Travel Lane 4", "width_ft": 10.5},
                {"label": "Right Parking", "width_ft": 8.0},
                {"label": "Right Sidewalk", "width_ft": 11.0},
            ]
        }
        osm = {"lane_count": "2"}
        out = apply_hitl_corrections(base, osm, {"row_ft": "80"})
        assert out["lane_count"] == 4
        assert any("Parking" in e["label"] for e in out["elements"])
        assert abs(out["confirmed_row_ft"] - 80.0) < 0.1
        lanes = [e for e in out["elements"] if "Travel Lane" in e["label"]]
        assert all(e["width_ft"] == 10.5 for e in lanes)


class TestIssueConflictFilter:
    def test_downgrades_two_way_finding_on_confirmed_oneway(self):
        from dual_hitl_issues import filter_issues_against_confirmed_facts

        issues = [{
            "title": "Bidirectional traffic assumed",
            "body": "Lanes in each direction create crossing conflicts.",
            "category": "street_operations",
            "confidence": "Confirmed · GSV",
        }]
        out = filter_issues_against_confirmed_facts(
            issues, {"oneway": True}, {"oneway": "yes"},
        )
        assert "SPECULATIVE" in out[0]["confidence"]

    def test_suppresses_wrong_way_on_confirmed_oneway(self):
        from dual_hitl_issues import filter_issues_against_confirmed_facts

        issues = [{
            "title": "Wrong-way driving observed",
            "body": "A vehicle appears to be traveling wrong-way against traffic flow.",
            "category": "street_operations",
            "confidence": "Confirmed · GSV",
        }]
        out = filter_issues_against_confirmed_facts(
            issues, {"oneway": True}, {"oneway": "yes"},
        )
        assert out == []


class TestConcerns2Filters:
    def test_filters_minor_pavement_issues(self):
        from dual_hitl_issues import filter_minor_pavement_issues

        issues = [
            {"title": "Small cracks in asphalt", "body": "Minor surface wear visible."},
            {"title": "No sidewalk buffer", "body": "Pedestrians walk next to traffic."},
        ]
        out = filter_minor_pavement_issues(issues)
        assert len(out) == 1
        assert "sidewalk" in out[0]["title"].lower()

    def test_extracts_vision_uncertainty_questions(self):
        from dual_hitl_issues import extract_vision_uncertainty_questions

        vision = (
            "Two travel lanes are visible. Curb ramps are not visible in this image. "
            "Crosswalk markings are unclear from the angle provided."
        )
        qs = extract_vision_uncertainty_questions(vision)
        assert qs
        assert any("curb ramp" in q.lower() or "crosswalk" in q.lower() for q in qs)

    def test_respects_user_affirmation_corrections(self):
        from dual_hitl_issues import apply_user_affirmation_to_issues

        issues = [{
            "title": "Unmarked crosswalks",
            "body": "Crosswalks lack visible markings.",
            "category": "pedestrian_safety",
        }]
        out = apply_user_affirmation_to_issues("there are crosswalks here", issues)
        assert out == []

    def test_separates_speculative_issues(self):
        from dual_hitl_issues import separate_speculative_issues

        issues = [
            {"title": "Confirmed gap", "body": "Sidewalk ends abruptly.", "confidence": "Confirmed · GSV"},
            {"title": "Maybe missing ramp", "body": "Ramp not visible.", "confidence": "Speculative · needs user confirm"},
        ]
        confirmed, pending = separate_speculative_issues(issues)
        assert len(confirmed) == 1
        assert len(pending) == 1

    def test_reconciles_install_interventions_when_feature_affirmed(self):
        from dual_hitl_issues import reconcile_interventions_after_issues_review

        ivs = [{
            "title": "Install marked crosswalks",
            "description": "Add new crosswalk markings at the intersection.",
        }]
        memory = ["User confirmed during issues review: there are crosswalks here"]
        out, warns = reconcile_interventions_after_issues_review(ivs, [], memory)
        assert "Upgrade existing" in out[0]["title"]
        assert warns

    def test_issue_review_recognizes_geometry_note(self):
        from dual_hitl_issues import looks_like_geometry_correction

        assert looks_like_geometry_correction(
            "Total ROW 80 ft, 4 travel lanes, parking 8 ft, sidewalk 11 ft"
        )
        assert not looks_like_geometry_correction(
            "Delete the crosswalk issue because there is already a crosswalk"
        )


class TestRecommendationGates:
    def test_recommendation_tracks_exclude_infeasible_and_skeptic_blocked(self):
        import os
        os.environ["CRAG_ROOT"] = "."
        from dual_agents.recommendation_tracks import build_recommendation_tracks

        alternatives = [
            {
                "name": "Bad ROW",
                "row_infeasible": True,
                "cross_section": [{"label": "Travel Lane 1", "width_m": 3.2}],
                "interventions": [],
            },
            {
                "name": "Blocked",
                "skeptic_blocked": True,
                "cross_section": [{"label": "Travel Lane 1", "width_m": 3.2}],
                "interventions": [],
            },
            {
                "name": "Eligible",
                "cross_section": [
                    {"label": "Travel Lane 1", "width_m": 3.2},
                    {"label": "Sidewalk", "width_m": 2.0},
                ],
                "interventions": [{"track": "compliance", "title": "Eligible"}],
                "persona_evaluations": {
                    "Pedestrian": {
                        "proposed_willingness": "I would use this improved street.",
                        "key_concern": "Keep sidewalk continuous.",
                    }
                },
            },
        ]
        result = build_recommendation_tracks(alternatives)
        selected = {t["alternative_name"] for t in result["tracks"]}
        assert selected == {"Eligible"}
        assert result["recommended_alternative_index"] == 2


class TestSpecialistCaching:
    def test_specialist_cache_key_is_stable_for_same_content(self):
        import os
        os.environ["CRAG_ROOT"] = "."
        from dual_agents.specialist import _stable_specialist_cache_key

        ivs_a = [{"id": 1, "title": "A", "description": "B", "track": "compliance"}]
        ivs_b = [{"track": "compliance", "description": "B", "title": "A", "id": 1}]
        key_a = _stable_specialist_cache_key(
            "pedestrian", ivs_a, "vision", "typology", "query",
            correction_memory=["fact"],
        )
        key_b = _stable_specialist_cache_key(
            "pedestrian", ivs_b, "vision", "typology", "query",
            correction_memory=["fact"],
        )
        assert key_a == key_b


class TestHitlGapPropagation:
    def test_filter_gap_queries_suppresses_crosswalk_absence_after_affirmation(self):
        from dual_hitl_issues import filter_gap_queries_against_hitl

        queries = [
            "absent crosswalk markings MUTCD 3B.18 high-visibility treatment",
            "missing sidewalk buffer pedestrian safety",
        ]
        memory = ["User confirmed during issues review: there is a crosswalk here"]
        out = filter_gap_queries_against_hitl(queries, correction_memory=memory)
        assert len(out) == 1
        assert "sidewalk" in out[0].lower()

    def test_build_hitl_exclusion_block_merges_vision_and_memory(self):
        from dual_hitl_issues import build_hitl_exclusion_block

        vision = (
            "[HITL CORRECTION — AUTHORITATIVE] There is a crosswalk.\n\n"
            "Vision body about the corridor."
        )
        block = build_hitl_exclusion_block(
            vision,
            correction_memory=["User confirmed during issues review: curb ramps exist"],
        )
        assert "crosswalk" in block.lower()
        assert "curb ramps" in block.lower()


class TestIdentifiedIssuesHitlGate:
    def _load_hitl_helper_funcs(self):
        from pathlib import Path

        source = (Path(__file__).resolve().parent / "dual_pipeline" / "hitl_helpers.py").read_text(
            encoding="utf-8"
        )
        start = source.index("def _normalize_next_nodes")
        end = source.index("\ndef _state_updates_from_node_result")
        ns: dict = {"Optional": __import__("typing").Optional}
        exec(source[start:end], ns)
        start2 = source.index("def pending_hitl_stage")
        end2 = source.index("\ndef stream_graph")
        exec(source[start2:end2], ns)
        return ns

    def test_pending_stage_detects_identified_issues_interrupt(self):
        ns = self._load_hitl_helper_funcs()

        class _Snap:
            next = ("identified_issues_hitl",)

        class _Graph:
            def get_state(self, config):
                return _Snap()

        assert ns["pending_hitl_stage"](_Graph(), {}) == "identified_issues"

    def test_interactive_review_resets_stale_approved_flag(self):
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent / "dual_pipeline" / "hitl_helpers.py"
        ).read_text(encoding="utf-8")
        assert (
            'pipeline_graph.update_state(config, {"identified_issues_approved": False})'
            in source
        )


class TestRowValidationPolicy:
    def test_clamp_enforces_minimums_but_never_gates_on_row(self):
        """_repair_xs_to_row (proportional repair-to-budget) is gone; feasibility.py's
        docstring now states ROW budget enforcement — rescaling, reclaiming, targeted
        repair, regen gating — has been removed entirely. What's left is: (1) clamp
        widths up to hard design-standard minimums, (2) never gate on ROW. This test
        checks both halves of that policy against the real current function."""
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent / "dual_agents" / "feasibility.py"
        source = path.read_text(encoding="utf-8")
        start = source.index("_MEDIAN_REFUGE_PATTERN =")
        end = source.index("\ndef _xs_width_m")
        ns: dict = {
            "re": __import__("re"),
            "copy": __import__("copy"),
            "Optional": __import__("typing").Optional,
            "List": __import__("typing").List,
            "Dict": __import__("typing").Dict,
            "Any": __import__("typing").Any,
        }
        exec(source[start:end], ns)
        clamp = ns["_clamp_normalize_and_check_feasibility"]

        # Below-minimum bike lane gets clamped up; untouched widths pass through.
        next_ivs = [{
            "title": "Add protected bike lane",
            "before_after_widths": [
                {"label": "Protected Bike Lane", "width_m": 1.0},  # below 1.52m floor
                {"label": "Travel Lane 1", "width_m": 4.5},
            ],
        }]
        ivs_out, feasible, reason, meta = clamp(next_ivs, {}, False, 20.0)
        assert feasible is True and reason is None
        assert ivs_out[0]["before_after_widths"][0]["width_m"] == 1.52
        assert ivs_out[0]["before_after_widths"][1]["width_m"] == 4.5

        # Grossly over any reasonable ROW budget — still reported feasible, still
        # left untouched. There is no repair/reject path left for ROW overage.
        oversized_ivs = [{
            "title": "Way oversized lane",
            "before_after_widths": [{"label": "Travel Lane 1", "width_m": 50.0}],
        }]
        _, feasible2, reason2, _ = clamp(oversized_ivs, {}, False, 20.0)
        assert feasible2 is True and reason2 is None
        assert oversized_ivs[0]["before_after_widths"][0]["width_m"] == 50.0


class TestSupervisorGranularRetry:
    def _load_supervisor_helpers(self):
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent / "dual_pipeline" / "persona_nodes.py"
        ).read_text(encoding="utf-8")
        start = source.index("_PERSONA_FAILURE_MARKERS = (")
        end = source.index("\ndef node_supervisor")
        ns: dict = {"PipelineState": dict, "os": __import__("os")}
        exec(source[start:end], ns)
        return ns

    def test_classify_persona_only_when_fields_fail_in_isolation(self):
        ns = self._load_supervisor_helpers()
        classify = ns["_classify_supervisor_retry"]
        state = {
            "persona_evaluations": {
                "Cyclist": {
                    "current_safety": "Not assessed (error).",
                    "key_concern": "Error: parse",
                    "recommendation": "",
                }
            },
            "persona_evaluations_by_tier": {},
            "design_alternatives": [{"row_infeasible": False}],
            "interventions": [],
            "specialist_outputs": [{"agent_id": "bike", "relevance": "primary", "objections": ["ok"]}],
            "router_result": {"agents": ["bike"]},
        }
        assert classify(state) == "retry_persona"

    def test_classify_content_only_escalates_never_redoes_alternatives(self):
        """Content-only failure (persona dissatisfaction / skeptic_blocked) must NOT
        trigger a full 5-round alternatives regeneration. Per the documented flow rule
        ('if something fails DO NOT REDO alternative generation since wastes tokens'),
        the classifier now returns 'escalate' — the supervisor records the concern in
        known_gaps and proceeds. retry_alternatives is retired entirely."""
        ns = self._load_supervisor_helpers()
        classify = ns["_classify_supervisor_retry"]
        state = {
            "persona_evaluations": {
                "Cyclist": {
                    "current_safety": "The sidewalk is narrow but usable.",
                    "current_comfort": "Comfort is moderate for cyclists.",
                    "current_willingness": "I would use this corridor cautiously.",
                    "proposed_safety": "Protected bike lanes improve perceived safety.",
                    "proposed_comfort": "Separated facilities feel much better.",
                    "proposed_willingness": "I would ride here daily with protection.",
                    # Genuine, non-generic dissatisfaction -> content domain active.
                    "key_concern": "The proposal still leaves cyclists exposed at the two "
                                   "unsignalized driveway crossings on the east side.",
                    "recommendation": "Add crossing protection at the driveways.",
                }
            },
            "design_alternatives": [{"skeptic_blocked": False}],
            "interventions": [],
            "specialist_outputs": [{"agent_id": "bike", "relevance": "primary", "objections": ["ok"]}],
            "router_result": {"agents": ["bike"]},
        }
        result = classify(state)
        assert result == "escalate"
        assert result != "retry_alternatives"

    def test_classify_multiple_domains_never_returns_retry_alternatives(self):
        """When specialist + content both fail, the classifier picks the cheap,
        targeted specialist retry — never the retired full-alternatives redo."""
        ns = self._load_supervisor_helpers()
        classify = ns["_classify_supervisor_retry"]
        state = {
            "persona_evaluations": {
                "Cyclist": {
                    "key_concern": "The design still ignores high-speed turning conflicts at the corner.",
                    "recommendation": "Add curb extensions and tighten corner radii.",
                }
            },
            "design_alternatives": [{"skeptic_blocked": False}],
            "interventions": [],
            "specialist_outputs": [],   # router expects an agent -> specialist domain fails
            "router_result": {"agents": ["bike"]},
        }
        result = classify(state)
        assert result == "retry_specialist"
        assert result != "retry_alternatives"

    def test_validation_warnings_alone_do_not_fail_persona_fields(self):
        """Issue 2 core: a persona whose fields were gracefully recovered (fallback
        filler / sanitization) carries validation_warnings but has usable narrative
        text. That must NOT mark the persona_fields domain as failed, which previously
        forced an expensive full alternatives redo on nearly every run."""
        ns = self._load_supervisor_helpers()
        persona_fields_failed = ns["_persona_fields_failed"]
        state = {
            "persona_evaluations": {
                "Freight_Driver": {
                    "current_safety": "As a freight driver, the lanes feel tight for my rig today.",
                    "current_comfort": "Turning at the corner is stressful in current conditions.",
                    "current_willingness": "I use this route but stay alert.",
                    "proposed_safety": "Wider effective lanes would ease my turns.",
                    "proposed_comfort": "A dedicated loading zone would help.",
                    "proposed_willingness": "I would prefer this corridor after changes.",
                    "key_concern": "Loading access disappears at peak hours for my deliveries.",
                    "recommendation": "Preserve a loading zone near the businesses.",
                    "validation_warnings": ["current_safety: grammatical fragment replaced"],
                }
            },
            "persona_evaluations_by_tier": {},
        }
        assert persona_fields_failed(state) is False


class TestEvidenceConfidenceAndRowFeedback:
    def test_apply_evidence_confidence_downgrades_hedged_absence(self):
        from dual_hitl_issues import apply_evidence_confidence_to_interventions

        ivs = [{
            "id": 1,
            "title": "Missing crosswalk markings",
            "description": "No marked crosswalk visible at the intersection.",
            "track": "compliance",
            "image_evidence": "Crosswalk not clearly visible from this angle.",
        }]
        out = apply_evidence_confidence_to_interventions(ivs)
        assert out[0]["track"] == "probable"
        assert out[0]["title"].startswith("[Cannot determine]")

class TestConcerns2PipelineFixes:
    def test_policy_fingerprint_distinguishes_bike_vs_vehicle(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent / "dual_agents" / "loop.py"
        source = path.read_text(encoding="utf-8")
        start = source.index("def _policy_fingerprint")
        end = source.index("\ndef _init_loop_variables")
        ns: dict = {}
        exec(source[start:end], ns)
        _policy_fingerprint = ns["_policy_fingerprint"]

        bike_alt = {
            "cross_section": [
                {"label": "Left Sidewalk", "width_ft": 11.0},
                {"label": "Left Bike Lane", "width_ft": 6.0},
                {"label": "Travel Lane 1", "width_ft": 10.0},
                {"label": "Right Sidewalk", "width_ft": 11.0},
            ],
            "interventions": [{"title": "Install protected bike lane"}],
        }
        vehicle_alt = {
            "cross_section": [
                {"label": "Left Sidewalk", "width_ft": 11.0},
                {"label": "Travel Lane 1", "width_ft": 12.0},
                {"label": "Travel Lane 2", "width_ft": 12.0},
                {"label": "Right Sidewalk", "width_ft": 11.0},
            ],
            "interventions": [{"title": "Resurface pavement quality"}],
        }
        assert _policy_fingerprint(bike_alt) != _policy_fingerprint(vehicle_alt)
        assert _policy_fingerprint(bike_alt)[2] == "bike_facility"

    def test_clean_persona_field_strips_hitl_noise(self):
        import importlib.util
        from pathlib import Path

        path = Path(__file__).resolve().parent / "dual_report" / "helpers.py"
        spec = importlib.util.spec_from_file_location("report_helpers", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        clean_persona_field = mod.clean_persona_field

        raw = (
            "there is a crosswalk "
            "====================================================================\n"
            "VISION REVIEW — CONF"
        )
        cleaned = clean_persona_field(raw)
        assert "===" not in cleaned
        assert "VISION REVIEW" not in cleaned
        assert "crosswalk" in cleaned

    def test_first_person_wrap_reframes_imperative(self):
        import re
        from pathlib import Path

        path = Path(__file__).resolve().parent / "dual_pipeline" / "alternatives_nodes.py"
        source = path.read_text(encoding="utf-8")
        start = source.index("_IMPERATIVE_VERBS =")
        end = source.index("\ndef _extract_alt_cross_section")
        ns: dict = {"re": re}
        exec(source[start:end], ns)
        out = ns["_first_person_wrap"](
            "The current design makes it uncomfortable because",
            "Implement a road diet to narrow travel lanes.",
        )
        assert "the street needs work to" in out.lower()
        assert "implement" in out.lower()


class TestPersonaEvaluator:
    def test_evaluate_persona_holistic_no_interventions(self, monkeypatch):
        import json
        from unittest.mock import MagicMock
        import dual_core
        from dual_persona_eval.evaluator import evaluate_persona_holistic

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "Driver": {
                "current_safety": "I feel relatively safe driving here, but the lanes are narrow and bad.",
                "current_comfort": "The ride is bumpy and uncomfortable at this location.",
                "current_willingness": "I am willing to drive here because there is no other route.",
                "key_concern": "The lack of visible lane markings is a safety issue.",
                "recommendation": "Repaint the lanes to make it safer for everyone."
            }
        })
        
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        import dual_persona_eval.evaluator
        monkeypatch.setattr(dual_persona_eval.evaluator, "llm", mock_llm)

        persona_info = {
            "profile": "A regular driver who commutes daily.",
            "voice": "Direct and practical.",
            "big_five": {"agreeableness": 5, "neuroticism": 4},
            "blind_spot": "None",
            "standards": ["MUTCD"]
        }

        res = evaluate_persona_holistic(
            persona_name="Driver",
            persona_info=persona_info,
            interventions=[],
            context_text="Some standards context.",
            vision_desc="Two lanes road with some trees.",
            query="Evaluate the street.",
            no_interventions=True
        )

        assert "current_safety" in res
        assert "current_comfort" in res
        assert "current_willingness" in res
        assert "key_concern" in res
        assert "recommendation" in res
        assert "proposed_safety" not in res

    def test_evaluate_persona_holistic_with_interventions(self, monkeypatch):
        import json
        from unittest.mock import MagicMock
        import dual_core
        from dual_persona_eval.evaluator import evaluate_persona_holistic

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "Driver": {
                "current_safety": "I feel relatively safe driving here, but the lanes are narrow and bad.",
                "current_comfort": "The ride is bumpy and uncomfortable at this location.",
                "current_willingness": "I am willing to drive here because there is no other route.",
                "proposed_safety": "I feel much safer with the new lane width here.",
                "proposed_comfort": "The ride is much smoother now with the new paving.",
                "proposed_willingness": "I am very willing to drive here now with these lanes.",
                "key_concern": "The lack of visible lane markings is a safety issue.",
                "recommendation": "Repaint the lanes to make it safer for everyone."
            }
        })
        
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = mock_response
        import dual_persona_eval.evaluator
        monkeypatch.setattr(dual_persona_eval.evaluator, "llm", mock_llm)

        persona_info = {
            "profile": "A regular driver who commutes daily.",
            "voice": "Direct and practical.",
            "big_five": {"agreeableness": 5, "neuroticism": 4},
            "blind_spot": "None",
            "standards": ["MUTCD"]
        }

        interventions = [{"id": "iv-1", "track": "compliance", "title": "Repaint lines", "description": "Repaint lanes"}]

        res = evaluate_persona_holistic(
            persona_name="Driver",
            persona_info=persona_info,
            interventions=interventions,
            context_text="Some standards context.",
            vision_desc="Two lanes road with some trees.",
            query="Evaluate the street.",
            no_interventions=False
        )

        assert "current_safety" in res
        assert "proposed_safety" in res


class TestResumeIgnoresInitialState:
    """Verify that stream_until_done_or_pause drops initial_state when the graph
    is already paused at a checkpoint, preventing stale values (e.g. empty
    vision_desc) from overwriting HITL-corrected state."""

    def test_source_contains_paused_guard(self):
        """Static check: the guard clause must exist in the source."""
        from pathlib import Path

        source = (
            Path(__file__).resolve().parent / "dual_pipeline" / "hitl_helpers.py"
        ).read_text(encoding="utf-8")
        assert "initial_state and graph_is_paused(pipeline_graph, config)" in source, (
            "stream_until_done_or_pause must check graph_is_paused before using initial_state"
        )

    def test_stream_until_done_or_pause_ignores_initial_state_on_paused_graph(self):
        """Functional check: when the graph is paused, initial_state must NOT be
        forwarded as stream_input (it would overwrite checkpoint values)."""
        from pathlib import Path
        import os

        source = (
            Path(__file__).resolve().parent / "dual_pipeline" / "hitl_helpers.py"
        ).read_text(encoding="utf-8")

        # Extract graph_is_paused
        start_gip = source.index("def graph_is_paused")
        end_gip = source.index("\n\ndef pending_hitl_stage")
        # Extract stream_until_done_or_pause (last function in file)
        start_sudop = source.index("def stream_until_done_or_pause")

        ns = {
            "os": os,
            "Tuple": __import__("typing").Tuple,
            "Optional": __import__("typing").Optional,
            "HitlPipelinePause": type("HitlPipelinePause", (Exception,), {}),
        }

        exec(source[start_gip:end_gip], ns)
        exec(source[start_sudop:], ns)

        # --- Build mocks ---
        called_with_stream_input = []

        def mock_stream_or_pause(graph, stream_input, config):
            called_with_stream_input.append(stream_input)
            return [], None

        paused_calls = [True, False]  # first call: paused; second: done

        def mock_graph_is_paused(g, c):
            if paused_calls:
                return paused_calls.pop(0)
            return False

        # Inject mocks into the namespace so the exec'd code sees them
        ns["_stream_graph_or_pause"] = mock_stream_or_pause
        ns["graph_is_paused"] = mock_graph_is_paused

        completed, pause = ns["stream_until_done_or_pause"](
            pipeline_graph=object(),
            config={},
            initial_state={"vision_desc": "stale empty value"},
            phase_label="TEST",
        )

        assert completed is True
        assert pause is None
        # The key assertion: stream_input must be None (not the stale initial_state)
        assert called_with_stream_input[0] is None, (
            f"Expected stream_input=None when graph is paused, got {called_with_stream_input[0]!r}"
        )

class TestConcernsMdFixes:
    """Focused regression tests for the concerns.md fixes (Issues 1, 3, 4)."""

    def test_as_int_id_coerces_string_ids_without_crashing(self):
        """Issue 1: LLM-returned JSON may carry a string 'id' ('5'). Mixing it with
        int ids in max() raised TypeError ('>' not supported between 'str' and 'int'),
        silently killing persona refinement. _as_int_id coerces defensively."""
        from dual_persona_eval.evaluator import _as_int_id
        assert _as_int_id("5") == 5
        assert _as_int_id(5) == 5
        assert _as_int_id(None) == 0
        assert _as_int_id("not-a-number") == 0
        # The real failure mode: max() over a mixed str/int id set must not raise.
        interventions = [{"id": 1}, {"id": "2"}, {"id": 3}]
        next_id = max((_as_int_id(iv.get("id", 0)) for iv in interventions), default=0) + 1
        assert next_id == 4

    def test_validation_as_int_id_matches(self):
        from dual_personas.validation import _as_int_id as _vid
        ivs = [{"id": 1}, {"id": "4"}]
        assert max((_vid(x.get("id")) for x in ivs), default=0) == 4

    def test_sorted_interventions_with_mixed_ids_does_not_crash(self):
        """concerns2.md: roadway_engineer_consensus / builder sort interventions by
        (track_rank, id). A string 'id' from the refinement/LLM path raised
        TypeError: '<' not supported between 'str' and 'int' in node_architect,
        crashing the whole pipeline right before the report. _as_int_id makes the
        sort key total-orderable."""
        from dual_persona_eval.helpers import _as_int_id
        _track_rank = {"compliance": 0, "innovation": 1, "probable": 2}
        interventions = [
            {"id": 3, "track": "compliance"},
            {"id": "6", "track": "innovation"},   # string id from refinement gap-add
            {"id": 7, "track": "innovation"},
            {"id": "gemini-concept-r2", "track": "innovation"},  # non-numeric id
        ]
        ordered = sorted(
            interventions,
            key=lambda iv: (_track_rank.get((iv.get("track") or "").lower(), 3),
                            _as_int_id(iv.get("id", 0))),
        )
        assert [iv["id"] for iv in ordered] == [3, "gemini-concept-r2", "6", 7]

    def test_current_field_accepts_descriptive_geometry(self):
        """Issue 3: bare adjectives/intransitive descriptions of EXISTING geometry
        must be accepted in current_* fields (freight/older-adult personas describe
        today's street this way), while genuine proposed-action verbs are rejected."""
        from dual_persona_eval.helpers import _field_leaks_interventions
        iv_words = {"protected", "bike", "lane", "median", "buffer"}
        iv_titles = ["Install protected bike lane"]

        # ✓ current-state descriptions — must NOT be flagged
        for ok in (
            "The lanes are too narrow for my truck today.",
            "The path narrows to under 4 ft where the pole sits.",
            "There is no median, so I'm stranded mid-crossing.",
            "The sidewalk is barely wide enough for my wheelchair.",
        ):
            assert _field_leaks_interventions(
                ok, iv_words, iv_titles, field_name="current_comfort"
            ) is None, f"false positive on: {ok!r}"

        # ✗ genuine proposed-action language — must still be flagged
        for bad in (
            "Narrowing the lanes would slow drivers down.",
            "Widening the sidewalk gives me room.",
            "Reduce the lanes to two and add a protected bike lane.",
        ):
            assert _field_leaks_interventions(
                bad, iv_words, iv_titles, field_name="current_safety"
            ) is not None, f"missed proposed-action leak on: {bad!r}"

    def test_forcing_questions_drop_hitl_contradiction(self):
        """Issue 4: a forcing question asserting absence of a HITL-confirmed feature
        is dropped by the deterministic backstop."""
        from dual_hitl_issues import filter_forcing_questions_against_hitl
        vision = "[HITL CORRECTION] There is a marked crosswalk at the mid-block segment."
        questions = [
            "Despite the presence of a crosswalk, there are no marked crosswalks visible mid-block?",
            "Where does the excess travel-lane width go given the posted speed?",
        ]
        kept = filter_forcing_questions_against_hitl(questions, vision_desc=vision)
        assert "excess travel-lane width" in " ".join(kept)
        assert not any("no marked crosswalks" in q for q in kept)
