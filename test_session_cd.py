"""Regression tests for Session C (recommendation tracks) and Session D (issues HITL)."""
import pytest


class TestRecommendationTracks:
    def _mod(self):
        try:
            import importlib
            return importlib.import_module("dual_agents.recommendation_tracks")
        except Exception as exc:
            pytest.skip(f"dual_agents.recommendation_tracks not importable: {exc}")

    def _sample_alts(self):
        return [
            {
                "name": "Parking Preserved",
                "cross_section": [
                    {"label": "Left Sidewalk", "width_ft": 6},
                    {"label": "Travel Lane 1", "width_ft": 10},
                    {"label": "Travel Lane 2", "width_ft": 10},
                    {"label": "Parking Lane", "width_ft": 8},
                    {"label": "Right Sidewalk", "width_ft": 6},
                ],
                "persona_evaluations": {
                    "Driver": {"proposed_willingness": "I would use this road comfortably."},
                    "Pedestrian": {"proposed_willingness": "Still concerned about narrow sidewalks."},
                },
                "rag_confidence": 0.8,
                "rag_sources": ["nacto.pdf"],
                "tradeoffs": "Less bike priority.",
            },
            {
                "name": "Bike Priority",
                "cross_section": [
                    {"label": "Left Sidewalk", "width_ft": 8},
                    {"label": "Bike Lane", "width_ft": 6},
                    {"label": "Travel Lane 1", "width_ft": 10},
                    {"label": "Travel Lane 2", "width_ft": 10},
                    {"label": "Right Sidewalk", "width_ft": 8},
                ],
                "persona_evaluations": {
                    "Cyclist": {"proposed_willingness": "Would use this corridor daily."},
                    "Driver": {"proposed_willingness": "Unlikely to be comfortable with less parking."},
                },
                "rag_confidence": 0.4,
                "tradeoffs": "Removes parking for bike facility.",
            },
            {
                "name": "Standards Baseline",
                "cross_section": [
                    {"label": "Left Sidewalk", "width_ft": 6},
                    {"label": "Travel Lane 1", "width_ft": 11},
                    {"label": "Travel Lane 2", "width_ft": 11},
                    {"label": "Right Sidewalk", "width_ft": 6},
                ],
                "persona_evaluations": {
                    "Pedestrian": {"proposed_willingness": "Moderately willing."},
                    "Driver": {"proposed_willingness": "Comfortable."},
                },
                "rag_confidence": 0.9,
                "rag_sources": ["mutcd.pdf", "aashto.pdf"],
            },
        ]

    def test_builds_three_tracks(self):
        rt = self._mod()
        result = rt.build_recommendation_tracks(self._sample_alts(), {})
        assert len(result["tracks"]) == 3
        keys = {t["key"] for t in result["tracks"]}
        assert keys == {"innovative", "balanced", "conventional"}

    def test_tracks_have_evidence_and_gives_up(self):
        rt = self._mod()
        result = rt.build_recommendation_tracks(self._sample_alts(), {})
        for t in result["tracks"]:
            assert t.get("gives_up")
            assert t.get("alternative_name")

    def test_markdown_includes_architect_lean(self):
        rt = self._mod()
        result = rt.build_recommendation_tracks(self._sample_alts(), {})
        md = rt.format_recommendation_tracks_markdown(result)
        assert "Architect's Lean" in md
        assert "INNOVATIVE" in md


class TestIdentifiedIssuesOps:
    def test_apply_add_and_edit(self):
        from dual_hitl_issues import apply_identified_issue_operations

        issues = [
            {"id": "issue-1", "title": "Missing crosswalk", "body": "No crosswalk visible.",
             "category": "pedestrian_safety", "confidence": "Confirmed · GSV"},
            {"id": "issue-2", "title": "Narrow sidewalk", "body": "Sidewalk under 5 ft.",
             "category": "accessibility", "confidence": "Confirmed · GSV"},
        ]
        ops = [
            {"op": "add", "fields": {
                "title": "Roundabout needed",
                "body": "Uncontrolled intersection warrants a roundabout.",
                "category": "street_operations",
            }},
            {"op": "edit", "id": "issue-1", "fields": {
                "body": "Crosswalk is present but faded — maintenance needed.",
            }, "match_reason": "crosswalk finding"},
        ]
        updated, warnings = apply_identified_issue_operations(issues, ops)
        assert not warnings
        assert len(updated) == 3
        titles = [u["title"] for u in updated]
        assert "Roundabout needed" in titles
        crosswalk = next(u for u in updated if "crosswalk" in u["title"].lower())
        assert "present" in crosswalk["body"].lower()

    def test_unknown_id_warns_not_crashes(self):
        from dual_hitl_issues import apply_identified_issue_operations

        issues = [{"id": "issue-1", "title": "A", "body": "B",
                   "category": "street_operations", "confidence": "x"}]
        updated, warnings = apply_identified_issue_operations(
            issues, [{"op": "delete", "id": "issue-99"}]
        )
        assert len(updated) == 1
        assert warnings


class TestPersonaEvaluationCurrent:
    def test_node_persona_evaluation_current_success(self, monkeypatch):
        pytest.importorskip("langgraph")
        from dual_pipeline.persona_nodes import node_persona_evaluation_current
        
        mock_evals = {
            "Driver": {
                "current_safety": "Good safety.",
                "current_comfort": "Good comfort.",
                "current_willingness": "Would use.",
                "key_concern": "None",
            }
        }
        
        called = 0
        def mock_run(*args, **kwargs):
            nonlocal called
            called += 1
            return mock_evals, [], []
            
        monkeypatch.setattr(
            "dual_pipeline.persona_nodes.run_persona_evaluation_with_negotiation",
            mock_run
        )
        
        state = {
            "active_personas": ["Driver"],
            "all_chunks": [],
            "identified_issues_approved": True,
        }
        
        res = node_persona_evaluation_current(state)
        assert called == 1
        assert res["persona_evaluations_current"] == mock_evals

    def test_node_persona_evaluation_current_all_fail_raises_runtime_error(self, monkeypatch):
        pytest.importorskip("langgraph")
        from dual_pipeline.persona_nodes import node_persona_evaluation_current
        
        mock_evals = {
            "Driver": {
                "current_safety": "Not assessed (error).",
                "current_comfort": "Not assessed (error).",
                "current_willingness": "Not assessed (error).",
                "key_concern": "Error: Timeout",
            }
        }
        
        called = 0
        def mock_run(*args, **kwargs):
            nonlocal called
            called += 1
            return mock_evals, [], []
            
        monkeypatch.setattr(
            "dual_pipeline.persona_nodes.run_persona_evaluation_with_negotiation",
            mock_run
        )
        
        state = {
            "active_personas": ["Driver"],
            "all_chunks": [],
            "identified_issues_approved": True,
        }
        
        with pytest.raises(RuntimeError, match="All 1 persona evaluations failed or crashed"):
            node_persona_evaluation_current(state)
        # Should try max_attempts = 2 times
        assert called == 2

    def test_node_persona_evaluation_current_partial_fail_warns_and_proceeds(self, monkeypatch):
        pytest.importorskip("langgraph")
        from dual_pipeline.persona_nodes import node_persona_evaluation_current
        
        mock_evals = {
            "Driver": {
                "current_safety": "Good safety.",
                "current_comfort": "Good comfort.",
                "current_willingness": "Would use.",
                "key_concern": "None",
            },
            "Cyclist": {
                "current_safety": "Not assessed (error).",
                "current_comfort": "Not assessed (error).",
                "current_willingness": "Not assessed (error).",
                "key_concern": "Error: API error",
            }
        }
        
        called = 0
        def mock_run(*args, **kwargs):
            nonlocal called
            called += 1
            return mock_evals, [], []
            
        monkeypatch.setattr(
            "dual_pipeline.persona_nodes.run_persona_evaluation_with_negotiation",
            mock_run
        )
        
        state = {
            "active_personas": ["Driver", "Cyclist"],
            "all_chunks": [],
            "identified_issues_approved": True,
        }
        
        res = node_persona_evaluation_current(state)
        assert called == 1
        assert res["persona_evaluations_current"] == mock_evals

