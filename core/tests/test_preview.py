"""
Tests for Goal Decomposition Preview.

Tests cover:
1. Schema validation (GoalPreview, NodePreview, EdgePreview, RiskFlag)
2. PreviewGenerator logic (prompt building, response parsing, validation)
3. Criteria coverage detection (auto-risk-flagging)
4. Edge case handling (empty goals, malformed LLM responses)
5. Display and serialization formats
"""

import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from framework.builder.preview import (
    EdgePreview,
    GoalPreview,
    NodePreview,
    PreviewGenerator,
    RiskFlag,
)
from framework.graph.goal import Constraint, Goal, SuccessCriterion


# === FIXTURES ===


def make_sample_goal(
    description: str = "Qualify inbound leads",
    criteria: list[dict] | None = None,
    constraints: list[dict] | None = None,
) -> Goal:
    """Create a sample Goal for testing."""
    if criteria is None:
        criteria = [
            {
                "id": "crit_score",
                "description": "All leads receive an ICP score",
                "metric": "llm_judge",
                "target": True,
            },
            {
                "id": "crit_route",
                "description": "Qualified leads routed to correct AE",
                "metric": "llm_judge",
                "target": True,
            },
        ]

    if constraints is None:
        constraints = [
            {
                "id": "const_cost",
                "description": "Must not exceed $0.50 per lead",
                "constraint_type": "hard",
                "category": "cost",
            },
        ]

    return Goal(
        id="test_goal",
        name="Test Goal",
        description=description,
        success_criteria=[SuccessCriterion(**c) for c in criteria],
        constraints=[Constraint(**c) for c in constraints],
    )


def make_sample_preview() -> GoalPreview:
    """Create a sample GoalPreview for testing."""
    return GoalPreview(
        goal_summary="Qualify inbound leads through enrichment and ICP scoring",
        proposed_nodes=[
            NodePreview(
                name="Lead Enrichment",
                node_type="llm_tool_use",
                purpose="Enrich lead data from external sources",
                estimated_tools=["web_search", "csv_tool"],
                estimated_llm_calls=1,
            ),
            NodePreview(
                name="ICP Scoring",
                node_type="llm_generate",
                purpose="Score leads against ICP criteria",
                estimated_tools=[],
                estimated_llm_calls=1,
            ),
            NodePreview(
                name="AE Router",
                node_type="router",
                purpose="Route qualified leads to the correct AE",
                estimated_tools=[],
                estimated_llm_calls=1,
            ),
        ],
        proposed_edges=[
            EdgePreview(
                source="Lead Enrichment",
                target="ICP Scoring",
                condition_type="on_success",
                routing_summary="Pass enriched data to scoring",
            ),
            EdgePreview(
                source="ICP Scoring",
                target="AE Router",
                condition_type="on_success",
                routing_summary="Route scored leads to AE assignment",
            ),
        ],
        estimated_complexity="simple",
        estimated_generation_cost="$0.02-$0.05",
        estimated_per_run_cost="$0.10-$0.20",
        risk_flags=[],
        suggested_refinements=["Consider adding explicit ICP definition to goal context"],
    )


# === SCHEMA TESTS ===


class TestNodePreview:
    def test_valid_creation(self):
        node = NodePreview(
            name="Lead Enrichment",
            node_type="llm_tool_use",
            purpose="Enrich lead data",
            estimated_tools=["web_search"],
            estimated_llm_calls=2,
        )
        assert node.name == "Lead Enrichment"
        assert node.node_type == "llm_tool_use"
        assert node.estimated_llm_calls == 2

    def test_default_values(self):
        node = NodePreview(
            name="Simple Node",
            node_type="function",
            purpose="Do something",
        )
        assert node.estimated_tools == []
        assert node.estimated_llm_calls == 1


class TestEdgePreview:
    def test_valid_creation(self):
        edge = EdgePreview(
            source="A",
            target="B",
            condition_type="on_success",
            routing_summary="Pass data from A to B",
        )
        assert edge.source == "A"
        assert edge.target == "B"


class TestRiskFlag:
    def test_valid_creation(self):
        flag = RiskFlag(
            severity="warning",
            message="No error handling detected",
            suggestion="Add on_failure edges",
        )
        assert flag.severity == "warning"


class TestGoalPreview:
    def test_node_count(self):
        preview = make_sample_preview()
        assert preview.node_count == 3

    def test_edge_count(self):
        preview = make_sample_preview()
        assert preview.edge_count == 2

    def test_json_serialization(self):
        preview = make_sample_preview()
        json_str = preview.model_dump_json(indent=2)
        parsed = json.loads(json_str)
        assert parsed["goal_summary"].startswith("Qualify")
        assert len(parsed["proposed_nodes"]) == 3

    def test_json_roundtrip(self):
        preview = make_sample_preview()
        json_str = preview.model_dump_json()
        restored = GoalPreview.model_validate_json(json_str)
        assert restored.goal_summary == preview.goal_summary
        assert len(restored.proposed_nodes) == len(preview.proposed_nodes)

    def test_display_output(self):
        preview = make_sample_preview()
        display = preview.to_display_str()
        assert "GOAL DECOMPOSITION PREVIEW" in display
        assert "Lead Enrichment" in display
        assert "ICP Scoring" in display
        assert "AE Router" in display
        assert "simple" in display


# === PREVIEW GENERATOR TESTS ===


class TestPreviewGenerator:
    @pytest.mark.asyncio
    async def test_generate_preview_success(self):
        """Test successful preview generation with mock LLM."""
        mock_llm = AsyncMock()
        sample_response = make_sample_preview().model_dump_json()
        mock_llm.generate.return_value = sample_response

        generator = PreviewGenerator(mock_llm)
        goal = make_sample_goal()

        preview = await generator.generate_preview(goal)

        assert preview.node_count == 3
        assert preview.edge_count == 2
        mock_llm.generate.assert_called_once()

    @pytest.mark.asyncio
    async def test_generate_preview_with_code_block(self):
        """Test that markdown code block wrappers are stripped."""
        mock_llm = AsyncMock()
        sample = make_sample_preview().model_dump_json()
        wrapped = f"```json\n{sample}\n```"
        mock_llm.generate.return_value = wrapped

        generator = PreviewGenerator(mock_llm)
        goal = make_sample_goal()

        preview = await generator.generate_preview(goal)

        assert preview.node_count == 3

    @pytest.mark.asyncio
    async def test_generate_preview_malformed_response(self):
        """Test graceful handling of malformed LLM response."""
        mock_llm = AsyncMock()
        mock_llm.generate.return_value = "This is not valid JSON at all"

        generator = PreviewGenerator(mock_llm)
        goal = make_sample_goal()

        preview = await generator.generate_preview(goal)

        # Should return a preview with error risk flag, not crash
        assert preview.node_count == 0
        assert len(preview.risk_flags) >= 1
        assert any("parsing error" in f.message.lower() for f in preview.risk_flags)

    def test_build_prompt(self):
        """Test that prompt includes goal context."""
        mock_llm = MagicMock()
        generator = PreviewGenerator(mock_llm)
        goal = make_sample_goal()

        prompt = generator._build_prompt(goal)

        assert "Qualify inbound leads" in prompt
        assert "ICP score" in prompt
        assert "routed to correct AE" in prompt


# === VALIDATION TESTS ===


class TestCriteriaCoverageDetection:
    def test_uncovered_criterion_flagged(self):
        """Test that uncovered success criteria get risk flags."""
        mock_llm = MagicMock()
        generator = PreviewGenerator(mock_llm)

        goal = make_sample_goal(
            criteria=[
                {
                    "id": "crit_enrich",
                    "description": "Lead data enriched from LinkedIn",
                    "metric": "llm_judge",
                    "target": True,
                },
                {
                    "id": "crit_notify",
                    "description": "Sales manager notified via Slack",
                    "metric": "llm_judge",
                    "target": True,
                },
            ]
        )

        # Preview only covers enrichment, not Slack notification
        preview = GoalPreview(
            goal_summary="Enrich leads",
            proposed_nodes=[
                NodePreview(
                    name="Data Enrichment",
                    node_type="llm_tool_use",
                    purpose="Enrich lead data from LinkedIn and other sources",
                    estimated_tools=["web_search"],
                ),
            ],
            proposed_edges=[],
            estimated_complexity="simple",
            estimated_generation_cost="$0.01",
            estimated_per_run_cost="$0.05",
        )

        enriched = generator._validate_and_enrich(preview, goal)

        # Should flag the uncovered Slack notification criterion
        criterion_flags = [
            f for f in enriched.risk_flags
            if "slack" in f.message.lower() or "notif" in f.message.lower()
        ]
        assert len(criterion_flags) >= 1

    def test_covered_criterion_not_flagged(self):
        """Test that covered criteria don't generate false warnings."""
        mock_llm = MagicMock()
        generator = PreviewGenerator(mock_llm)

        goal = make_sample_goal(
            criteria=[
                {
                    "id": "crit_score",
                    "description": "All leads receive an ICP score",
                    "metric": "llm_judge",
                    "target": True,
                },
            ]
        )

        preview = GoalPreview(
            goal_summary="Score leads",
            proposed_nodes=[
                NodePreview(
                    name="ICP Scoring",
                    node_type="llm_generate",
                    purpose="Score all leads against ICP criteria",
                ),
            ],
            proposed_edges=[],
            estimated_complexity="simple",
            estimated_generation_cost="$0.01",
            estimated_per_run_cost="$0.05",
        )

        enriched = generator._validate_and_enrich(preview, goal)

        # Should NOT flag the criterion as uncovered
        criterion_flags = [
            f for f in enriched.risk_flags if "success criterion" in f.message
        ]
        assert len(criterion_flags) == 0


class TestDisconnectedNodeDetection:
    def test_disconnected_node_flagged(self):
        """Test that disconnected nodes get risk flags."""
        mock_llm = MagicMock()
        generator = PreviewGenerator(mock_llm)

        goal = make_sample_goal()

        preview = GoalPreview(
            goal_summary="Test",
            proposed_nodes=[
                NodePreview(name="A", node_type="function", purpose="Do A"),
                NodePreview(name="B", node_type="function", purpose="Do B"),
                NodePreview(name="C", node_type="function", purpose="Do C"),  # disconnected
            ],
            proposed_edges=[
                EdgePreview(
                    source="A", target="B",
                    condition_type="always",
                    routing_summary="A to B",
                ),
            ],
            estimated_complexity="simple",
            estimated_generation_cost="$0.01",
            estimated_per_run_cost="$0.05",
        )

        enriched = generator._validate_and_enrich(preview, goal)

        disconnected_flags = [
            f for f in enriched.risk_flags if "disconnected" in f.message.lower()
        ]
        assert len(disconnected_flags) >= 1


class TestErrorHandlingDetection:
    def test_missing_error_handling_flagged(self):
        """Test that graphs without error handling get an info flag."""
        mock_llm = MagicMock()
        generator = PreviewGenerator(mock_llm)

        goal = make_sample_goal()

        preview = GoalPreview(
            goal_summary="Test",
            proposed_nodes=[
                NodePreview(name="A", node_type="llm_generate", purpose="Do A"),
                NodePreview(name="B", node_type="llm_generate", purpose="Do B"),
                NodePreview(name="C", node_type="llm_generate", purpose="Do C"),
            ],
            proposed_edges=[
                EdgePreview(source="A", target="B", condition_type="on_success", routing_summary="A to B"),
                EdgePreview(source="B", target="C", condition_type="on_success", routing_summary="B to C"),
            ],
            estimated_complexity="simple",
            estimated_generation_cost="$0.01",
            estimated_per_run_cost="$0.05",
        )

        enriched = generator._validate_and_enrich(preview, goal)

        error_flags = [
            f for f in enriched.risk_flags if "error handling" in f.message.lower()
        ]
        assert len(error_flags) >= 1


class TestComplexityAssessment:
    def test_simple(self):
        gen = PreviewGenerator.__new__(PreviewGenerator)
        assert gen._assess_complexity(2) == "simple"

    def test_moderate(self):
        gen = PreviewGenerator.__new__(PreviewGenerator)
        assert gen._assess_complexity(5) == "moderate"

    def test_complex(self):
        gen = PreviewGenerator.__new__(PreviewGenerator)
        assert gen._assess_complexity(10) == "complex"
