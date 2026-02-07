"""
Goal Decomposition Preview - See what Hive will build before it builds.

Generates a lightweight structural preview of the agent graph that would
be created for a given Goal, using a single cheap LLM call (not the full
multi-step builder workflow).

This addresses the trust barrier for first-time users: instead of going
from intent to implementation in one opaque jump, users see a structured
preview they can inspect, critique, and approve before committing to
full generation.

Product insight: Adding a step ACCELERATES time-to-value by eliminating
the "generate -> realize it's wrong -> delete -> re-describe -> re-generate"
cycle.
"""

import json
from typing import Any

from pydantic import BaseModel, Field

from framework.graph.goal import Goal, SuccessCriterion


class NodePreview(BaseModel):
    """
    Preview of a proposed node in the agent graph.

    Provides enough detail for a user to validate the decomposition
    without generating actual code.
    """

    name: str = Field(description="Descriptive node name (e.g., 'Lead Enrichment')")
    node_type: str = Field(
        description="Node type: 'llm_generate', 'llm_tool_use', 'router', 'function', 'hitl'"
    )
    purpose: str = Field(description="One-sentence description of what this node does")
    estimated_tools: list[str] = Field(
        default_factory=list,
        description="Tools this node would likely use (e.g., 'web_search', 'csv_tool')",
    )
    estimated_llm_calls: int = Field(
        default=1, ge=0, description="Rough estimate of LLM calls per execution"
    )

    model_config = {"extra": "allow"}


class EdgePreview(BaseModel):
    """
    Preview of a proposed edge (connection) between nodes.

    Shows routing logic so users can validate the flow.
    """

    source: str = Field(description="Source node name")
    target: str = Field(description="Target node name")
    condition_type: str = Field(
        description="Edge type: 'always', 'on_success', 'on_failure', 'conditional', 'llm_decide'"
    )
    routing_summary: str = Field(
        description="Human-readable routing logic (e.g., 'Route to AE if score > 70')"
    )

    model_config = {"extra": "allow"}


class RiskFlag(BaseModel):
    """
    A potential issue identified during preview generation.

    Risks are categorized as warnings (should address) or info (nice to know).
    Each includes a concrete suggestion for improvement.
    """

    severity: str = Field(description="'warning' or 'info'")
    message: str = Field(description="What the risk is")
    suggestion: str = Field(description="How to mitigate it")

    model_config = {"extra": "allow"}


class GoalPreview(BaseModel):
    """
    Complete preview of what the builder would generate.

    This is the user-facing artifact shown before full graph generation.
    It provides enough information for an informed approve/reject/edit decision.
    """

    goal_summary: str = Field(description="Restated goal in structured form")
    proposed_nodes: list[NodePreview] = Field(default_factory=list)
    proposed_edges: list[EdgePreview] = Field(default_factory=list)
    estimated_complexity: str = Field(
        description="Estimated complexity: 'simple' (1-3 nodes), 'moderate' (4-7), 'complex' (8+)"
    )
    estimated_generation_cost: str = Field(
        description="Estimated cost to generate the agent (e.g., '$0.02-$0.05')"
    )
    estimated_per_run_cost: str = Field(
        description="Estimated cost per agent execution (e.g., '$0.10-$0.30')"
    )
    risk_flags: list[RiskFlag] = Field(default_factory=list)
    suggested_refinements: list[str] = Field(
        default_factory=list,
        description="Suggestions for improving the goal definition",
    )

    model_config = {"extra": "allow"}

    @property
    def node_count(self) -> int:
        return len(self.proposed_nodes)

    @property
    def edge_count(self) -> int:
        return len(self.proposed_edges)

    def to_display_str(self) -> str:
        """Format the preview for terminal display."""
        lines = [
            f"{'=' * 60}",
            f"  GOAL DECOMPOSITION PREVIEW",
            f"{'=' * 60}",
            "",
            f"  Summary: {self.goal_summary}",
            f"  Complexity: {self.estimated_complexity}",
            f"  Est. generation cost: {self.estimated_generation_cost}",
            f"  Est. per-run cost: {self.estimated_per_run_cost}",
            "",
            f"  PROPOSED NODES ({self.node_count}):",
        ]

        for i, node in enumerate(self.proposed_nodes, 1):
            lines.append(f"    {i}. [{node.node_type}] {node.name}")
            lines.append(f"       Purpose: {node.purpose}")
            if node.estimated_tools:
                lines.append(f"       Tools: {', '.join(node.estimated_tools)}")
            lines.append(f"       Est. LLM calls: {node.estimated_llm_calls}")

        lines.append("")
        lines.append(f"  PROPOSED EDGES ({self.edge_count}):")

        for edge in self.proposed_edges:
            lines.append(f"    {edge.source} -> {edge.target}")
            lines.append(f"      Condition: [{edge.condition_type}] {edge.routing_summary}")

        if self.risk_flags:
            lines.append("")
            lines.append("  RISK FLAGS:")
            for flag in self.risk_flags:
                icon = "!!" if flag.severity == "warning" else "i"
                lines.append(f"    [{icon}] {flag.message}")
                lines.append(f"        -> {flag.suggestion}")

        if self.suggested_refinements:
            lines.append("")
            lines.append("  SUGGESTED REFINEMENTS:")
            for sug in self.suggested_refinements:
                lines.append(f"    * {sug}")

        lines.append("")
        lines.append(f"{'=' * 60}")

        return "\n".join(lines)


# === PREVIEW SYSTEM PROMPT ===

_PREVIEW_SYSTEM_PROMPT = """You are an agent architecture planner for the Aden Hive framework.

Given a goal description, success criteria, and constraints, propose a minimal
agent graph (nodes and edges) that would achieve the goal.

Be specific about:
- Node types (llm_generate, llm_tool_use, router, function, hitl)
- Tools each node would need
- Edge conditions and routing logic
- Potential risks in the design

Respond ONLY with valid JSON matching this schema:
{
  "goal_summary": "...",
  "proposed_nodes": [
    {
      "name": "...",
      "node_type": "llm_tool_use",
      "purpose": "...",
      "estimated_tools": ["tool_name"],
      "estimated_llm_calls": 1
    }
  ],
  "proposed_edges": [
    {
      "source": "...",
      "target": "...",
      "condition_type": "on_success",
      "routing_summary": "..."
    }
  ],
  "estimated_complexity": "moderate",
  "estimated_generation_cost": "$0.03-$0.08",
  "estimated_per_run_cost": "$0.10-$0.30",
  "risk_flags": [],
  "suggested_refinements": []
}"""


class PreviewGenerator:
    """
    Generates a lightweight preview of what the builder would create.

    Uses a SINGLE cheap LLM call to decompose the goal into a structural
    preview, then validates the preview against the goal's success criteria
    to auto-detect coverage gaps.

    This mirrors the HybridJudge pattern: do the cheap/fast thing first
    (structural preview), and only escalate to the expensive path (full
    graph generation) after user approval.

    Usage:
        generator = PreviewGenerator(llm_provider)
        preview = await generator.generate_preview(goal)
        print(preview.to_display_str())
        # User reviews...
        goal.approved_preview = preview.model_dump()
        # Pass to builder for constrained generation
    """

    def __init__(self, llm):
        """
        Initialize with an LLM provider.

        Args:
            llm: Any LLM provider that supports a generate/complete method.
                 Compatible with LiteLLM-based providers used throughout Hive.
        """
        self.llm = llm

    async def generate_preview(self, goal: Goal) -> GoalPreview:
        """
        Generate a preview using a single LLM call.

        Args:
            goal: The Goal to decompose into a preview.

        Returns:
            A GoalPreview with proposed nodes, edges, cost estimates, and risk flags.
        """
        prompt = self._build_prompt(goal)

        # Use a smaller/cheaper model for preview to minimize cost
        response = await self.llm.generate(
            system=_PREVIEW_SYSTEM_PROMPT,
            prompt=prompt,
        )

        preview = self._parse_response(response)
        preview = self._validate_and_enrich(preview, goal)

        return preview

    def _build_prompt(self, goal: Goal) -> str:
        """
        Build the preview prompt from goal data.

        Uses Goal.to_prompt_context() as the foundation, which provides
        a structured representation of the goal, criteria, and constraints.
        """
        # Use the existing to_prompt_context() method
        goal_context = goal.to_prompt_context()

        capabilities_text = ""
        if goal.required_capabilities:
            capabilities_text = (
                f"\n\nRequired capabilities: {', '.join(goal.required_capabilities)}"
            )

        return f"""{goal_context}{capabilities_text}

Based on this goal, propose an agent graph.

For each node:
- Choose the right type (llm_generate for text creation, llm_tool_use for tool operations, router for branching, function for deterministic logic, hitl for human review)
- List specific tools it would use
- Estimate LLM calls per execution

For each edge:
- Define the routing condition
- Explain the logic in plain language

Also identify:
- Risks (missing error handling, ambiguous criteria, uncovered success conditions)
- Suggestions to improve the goal definition
- Estimated complexity and costs

Prefer MINIMAL graphs - use the fewest nodes that achieve the goal."""

    def _parse_response(self, response: str) -> GoalPreview:
        """
        Parse LLM response into a GoalPreview.

        Handles common LLM formatting issues (markdown code blocks, extra text).
        """
        # Strip markdown code block wrappers if present
        text = response.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

        try:
            data = json.loads(text)
            return GoalPreview.model_validate(data)
        except (json.JSONDecodeError, Exception) as e:
            # If parsing fails, return a minimal preview with an error flag
            return GoalPreview(
                goal_summary="Preview generation encountered a parsing error",
                proposed_nodes=[],
                proposed_edges=[],
                estimated_complexity="unknown",
                estimated_generation_cost="unknown",
                estimated_per_run_cost="unknown",
                risk_flags=[
                    RiskFlag(
                        severity="warning",
                        message=f"Failed to parse LLM response: {str(e)[:100]}",
                        suggestion="Try regenerating the preview or specify the goal more precisely",
                    )
                ],
            )

    def _validate_and_enrich(
        self, preview: GoalPreview, goal: Goal
    ) -> GoalPreview:
        """
        Validate the preview against the goal and add risk flags.

        Cross-references Goal.success_criteria against proposed nodes
        to detect coverage gaps. This is the key product-level validation
        that pure LLM generation misses.
        """
        # Check for criteria without corresponding nodes
        for criterion in goal.success_criteria:
            if not self._criterion_has_coverage(criterion, preview.proposed_nodes):
                preview.risk_flags.append(
                    RiskFlag(
                        severity="warning",
                        message=(
                            f"Success criterion '{criterion.description}' "
                            "has no clear corresponding node"
                        ),
                        suggestion=(
                            f"Consider adding a dedicated node to address: "
                            f"{criterion.description}"
                        ),
                    )
                )

        # Check for nodes with no incoming or outgoing edges (disconnected)
        node_names = {n.name for n in preview.proposed_nodes}
        edge_sources = {e.source for e in preview.proposed_edges}
        edge_targets = {e.target for e in preview.proposed_edges}

        for node_name in node_names:
            # Start node won't have incoming edges
            is_start = node_name not in edge_targets
            # End node won't have outgoing edges
            is_end = node_name not in edge_sources

            if is_start and is_end and len(preview.proposed_nodes) > 1:
                preview.risk_flags.append(
                    RiskFlag(
                        severity="warning",
                        message=f"Node '{node_name}' is disconnected (no edges)",
                        suggestion=f"Connect '{node_name}' to the graph or remove it",
                    )
                )

        # Check for missing error handling
        has_error_handling = any(
            e.condition_type == "on_failure" for e in preview.proposed_edges
        )
        if not has_error_handling and len(preview.proposed_nodes) > 2:
            preview.risk_flags.append(
                RiskFlag(
                    severity="info",
                    message="No error handling edges detected",
                    suggestion=(
                        "Consider adding 'on_failure' edges for graceful "
                        "degradation when nodes encounter errors"
                    ),
                )
            )

        # Check for hard constraints without corresponding validation
        hard_constraints = [c for c in goal.constraints if c.constraint_type == "hard"]
        if hard_constraints and not any(
            n.node_type == "function" or n.node_type == "hitl"
            for n in preview.proposed_nodes
        ):
            preview.risk_flags.append(
                RiskFlag(
                    severity="info",
                    message=(
                        f"{len(hard_constraints)} hard constraint(s) defined but "
                        "no function/hitl nodes for enforcement"
                    ),
                    suggestion=(
                        "Consider adding a validation node or human-in-the-loop "
                        "checkpoint to enforce hard constraints"
                    ),
                )
            )

        # Validate estimated complexity matches node count
        actual_complexity = self._assess_complexity(len(preview.proposed_nodes))
        if actual_complexity != preview.estimated_complexity:
            preview.estimated_complexity = actual_complexity

        return preview

    def _criterion_has_coverage(
        self, criterion: SuccessCriterion, nodes: list[NodePreview]
    ) -> bool:
        """
        Check if a success criterion is addressed by at least one proposed node.

        Uses keyword matching between the criterion description and node
        names/purposes. This is a heuristic — not perfect, but catches
        obvious gaps.
        """
        criterion_words = set(criterion.description.lower().split())
        # Remove common stop words
        stop_words = {"the", "a", "an", "is", "are", "be", "to", "of", "and", "in", "for", "on", "with", "that", "this", "it"}
        criterion_words -= stop_words

        for node in nodes:
            node_text = f"{node.name} {node.purpose}".lower()
            node_words = set(node_text.split()) - stop_words

            # Check for meaningful word overlap
            overlap = criterion_words & node_words
            if len(overlap) >= 2 or (len(overlap) >= 1 and len(criterion_words) <= 3):
                return True

        return False

    def _assess_complexity(self, node_count: int) -> str:
        """Assess complexity based on node count."""
        if node_count <= 3:
            return "simple"
        elif node_count <= 7:
            return "moderate"
        else:
            return "complex"
