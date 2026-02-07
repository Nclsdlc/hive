"""
CLI commands for Goal Decomposition Preview.

Registers the `preview` subcommand with the main hive CLI.
Follows the same register_commands() pattern used by
framework.runner.cli and framework.testing.cli.

Usage:
    hive preview "Qualify inbound sales leads by enriching data and scoring against ICP"
    hive preview "..." --criteria "Leads scored within 30s" --criteria "All leads get a tier"
    hive preview "..." --format json
"""

import asyncio
import json
import sys
from pathlib import Path

from framework.builder.preview import GoalPreview, PreviewGenerator
from framework.graph.goal import Constraint, Goal, SuccessCriterion


def register_preview_commands(subparsers) -> None:
    """Register preview commands with the CLI subparsers."""
    preview_parser = subparsers.add_parser(
        "preview",
        help="Preview what agent graph Hive would generate for a goal",
        description=(
            "Generates a lightweight structural preview of the agent graph "
            "that would be created for a given goal. Shows proposed nodes, "
            "edges, cost estimates, and risk flags BEFORE committing to "
            "full graph generation."
        ),
    )

    preview_parser.add_argument(
        "goal_description",
        type=str,
        help="Natural language goal description (e.g., 'Qualify inbound sales leads...')",
    )

    preview_parser.add_argument(
        "--criteria",
        type=str,
        action="append",
        default=[],
        metavar="CRITERION",
        help="Success criterion (repeatable, e.g., --criteria 'Leads scored in <30s')",
    )

    preview_parser.add_argument(
        "--constraint",
        type=str,
        action="append",
        default=[],
        metavar="CONSTRAINT",
        help="Constraint (repeatable, e.g., --constraint 'Must not exceed $1/run')",
    )

    preview_parser.add_argument(
        "--format",
        type=str,
        default="display",
        choices=["display", "json", "markdown"],
        dest="output_format",
        help="Output format (default: display)",
    )

    preview_parser.add_argument(
        "--save",
        type=str,
        default=None,
        metavar="OUTPUT_PATH",
        help="Save preview JSON to this path (for passing to builder later)",
    )

    preview_parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model for preview generation (default: uses cheapest available)",
    )

    preview_parser.set_defaults(func=_handle_preview)


def _handle_preview(args) -> int:
    """Handle the preview subcommand."""
    # Build Goal from CLI arguments
    goal = _build_goal_from_args(args)

    # Initialize LLM provider
    try:
        llm = _create_llm_provider(args)
    except Exception as e:
        print(f"Error initializing LLM provider: {e}")
        print("Ensure ANTHROPIC_API_KEY or appropriate credentials are set.")
        return 1

    # Generate preview
    generator = PreviewGenerator(llm)

    try:
        preview = asyncio.run(generator.generate_preview(goal))
    except Exception as e:
        print(f"Error generating preview: {e}")
        return 1

    # Output preview
    _output_preview(preview, args.output_format)

    # Save if requested
    if args.save:
        save_path = Path(args.save)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, "w") as f:
            f.write(preview.model_dump_json(indent=2))
        print(f"\nPreview saved to: {save_path}")

    # Show risk summary
    warnings = [f for f in preview.risk_flags if f.severity == "warning"]
    if warnings:
        print(f"\n  {len(warnings)} warning(s) detected. Review risk flags above.")

    return 0


def _build_goal_from_args(args) -> Goal:
    """Construct a Goal from CLI arguments."""
    # Build success criteria
    criteria = []
    for i, criterion_desc in enumerate(args.criteria):
        criteria.append(
            SuccessCriterion(
                id=f"cli_crit_{i}",
                description=criterion_desc,
                metric="llm_judge",
                target=True,
                weight=1.0,
            )
        )

    # Build constraints
    constraints = []
    for i, constraint_desc in enumerate(args.constraint):
        # Auto-detect hard vs soft from language
        constraint_type = "hard" if any(
            kw in constraint_desc.lower()
            for kw in ["must", "never", "always", "required"]
        ) else "soft"

        constraints.append(
            Constraint(
                id=f"cli_const_{i}",
                description=constraint_desc,
                constraint_type=constraint_type,
            )
        )

    return Goal(
        id="preview_goal",
        name="CLI Preview Goal",
        description=args.goal_description,
        success_criteria=criteria,
        constraints=constraints,
    )


def _create_llm_provider(args):
    """
    Create an LLM provider for preview generation.

    Uses the cheapest available model by default to minimize preview cost.
    This is intentional: the preview should cost cents, not dollars.
    """
    # Import here to avoid circular imports and allow for provider flexibility
    from framework.llm.provider import create_provider

    model = args.model or "claude-haiku-4-5-20251001"
    return create_provider(model=model)


def _output_preview(preview: GoalPreview, output_format: str) -> None:
    """Output preview in the requested format."""
    if output_format == "json":
        print(preview.model_dump_json(indent=2))
    elif output_format == "markdown":
        print(_preview_to_markdown(preview))
    else:
        print(preview.to_display_str())


def _preview_to_markdown(preview: GoalPreview) -> str:
    """Convert preview to Markdown format."""
    lines = [
        "# Goal Decomposition Preview",
        "",
        f"**Summary:** {preview.goal_summary}  ",
        f"**Complexity:** {preview.estimated_complexity}  ",
        f"**Generation cost:** {preview.estimated_generation_cost}  ",
        f"**Per-run cost:** {preview.estimated_per_run_cost}",
        "",
        f"## Proposed Nodes ({preview.node_count})",
        "",
    ]

    for i, node in enumerate(preview.proposed_nodes, 1):
        lines.append(f"### {i}. {node.name} (`{node.node_type}`)")
        lines.append(f"- **Purpose:** {node.purpose}")
        if node.estimated_tools:
            lines.append(f"- **Tools:** {', '.join(node.estimated_tools)}")
        lines.append(f"- **Est. LLM calls:** {node.estimated_llm_calls}")
        lines.append("")

    lines.append(f"## Proposed Edges ({preview.edge_count})")
    lines.append("")
    lines.append("| Source | Target | Condition | Logic |")
    lines.append("|--------|--------|-----------|-------|")

    for edge in preview.proposed_edges:
        lines.append(
            f"| {edge.source} | {edge.target} | `{edge.condition_type}` | {edge.routing_summary} |"
        )

    if preview.risk_flags:
        lines.append("")
        lines.append("## Risk Flags")
        lines.append("")
        for flag in preview.risk_flags:
            icon = "**Warning**" if flag.severity == "warning" else "Info"
            lines.append(f"- {icon}: {flag.message}")
            lines.append(f"  - *Suggestion:* {flag.suggestion}")

    if preview.suggested_refinements:
        lines.append("")
        lines.append("## Suggested Refinements")
        lines.append("")
        for sug in preview.suggested_refinements:
            lines.append(f"- {sug}")

    return "\n".join(lines)
