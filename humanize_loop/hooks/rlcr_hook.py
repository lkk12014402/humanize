"""RLCR AgentHook — inject review logic into nanobot's agent loop.

Use this when running nanobot directly (not via external loop controller).
It hooks into after_iteration to trigger review after the implementer finishes.
"""

from __future__ import annotations

import asyncio
from typing import Any, Optional

try:
    from nanobot.agent.hook import AgentHook, AgentHookContext
    from nanobot.providers.base import LLMProvider

    NANOBOT_AVAILABLE = True
except ImportError:
    NANOBOT_AVAILABLE = False

    # Stub for when nanobot is not installed
    class AgentHook:  # type: ignore
        async def after_iteration(self, context): pass

    class AgentHookContext:  # type: ignore
        pass


from ..adapters.nanobot_bridge import provider_chat, ProviderConfig, create_provider
from ..controller import MARKER_COMPLETE, MARKER_STOP


class RLCRHook(AgentHook):
    """AgentHook that injects RLCR review after each agent iteration.
    
    When the implementer (nanobot agent) completes an iteration with
    no more tool calls (indicating it thinks it's done), this hook:
    1. Sends the output to a reviewer provider
    2. If not COMPLETE, injects feedback as a follow-up user message
    3. The agent loop naturally continues with the feedback
    
    This gives you RLCR inside nanobot's own agent loop, without
    needing the external controller.
    """

    def __init__(
        self,
        reviewer_config: ProviderConfig,
        plan: str = "",
        max_reviews: int = 5,
    ):
        if NANOBOT_AVAILABLE:
            super().__init__()
        self._reviewer = create_provider(reviewer_config)
        self._reviewer_config = reviewer_config
        self._plan = plan
        self._max_reviews = max_reviews
        self._review_count = 0
        self._completed = False

    async def after_iteration(self, context: AgentHookContext) -> None:
        """Called after each agent iteration. Triggers review if agent seems done."""
        if not NANOBOT_AVAILABLE:
            return

        if self._completed or self._review_count >= self._max_reviews:
            return

        # Only trigger review when agent appears to be finishing
        # (no tool calls in the response = it thinks it's done)
        if hasattr(context, 'response') and context.response:
            if context.response.has_tool_calls:
                return  # Still working, don't interrupt

        # Get the agent's latest content
        final_content = context.final_content or ""
        if not final_content:
            return

        # Run review
        self._review_count += 1
        review_prompt = self._build_review_prompt(final_content)

        review_result = await provider_chat(
            self._reviewer,
            [{"role": "user", "content": review_prompt}],
            model=self._reviewer_config.model,
            effort=self._reviewer_config.effort,
        )

        # Parse verdict
        verdict = self._parse_verdict(review_result)

        if verdict == "complete":
            self._completed = True
            return

        if verdict == "stop":
            self._completed = True
            context.stop_reason = "reviewer_stop"
            return

        # Inject feedback — the agent loop will pick it up
        # by appending a user message to context.messages
        feedback_msg = {
            "role": "user",
            "content": (
                f"## Review Feedback (Round {self._review_count})\n\n"
                f"{review_result}\n\n"
                "Please address these issues and continue."
            ),
        }
        if hasattr(context, 'messages') and isinstance(context.messages, list):
            context.messages.append(feedback_msg)

    def _build_review_prompt(self, impl_output: str) -> str:
        return f"""# Review Request

## Plan
{self._plan}

## Implementation Output
{impl_output}

## Instructions
If ALL goals are achieved, respond with: {MARKER_COMPLETE}
If fundamentally broken, respond with: {MARKER_STOP}
Otherwise, list specific issues to fix.
"""

    @staticmethod
    def _parse_verdict(review_output: str) -> str:
        upper = review_output.upper().strip()
        for line in upper.split("\n"):
            line = line.strip()
            if line == MARKER_COMPLETE:
                return "complete"
            if line == MARKER_STOP:
                return "stop"
        if upper == MARKER_COMPLETE:
            return "complete"
        return "continue"
