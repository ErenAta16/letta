"""
Regression tests for two compounding bugs in summarize_via_sliding_window() /
self_summarize_sliding_window() (see letta-ai/letta#3270, root-caused in that
issue's comments):

1. `eviction_percentage` (how much of the message buffer to evict) was assigned
   the raw, un-inverted `sliding_window_percentage` instead of
   `max(1 - sliding_window_percentage, 0.10)`. The correct formula was computed
   right above the assignment but its result was discarded -- an orphaned
   `max(...)` expression with no effect.

2. `goal_tokens` (the target token count after eviction) used
   `(1 - sliding_window_percentage) * context_window` instead of
   `sliding_window_percentage * context_window`.

CompactionSettings.sliding_window_percentage is documented as "the percentage of
the context window to keep post-summarization", and both bugs inverted that
semantic: a "keep 30%" config (the project default) would only evict a small
minority of the message buffer instead of the majority, and would compare the
post-eviction token count against a target that was the complement of what was
configured. tests/integration_test_summarizer.py's own comments document the
intended formula ("message_count_cutoff_percent starts at max(0.7, 0.10) = 0.7"
for sliding_window_percentage=0.3).

test_*_evicts_the_majority_of_messages isolates the effect of the *starting*
eviction percentage by mocking count_tokens() to always report 0 tokens, which
forces the while-loop to exit after exactly one 0.10 increment. That makes the
resulting cutoff index a direct, deterministic function of the starting
eviction_percentage alone.

test_*_converges_near_configured_keep_percentage uses a token counter
proportional to message count (instead of a constant) so goal_tokens actually
participates in the loop's exit condition, exercising both fixes together.
"""

from unittest.mock import AsyncMock, patch

import pytest

from letta.schemas.enums import MessageRole
from letta.schemas.letta_message_content import TextContent
from letta.schemas.llm_config import LLMConfig
from letta.schemas.message import Message as PydanticMessage
from letta.services.summarizer.summarizer_config import CompactionSettings

TOKENS_PER_MESSAGE = 100


def _build_messages(n_pairs: int):
    """system message + n_pairs of (user, assistant) messages."""
    messages = [PydanticMessage(role=MessageRole.system, content=[TextContent(type="text", text="sys")])]
    for i in range(n_pairs):
        messages.append(PydanticMessage(role=MessageRole.user, content=[TextContent(type="text", text=f"u{i}")]))
        messages.append(PydanticMessage(role=MessageRole.assistant, content=[TextContent(type="text", text=f"a{i}")]))
    return messages


def _llm_config():
    return LLMConfig(model="gpt-4", model_endpoint_type="openai", context_window=8192)


@pytest.mark.asyncio
async def test_sliding_window_keep_30_percent_evicts_the_majority_of_messages():
    """sliding_window_percentage=0.3 ("keep 30%") must evict most of the buffer,
    not keep most of it."""
    from letta.services.summarizer.summarizer_sliding_window import summarize_via_sliding_window

    messages = _build_messages(50)  # 101 messages total
    summarizer_config = CompactionSettings(sliding_window_percentage=0.3)

    with (
        patch(
            "letta.services.summarizer.summarizer_sliding_window.count_tokens",
            new=AsyncMock(return_value=0),
        ),
        patch(
            "letta.services.summarizer.summarizer_sliding_window.simple_summary",
            new=AsyncMock(return_value="fake summary"),
        ),
    ):
        _summary, remaining = await summarize_via_sliding_window(
            actor=None,
            llm_config=_llm_config(),
            agent_llm_config=_llm_config(),
            summarizer_config=summarizer_config,
            in_context_messages=messages,
        )

    kept_fraction = len(remaining) / len(messages)
    # Buggy code (eviction_percentage starting at the raw 0.3) only evicts ~40%,
    # keeping ~61/101 (~60%) of messages. Fixed code starts at max(0.7, 0.10) = 0.7
    # and keeps ~21/101 (~21%). Assert we're on the "evict the majority" side.
    assert kept_fraction < 0.5, (
        f"sliding_window_percentage=0.3 ('keep 30%') should evict the majority of "
        f"messages, but kept {kept_fraction:.0%} ({len(remaining)}/{len(messages)})."
    )


@pytest.mark.asyncio
async def test_self_sliding_window_keep_30_percent_evicts_the_majority_of_messages():
    """Same contract for the self-compaction sliding window implementation."""
    from letta.schemas.agent import AgentType
    from letta.services.summarizer.self_summarizer import self_summarize_sliding_window

    messages = _build_messages(50)  # 101 messages total
    summarizer_config = CompactionSettings(sliding_window_percentage=0.3)

    with (
        patch(
            "letta.services.summarizer.self_summarizer.count_tokens",
            new=AsyncMock(return_value=0),
        ),
        patch(
            "letta.services.summarizer.self_summarizer.self_summarize_all",
            new=AsyncMock(return_value=("fake summary", [messages[0]])),
        ),
    ):
        _summary_text, remaining = await self_summarize_sliding_window(
            actor=None,
            agent_id="agent-test-self-sliding-window",
            agent_llm_config=_llm_config(),
            telemetry_manager=None,
            llm_client=None,
            agent_type=AgentType.letta_v1_agent,
            messages=messages,
            compaction_settings=summarizer_config,
            timezone="UTC",
        )

    kept_fraction = len(remaining) / len(messages)
    assert kept_fraction < 0.5, (
        f"sliding_window_percentage=0.3 ('keep 30%') should evict the majority of "
        f"messages, but kept {kept_fraction:.0%} ({len(remaining)}/{len(messages)})."
    )


@pytest.mark.asyncio
async def test_sliding_window_converges_near_configured_keep_percentage():
    """With a token counter proportional to message count, the loop's exit
    condition (approx_token_count vs goal_tokens) actually matters. This
    exercises the goal_tokens fix: with the old `(1 - percentage) * window`
    formula the goal was ~7000 tokens (way looser than the configured "keep
    30%" contract), so the loop stopped as soon as it dropped below ~70
    messages. With the fix, goal_tokens is ~30 messages worth of tokens, so
    the loop should converge close to keeping ~30% of the buffer.
    """
    from letta.services.summarizer.summarizer_sliding_window import summarize_via_sliding_window

    messages = _build_messages(50)  # 101 messages total
    summarizer_config = CompactionSettings(sliding_window_percentage=0.3)
    llm_config = LLMConfig(model="gpt-4", model_endpoint_type="openai", context_window=101 * TOKENS_PER_MESSAGE)

    async def fake_count_tokens(_actor, _llm_config, messages):
        return len(messages) * TOKENS_PER_MESSAGE

    with (
        patch(
            "letta.services.summarizer.summarizer_sliding_window.count_tokens",
            new=AsyncMock(side_effect=fake_count_tokens),
        ),
        patch(
            "letta.services.summarizer.summarizer_sliding_window.simple_summary",
            new=AsyncMock(return_value="fake summary"),
        ),
    ):
        _summary, remaining = await summarize_via_sliding_window(
            actor=None,
            llm_config=llm_config,
            agent_llm_config=llm_config,
            summarizer_config=summarizer_config,
            in_context_messages=messages,
        )

    kept_fraction = len(remaining) / len(messages)
    # Configured to keep 30%; allow generous slack for the 10%-step search
    # granularity and the "must land on an assistant message" constraint, but
    # this must be nowhere near the ~70% the pre-fix formula converged to.
    assert kept_fraction <= 0.45, (
        f"sliding_window_percentage=0.3 ('keep 30%') should converge close to "
        f"keeping 30% of messages, but kept {kept_fraction:.0%} ({len(remaining)}/{len(messages)})."
    )
