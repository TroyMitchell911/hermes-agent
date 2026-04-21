"""Tests for Copilot x-initiator billing optimization.

GitHub Copilot bills premium requests based on the x-initiator header:
- "user" = counts as a premium request (billed)
- "agent" = free (tool-call continuation)

The first API call in a conversation (no assistant/tool messages) should
send x-initiator: "user".  All subsequent calls should send "agent"
(via default_headers on the client).
"""

import sys
import types
from types import SimpleNamespace

import pytest

sys.modules.setdefault("fire", types.SimpleNamespace(Fire=lambda *a, **k: None))
sys.modules.setdefault("firecrawl", types.SimpleNamespace(Firecrawl=object))
sys.modules.setdefault("fal_client", types.SimpleNamespace())

import run_agent


def _patch_agent_bootstrap(monkeypatch):
    monkeypatch.setattr(
        run_agent,
        "get_tool_definitions",
        lambda **kwargs: [
            {
                "type": "function",
                "function": {
                    "name": "terminal",
                    "description": "Run shell commands.",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
    )
    monkeypatch.setattr(run_agent, "check_toolset_requirements", lambda: {})


def _build_copilot_chat_agent(monkeypatch):
    """Build a Copilot agent using chat completions API."""
    _patch_agent_bootstrap(monkeypatch)
    agent = run_agent.AIAgent(
        model="claude-opus-4.6",
        provider="copilot",
        base_url="https://api.githubcopilot.com",
        api_key="gh-token",
        quiet_mode=True,
        max_iterations=4,
        skip_context_files=True,
        skip_memory=True,
    )
    return agent


def _build_copilot_responses_agent(monkeypatch):
    """Build a Copilot agent using Responses API."""
    _patch_agent_bootstrap(monkeypatch)
    agent = run_agent.AIAgent(
        model="gpt-5.4",
        provider="copilot",
        api_mode="codex_responses",
        base_url="https://api.githubcopilot.com",
        api_key="gh-token",
        quiet_mode=True,
        max_iterations=4,
        skip_context_files=True,
        skip_memory=True,
    )
    return agent


class TestCopilotInitiatorChatCompletions:
    """x-initiator for chat completions API path."""

    def test_first_call_sets_user_initiator(self, monkeypatch):
        agent = _build_copilot_chat_agent(monkeypatch)
        messages = [{"role": "user", "content": "hello"}]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs.get("extra_headers", {}).get("x-initiator") == "user"

    def test_continuation_has_no_override(self, monkeypatch):
        """When messages contain assistant/tool, no extra_headers override
        is needed — the default_headers on the client already has 'agent'."""
        agent = _build_copilot_chat_agent(monkeypatch)
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
            {"role": "user", "content": "do something"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        # No extra_headers override — client default_headers has "agent"
        assert "extra_headers" not in kwargs or kwargs["extra_headers"].get("x-initiator") != "user"

    def test_tool_message_means_agent(self, monkeypatch):
        agent = _build_copilot_chat_agent(monkeypatch)
        messages = [
            {"role": "user", "content": "run ls"},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "terminal", "arguments": "{}"}}]},
            {"role": "tool", "content": "file.txt", "tool_call_id": "1"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        assert "extra_headers" not in kwargs or kwargs["extra_headers"].get("x-initiator") != "user"

    def test_system_only_still_user(self, monkeypatch):
        """System + user messages (no assistant/tool) = first call = user."""
        agent = _build_copilot_chat_agent(monkeypatch)
        messages = [
            {"role": "system", "content": "You are helpful"},
            {"role": "user", "content": "hello"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs.get("extra_headers", {}).get("x-initiator") == "user"


class TestCopilotInitiatorResponsesAPI:
    """x-initiator for Responses (codex) API path."""

    def test_first_call_sets_user_initiator(self, monkeypatch):
        agent = _build_copilot_responses_agent(monkeypatch)
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hello"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs.get("extra_headers", {}).get("x-initiator") == "user"

    def test_continuation_no_user_override(self, monkeypatch):
        agent = _build_copilot_responses_agent(monkeypatch)
        messages = [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "next"},
        ]
        kwargs = agent._build_api_kwargs(messages)
        assert kwargs.get("extra_headers", {}).get("x-initiator") != "user"


class TestNonCopilotNotAffected:
    """Non-copilot providers should not get x-initiator extra_headers."""

    def test_openrouter_no_initiator(self, monkeypatch):
        _patch_agent_bootstrap(monkeypatch)
        agent = run_agent.AIAgent(
            model="claude-opus-4.6",
            provider="openrouter",
            base_url="https://openrouter.ai/api/v1",
            api_key="or-token",
            quiet_mode=True,
            max_iterations=4,
            skip_context_files=True,
            skip_memory=True,
        )
        messages = [{"role": "user", "content": "hello"}]
        kwargs = agent._build_api_kwargs(messages)
        assert "extra_headers" not in kwargs or "x-initiator" not in kwargs.get("extra_headers", {})
