"""claude-plan: provider (the user's own Claude Code CLI, headless)."""

from freefall.config import Config
from freefall.providers import claude_plan, get_provider
from freefall.types import Frame, Message


def test_registry_aliases_need_no_model():
    for spec in ("claude-plan:", "claude-code:sonnet", "claude-plan:default"):
        p = get_provider(spec, Config())
        assert isinstance(p, claude_plan.ClaudePlanProvider)
    assert get_provider("claude-plan:default", Config()).model == ""


def test_argv_turns_every_tool_off():
    p = claude_plan.ClaudePlanProvider("haiku", claude_bin="/x/claude", effort="low")
    a = p.argv("SYS")
    i = a.index("--tools")
    assert a[i + 1] == ""
    for flag in ("--strict-mcp-config", "--no-session-persistence", "--disable-slash-commands", "-p"):
        assert flag in a
    assert a[a.index("--system-prompt") + 1] == "SYS"
    assert a[a.index("--model") + 1] == "haiku"
    assert a[a.index("--effort") + 1] == "low"


def test_child_env_drops_keys():
    env = claude_plan.child_env({"ANTHROPIC_API_KEY": "k", "OPENAI_API_KEY": "k", "PATH": "p", "CLAUDECODE": "1"})
    assert "ANTHROPIC_API_KEY" not in env and "OPENAI_API_KEY" not in env and "CLAUDECODE" not in env
    assert env["PATH"] == "p"


def test_build_turn_images_first_and_long_system_inlined(monkeypatch):
    f = Frame(jpeg=b"\xff\xd8x", width=2, height=2, t=0.0)
    system, msg = claude_plan.build_turn([Message("system", "S"), Message("user", "U")], [f])
    blocks = msg["message"]["content"]
    assert system == "S" and blocks[0]["type"] == "image" and blocks[-1] == {"type": "text", "text": "U"}
    monkeypatch.setattr(claude_plan, "_MAX_ARG_SYSTEM", 3)
    system, msg = claude_plan.build_turn([Message("system", "LONG"), Message("user", "U")], [])
    assert system == "" and "LONG" in msg["message"]["content"][-1]["text"]
