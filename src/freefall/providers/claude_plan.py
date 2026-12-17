"""Claude plan provider: plans through the user's own Claude Code CLI.

`claude-plan:<model>` (alias `claude-code:`) runs the `claude` CLI the user
already installed and signed in with (`claude auth login`), headless
(`claude -p`), streaming JSON over stdio. People with a Claude Pro/Max plan can
then run Freefall without an Anthropic API key.

Heads-up: Anthropic's terms restrict using a Claude Free/Pro/Max plan from
other apps. This provider never touches the OAuth token (it only runs the
official CLI, which signs in by itself), but whether driving Claude Code this
way is allowed for your account is your call. Use an API key (`anthropic:`)
if you want to be fully on the safe side.

What Freefall does here:

- Finds `claude` (an absolute `claude_bin` / FREEFALL_CLAUDE_BIN, else the
  usual install folders and PATH; on macOS/Linux the same ownership checks as
  the ChatGPT plan provider).
- Every turn is one fresh, non-persisted `claude -p` process with ALL tools
  off (`--tools ""`), no MCP servers (`--strict-mcp-config`), no user/project
  settings, hooks or skills, and an empty working folder. The model can only
  write text.
- The environment drops ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN so Claude
  Code uses the plan sign-in, not a key.
- The text streams back as it is written; the brain's LineParser and safety
  gate treat it exactly like the `anthropic:` provider's output.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any, AsyncIterator, Sequence

from .base import Frame, Message, ProviderError, StreamTiming, ToolSpec

SIGN_IN_HINT = "Run `claude auth login` (or just `claude` then /login) and sign in with your Claude plan."
INSTALL_HINT = (
    "Claude Code CLI not found. Install it (https://docs.claude.com/claude-code), sign in with your plan, "
    "or set claude_bin / FREEFALL_CLAUDE_BIN to its absolute path."
)
# Windows caps a command line at 32767 chars; keep the system prompt on the
# command line only when it fits comfortably, else send it inside the turn.
_MAX_ARG_SYSTEM = 24000 if sys.platform == "win32" else 400_000
_DROP_ENV = {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL", "CLAUDECODE"}


def find_claude(config: Any = None, env: dict[str, str] | None = None, home: Path | None = None) -> str | None:
    env = os.environ if env is None else env
    explicit = (getattr(config, "claude_bin", "") or env.get("FREEFALL_CLAUDE_BIN") or "").strip()
    home = home or Path.home()
    if sys.platform == "win32":
        if explicit:
            p = os.path.expanduser(explicit)
            return p if os.path.isabs(p) and os.path.isfile(p) else None
        found = shutil.which("claude", path=env.get("PATH"))
        if found:
            return found
        for cand in (home / ".local/bin/claude.exe", home / "AppData/Local/Programs/claude/claude.exe"):
            if cand.is_file():
                return str(cand)
        return None
    from . import chatgpt  # POSIX: reuse the trusted-executable checks

    if explicit:
        p = os.path.expanduser(explicit)
        return chatgpt.trusted_executable(p) if os.path.isabs(p) else None
    seen: set[str] = set()
    folders = [str(home / ".claude/local"), *chatgpt._candidate_dirs(home), *chatgpt._path_dirs(env)]
    for folder in folders:
        if folder in seen or not chatgpt._safe_owner(Path(folder)):
            continue
        seen.add(folder)
        found = chatgpt.trusted_executable(os.path.join(folder, "claude"))
        if found:
            return found
    return None


def child_env(env: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ if env is None else env)
    for k in list(env):
        if k in _DROP_ENV or k.endswith("_API_KEY"):
            env.pop(k, None)
    env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    env.setdefault("DISABLE_AUTOUPDATER", "1")
    return env


def build_turn(messages: Sequence[Message], images: Sequence[Frame]) -> tuple[str, dict]:
    """(system prompt, one stream-json user message). Images go inline as base64."""
    system = "\n\n".join(m.content for m in messages if m.role == "system" and m.content)
    convo = [m for m in messages if m.role != "system" and m.content]
    if len(convo) == 1:
        text = convo[0].content
    else:
        text = "\n\n".join(f"[{m.role}]\n{m.content}" for m in convo)
    text = text or "Look at the screen and choose the next commands."
    blocks: list[dict] = [
        {"type": "image", "source": {"type": "base64", "media_type": f.mime, "data": f.b64()}} for f in images
    ]
    if len(system) > _MAX_ARG_SYSTEM:
        text = f"<freefall_instructions>\n{system}\n</freefall_instructions>\n\n{text}"
        system = ""
    blocks.append({"type": "text", "text": text})
    msg = {"type": "user", "message": {"role": "user", "content": blocks}}
    return system, msg


class ClaudePlanProvider:
    """Plans with the user's Claude plan through their own Claude Code CLI."""

    supports_images = True
    supports_audio_in = False
    coordinate_space = "pixels"

    def __init__(
        self,
        model: str = "",
        *,
        claude_bin: str | None = None,
        workdir: str | None = None,
        effort: str = "",
        turn_timeout_s: float = 120.0,
    ):
        self.model = "" if model in ("", "default") else model
        self.name = f"claude-plan:{self.model or 'default'}"
        self.claude_bin = claude_bin
        self.workdir = workdir
        self.effort = effort
        self.turn_timeout_s = turn_timeout_s
        self.timing = StreamTiming()

    def argv(self, system: str) -> list[str]:
        if not self.claude_bin:
            raise ProviderError(INSTALL_HINT)
        a = [
            self.claude_bin,
            "-p",
            "--input-format",
            "stream-json",
            "--output-format",
            "stream-json",
            "--verbose",
            "--include-partial-messages",
            "--tools",
            "",
            "--strict-mcp-config",
            "--setting-sources",
            "",
            "--disable-slash-commands",
            "--no-session-persistence",
            "--max-turns",
            "1",
        ]
        if system:
            a += ["--system-prompt", system]
        if self.model:
            a += ["--model", self.model]
        if self.effort:
            a += ["--effort", self.effort]
        return a

    async def stream(
        self,
        messages: list[Message],
        *,
        images: Sequence[Frame] = (),
        tools: Sequence[ToolSpec] = (),
        max_tokens: int = 800,
    ) -> AsyncIterator[str]:
        self.timing = StreamTiming()
        system, msg = build_turn(messages, images)
        cwd = self.workdir or str(Path.home())
        Path(cwd).mkdir(parents=True, exist_ok=True)
        try:
            proc = await asyncio.create_subprocess_exec(
                *self.argv(system),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=cwd,
                env=child_env(),
                limit=16 * 1024 * 1024,
            )
        except OSError as exc:
            raise ProviderError(f"could not start the Claude Code CLI: {exc}") from exc
        finished = False
        got_text = False
        try:
            assert proc.stdin and proc.stdout
            proc.stdin.write((json.dumps(msg) + "\n").encode())
            await proc.stdin.drain()
            proc.stdin.close()
            loop = asyncio.get_running_loop()
            deadline = loop.time() + self.turn_timeout_s
            while True:
                async with asyncio.timeout_at(deadline):
                    raw = await proc.stdout.readline()
                if not raw:
                    break
                try:
                    ev = json.loads(raw)
                except ValueError:
                    continue
                kind = ev.get("type")
                if kind == "system":
                    self.timing.mark_headers()
                elif kind == "stream_event":
                    e = ev.get("event") or {}
                    et = e.get("type")
                    if et == "content_block_delta":
                        d = e.get("delta") or {}
                        if d.get("type") == "text_delta" and d.get("text"):
                            self.timing.mark_token()
                            got_text = True
                            yield d["text"]
                    elif et == "message_start":
                        u = (e.get("message") or {}).get("usage") or {}
                        self.timing.input_tokens = u.get("input_tokens", self.timing.input_tokens)
                    elif et == "message_delta":
                        self.timing.output_tokens = (e.get("usage") or {}).get("output_tokens")
                        if (e.get("delta") or {}).get("stop_reason") == "max_tokens":
                            self.timing.truncated = True
                elif kind == "assistant" and not got_text:
                    # No partial events (older CLI): take the whole message.
                    for b in (ev.get("message") or {}).get("content") or []:
                        if b.get("type") == "text" and b.get("text"):
                            self.timing.mark_token()
                            got_text = True
                            yield b["text"]
                elif kind == "result":
                    finished = True
                    if ev.get("is_error"):
                        detail = str(ev.get("result") or ev.get("subtype") or "error")[:300]
                        low = detail.lower()
                        if "login" in low or "auth" in low or "credit" in low:
                            detail += f". {SIGN_IN_HINT}"
                        status = 429 if ("limit" in low or "overloaded" in low) else None
                        raise ProviderError(f"Claude Code error: {detail}", status=status)
                    break
            if not finished:
                err = b""
                if proc.stderr:
                    try:
                        err = await asyncio.wait_for(proc.stderr.read(2000), 2)
                    except (TimeoutError, asyncio.TimeoutError):
                        pass
                tail = err.decode("utf-8", "replace").strip()
                hint = f" {SIGN_IN_HINT}" if "login" in tail.lower() else ""
                raise ProviderError(f"the Claude Code CLI stopped mid-turn{': ' + tail if tail else ''}.{hint}")
        except TimeoutError as exc:
            raise ProviderError(f"the Claude turn took longer than {self.turn_timeout_s:.0f} s") from exc
        finally:
            if proc.returncode is None:
                try:
                    proc.kill()
                except ProcessLookupError:
                    pass
            try:
                await asyncio.wait_for(proc.wait(), 5)
            except (TimeoutError, asyncio.TimeoutError, RuntimeError):
                pass
            self.timing.mark_done()


def create(model: str, config: Any) -> ClaudePlanProvider:
    data_dir = Path(getattr(config, "data_dir", "") or Path.home() / ".freefall").expanduser()
    return ClaudePlanProvider(
        model,
        claude_bin=find_claude(config),
        workdir=str(data_dir / "claude-workdir"),
        effort=getattr(config, "claude_effort", "") or "",
    )
