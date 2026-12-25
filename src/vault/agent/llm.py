"""LLM access for the research agent: a chain of providers with automatic fallback.

Providers, tried in the order given in config/agent.yaml (`research.providers`):

- `claude_cli`     Claude through the Claude Code CLI in headless mode: runs on your Claude plan,
                   no API key. One call = one `claude -p` process, prompt on stdin, JSON out, no tools.
- `openai_compat`  Any service with an OpenAI-compatible chat endpoint. Presets for the free tiers
                   of Gemini, Groq, OpenRouter, Cerebras and Mistral, and for a local Ollama.
                   Keys come from the environment / the git-ignored .env file, never from config.

When a provider is out of quota, rate limited, not logged in or broken, it is put on a cooldown
and the next one is used. Only when every provider is cooling down does the caller have to wait.
"""

from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import requests
from dotenv import dotenv_values

from vault.agent import free_tier
from vault.config import PROJECT_ROOT


class LLMError(RuntimeError):
    """The LLM could not be reached or did not return usable JSON."""

    cooldown = 120.0


class LLMNotLoggedIn(LLMError):
    """No login or no API key: nothing will change until the user acts."""

    cooldown = 600.0


class LLMQuota(LLMError):
    """Usage limit or rate limit. `retry_in` is how long the provider asked us to stay away."""

    def __init__(self, message: str, retry_in: float | None = None):
        super().__init__(message)
        self.retry_in = retry_in


class LLMTooLong(LLMError):
    """The prompt is larger than this provider takes in one request (HTTP 413, a context limit, or a
    tokens-per-minute limit smaller than the prompt). Waiting does not help: another provider must answer."""

    cooldown = 30.0


_SPAN = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|h|m|s)")
_RETRY_IN = re.compile(r"(?:try again|retry|available again)\s+in\s+((?:\d+(?:\.\d+)?\s*(?:ms|h|m|s)\s*)+)", re.IGNORECASE)
DAILY_WORDS = ("per day", "per-day", "perday", "daily", "requests per day", "tokens per day", "rpd", "tpd")


def span_seconds(text: str | None) -> float | None:
    """'7.66s', '2m59.56s', '1h2m', '350ms' or a plain number of seconds -> seconds; None when it is none of these."""
    text = (text or "").strip().lower()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    parts = _SPAN.findall(text)
    if not parts or _SPAN.sub("", text).strip():
        return None
    scale = {"ms": 0.001, "s": 1.0, "m": 60.0, "h": 3600.0}
    return sum(float(n) * scale[unit] for n, unit in parts)


def retry_hint(headers: Any, message: str) -> float | None:
    """How long a service asks us to stay away after a rate limit, in seconds: its Retry-After header, the
    'x-ratelimit-reset-*' headers some services send, or the 'try again in 7.2s' of its message. None = it did
    not say."""
    get = getattr(headers, "get", lambda _name: None)
    waits = [span_seconds(get(name)) for name in ("Retry-After", "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens")]
    found = _RETRY_IN.search(message or "")
    if found:
        waits.append(span_seconds(found.group(1).replace(" ", "")))
    # The reset headers come with every answer; on a refusal the longest one is the limit that was hit.
    waits = [w for w in waits if w is not None]
    return max(waits) if waits else None


class LLMUnavailable(LLMError):
    """Every provider in the chain is failing or cooling down."""

    def __init__(self, message: str, retry_in: float):
        super().__init__(message)
        self.retry_in = retry_in


@dataclass
class LLMReply:
    data: dict[str, Any]
    model: str
    duration_ms: int
    input_tokens: int | None = None
    output_tokens: int | None = None
    provider: str = ""


# -- helpers -----------------------------------------------------------------------------------

def find_cli(configured: str | None = None) -> str | None:
    """Configured path, then PATH, then the copy the Claude desktop app ships."""
    if configured and Path(configured).exists():
        return configured
    on_path = shutil.which("claude")
    if on_path:
        return on_path
    env_path = os.environ.get("CLAUDE_CODE_EXECPATH")
    if env_path and Path(env_path).exists():
        return env_path
    local = os.environ.get("LOCALAPPDATA")
    if local:
        found = glob.glob(os.path.join(local, "Claude-Data", "*", "claude-code", "*", "*", "claude.exe"))
        if found:
            return max(found, key=os.path.getmtime)
    return None


def clean_env() -> dict[str, str]:
    """Environment without the variables of a surrounding Claude Code session."""
    return {k: v for k, v in os.environ.items()
            if not (k.startswith("CLAUDE_CODE") or k in ("CLAUDECODE", "CLAUDE_PID", "CLAUDE_EFFORT")
                    or k.startswith("CLAUDE_AGENT_SDK") or k.startswith("CLAUDE_PREVIEW"))}


def extract_json(text: str) -> dict[str, Any]:
    """The first JSON object in a reply, tolerating code fences or a sentence around it."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    start = text.find("{")
    if start < 0:
        raise LLMError("reply contained no JSON object")
    decoder = json.JSONDecoder()
    try:
        value, _ = decoder.raw_decode(text[start:])
    except ValueError as exc:
        raise LLMError(f"reply was not valid JSON: {exc}") from None
    if not isinstance(value, dict):
        raise LLMError("reply JSON was not an object")
    return value


def conform(value: Any, schema: dict[str, Any], path: str = "reply") -> Any:
    """Check a reply against the (small) JSON schema subset we use and repair harmless slips:
    numbers sent as strings, a missing list. Raises LLMError when the shape is wrong, so a model
    that cannot follow the format counts as a failed provider, not as bad research."""
    kind = schema.get("type")
    if kind == "object":
        if not isinstance(value, dict):
            raise LLMError(f"{path}: expected an object")
        out = {}
        for key, sub in (schema.get("properties") or {}).items():
            if key in value and value[key] is not None:
                out[key] = conform(value[key], sub, f"{path}.{key}")
            elif key in (schema.get("required") or []):
                if sub.get("type") == "array":
                    out[key] = []
                elif sub.get("type") == "string" and "enum" not in sub:
                    out[key] = ""
                elif sub.get("type") == "integer" and "default" in sub:
                    out[key] = sub["default"]
                else:
                    raise LLMError(f"{path}.{key}: missing")
        return out
    if kind == "array":
        if not isinstance(value, list):
            raise LLMError(f"{path}: expected a list")
        return [conform(v, schema.get("items") or {}, f"{path}[{i}]") for i, v in enumerate(value)]
    if kind in ("integer", "number"):
        if isinstance(value, bool):
            raise LLMError(f"{path}: expected a number")
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise LLMError(f"{path}: expected a number") from None
        if not math.isfinite(number):          # JSON parsers accept NaN and Infinity; nothing here can use them
            raise LLMError(f"{path}: expected a finite number")
        return int(round(number)) if kind == "integer" else number
    if kind == "boolean":
        if isinstance(value, bool):
            return value
        if str(value).lower() in ("true", "false", "yes", "no"):
            return str(value).lower() in ("true", "yes")
        raise LLMError(f"{path}: expected true or false")
    if kind == "string":
        text = value if isinstance(value, str) else json.dumps(value)
        if "enum" in schema and text not in schema["enum"]:
            lowered = {str(e).lower(): e for e in schema["enum"]}
            if text.strip().lower() not in lowered:
                raise LLMError(f"{path}: {text[:40]!r} is not one of {schema['enum']}")
            text = lowered[text.strip().lower()]
        return text
    return value


_RESET = re.compile(r"resets?\s+(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)", re.IGNORECASE)


def seconds_until_reset(message: str, now: datetime | None = None) -> float | None:
    """'You've hit your 5-hour limit - resets 1:40am (Asia/Kolkata)' -> seconds until then.
    The time is in the computer's local timezone, which is how the CLI prints it."""
    match = _RESET.search(message)
    if not match:
        return None
    hour, minute = int(match.group(1)) % 12, int(match.group(2) or 0)
    if match.group(3).lower() == "pm":
        hour += 12
    now = now or datetime.now()
    target = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return (target - now).total_seconds() + 60.0


QUOTA_WORDS = ("usage limit", "hit your", "rate limit", "limit reached", "quota", "too many requests", "overloaded",
               "resource_exhausted", "credit balance")


# -- providers ---------------------------------------------------------------------------------

class ClaudeCLI:
    kind = "claude_cli"

    def __init__(self, cli_path: str | None = None, timeout_seconds: float = 600, workdir: Path | None = None,
                 name: str = "claude", models: dict[str, str] | None = None):
        self.name = name
        self.cli_path = find_cli(cli_path)
        self.timeout = timeout_seconds
        self.models = {"plan": "sonnet", "review": "sonnet", "triage": "haiku", **(models or {})}
        self.share_track_record = True
        # A neutral folder: the project's CLAUDE.md and hooks must not leak into research prompts.
        self.workdir = workdir or PROJECT_ROOT / "data" / "llm_work"

    def available(self) -> bool:
        return self.cli_path is not None

    def describe(self) -> str:
        return self.cli_path or "Claude CLI not found"

    def model_for(self, role: str) -> str:
        return self.models.get(role) or self.models.get("plan") or role

    def run(self, args: list[str], stdin: str | None = None, timeout: float | None = None) -> subprocess.CompletedProcess:
        if not self.cli_path:
            raise LLMNotLoggedIn("Claude CLI not found. Install Claude Code (claude.com/claude-code), sign in once by running "
                                 "`claude` in a terminal, or set research.cli_path to where it is.")
        self.workdir.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
        return subprocess.run([self.cli_path, *args], input=stdin, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", cwd=str(self.workdir), env=clean_env(),
                              timeout=timeout or self.timeout, creationflags=flags)

    def ask_json(self, system: str, prompt: str, schema: dict[str, Any], role: str = "plan") -> LLMReply:
        model = self.model_for(role)
        # --strict-mcp-config and --setting-sources project keep your personal plugins, hooks and MCP
        # servers out of the call. With them loaded every call carried about 50,000 extra tokens.
        args = ["-p", "--output-format", "json", "--model", model, "--tools", "", "--disable-slash-commands",
                "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "project",
                "--system-prompt", system, "--json-schema", json.dumps(schema)]
        envelope, duration = self._call(args, prompt)
        structured = envelope.get("structured_output")
        data = structured if isinstance(structured, dict) else extract_json(str(envelope.get("result") or ""))
        return self._reply(conform(data, schema), model, duration, envelope)

    def ask_text(self, system: str, prompt: str, role: str = "plan", web: bool = False) -> LLMReply:
        """A plain-text answer. With `web` the call may use Claude Code's WebSearch and WebFetch (nothing else:
        no files, no shell). The reply's data is {"text": ..., "web": whether web search was available}."""
        model = self.model_for(role)
        tools = "WebSearch,WebFetch" if web else ""
        args = ["-p", "--output-format", "json", "--model", model, "--tools", tools, "--disable-slash-commands",
                "--no-session-persistence", "--strict-mcp-config", "--setting-sources", "project", "--system-prompt", system]
        if web:
            args += ["--allowedTools", tools]
        envelope, duration = self._call(args, prompt)
        text = str(envelope.get("result") or "").strip()
        if not text:
            raise LLMError("Claude returned no text")
        return self._reply({"text": text, "web": web}, model, duration, envelope)

    def _call(self, args: list[str], prompt: str) -> tuple[dict[str, Any], int]:
        started = time.monotonic()
        try:
            proc = self.run(args, stdin=prompt)
        except subprocess.TimeoutExpired:
            raise LLMError(f"Claude did not answer within {self.timeout:.0f} s") from None
        duration = int((time.monotonic() - started) * 1000)
        try:
            envelope = json.loads(proc.stdout)
        except ValueError:
            raise LLMError(f"Claude CLI output was not JSON: {(proc.stdout or proc.stderr)[:300]}") from None
        if not isinstance(envelope, dict):
            raise LLMError("Claude CLI output had an unexpected shape")
        if envelope.get("is_error"):
            message = str(envelope.get("result") or envelope.get("terminal_reason") or "unknown error")
            low = message.lower()
            if "not logged in" in low or "/login" in low:
                raise LLMNotLoggedIn("Claude CLI is not logged in. Open a terminal and run `claude auth login` once "
                                     "(the same as `vault llm login`).")
            if any(word in low for word in QUOTA_WORDS):
                raise LLMQuota(f"Claude plan limit: {message[:200]}", seconds_until_reset(message))
            raise LLMError(f"Claude: {message[:300]}")
        return envelope, duration

    def _reply(self, data: dict[str, Any], model: str, duration: int, envelope: dict[str, Any]) -> LLMReply:
        usage = envelope.get("usage") or {}
        tokens_in = sum(int(usage.get(k) or 0) for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
        return LLMReply(data, model, duration, tokens_in or None, usage.get("output_tokens"), self.name)


# base_url, environment variable holding the key, where to get a key, model preferences (regex, best first)
PRESETS: dict[str, dict[str, Any]] = {
    # Claude with an API key (the Claude Platform's Messages API): not the Claude Code CLI, which uses a Claude login.
    # Checked against the API reference on 25 Dec 2026: version header, model ids, no `temperature` on this version.
    "claude_api": {"type": "anthropic", "base_url": "https://api.anthropic.com/v1", "key_env": "ANTHROPIC_API_KEY",
                   "key_url": "https://platform.claude.com/keys/api-keys", "models": {"default": "claude-opus-5-6"},
                   "api_version": "2026-10-21"},
    "gemini": {"base_url": "https://generativelanguage.googleapis.com/v1beta/openai", "key_env": "GEMINI_API_KEY",
               "key_url": "https://aistudio.google.com/apikey",
               "prefer": [r"gemini-[\d.]+-flash$", r"gemini-[\d.]+-flash-(?!lite|image|tts|live)", r"gemini-.*flash"],
               "avoid": r"image|tts|live|audio|embedding|lite|vision|thinking-exp"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY",
             "key_url": "https://console.groq.com/keys",
             "prefer": [r"gpt-oss-120b", r"llama-3\.3-70b", r"kimi", r"qwen", r"llama.*70b", r"llama"],
             "avoid": r"whisper|tts|guard|vision|safeguard|compound",
             # the free key counts tokens per minute (about 8K on the day free_tier.py was checked): a longer
             # prompt is refused whole, so it goes to another service. Learned again from the service's own answer.
             "max_prompt_chars": 22000},
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY",
                   "key_url": "https://openrouter.ai/keys",
                   "prefer": [r"nemotron.*ultra.*:free$", r"gemma-[\d.]+-\d\d+b.*:free$", r"deepseek.*:free$", r"qwen.*:free$",
                              r"gpt-oss.*:free$", r"llama.*70b.*:free$", r":free$"],
                   "avoid": r"vision|image|guard|embed|code|note|nano|-vl|small|lightning|omni|\b\d(\.\d)?b\b"},
    "cerebras": {"base_url": "https://api.cerebras.ai/v1", "key_env": "CEREBRAS_API_KEY",
                 "key_url": "https://cloud.cerebras.ai", "prefer": [r"gpt-oss-120b", r"qwen", r"llama.*70b", r"llama"],
                 "avoid": r"guard|embed"},
    "mistral": {"base_url": "https://api.mistral.ai/v1", "key_env": "MISTRAL_API_KEY",
                "key_url": "https://console.mistral.ai/api-keys",
                "prefer": [r"mistral-large-latest", r"mistral-medium-latest", r"mistral-small-latest"],
                "avoid": r"embed|ocr|moderation|voxtral|pixtral"},
    "ollama": {"base_url": "http://127.0.0.1:11434/v1", "key_env": "", "key_url": "https://ollama.com (runs on this computer)",
               "prefer": [r"qwen", r"llama", r"deepseek", r"mistral", r"."], "avoid": r"embed"},
    "deepseek": {"base_url": "https://api.deepseek.com/v1", "key_env": "DEEPSEEK_API_KEY", "key_url": "https://platform.deepseek.com/api_keys",
                 "prefer": [r"deepseek-chat", r"deepseek"], "avoid": r"embed"},
    "openai": {"base_url": "https://api.openai.com/v1", "key_env": "OPENAI_API_KEY", "key_url": "https://platform.openai.com/api-keys",
               "prefer": [r"^gpt-[\d.]+-mini$", r"^gpt-[\d.]+$", r"^gpt-"],
               "avoid": r"audio|realtime|image|embed|tts|transcribe|search|instruct|nano|codex|preview"},
    "xai": {"base_url": "https://api.x.ai/v1", "key_env": "XAI_API_KEY", "key_url": "https://console.x.ai",
            "prefer": [r"grok-[\d.]+-mini", r"grok-[\d.]+", r"grok"], "avoid": r"image|vision|embed"},
    "together": {"base_url": "https://api.together.xyz/v1", "key_env": "TOGETHER_API_KEY", "key_url": "https://api.together.ai/settings/api-keys",
                 "prefer": [r"llama-3\.3-70b.*turbo", r"qwen.*instruct", r"deepseek"], "avoid": r"vision|embed|guard|image"},
    "nvidia": {"base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY", "key_url": "https://build.nvidia.com",
               "prefer": [r"nemotron.*ultra", r"llama-3\.3-70b", r"qwen", r"deepseek"], "avoid": r"vision|embed|guard|reward|vlm"},
    # Added 2026-12-01; the endpoints and model lists were checked that day.
    "sambanova": {"base_url": "https://api.sambanova.ai/v1", "key_env": "SAMBANOVA_API_KEY",
                  "key_url": "https://cloud.sambanova.ai/apis",
                  "prefer": [r"gpt-oss-120b", r"glm", r"deepseek", r"llama.*70b", r"minimax", r"gemma"], "avoid": r"embed|guard|whisper"},
    "huggingface": {"base_url": "https://router.huggingface.co/v1", "key_env": "HF_TOKEN",
                    "key_url": "https://huggingface.co/settings/tokens",
                    "prefer": [r"gpt-oss-120b", r"deepseek-v[\d.]+-pro", r"kimi", r"glm-[\d.]+$", r"llama-3\.3-70b", r"qwen"],
                    "avoid": r"-vl|vision|coder|embed|guard|flash|mini|small|\b\d(\.\d)?b\b"},
    "cohere": {"base_url": "https://api.cohere.ai/compatibility/v1", "key_env": "COHERE_API_KEY",
               "key_url": "https://dashboard.cohere.com/api-keys",
               "prefer": [r"command-a", r"command-r-plus", r"command-r", r"command"], "avoid": r"embed|rerank|aya|vision|translate"},
    "zai": {"base_url": "https://api.z.ai/api/paas/v4", "key_env": "ZAI_API_KEY",
            "key_url": "https://z.ai/manage-apikey/apikey-list",
            "prefer": [r"glm-[\d.]+-flash$", r"glm-[\d.]+-flash", r"glm"], "avoid": r"v$|vision|image|video|embed|voice|ocr"},
    # Added 2026-12-04. A {NAME} in a base URL is filled from .env like a key (Cloudflare has the account in the path).
    "cloudflare": {"base_url": "https://api.cloudflare.com/client/v4/accounts/{CLOUDFLARE_ACCOUNT_ID}/ai/v1",
                   "key_env": "CLOUDFLARE_API_TOKEN", "key_url": "https://dash.cloudflare.com/profile/api-tokens",
                   "models": {"default": "@cf/meta/llama-3.3-70b-instruct-fp8-fast"},      # no model list on this endpoint
                   "prefer": [r"llama-3\.3-70b", r"qwen", r"llama"], "avoid": r"embed|guard|vision|whisper|tts"},
    # Singapore region. Alibaba's page (read 2026-12-04) gives a URL per workspace and marks dashscope-intl.aliyuncs.com
    # as the old one; no model list is documented for either service, so each has a default model from its docs.
    "alibaba": {"base_url": "https://{DASHSCOPE_WORKSPACE_ID}.ap-southeast-1.maas.aliyuncs.com/compatible-mode/v1",
                "key_env": "DASHSCOPE_API_KEY", "models": {"default": "qwen4-max"},
                "key_url": "https://modelstudio.console.alibabacloud.com/ap-southeast-1/settings/api-key",
                "prefer": [r"^qwen-plus", r"^qwen-max", r"^qwen-turbo", r"^qwen"],
                "avoid": r"vl|audio|tts|asr|embed|ocr|image|mt|omni|coder|rerank|wan|realtime"},
}
# Services with a free tier (a key without a card) on the day free_tier.py was checked. Limits change; the Test
# button shows what a key can do today.
FREE_PRESETS = free_tier.FREE_PRESETS
CLAUDE_MODELS = ["sonnet", "opus", "haiku"]          # Claude Code aliases; a full model id also works


def env_file_values(env_file: Path | None = None) -> dict[str, str]:
    path = env_file or PROJECT_ROOT / ".env"
    try:
        return {k: v for k, v in dotenv_values(path).items() if v}
    except OSError:
        return {}


def env_lookup(env_file: Path | None = None) -> Callable[[str], str | None]:
    """Keys from .env first (read now, so a key saved from the dashboard counts), then the environment."""
    values = env_file_values(env_file)
    return lambda name: values.get(name) or os.environ.get(name)


_KEY_NAME = re.compile(r"^[A-Z][A-Z0-9_]{2,60}$")
_URL_SLOT = re.compile(r"\{([A-Z][A-Z0-9_]{2,60})\}")        # {CLOUDFLARE_ACCOUNT_ID} in a base URL: a value from .env
_SLOT_VALUE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


def url_slots(base_url: str) -> list[str]:
    """Names of the .env values a base URL needs besides the key."""
    return _URL_SLOT.findall(base_url or "")
_KEY_VALUE = re.compile(r"^[A-Za-z0-9_\-.:/+=]{8,500}$")


def write_env_key(name: str, value: str | None, env_file: Path | None = None) -> None:
    """Set (or with None remove) one NAME=value line in the git-ignored .env, keeping every other line."""
    if not _KEY_NAME.match(name or ""):
        raise ValueError("Key name must look like GEMINI_API_KEY")
    if name.startswith("BRAIN_"):
        raise ValueError("BRAIN credentials cannot be changed here")
    if value is not None:
        value = value.strip()
        if not _KEY_VALUE.match(value):
            raise ValueError("That does not look like an API key (no spaces or quotes, 8 to 500 characters)")
    path = env_file or PROJECT_ROOT / ".env"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    out, done = [], False
    for line in lines:
        if re.match(rf"^\s*(export\s+)?{re.escape(name)}\s*=", line):
            if value is not None and not done:
                out.append(f"{name}={value}")
                done = True
            continue
        out.append(line)
    if value is not None and not done:
        out.append(f"{name}={value}")
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text("\n".join(out) + "\n", encoding="utf-8")
    os.replace(tmp, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def key_hint(value: str | None) -> str | None:
    return f"…{value[-4:]}" if value and len(value) >= 12 else ("set" if value else None)


def _natural(text: str) -> list[Any]:
    return [(1, int(p)) if p.isdigit() else (0, p) for p in re.split(r"(\d+)", text)]


class OpenAICompat:
    """Chat completions over HTTP for any OpenAI-compatible service (plain `requests`; this is
    not the BRAIN client and never touches BRAIN)."""

    kind = "openai_compat"

    def __init__(self, name: str, base_url: str, key_env: str = "", models: dict[str, str] | None = None,
                 prefer: list[str] | None = None, avoid: str = "", timeout_seconds: float = 300,
                 share_track_record: bool = False, key_url: str = "", session: Any = None,
                 env: Callable[[str], str | None] | None = None, max_prompt_chars: int = 0,
                 temperature: float | None = None, min_gap_seconds: float = 0.0):
        self.max_prompt_chars = int(max_prompt_chars or 0)     # 0 = no limit known; learned when the service says "too large"
        self.temperature = temperature                         # for JSON answers; None = 0.4
        self.min_gap = float(min_gap_seconds or 0.0)           # the chain asks another provider first inside this gap
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.key_env = key_env
        self.key_url = key_url
        self.models = dict(models or {})
        self.prefer = list(prefer or [r"."])
        self.avoid = avoid
        self.timeout = timeout_seconds
        self.share_track_record = share_track_record
        self._session = session or requests.Session()
        self._env = env or os.environ.get
        self._auto_model: str | None = None
        self._bad: set[str] = set()        # models this key cannot use (restricted, withdrawn)
        self._replaced: dict[str, str] = {}  # a configured model the service does not have -> the one used instead
        self._json_mode = True

    def _key(self) -> str | None:
        return ((self._env(self.key_env) or "").strip() or None) if self.key_env else None

    def _slot(self, name: str) -> str | None:
        value = (self._env(name) or "").strip()
        return value if _SLOT_VALUE.match(value) else None       # it goes into a URL: plain characters only

    def _url(self) -> str:
        return _URL_SLOT.sub(lambda m: self._slot(m.group(1)) or "", self.base_url)

    def missing(self) -> list[str]:
        """The .env values this provider still needs."""
        need = [self.key_env] if self.key_env and not self._key() else []
        return need + [name for name in url_slots(self.base_url) if not self._slot(name)]

    def available(self) -> bool:
        return not self.missing()

    def describe(self) -> str:
        if self.key_env and not self._key():
            return f"no key: put {self.key_env}=... in .env (free key: {self.key_url})"
        missing = self.missing()
        if missing:
            return f"not set up: put {missing[0]}=... in .env"
        return self._url()

    def _headers(self) -> dict[str, str]:
        key = self._key()
        return {"Authorization": f"Bearer {key}"} if key else {}

    def _fail(self, resp: requests.Response) -> LLMError:
        try:
            body = resp.json()
            if isinstance(body, list) and body:
                body = body[0]
            detail = body.get("error") if isinstance(body, dict) else body
            message = str((detail.get("message") if isinstance(detail, dict) else detail) or "")[:240]
        except ValueError:
            message = resp.text[:240]
        text = f"{self.name}: HTTP {resp.status_code} {message}".strip()
        if resp.status_code == 401 or (resp.status_code == 403 and not message):
            return LLMNotLoggedIn(f"{self.name}: key rejected (HTTP {resp.status_code}). Check {self.key_env} in .env.")
        low = message.lower()
        if resp.status_code == 413 or any(w in low for w in ("request too large", "context length", "maximum context",
                                                             "context window", "too many tokens", "reduce the length")):
            return LLMTooLong(text)
        if resp.status_code in (402, 429, 503, 529) or any(w in low for w in QUOTA_WORDS):
            wait = retry_hint(resp.headers, message)
            if wait is None and any(w in low for w in DAILY_WORDS):
                wait = 3600.0        # a limit per day: asking again in a minute only burns the next provider's turn
            return LLMQuota(text, wait)
        return LLMError(text)

    def list_models(self) -> list[str]:
        try:
            resp = self._session.get(f"{self._url()}/models", headers=self._headers(), timeout=30)
        except requests.RequestException as exc:
            raise LLMError(f"{self.name}: not reachable ({type(exc).__name__})") from None
        if resp.status_code != 200:
            raise self._fail(resp)
        items = (resp.json() or {}).get("data") or []
        return sorted({str(m.get("id") or "").removeprefix("models/") for m in items if isinstance(m, dict) and m.get("id")})

    def pick_model(self) -> str:
        """Best available model by the preference patterns; newest version among equals."""
        if self._auto_model is None:
            names = [m for m in self.list_models()
                     if m not in self._bad and not (self.avoid and re.search(self.avoid, m, re.IGNORECASE))]
            for pattern in self.prefer:
                matches = [m for m in names if re.search(pattern, m, re.IGNORECASE)]
                if matches:
                    self._auto_model = max(matches, key=_natural)
                    break
            else:
                raise LLMError(f"{self.name}: no usable model found; set one in config (see `vault llm models {self.name}`)")
        return self._auto_model

    def model_for(self, role: str) -> str:
        chosen = self.models.get(role) or self.models.get("default") or "auto"
        return self.pick_model() if chosen == "auto" else self._replaced.get(chosen, chosen)

    def ask_json(self, system: str, prompt: str, schema: dict[str, Any], role: str = "plan") -> LLMReply:
        system = (f"{system}\n\nReply with ONE JSON object and nothing else. It must follow this JSON schema "
                  f"(same keys, same types):\n{json.dumps(schema, separators=(',', ':'))}")
        text, model, usage, duration = self._complete(system, prompt, role, True,
                                                      0.4 if self.temperature is None else self.temperature)
        return LLMReply(conform(extract_json(text), schema), model, duration, usage.get("prompt_tokens"),
                        usage.get("completion_tokens"), self.name)

    def ask_text(self, system: str, prompt: str, role: str = "plan", web: bool = False) -> LLMReply:
        """A plain-text answer. These services are asked without web search, whatever `web` says: the reply's
        data is {"text": ..., "web": False}."""
        text, model, usage, duration = self._complete(system, prompt, role, False, 0.0)
        if not text.strip():
            raise LLMError(f"{self.name}: returned no text")
        return LLMReply({"text": text.strip(), "web": False}, model, duration, usage.get("prompt_tokens"),
                        usage.get("completion_tokens"), self.name)

    def _complete(self, system: str, prompt: str, role: str, want_json: bool, temperature: float) -> tuple[str, str, dict[str, Any], int]:
        if not self.available():
            raise LLMNotLoggedIn(f"{self.name}: {self.describe()}")
        auto = (self.models.get(role) or self.models.get("default") or "auto") == "auto"
        started = time.monotonic()
        resp, model = None, ""
        for attempt in range(4):
            model = self.model_for(role)
            payload: dict[str, Any] = {"model": model, "temperature": temperature, "messages": [
                {"role": "system", "content": system}, {"role": "user", "content": prompt}]}
            if want_json and self._json_mode:
                payload["response_format"] = {"type": "json_object"}
            try:
                resp = self._session.post(f"{self._url()}/chat/completions", json=payload, headers=self._headers(),
                                          timeout=self.timeout)
            except requests.Timeout:
                raise LLMError(f"{self.name} did not answer within {self.timeout:.0f} s") from None
            except requests.RequestException as exc:
                raise LLMError(f"{self.name}: not reachable ({type(exc).__name__})") from None
            if resp.status_code == 400 and want_json and self._json_mode and "response_format" in resp.text:
                self._json_mode = False        # this service has no JSON mode: ask in plain text
                continue
            if resp.status_code in (400, 403, 404) and auto and attempt < 3:
                self._bad.add(model)           # this model is not for us: let `auto` choose the next best
                self._auto_model = None
                continue
            if resp.status_code == 404 and not auto and attempt < 3 and self.prefer and model not in self._bad:
                # The model set for this service does not exist there (a name that changed, a typing mistake):
                # take the best one of the service's own list instead, when it has a list.
                self._bad.add(model)
                self._auto_model = None
                try:
                    self._replaced[model] = self.pick_model()
                except LLMError:
                    break
                continue
            break
        if resp.status_code == 404:
            raise LLMError(f"{self.name}: model {model!r} not found. Run `vault llm models {self.name}` or set it to auto.")
        if resp.status_code != 200:
            raise self._fail(resp)
        try:
            body = resp.json()
            text = body["choices"][0]["message"]["content"] or ""
        except (ValueError, KeyError, IndexError, TypeError):
            raise LLMError(f"{self.name}: unexpected response shape") from None
        return str(text), model, body.get("usage") or {}, int((time.monotonic() - started) * 1000)


class AnthropicAPI(OpenAICompat):
    """Claude through the Messages API with an API key (plain `requests`, like the other services here; the
    Anthropic SDK is not part of this project's stack). The key comes from .env and is sent only to the API host."""

    kind = "anthropic"
    DEFAULT_MODEL = "claude-opus-5-6"

    def __init__(self, *args: Any, api_version: str = "2026-10-21", max_tokens: int = 16000, thinking: str = "adaptive",
                 **kwargs: Any):
        super().__init__(*args, **kwargs)
        self.api_version = api_version
        self.max_tokens = int(max_tokens)
        self.thinking = thinking if thinking in ("adaptive", "off") else "adaptive"

    def describe(self) -> str:
        if not self._key():
            return f"no key: put {self.key_env}=... in .env (create a key: {self.key_url})"
        return self._url()

    def _headers(self) -> dict[str, str]:
        return {"x-api-key": self._key() or "", "anthropic-version": self.api_version, "content-type": "application/json"}

    def list_models(self) -> list[str]:
        try:
            resp = self._session.get(f"{self._url()}/models?limit=100", headers=self._headers(), timeout=30)
        except requests.RequestException as exc:
            raise LLMError(f"{self.name}: not reachable ({type(exc).__name__})") from None
        if resp.status_code != 200:
            raise self._fail(resp)
        items = (resp.json() or {}).get("data") or []
        return sorted({str(m.get("id")) for m in items if isinstance(m, dict) and m.get("id")})

    def model_for(self, role: str) -> str:
        chosen = self.models.get(role) or self.models.get("default") or "auto"
        return self.DEFAULT_MODEL if chosen == "auto" else chosen

    def _fail(self, resp: requests.Response) -> LLMError:
        error = super()._fail(resp)
        if resp.status_code == 402:        # no credit left: asking again in a minute changes nothing
            return LLMQuota(str(error), 3600.0)
        if resp.status_code in (500, 504) and not isinstance(error, LLMQuota):
            return LLMQuota(str(error), 120.0)
        return error

    def _complete(self, system: str, prompt: str, role: str, want_json: bool, temperature: float) -> tuple[str, str, dict[str, Any], int]:
        # `temperature` is not sent: the API version used here does not take sampling settings.
        if not self.available():
            raise LLMNotLoggedIn(f"{self.name}: {self.describe()}")
        model = self.model_for(role)
        started = time.monotonic()
        resp = None
        for _ in range(2):
            payload: dict[str, Any] = {"model": model, "max_tokens": self.max_tokens, "system": system,
                                       "messages": [{"role": "user", "content": prompt}]}
            if self.thinking == "adaptive":
                payload["thinking"] = {"type": "adaptive"}
            try:
                resp = self._session.post(f"{self._url()}/messages", json=payload, headers=self._headers(), timeout=self.timeout)
            except requests.Timeout:
                raise LLMError(f"{self.name} did not answer within {self.timeout:.0f} s") from None
            except requests.RequestException as exc:
                raise LLMError(f"{self.name}: not reachable ({type(exc).__name__})") from None
            if resp.status_code == 400 and self.thinking == "adaptive" and "thinking" in resp.text.lower():
                self.thinking = "off"          # this model does not take adaptive thinking: ask without it
                continue
            break
        if resp.status_code == 404:
            raise LLMError(f"{self.name}: model {model!r} not found. Press Load models on the Settings tab and pick one.")
        if resp.status_code != 200:
            raise self._fail(resp)
        try:
            body = resp.json()
            blocks = body["content"]
            text = "".join(str(b.get("text") or "") for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        except (ValueError, KeyError, TypeError, AttributeError):
            raise LLMError(f"{self.name}: unexpected response shape") from None
        stop = body.get("stop_reason")
        if stop == "refusal":
            raise LLMError(f"{self.name}: the model declined to answer this request")
        if stop == "max_tokens" and want_json:
            raise LLMError(f"{self.name}: the answer was cut off at {self.max_tokens} tokens (raise max_tokens for this provider)")
        usage = body.get("usage") or {}
        return text, str(body.get("model") or model), {"prompt_tokens": usage.get("input_tokens"),
                                                         "completion_tokens": usage.get("output_tokens")}, \
            int((time.monotonic() - started) * 1000)


def provider_kind(item: dict[str, Any]) -> str:
    """claude_cli (the Claude Code program), anthropic (Claude with an API key) or openai_compat (everything else)."""
    name = str(item.get("name") or "")
    if item.get("type") in ("claude_cli", "anthropic", "openai_compat"):
        return str(item["type"])
    if name == "claude":
        return "claude_cli"
    return str(PRESETS.get(str(item.get("preset") or name), {}).get("type") or "openai_compat")


# -- chain -------------------------------------------------------------------------------------

class LLMChain:
    """Providers in order of preference. A failing provider cools down; the next one answers."""

    def __init__(self, providers: list[Any], clock: Callable[[], float] = time.monotonic, quota_base: float = 900.0):
        self.providers = providers
        self.clock = clock
        # First rest after a limit the service gave no time for. 900 s suits a plan with a long window; a free key
        # mostly hits its per-minute limit, where a minute is enough (`research.free_pacing`). Doubles per strike.
        self.quota_base = float(quota_base)
        self.last: dict[str, float] = {}       # when each provider was last asked (for its `min_gap`)
        self.cool: dict[str, float] = {}
        self.status: dict[str, dict[str, Any]] = {p.name: {"state": "untried", "detail": ""} for p in providers}
        self._strikes: dict[str, int] = {}

    def names(self) -> list[str]:
        return [p.name for p in self.providers]

    def ready(self, skip: set[str] | None = None) -> list[Any]:
        now = self.clock()
        return [p for p in self.providers if p.name not in (skip or set()) and self.cool.get(p.name, 0.0) <= now]

    def retry_in(self, skip: set[str] | None = None) -> float:
        waits = [self.cool.get(p.name, 0.0) - self.clock() for p in self.providers if p.name not in (skip or set())]
        return max(min(waits), 5.0) if waits else 600.0

    def snapshot(self) -> list[dict[str, Any]]:
        now = self.clock()
        return [{"name": p.name, "kind": p.kind, **self.status[p.name],
                 "cooldown_seconds": max(0, round(self.cool.get(p.name, 0.0) - now))} for p in self.providers]

    def ask_json(self, system: str, prompt: str, schema: dict[str, Any], role: str = "plan", *,
                 private: str = "", skip: set[str] | None = None,
                 on_error: Callable[[str, str], None] | None = None) -> LLMReply:
        """`private` is appended only for providers allowed to see your own alphas
        (share_track_record). `on_error(provider, message)` is told about every failure."""
        return self._first(lambda provider: provider.ask_json(
            system, prompt + (private if private and getattr(provider, "share_track_record", False) else ""), schema, role),
            skip, on_error, size=lambda provider: len(system) + len(prompt) + (
                len(private) if private and getattr(provider, "share_track_record", False) else 0))

    def ask_text(self, system: str, prompt: str, role: str = "plan", *, web: bool = False, skip: set[str] | None = None,
                 on_error: Callable[[str, str], None] | None = None) -> LLMReply:
        """A plain-text answer from the first provider that can give one. `web`: a provider that can search the
        web does (reply.data["web"] says whether it could)."""
        return self._first(lambda provider: provider.ask_text(system, prompt, role, web), skip, on_error,
                           size=lambda provider: len(system) + len(prompt))

    def _in_turn(self, skip: set[str] | None) -> list[Any]:
        """The ready providers; one that was asked less than its own `min_gap` ago goes to the end of the line, so
        calls that come close together spread over the services instead of running into one per-minute limit."""
        now = self.clock()
        rested = lambda p: now - self.last.get(p.name, -1e9) >= float(getattr(p, "min_gap", 0.0) or 0.0)  # noqa: E731
        ready = self.ready(skip)
        return [p for p in ready if rested(p)] + [p for p in ready if not rested(p)]

    def _first(self, call: Callable[[Any], LLMReply], skip: set[str] | None,
               on_error: Callable[[str, str], None] | None, size: Callable[[Any], int] | None = None) -> LLMReply:
        problems = []
        for provider in self._in_turn(skip):
            chars = size(provider) if size else 0
            limit = int(getattr(provider, "max_prompt_chars", 0) or 0)
            if limit and chars > limit:
                # Not a failure of the provider: this one request is too big for it. No rest, no strike.
                problems.append(f"{provider.name}: prompt of {chars:,} characters is over its {limit:,}")
                continue
            self.last[provider.name] = self.clock()
            try:
                reply = call(provider)
            except LLMError as exc:
                if isinstance(exc, LLMTooLong) and chars:
                    # Remember the size it refused, a little lower: the next long prompt goes elsewhere at once.
                    provider.max_prompt_chars = min(limit or chars, int(chars * 0.85))
                    self.status[provider.name] = {"state": "ok", "detail": f"takes prompts up to about {provider.max_prompt_chars:,} characters"}
                    problems.append(str(exc)[:160])
                    if on_error:
                        on_error(provider.name, str(exc))
                    continue
                self._strikes[provider.name] = self._strikes.get(provider.name, 0) + 1
                wait = getattr(exc, "retry_in", None)
                if wait is None:
                    base = self.quota_base if isinstance(exc, LLMQuota) else exc.cooldown
                    wait = min(base * 2 ** (self._strikes[provider.name] - 1), 3 * 3600.0)
                self.cool[provider.name] = self.clock() + max(float(wait), 30.0 if self.quota_base >= 900.0 else 5.0)
                state = ("needs setup" if isinstance(exc, LLMNotLoggedIn) else "out of quota" if isinstance(exc, LLMQuota)
                         else "error")
                self.status[provider.name] = {"state": state, "detail": str(exc)[:240]}
                problems.append(str(exc)[:160])
                if on_error:
                    on_error(provider.name, str(exc))
                continue
            self._strikes[provider.name] = 0
            self.status[provider.name] = {"state": "ok", "detail": reply.model}
            reply.provider = provider.name
            return reply
        detail = "; ".join(problems) or "; ".join(
            f"{name}: {self.status[name]['state']}" for name in self.names() if name not in (skip or set())) or "no provider configured"
        raise LLMUnavailable(f"no LLM available ({detail})", self.retry_in(skip))


DEFAULT_PROVIDERS = [{"name": "claude", "type": "claude_cli"}, {"name": "gemini"}, {"name": "groq"},
                     {"name": "openrouter"}, {"name": "cerebras"}]


def claude_cli_allowed(research_cfg: dict[str, Any] | None) -> bool:
    """`research.claude_cli: false` leaves the Claude Code CLI out altogether: it is not asked and not offered."""
    return (research_cfg or {}).get("claude_cli", True) is not False


def default_providers(research_cfg: dict[str, Any] | None) -> list[dict[str, Any]]:
    """`research.providers`, or the built-in list when it is empty (without Claude where the CLI is switched off)."""
    cfg = research_cfg or {}
    listed = cfg.get("providers") or DEFAULT_PROVIDERS
    if claude_cli_allowed(cfg):
        return list(listed)
    return [p for p in listed if not (isinstance(p, dict) and (p.get("type") == "claude_cli" or (
        not p.get("type") and p.get("name") == "claude")))]


def build_chain(research_cfg: dict[str, Any] | None, clock: Callable[[], float] = time.monotonic,
                env_file: Path | None = None) -> LLMChain:
    """The provider chain described by `research.providers` in config/agent.yaml."""
    cfg = research_cfg or {}
    lookup = env_lookup(env_file)
    timeout = float(cfg.get("timeout_seconds", 600))
    free = bool(cfg.get("free_pacing", False))          # tuned for free keys: short rests, calls spread out
    gap = float(cfg.get("min_gap_seconds", 4.0 if free else 0.0))
    temperature = cfg.get("temperature")
    providers: list[Any] = []
    for item in default_providers(cfg):
        if not isinstance(item, dict) or not item.get("name") or item.get("enabled") is False:
            continue
        name = str(item["name"])
        kind = provider_kind(item)
        if kind == "claude_cli" and not claude_cli_allowed(cfg):
            continue
        if kind == "claude_cli":
            models = {"plan": cfg.get("plan_model"), "review": cfg.get("review_model"), "triage": cfg.get("triage_model")}
            models = {k: v for k, v in {**models, **(item.get("models") or {})}.items() if v}
            providers.append(ClaudeCLI(item.get("cli_path") or cfg.get("cli_path") or None, timeout, name=name, models=models))
            continue
        preset = PRESETS.get(str(item.get("preset") or name), {})
        base_url = item.get("base_url") or preset.get("base_url")
        if not base_url:
            continue
        if kind == "anthropic":
            providers.append(AnthropicAPI(
                name, base_url, item.get("key_env", preset.get("key_env", "ANTHROPIC_API_KEY")),
                item.get("models") or preset.get("models"), timeout_seconds=float(item.get("timeout_seconds", timeout)),
                share_track_record=bool(item.get("share_track_record", False)), key_url=preset.get("key_url", ""), env=lookup,
                max_prompt_chars=int(item.get("max_prompt_chars", 0) or 0), min_gap_seconds=float(item.get("min_gap_seconds", gap)),
                api_version=str(item.get("api_version") or preset.get("api_version") or "2026-10-21"),
                max_tokens=int(item.get("max_tokens", 16000)), thinking=str(item.get("thinking", "adaptive"))))
            continue
        providers.append(OpenAICompat(
            name, base_url, item.get("key_env", preset.get("key_env", "")), item.get("models") or preset.get("models"),
            item.get("prefer") or preset.get("prefer"), item.get("avoid", preset.get("avoid", "")),
            float(item.get("timeout_seconds", min(timeout, 300))), bool(item.get("share_track_record", False)),
            preset.get("key_url", ""), env=lookup,
            max_prompt_chars=int(item.get("max_prompt_chars", preset.get("max_prompt_chars", 0)) or 0),
            temperature=float(temperature) if temperature is not None else None,
            min_gap_seconds=float(item.get("min_gap_seconds", gap))))
    return LLMChain(providers, clock, quota_base=60.0 if free else 900.0)


def chain_signature(research_cfg: dict[str, Any] | None, env_file: Path | None = None) -> str:
    """Changes when the provider list or a key changes: the running agent then rebuilds its chain."""
    path = env_file or PROJECT_ROOT / ".env"
    try:
        stamp = path.stat().st_mtime
    except OSError:
        stamp = 0.0
    cfg = research_cfg or {}
    return json.dumps([cfg.get("providers"), cfg.get("plan_model"), cfg.get("review_model"), cfg.get("triage_model"), stamp,
                       cfg.get("claude_cli"), cfg.get("free_pacing"), cfg.get("temperature"), cfg.get("min_gap_seconds")],
                      sort_keys=True, default=str)
