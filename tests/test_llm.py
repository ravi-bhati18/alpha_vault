"""LLM provider chain: fallback, cooldowns, the OpenAI-compatible provider, reply checking."""

import json
from datetime import datetime

import pytest

from vault.agent.llm import (LLMChain, LLMError, LLMNotLoggedIn, LLMQuota, LLMReply, LLMUnavailable, OpenAICompat,
                             build_chain, conform, seconds_until_reset)

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}, "n": {"type": "integer"},
                                           "items": {"type": "array", "items": {"type": "string"}},
                                           "side": {"type": "string", "enum": ["positive", "negative"]}},
          "required": ["ok", "n", "items", "side"], "additionalProperties": False}


class Provider:
    kind = "fake"

    def __init__(self, name, error=None, share=False):
        self.name, self.error, self.share_track_record = name, error, share
        self.prompts = []

    def ask_json(self, system, prompt, schema, role):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LLMReply({"from": self.name}, f"{self.name}-model", 5)


def test_chain_falls_through_to_the_next_provider_and_rests_the_failed_one(clock):
    claude = Provider("claude", LLMQuota("Claude plan limit", 3600.0), share=True)
    gemini, groq = Provider("gemini"), Provider("groq")
    chain = LLMChain([claude, gemini, groq], clock)
    seen = []
    reply = chain.ask_json("s", "prompt", {}, "plan", private=" +MY ALPHAS", on_error=lambda n, m: seen.append((n, m)))
    assert (reply.provider, reply.data) == ("gemini", {"from": "gemini"})
    assert seen == [("claude", "Claude plan limit")]
    assert claude.prompts == ["prompt +MY ALPHAS"] and gemini.prompts == ["prompt"]      # my alphas only go to Claude

    chain.ask_json("s", "p2", {}, "plan")
    assert len(claude.prompts) == 1 and len(gemini.prompts) == 2                           # claude rests for the hour
    state = {p["name"]: p for p in chain.snapshot()}
    assert state["claude"]["state"] == "out of quota" and 3500 < state["claude"]["cooldown_seconds"] <= 3600
    assert state["gemini"]["state"] == "ok" and state["groq"]["state"] == "untried"

    clock.sleep(3601)
    claude.error = None
    assert chain.ask_json("s", "p3", {}, "plan").provider == "claude"                      # back first once it recovers


def test_chain_reports_when_nobody_can_answer(clock):
    chain = LLMChain([Provider("a", LLMNotLoggedIn("a: no key")), Provider("b", LLMError("b: HTTP 500"))], clock)
    with pytest.raises(LLMUnavailable) as info:
        chain.ask_json("s", "p", {}, "plan")
    assert "a: no key" in str(info.value) and "b: HTTP 500" in str(info.value)
    assert 100 <= info.value.retry_in <= 130                                               # the shortest cooldown (b: 120 s)
    assert chain.ready() == []
    with pytest.raises(LLMUnavailable):                                                    # no call is made while all rest
        chain.ask_json("s", "p", {}, "plan", skip={"a"})
    assert LLMChain([], clock).retry_in() == 600.0


def test_skip_keeps_a_capped_provider_out(clock):
    a, b = Provider("a"), Provider("b")
    assert LLMChain([a, b], clock).ask_json("s", "p", {}, "plan", skip={"a"}).provider == "b" and a.prompts == []


def test_reset_time_is_read_from_the_claude_message():
    now = datetime(2026, 11, 16, 23, 10)
    message = "You've hit your 5-hour limit · resets 1:40am (Asia/Kolkata)"
    assert seconds_until_reset(message, now) == pytest.approx(2.5 * 3600 + 60)
    assert seconds_until_reset("resets 11pm", now) == pytest.approx(24 * 3600 - 600 + 60)   # already past today: tomorrow
    assert seconds_until_reset("something else", now) is None


def test_conform_repairs_small_slips_and_rejects_wrong_shapes():
    assert conform({"ok": "true", "n": "3", "side": "Positive", "extra": 1}, SCHEMA) == {"ok": True, "n": 3, "items": [], "side": "positive"}
    for bad in ({"ok": True, "n": "many", "items": [], "side": "positive"}, {"ok": True, "n": 1, "items": {}, "side": "positive"},
                {"ok": True, "n": 1, "items": [], "side": "sideways"}, {"n": 1, "items": [], "side": "positive"}, []):
        with pytest.raises(LLMError):
            conform(bad, SCHEMA)


class Resp:
    def __init__(self, status, body, headers=None):
        self.status_code, self._body, self.headers = status, body, headers or {}
        self.text = json.dumps(body)

    def json(self):
        return self._body


class Http:
    """Stands in for requests.Session against an OpenAI-compatible service."""

    def __init__(self, models, replies):
        self.models, self.replies, self.posts, self.headers_seen = models, list(replies), [], []

    def get(self, url, headers=None, timeout=None):
        self.headers_seen.append(headers)
        return Resp(200, {"data": [{"id": m} for m in self.models]})

    def post(self, url, json=None, headers=None, timeout=None):
        self.posts.append(json)
        self.headers_seen.append(headers)
        return self.replies.pop(0)


def _answer(obj, prefix=""):
    return Resp(200, {"choices": [{"message": {"content": prefix + json.dumps(obj)}}], "usage": {"prompt_tokens": 900, "completion_tokens": 40}})


GOOD = {"ok": True, "n": 2, "items": ["a"], "side": "negative"}


def test_openai_compatible_provider_picks_a_model_and_parses_the_reply():
    http = Http(["models/gemini-2.0-flash", "models/gemini-2.5-flash", "models/gemini-2.5-flash-lite", "models/gemini-2.5-flash-image",
                 "models/text-embedding-004"], [_answer(GOOD, "Here is the JSON:\n")])
    p = OpenAICompat("gemini", "https://llm.test/v1", "GEMINI_API_KEY", prefer=[r"gemini-[\d.]+-flash$"], avoid=r"image|lite|embedding",
                     session=http, env={"GEMINI_API_KEY": "k-123"}.get)
    reply = p.ask_json("system text", "user text", SCHEMA, "plan")
    assert reply.data == GOOD and reply.model == "gemini-2.5-flash" and (reply.input_tokens, reply.output_tokens) == (900, 40)
    sent = http.posts[0]
    assert sent["model"] == "gemini-2.5-flash" and sent["response_format"] == {"type": "json_object"}
    assert "JSON schema" in sent["messages"][0]["content"] and sent["messages"][1]["content"] == "user text"
    assert all(h == {"Authorization": "Bearer k-123"} for h in http.headers_seen)
    assert "k-123" not in p.describe()


def test_openai_compatible_provider_errors_are_classified():
    env = {"K": "secret"}.get
    no_key = OpenAICompat("groq", "https://llm.test/v1", "GROQ_API_KEY", session=Http([], []), env={}.get)
    assert not no_key.available() and "GROQ_API_KEY" in no_key.describe()
    with pytest.raises(LLMNotLoggedIn):
        no_key.ask_json("s", "p", SCHEMA)

    limited = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "m1"}, env=env,
                           session=Http([], [Resp(429, {"error": {"message": "Rate limit reached"}}, {"Retry-After": "42"})]))
    with pytest.raises(LLMQuota) as info:
        limited.ask_json("s", "p", SCHEMA)
    assert info.value.retry_in == 42.0

    rejected = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "m1"}, env=env,
                            session=Http([], [Resp(401, {"error": {"message": "bad key"}})]))
    with pytest.raises(LLMNotLoggedIn) as info:
        rejected.ask_json("s", "p", SCHEMA)
    assert "secret" not in str(info.value)

    # No JSON mode on this service: the provider asks again in plain text and still parses the answer.
    http = Http([], [Resp(400, {"error": {"message": "response_format is not supported"}}), _answer(GOOD)])
    plain = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "m1"}, env=env, session=http)
    assert plain.ask_json("s", "p", SCHEMA).data == GOOD and "response_format" not in http.posts[1]

    wrong = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "m1"}, env=env,
                         session=Http([], [_answer({"ok": True})]))
    with pytest.raises(LLMError):                                                          # shape check: missing keys
        wrong.ask_json("s", "p", SCHEMA)


def test_build_chain_from_config(tmp_path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("GEMINI_API_KEY=from-env-file\n", encoding="utf-8")
    chain = build_chain({"plan_model": "opus", "providers": [
        {"name": "claude", "type": "claude_cli"}, {"name": "gemini"}, {"name": "off", "base_url": "https://x/v1", "enabled": False},
        {"name": "mine", "base_url": "https://host/v1", "key_env": "", "models": {"default": "local-1"}, "share_track_record": True},
        {"name": "nonsense"}]}, env_file=tmp_path / ".env")
    assert chain.names() == ["claude", "gemini", "mine"]
    claude, gemini, mine = chain.providers
    assert claude.model_for("plan") == "opus" and claude.model_for("triage") == "haiku" and claude.share_track_record
    assert gemini.available() and gemini.base_url.endswith("/v1beta/openai") and not gemini.share_track_record
    assert mine.available() and mine.model_for("review") == "local-1" and mine.share_track_record
    assert len(build_chain({}).providers) == 5                                             # defaults: claude + four free services


def test_a_model_the_service_does_not_have_is_replaced_from_its_own_list_and_numbers_must_be_finite():
    env = {"K": "secret"}.get
    http = Http(["qwen-plus", "qwen-vl-max", "text-embedding-v3"],
                [Resp(404, {"error": {"message": "model not found"}}), _answer(GOOD), _answer(GOOD)])
    p = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "no-such-model"}, prefer=[r"^qwen-plus", r"^qwen"],
                     avoid=r"vl|embed", env=env, session=http)
    reply = p.ask_json("s", "p", SCHEMA)
    assert reply.data == GOOD and reply.model == "qwen-plus" and [x["model"] for x in http.posts] == ["no-such-model", "qwen-plus"]
    assert p.ask_json("s", "p", SCHEMA).model == "qwen-plus" and len(http.posts) == 3          # remembered for this run
    # a service without a preference list: the plain error, as before
    bare = OpenAICompat("x", "https://llm.test/v1", "K", models={"default": "gone"}, env=env,
                        session=Http([], [Resp(404, {"error": {"message": "nope"}})]))
    with pytest.raises(LLMError, match="not found"):
        bare.ask_json("s", "p", SCHEMA)
    for bad in (float("nan"), float("inf")):
        with pytest.raises(LLMError, match="finite"):
            conform({**GOOD, "n": bad}, SCHEMA)


def test_a_plain_text_answer_and_the_chain_falls_through_to_the_next_provider():
    """SPC test runs and other plain-text calls: no JSON mode, temperature 0, and a provider that fails hands over."""
    from vault.agent.llm import ClaudeCLI, LLMChain

    http = Http([], [Resp(429, {"error": {"message": "quota exceeded"}})])
    empty = OpenAICompat("first", "https://llm.test/v1", "K", models={"default": "m1"}, env={"K": "s"}.get, session=http)
    http2 = Http([], [Resp(200, {"choices": [{"message": {"content": "  the portfolio  "}}], "usage": {"prompt_tokens": 5}})])
    good = OpenAICompat("second", "https://llm.test/v1", "K", models={"default": "m2"}, env={"K": "s"}.get, session=http2)
    failed = []
    reply = LLMChain([empty, good]).ask_text("sys", "the prompt", "review", web=True, on_error=lambda n, m: failed.append(n))
    assert reply.data == {"text": "the portfolio", "web": False} and reply.provider == "second" and failed == ["first"]
    sent = http2.posts[0]
    assert "response_format" not in sent and sent["temperature"] == 0.0 and sent["messages"][1]["content"] == "the prompt"
    assert "JSON" not in sent["messages"][0]["content"]

    class Cli(ClaudeCLI):                   # Claude may search the web for such a call, and use nothing else
        def __init__(self):
            super().__init__(cli_path=None)
            self.cli_path, self.seen = "claude", []

        def run(self, args, stdin=None, timeout=None):
            self.seen.append(args)

            class Done:
                stdout, stderr = json.dumps({"result": "answer", "usage": {"input_tokens": 3, "output_tokens": 2}}), ""
            return Done()

    cli = Cli()
    assert cli.ask_text("sys", "p", "review", web=True).data == {"text": "answer", "web": True}
    args = cli.seen[0]
    assert args[args.index("--tools") + 1] == "WebSearch,WebFetch" and args[args.index("--allowedTools") + 1] == "WebSearch,WebFetch"
    assert cli.ask_text("sys", "p", "review").data["web"] is False
    assert cli.seen[1][cli.seen[1].index("--tools") + 1] == "" and "--allowedTools" not in cli.seen[1]


# -- Claude with an API key (Messages API) -------------------------------------------------------

def _claude(text, stop="end_turn", thinking=True):
    blocks = ([{"type": "thinking", "thinking": "weighing it", "signature": "s"}] if thinking else []) + [{"type": "text", "text": text}]
    return Resp(200, {"type": "message", "role": "assistant", "model": "claude-opus-5-6", "content": blocks, "stop_reason": stop,
                      "usage": {"input_tokens": 900, "output_tokens": 40}})


def test_claude_with_an_api_key_asks_the_messages_api_and_reads_the_text_blocks():
    from vault.agent.llm import AnthropicAPI, LLMNotLoggedIn, LLMQuota, build_chain, provider_kind

    http = Http([], [_claude(json.dumps(GOOD))])
    llm = AnthropicAPI("claude_api", "https://api.test/v1", "ANTHROPIC_API_KEY", {"default": "claude-opus-5-6", "triage": "claude-haiku-5-5"},
                       session=http, env={"ANTHROPIC_API_KEY": "sk-test-1"}.get)
    reply = llm.ask_json("You are a quant.", "Answer.", SCHEMA)
    assert reply.data == GOOD and reply.provider == "claude_api" and reply.model == "claude-opus-5-6"
    assert (reply.input_tokens, reply.output_tokens) == (900, 40)
    sent, headers = http.posts[0], http.headers_seen[0]
    assert set(sent) == {"model", "max_tokens", "system", "messages", "thinking"}            # no temperature on this API version
    assert sent["model"] == "claude-opus-5-6" and sent["thinking"] == {"type": "adaptive"} and sent["max_tokens"] == 16000
    assert sent["messages"] == [{"role": "user", "content": "Answer."}] and sent["system"].startswith("You are a quant.")
    assert headers == {"x-api-key": "sk-test-1", "anthropic-version": "2026-10-21", "content-type": "application/json"}
    assert llm.model_for("triage") == "claude-haiku-5-5" and llm.model_for("review") == "claude-opus-5-6"

    # a model that does not take adaptive thinking: asked again without it, and not offered it again
    http = Http([], [Resp(400, {"type": "error", "error": {"type": "invalid_request_error", "message": "thinking: adaptive is not supported"}}),
                     _claude("plain words", thinking=False), _claude("again", thinking=False)])
    llm = AnthropicAPI("claude_api", "https://api.test/v1", "K", session=http, env={"K": "sk"}.get)
    assert llm.ask_text("s", "p").data == {"text": "plain words", "web": False}
    assert "thinking" in http.posts[0] and "thinking" not in http.posts[1]
    assert llm.ask_text("s", "p").data["text"] == "again" and "thinking" not in http.posts[2]

    def failing(resp):
        return AnthropicAPI("claude_api", "https://api.test/v1", "K", session=Http([], [resp]), env={"K": "sk-secret-9"}.get)

    with pytest.raises(LLMNotLoggedIn) as bad:
        failing(Resp(401, {"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}})).ask_text("s", "p")
    assert "ANTHROPIC" not in str(bad.value) and "sk-secret-9" not in str(bad.value) and "Check K in .env" in str(bad.value)
    with pytest.raises(LLMQuota) as limited:
        failing(Resp(429, {"type": "error", "error": {"type": "rate_limit_error", "message": "rate limit"}}, {"Retry-After": "30"})).ask_text("s", "p")
    assert limited.value.retry_in == 30
    with pytest.raises(LLMQuota) as broke:
        failing(Resp(402, {"type": "error", "error": {"type": "billing_error", "message": "credit balance is too low"}})).ask_text("s", "p")
    assert broke.value.retry_in == 3600
    with pytest.raises(LLMQuota):
        failing(Resp(529, {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}})).ask_text("s", "p")
    with pytest.raises(LLMError, match="cut off"):
        failing(_claude('{"ok": tr', stop="max_tokens")).ask_json("s", "p", SCHEMA)
    with pytest.raises(LLMError, match="declined"):
        failing(_claude("", stop="refusal")).ask_text("s", "p")
    assert not AnthropicAPI("claude_api", "https://api.test/v1", "K", session=Http([], []), env={}.get).available()

    # in the provider list it is a preset of its own kind, next to the Claude Code CLI
    assert provider_kind({"name": "claude_api"}) == "anthropic" and provider_kind({"name": "claude"}) == "claude_cli"
    assert provider_kind({"name": "groq"}) == "openai_compat"
    chain = build_chain({"claude_cli": False, "providers": [{"name": "claude_api"}, {"name": "groq"}]})
    first = chain.providers[0]
    assert isinstance(first, AnthropicAPI) and first.base_url == "https://api.anthropic.com/v1" and first.key_env == "ANTHROPIC_API_KEY"
    assert first.model_for("plan") == "claude-opus-5-6" and first.share_track_record is False
