"""LLM client for GENEVA: one function, query(prompt, model_id, ...) -> text.

Backends (argument `backend`, else $GENEVA_BACKEND, else chosen from the model name):
  anthropic  Claude through the Anthropic API (official SDK; key in $ANTHROPIC_API_KEY). Requests are streamed so
             long outputs don't hit HTTP timeouts. Effort: $GENEVA_CLAUDE_EFFORT (low|medium|high|xhigh|max; unset =
             model default). Thinking override: $GENEVA_CLAUDE_THINKING (adaptive|disabled; unset = model default).
             $ANTHROPIC_BASE_URL is honoured by the SDK, so an Anthropic-compatible gateway works too.
  bedrock    Claude through AWS Bedrock (anthropic.AnthropicBedrock; AWS credentials from the environment).
  vertex     Claude through Google Vertex AI (anthropic.AnthropicVertex; $VERTEX_PROJECT, $VERTEX_LOCATION).
  openai     OpenAI API (key in $OPENAI_API_KEY; $OPENAI_BASE_URL for a compatible endpoint).
  vllm       a local OpenAI-compatible server (vLLM), base URL $VLLM_BASE_URL (default http://localhost:8000/v1).
             Qwen3/3.5: thinking off (chat template enable_thinking=False), as in the paper's Qwen runs.
             gpt-oss: reasoning effort $GENEVA_REASONING_EFFORT (default medium; it cannot be turned off).

Default by model name: "claude" -> anthropic; qwen / gpt-oss / medgemma / kimi -> vllm; anything else -> openai.
If $GENEVA_TOKEN_LOG is set, every call appends one JSON line of token counts to that file.
"""
from __future__ import annotations

import datetime
import json
import os
import re
import sys
import threading
import time
from typing import Optional

_TOKEN_LOCK = threading.Lock()
_TOKEN_FH: dict = {}
_CLIENTS: dict = {}


def _log_tokens(backend: str, model: str, prompt_chars: int, inp, out, **extra) -> None:
    path = os.environ.get("GENEVA_TOKEN_LOG")
    if not path:
        return
    with _TOKEN_LOCK:
        if path not in _TOKEN_FH:
            if os.path.dirname(path):
                os.makedirs(os.path.dirname(path), exist_ok=True)
            _TOKEN_FH[path] = open(path, "a", buffering=1)
        rec = {"ts": time.time(), "pid": os.getpid(), "provider": backend, "model": model, "prompt_chars": prompt_chars,
               "input_tokens": inp, "output_tokens": out, **{k: v for k, v in extra.items() if v is not None}}
        _TOKEN_FH[path].write(json.dumps(rec, separators=(",", ":")) + "\n")


def default_backend(model_id: str) -> str:
    m = model_id.lower()
    if "claude" in m:
        return "anthropic"
    if any(k in m for k in ("qwen", "gpt-oss", "medgemma", "kimi")):
        return "vllm"
    return "openai"


def _client(backend: str):
    if backend in _CLIENTS:
        return _CLIENTS[backend]
    if backend == "anthropic":
        import anthropic
        c = anthropic.Anthropic(max_retries=0)
    elif backend == "bedrock":
        import anthropic
        c = anthropic.AnthropicBedrock(max_retries=0)
    elif backend == "vertex":
        import anthropic
        c = anthropic.AnthropicVertex(project_id=os.environ.get("VERTEX_PROJECT"),
                                      region=os.environ.get("VERTEX_LOCATION", "global"), max_retries=0)
    elif backend == "openai":
        import openai
        c = openai.OpenAI(max_retries=0)
    elif backend == "vllm":
        import openai
        c = openai.OpenAI(base_url=os.environ.get("VLLM_BASE_URL", "http://localhost:8000/v1"),
                          api_key=os.environ.get("VLLM_API_KEY", "EMPTY"), max_retries=0)
    else:
        raise ValueError(f"unknown backend {backend!r}: use anthropic, bedrock, vertex, openai or vllm")
    _CLIENTS[backend] = c
    return c


def _claude_rejects_temperature(model_id: str) -> bool:
    """Claude 5-family models (and Opus 4.x on some platforms) reject a temperature override."""
    m = model_id.lower()
    return "opus" in m or re.search(r"claude-(?:sonnet|opus|haiku|fable)-5", m) is not None


def _openai_reasoning(model_id: str) -> bool:
    """GPT-5-family and o-series: max_completion_tokens instead of max_tokens, no temperature override."""
    m = model_id.lower()
    return m.startswith("gpt-5") or re.match(r"o\d", m) is not None


def _claude_call(backend, model_id, prompt, max_tokens, timeout, temperature) -> str:
    kw = {"model": model_id, "max_tokens": max_tokens, "messages": [{"role": "user", "content": prompt}],
          "timeout": timeout}
    if not _claude_rejects_temperature(model_id):
        kw["temperature"] = temperature
    thinking = (os.environ.get("GENEVA_CLAUDE_THINKING") or "").strip().lower()
    if thinking:
        kw["thinking"] = {"type": thinking}
    effort = (os.environ.get("GENEVA_CLAUDE_EFFORT") or "").strip().lower()
    if effort:
        kw["output_config"] = {"effort": effort}
    with _client(backend).messages.stream(**kw) as stream:
        resp = stream.get_final_message()
    if resp.stop_reason == "refusal":
        raise RuntimeError(f"{model_id} refused the request")
    if resp.stop_reason == "max_tokens":
        print(f"    WARNING: {model_id} hit max_tokens={max_tokens}; response truncated", file=sys.stderr, flush=True)
    u = resp.usage
    _log_tokens(backend, model_id, len(prompt), u.input_tokens, u.output_tokens)
    return "".join(b.text for b in resp.content if getattr(b, "type", None) == "text")


def _openai_call(backend, model_id, prompt, max_tokens, timeout, temperature, seed, repetition_penalty) -> str:
    kw: dict = {}
    if backend == "vllm":
        m = model_id.lower()
        kw["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        if "kimi" in m:
            kw["extra_body"]["chat_template_kwargs"] = {"thinking": os.environ.get("GENEVA_VLLM_THINKING", "0") == "1"}
        if "gpt-oss" in m:
            kw["reasoning_effort"] = os.environ.get("GENEVA_REASONING_EFFORT", "medium")
        if repetition_penalty is not None:
            kw["extra_body"]["repetition_penalty"] = repetition_penalty
    if seed is not None:
        kw["seed"] = seed
    if backend == "openai" and _openai_reasoning(model_id):
        kw["max_completion_tokens"] = max_tokens
    else:
        kw["temperature"] = temperature
        kw["max_tokens"] = max_tokens
    resp = _client(backend).chat.completions.create(model=model_id, messages=[{"role": "user", "content": prompt}],
                                                    timeout=timeout, **kw)
    if resp.choices[0].finish_reason == "length":
        print(f"    WARNING: {model_id} hit max_tokens={max_tokens}; response truncated", file=sys.stderr, flush=True)
    u = resp.usage
    _log_tokens(backend, model_id, len(prompt), u and u.prompt_tokens, u and u.completion_tokens)
    return resp.choices[0].message.content


def _shrink_on_context_overflow(err: Exception, current: int) -> Optional[int]:
    """vLLM 'maximum context length' errors: a max_tokens that fits, or None."""
    s = str(err)
    mc, mi = re.search(r"maximum context length is (\d+)", s), re.search(r"(\d+)\s+input tokens", s)
    if not (mc and mi):
        return None
    new = int(mc.group(1)) - int(mi.group(1)) - 256
    return new if 256 <= new < current else None


_TRANSIENT = ("timeout", "timed out", "rate limit", "overloaded", "connection", "peer closed", "incomplete chunked",
              "429", "499", "500", "502", "503", "504", "529")


def query(prompt: str, model_id: str, URL: str = "", api_key: str = "", temperature: float = 0.0,
          max_tokens: Optional[int] = None, timeout: int = 900, max_retries: int = 3, backend: Optional[str] = None,
          seed: Optional[int] = None, repetition_penalty: Optional[float] = None) -> str:
    """Send one user prompt and return the text reply. `URL` and `api_key` are kept for call-site compatibility and
    ignored: keys and endpoints come from the environment (see the module docstring)."""
    max_tokens = max_tokens or 4096
    timeout = max(timeout, int(max_tokens / 40) + 300)          # big budgets need more wall-clock
    max_retries = max(max_retries, int(os.environ.get("GENEVA_MAX_RETRIES") or 0))
    backend = backend or os.environ.get("GENEVA_BACKEND") or default_backend(model_id)
    for attempt in range(max_retries):
        try:
            if backend in ("anthropic", "bedrock", "vertex"):
                return _claude_call(backend, model_id, prompt, max_tokens, timeout, temperature)
            return _openai_call(backend, model_id, prompt, max_tokens, timeout, temperature, seed, repetition_penalty)
        except Exception as e:  # noqa: BLE001 - retry transient failures, re-raise the rest
            shrunk = _shrink_on_context_overflow(e, max_tokens)
            if shrunk and attempt < max_retries - 1:
                print(f"    context overflow for {model_id}: max_tokens {max_tokens} -> {shrunk}")
                max_tokens = shrunk
                continue
            if any(k in str(e).lower() for k in _TRANSIENT) and attempt < max_retries - 1:
                wait = min(120, 5 * 3 ** attempt)
                print(f"    transient error ({type(e).__name__}: {e}); retry {attempt + 2}/{max_retries} in {wait}s")
                time.sleep(wait)
                continue
            raise RuntimeError(f"request failed for {model_id} (backend={backend}) after {attempt + 1} attempt(s): {e}") from e
    raise RuntimeError(f"request failed for {model_id}")


def log_error(save_dir: str, patient_id: str, error_msg: str) -> None:
    """Append a timestamped error entry to <save_dir>/error_log.txt."""
    with open(os.path.join(save_dir, "error_log.txt"), "a") as f:
        f.write(f"[{datetime.datetime.now():%Y-%m-%d %H:%M:%S}] Patient ID: {patient_id}\nError: {error_msg}\n{'-' * 80}\n")
