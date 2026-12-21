"""LLM clients for answering (and, optionally, summarising history) during evaluation.

All clients answer at temperature 0 and are wrapped in :class:`CachedLLM`, a disk cache keyed
by ``sha256(model | max_tokens | messages)``: re-running the eval never pays twice and returns
identical answers. ``dry`` makes no calls at all (used for the dry run and cost estimates).

The default answering model is LOCAL: ``ollama:qwen2.5:3b-instruct`` (no paid API). The eval
then counts tokens with the matching Hugging Face tokenizer ``hf:Qwen/Qwen2.5-3B-Instruct``,
and :class:`OllamaChat` sends the assembler's own ChatML render in Ollama's *raw* mode, so the
model sees byte for byte the prompt whose tokens the assembler counted: budgets are exact.
For a hosted model whose tokenizer differs (e.g. Claude, whose tokenizer is not public) the
budgets are approximate; see docs/TECHNICAL.md (Limitations).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from assembler.schema import ChatMessage
from assembler.template import DEFAULT_TEMPLATE, ChatTemplate
from eval.sysmem import free_ram_gb


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int | None  # as billed by the provider (None for dry runs)
    output_tokens: int
    cached: bool = False
    llm_ms: float | None = None  # wall time of the original (uncached) call


class LLM(Protocol):
    name: str

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion: ...


# USD per million tokens (input, output). List prices as known when this was written; CHECK
# the provider's pricing page before relying on an estimate. Override with --price-in/out.
PRICES: dict[str, tuple[float, float]] = {
    "gpt-4o-mini": (0.15, 0.60),
}
# The eval answers with a free local model, so its cost metric is HYPOTHETICAL: what the same
# prompt tokens would cost per 1,000 requests if served by a hosted model at these list prices.
HYPOTHETICAL_PRICE_MODEL = "gpt-4o-mini"


class DryRunLLM:
    """No API call: returns an empty answer. Lets the whole pipeline (assembly, metrics,
    token and cost accounting) run before any LLM budget is spent."""

    name = "dry"

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        return Completion("", None, 0)


# What the current call is for (question id, budget, method), set by the caller (run_eval)
# so that every timeout / error line in the log says which call it was.
CALL_LABEL: ContextVar[str] = ContextVar("call_label", default="")
MAX_RETRIES = 2  # 1 attempt + at most 2 retries


def is_timeout(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError | socket.timeout):
        return True
    return isinstance(exc, urllib.error.URLError) and isinstance(
        exc.reason, TimeoutError | socket.timeout
    )


def _retry(fn: Callable[[], Completion], retries: int = MAX_RETRIES) -> Completion:
    """Call ``fn``; on failure log it (with :data:`CALL_LABEL`) and retry with a short
    backoff, at most ``retries`` times, then re-raise."""
    attempts = retries + 1
    for k in range(attempts):
        try:
            return fn()
        except Exception as exc:  # timeouts, rate limits, transient errors
            kind = "timeout" if is_timeout(exc) else "error"
            print(
                f"[{kind}] {CALL_LABEL.get() or '?'} attempt {k + 1}/{attempts}: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
            if k == attempts - 1:
                raise
            time.sleep(2**k)
    raise AssertionError("unreachable")


class OpenAIChat:
    def __init__(self, model: str = "gpt-4o-mini", seed: int = 42) -> None:
        from openai import OpenAI  # lazy: optional dependency

        self.name = f"openai:{model}"
        self.model = model
        self.seed = seed
        self._client = OpenAI()

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        def call() -> Completion:
            r = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": m.role, "content": m.content} for m in messages],
                temperature=0,
                max_tokens=max(1, max_tokens),
                seed=self.seed,
            )
            u = r.usage
            return Completion(
                r.choices[0].message.content or "",
                u.prompt_tokens if u else None,
                u.completion_tokens if u else 0,
            )

        return _retry(call)


class AnthropicChat:
    def __init__(self, model: str) -> None:
        from anthropic import Anthropic  # lazy: optional dependency

        self.name = f"anthropic:{model}"
        self.model = model
        self._client = Anthropic()

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        system = "\n\n".join(m.content for m in messages if m.role == "system")
        rest = [{"role": m.role, "content": m.content} for m in messages if m.role != "system"]

        def call() -> Completion:
            r = self._client.messages.create(
                model=self.model,
                system=system,
                messages=rest,
                max_tokens=max(1, max_tokens),
                temperature=0,
            )
            text = "".join(getattr(b, "text", "") for b in r.content)
            return Completion(text, r.usage.input_tokens, r.usage.output_tokens)

        return _retry(call)


PostFn = Callable[[str, dict[str, object], float], dict[str, object]]


def _post_json(url: str, body: dict[str, object], timeout: float) -> dict[str, object]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 (local Ollama URL)
        out: dict[str, object] = json.loads(r.read().decode("utf-8"))
        return out


def _gb(x: float | None) -> str:
    return f"{x:.2f} GB" if x is not None else "n/a"


def _loaded_models(host: str, timeout: float = 5.0) -> set[str] | None:
    try:
        with urllib.request.urlopen(f"{host}/api/ps", timeout=timeout) as r:  # noqa: S310
            d = json.loads(r.read().decode("utf-8"))
        return {str(m.get("name")) for m in d.get("models", [])}
    except Exception:  # server busy or down: unknown
        return None


def reset_ollama(
    model: str,
    reason: str,
    host: str = "http://localhost:11434",
    wait_s: float = 60.0,
    run: Callable[..., object] = subprocess.run,
    loaded: Callable[[str], set[str] | None] = _loaded_models,
    free_ram: Callable[[], float | None] = free_ram_gb,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Preventive reset: unload ``model`` (``ollama stop``), wait until Ollama reports it
    gone, and log ``[reset]`` with free RAM before and after. Call it only BETWEEN calls.

    Why: on this laptop Ollama's llama-server grows with use (model 2.3 GB; the process went
    4.5 -> 6.8 GB within an hour on 2026-11-27) until the free-RAM guard stops the run.
    Unloading returns that memory; the next call reloads the model (a few seconds). Answers
    are unaffected (temperature 0, fixed seed, same options) and cached answers are reused.
    A failed reset is logged and the run simply continues."""
    before = free_ram()
    exe = shutil.which("ollama") or os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe")
    try:
        run([exe, "stop", model], capture_output=True, text=True, timeout=wait_s, check=True)
    except Exception as exc:
        print(f"[reset] {reason}: ollama stop {model} FAILED ({type(exc).__name__}: {exc}); "
              f"continuing, free RAM {_gb(before)}", flush=True)  # fmt: skip
        return
    waited = 0.0
    while waited < wait_s:
        names = loaded(host)
        if names is not None and model not in names:
            break
        sleep(1.0)
        waited += 1.0
    sleep(2.0)  # let the OS take the pages back before measuring
    print(f"[reset] {reason}: ollama stop {model}; free RAM {_gb(before)} -> {_gb(free_ram())}",
          flush=True)  # fmt: skip


class OllamaChat:
    """A local model served by Ollama (``http://localhost:11434``; override with OLLAMA_HOST).

    Raw mode: the prompt is the assembler's ChatML render (``ChatTemplate.render``), the same
    string the assembler counted, so Ollama's own chat template is bypassed and cannot add or
    trim anything. Greedy decoding (temperature 0, fixed seed), ``num_predict`` = the output
    reserve, and one fixed ``num_ctx`` for every call: changing it reloads the model, and a
    prompt longer than ``num_ctx`` would be truncated *silently* (run_eval refuses that).
    """

    def __init__(
        self,
        model: str,
        num_ctx: int = 10_240,
        seed: int = 42,
        host: str | None = None,
        template: ChatTemplate = DEFAULT_TEMPLATE,
        post: PostFn = _post_json,
        timeout_s: float = 180.0,
    ) -> None:
        host = host or os.environ.get("OLLAMA_HOST") or "http://localhost:11434"
        self.host = host if host.startswith("http") else f"http://{host}"
        self.name = f"ollama:{model}"
        self.model = model
        self.num_ctx = num_ctx
        self.seed = seed
        self.template = template
        self._post = post
        self.timeout_s = timeout_s

    def reset(self, reason: str) -> None:
        reset_ollama(self.model, reason, host=self.host)

    def payload(self, messages: Sequence[ChatMessage], max_tokens: int) -> dict[str, object]:
        return {
            "model": self.model,
            "prompt": self.template.render([(m.role, m.content) for m in messages]),
            "raw": True,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "seed": self.seed,
                "num_predict": max(1, max_tokens),
                "num_ctx": self.num_ctx,
                "stop": ["<|im_end|>", "<|im_start|>", "<|endoftext|>"],
            },
        }

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        body = self.payload(messages, max_tokens)

        def call() -> Completion:
            t0 = time.perf_counter()
            d = self._post(f"{self.host}/api/generate", body, self.timeout_s)
            ms = (time.perf_counter() - t0) * 1000
            pe, ev = d.get("prompt_eval_count"), d.get("eval_count")
            return Completion(
                str(d.get("response", "")),
                pe if isinstance(pe, int) else None,
                ev if isinstance(ev, int) else 0,
                llm_ms=ms,
            )

        return _retry(call)


class CachedLLM:
    """Disk cache (one JSON file per request) around any :class:`LLM`."""

    def __init__(self, llm: LLM, cache_dir: Path) -> None:
        self.llm = llm
        self.name = llm.name
        self.dir = cache_dir / llm.name.replace(":", "_").replace("/", "_")
        self._lock = threading.Lock()
        self.calls = 0
        self.hits = 0

    def reset(self, reason: str) -> bool:
        """Preventive server reset, if the wrapped client supports one (Ollama)."""
        fn = getattr(self.llm, "reset", None)
        if fn is None:
            return False
        fn(reason)
        return True

    def _key(self, messages: Sequence[ChatMessage], max_tokens: int) -> str:
        body = json.dumps(
            [self.name, max_tokens, [m.model_dump() for m in messages]],
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(body.encode("utf-8")).hexdigest()

    def has(self, messages: Sequence[ChatMessage], max_tokens: int) -> bool:
        """Whether this request's answer is already cached (no model call needed)."""
        return (self.dir / f"{self._key(messages, max_tokens)}.json").exists()

    def complete(self, messages: Sequence[ChatMessage], max_tokens: int) -> Completion:
        path = self.dir / f"{self._key(messages, max_tokens)}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8"))
            with self._lock:
                self.hits += 1
            return Completion(
                d["text"], d["prompt_tokens"], d["output_tokens"], True, d.get("llm_ms")
            )
        out = self.llm.complete(messages, max_tokens)
        with self._lock:
            self.calls += 1
        if self.llm.name != "dry":
            self.dir.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps(
                    {
                        "text": out.text,
                        "prompt_tokens": out.prompt_tokens,
                        "output_tokens": out.output_tokens,
                        "llm_ms": out.llm_ms,
                    }
                ),
                encoding="utf-8",
            )
        return out


def make_llm(spec: str, cache_dir: Path, num_ctx: int = 10_240) -> CachedLLM:
    """``dry`` | ``ollama:<model>`` | ``openai:<model>`` | ``anthropic:<model>``."""
    if spec == "dry":
        return CachedLLM(DryRunLLM(), cache_dir)
    provider, _, model = spec.partition(":")
    if provider == "ollama":
        if not model:
            raise SystemExit("give a model: ollama:<model>, e.g. ollama:qwen2.5:3b-instruct")
        return CachedLLM(OllamaChat(model, num_ctx=num_ctx), cache_dir)
    if provider == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            raise SystemExit("OPENAI_API_KEY is not set")
        return CachedLLM(OpenAIChat(model or "gpt-4o-mini"), cache_dir)
    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY") or not model:
            raise SystemExit("set ANTHROPIC_API_KEY and give a model: anthropic:<model-id>")
        return CachedLLM(AnthropicChat(model), cache_dir)
    raise SystemExit(f"unknown --llm {spec!r}")


def summarizer_fn(llm: LLM, max_tokens: int = 256) -> Callable[[str], str]:
    """Adapt an answering LLM to the ``llm_fn(prompt) -> str`` that SummarizeCompressor
    expects (the summary prompt itself comes from assembler.compress).

    ``fn.name`` carries the model name: SummarizeCompressor keys its disk cache by it, so a
    dry run's empty summaries can never be served to a real model (without it, every
    llm_fn shared the key ``"llm"``)."""

    def fn(prompt: str) -> str:
        return llm.complete([ChatMessage(role="user", content=prompt)], max_tokens).text

    fn.name = f"{llm.name}|max_tokens={max_tokens}"  # type: ignore[attr-defined]
    return fn
