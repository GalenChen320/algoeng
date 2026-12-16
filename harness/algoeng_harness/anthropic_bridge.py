"""Translate Anthropic Messages <-> OpenAI Chat Completions.

The optional Claude Code adapter uses this for text and tool calls.
Images, documents and server-side tools are outside its scope.
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Iterator

STOP_REASON = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "end_turn",
    None: "end_turn",
}


def _text_of(blocks: Any) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        return ""
    out = []
    for b in blocks:
        if isinstance(b, str):
            out.append(b)
        elif isinstance(b, dict) and b.get("type") == "text":
            out.append(b.get("text", ""))
    return "\n".join(x for x in out if x)


CACHE_MIN_CHARS = 8000  # ~2k tokens: below Anthropic's minimum cacheable prefix, skip


def _has_breakpoint(content: Any) -> bool:
    return isinstance(content, list) and any(
        isinstance(b, dict) and b.get("cache_control") for b in content
    )


def add_cache_breakpoints(body: dict, msgs: list[dict]) -> None:
    """Carry the request's cache breakpoints over to the converted messages, in place.

    Claude Code resends the whole history every step, so without caching every step is billed as
    fresh input (measured: 2.2 G input tokens for one 51-task run, 0 of them cached). It already
    places its own `cache_control` marks -- on the system blocks and on the last settled message --
    but flattening Anthropic content blocks into OpenAI strings drops them, which is why the first
    attempt at this still missed on every step.

    Anthropic matches the cached prefix in the order tools -> system -> messages, so a breakpoint
    only takes effect if everything before it is byte-identical. `tools` is 30 kB here and carries
    no mark of its own, so the last tool is marked as well; otherwise the tool definitions are
    re-read on every step and nothing before the first marked message can ever hit.

    The final message is deliberately left unmarked: it is the new turn, differs every step, and a
    breakpoint there would only write an entry that is already stale. Pairs with the gateway's
    cache_task_id, which pins the conversation to the account holding the cache.
    """
    marked = False
    # 1. system: Claude Code marks its own blocks. Flattening loses the marks, so re-apply one as
    #    long as the request had any -- the size floor only applies when we decide on our own.
    if msgs and msgs[0].get("role") == "system":
        text = msgs[0].get("content")
        if (
            isinstance(text, str)
            and text
            and (_has_breakpoint(body.get("system")) or len(text) >= CACHE_MIN_CHARS)
        ):
            msgs[0]["content"] = [
                {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
            ]
            marked = True

    # 2. messages: mirror the position Claude Code marked. It marks the last *settled* turn, which
    #    is normally the final element of the request (the new turn is appended by the next step),
    #    so that position must be honoured rather than skipped.
    src = body.get("messages") or []
    for i in range(len(src) - 1, -1, -1):
        if not _has_breakpoint(src[i].get("content")):
            continue
        # One source message can expand into several (tool_result turns are split out), so walk
        # back from the proportional position to the nearest block that can carry a mark.
        start = len(msgs) - 1 if i == len(src) - 1 else min(i, len(msgs) - 1)
        for j in range(start, -1, -1):
            text = msgs[j].get("content")
            if isinstance(text, str) and text:
                msgs[j]["content"] = [
                    {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
                ]
                marked = True
                break
        break
    return marked


def to_openai(body: dict) -> dict:
    """Anthropic /v1/messages request -> OpenAI /v1/chat/completions request."""
    msgs: list[dict] = []
    if body.get("system"):
        sys_text = _text_of(body["system"])
        if sys_text:
            msgs.append({"role": "system", "content": sys_text})

    for m in body.get("messages", []):
        role = m.get("role", "user")
        content = m.get("content")
        if isinstance(content, str):
            msgs.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue

        texts: list[str] = []
        tool_calls: list[dict] = []
        # tool_results must become their own `tool` messages, emitted before the text turn
        pending_results: list[dict] = []
        for b in content:
            if not isinstance(b, dict):
                continue
            kind = b.get("type")
            if kind == "text":
                texts.append(b.get("text", ""))
            elif kind == "thinking":
                pass
            elif kind == "tool_use":
                tool_calls.append(
                    {
                        "id": b.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "type": "function",
                        "function": {
                            "name": b.get("name", ""),
                            "arguments": json.dumps(b.get("input") or {}),
                        },
                    }
                )
            elif kind == "tool_result":
                raw = b.get("content")
                text = _text_of(raw) if not isinstance(raw, str) else raw
                if b.get("is_error"):
                    text = f"Error: {text}"
                pending_results.append(
                    {
                        "role": "tool",
                        "tool_call_id": b.get("tool_use_id", ""),
                        "content": text or "(no output)",
                    }
                )
            elif kind == "image":
                texts.append("[image omitted]")

        msgs.extend(pending_results)
        if tool_calls:
            msgs.append(
                {
                    "role": "assistant",
                    "content": "\n".join(t for t in texts if t) or None,
                    "tool_calls": tool_calls,
                }
            )
        elif texts:
            msgs.append({"role": role, "content": "\n".join(t for t in texts if t)})

    cached = add_cache_breakpoints(body, msgs)

    out: dict[str, Any] = {
        "model": body.get("model"),
        "messages": msgs,
        "stream": bool(body.get("stream")),
    }
    if body.get("max_tokens"):
        out["max_tokens"] = body["max_tokens"]
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("stop_sequences", "stop"),
    ):
        if body.get(src) is not None:
            out[dst] = body[src]
    if out["stream"]:
        out["stream_options"] = {"include_usage": True}

    if body.get("tools"):
        fns = []
        for t in body["tools"]:
            if not isinstance(t, dict) or not t.get("name"):
                continue
            fns.append(
                {
                    "type": "function",
                    "function": {
                        "name": t["name"],
                        "description": (t.get("description") or "")[:1024],
                        "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
                    },
                }
            )
        if fns:
            # Anthropic matches the cached prefix as tools -> system -> messages, so the tool
            # definitions (~30 kB, and identical for the whole session) must be inside it too.
            if cached:
                fns[-1]["cache_control"] = {"type": "ephemeral"}
            out["tools"] = fns

    tc = body.get("tool_choice")
    if isinstance(tc, dict):
        kind = tc.get("type")
        if kind == "any":
            out["tool_choice"] = "required"
        elif kind == "tool" and tc.get("name"):
            out["tool_choice"] = {"type": "function", "function": {"name": tc["name"]}}
        elif kind == "none":
            out["tool_choice"] = "none"
        else:
            out["tool_choice"] = "auto"
    return out


def _usage(u: dict | None) -> dict:
    """OpenAI usage -> Anthropic usage.

    The gateway reports cache accounting both at the top level and under prompt_tokens_details;
    it must be carried over, otherwise every cached step is billed as fresh input in our own
    reporting. Anthropic's input_tokens counts only the uncached part, while OpenAI's
    prompt_tokens is the total, so the cached tokens are subtracted out.
    """
    # Providers spell the cache counters differently: Anthropic via Bedrock reports them at the
    # top level, Moonshot only inside prompt_tokens_details and as `cache_write_tokens`.
    u = u or {}
    det = u.get("prompt_tokens_details") or {}
    read = u.get("cache_read_input_tokens") or det.get("cached_tokens") or 0
    write = (
        u.get("cache_creation_input_tokens")
        or det.get("cache_creation_tokens")
        or det.get("cache_write_tokens")
        or 0
    )
    prompt = u.get("prompt_tokens", 0)
    return {
        "input_tokens": max(prompt - read - write, 0) if prompt else 0,
        "output_tokens": u.get("completion_tokens", 0),
        "cache_creation_input_tokens": write,
        "cache_read_input_tokens": read,
    }


# Rough tokens-per-character for mixed English prose + source code. Biased low (i.e. the token
# estimate comes out high) so that a client using this for context management compacts a little
# early rather than overflowing.
_CHARS_PER_TOKEN = 3.9


def estimate_input_tokens(body: dict) -> int:
    """Approximate prompt size of an Anthropic request.

    Needed because OpenAI streaming only reports usage in its final chunk, while Anthropic sends
    `input_tokens` up front in `message_start` -- and because this gateway has no
    /v1/messages/count_tokens, which Claude Code polls for context management. The exact count
    replaces this estimate in `message_delta` as soon as the upstream reports it.
    """
    chars = 0
    sys_blocks = body.get("system")
    chars += len(_text_of(sys_blocks)) if sys_blocks else 0
    for m in body.get("messages", []):
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for b in c:
                if not isinstance(b, dict):
                    continue
                kind = b.get("type")
                if kind == "text":
                    chars += len(b.get("text", ""))
                elif kind == "thinking":
                    chars += len(b.get("thinking", ""))
                elif kind == "tool_use":
                    chars += len(b.get("name", "")) + len(json.dumps(b.get("input") or {}))
                elif kind == "tool_result":
                    raw = b.get("content")
                    chars += len(raw if isinstance(raw, str) else _text_of(raw))
                elif kind == "image":
                    chars += 4000  # a screenshot is ~1.2k tokens
    for t in body.get("tools") or []:
        if isinstance(t, dict):
            chars += (
                len(t.get("name", ""))
                + len(t.get("description") or "")
                + len(json.dumps(t.get("input_schema") or {}))
            )
    # +3 tokens of framing per message, as Anthropic/OpenAI both add role scaffolding
    return int(chars / _CHARS_PER_TOKEN) + 3 * (len(body.get("messages") or []) + 1)


def from_openai(resp: dict, model: str) -> dict:
    """OpenAI chat-completion response -> Anthropic message response."""
    choice = (resp.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    blocks: list[dict] = []
    if msg.get("reasoning_content"):
        blocks.append({"type": "thinking", "thinking": msg["reasoning_content"], "signature": ""})
    if msg.get("content"):
        blocks.append({"type": "text", "text": msg["content"]})
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except ValueError:
            args = {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                "name": fn.get("name", ""),
                "input": args,
            }
        )
    if not blocks:
        blocks.append({"type": "text", "text": ""})
    return {
        "id": resp.get("id") or f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": blocks,
        "stop_reason": STOP_REASON.get(choice.get("finish_reason"), "end_turn"),
        "stop_sequence": None,
        "usage": _usage(resp.get("usage")),
    }


def _sse(event: str, data: dict) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


class StreamTranslator:
    """Feed OpenAI SSE lines in, get Anthropic SSE frames out.

    Anthropic's shape is a strict envelope: message_start, then for each content block
    content_block_start / content_block_delta* / content_block_stop, then message_delta and
    message_stop. OpenAI instead sends flat deltas, with tool-call arguments arriving as text
    fragments addressed by a tool index, so blocks are opened lazily and closed on switch.
    """

    def __init__(self, model: str, input_tokens: int = 0):
        self.model = model
        self.msg_id = f"msg_{uuid.uuid4().hex[:24]}"
        self.started = False
        self.index = -1  # current Anthropic content block index
        self.open_kind: str | None = None  # 'thinking' | 'text' | 'tool'
        self.tool_slot: dict[int, int] = {}  # OpenAI tool index -> Anthropic block index
        self.stop_reason = "end_turn"
        # input_tokens starts as the local estimate: OpenAI only reports usage in its last
        # chunk, but Anthropic clients read it from message_start to track context growth.
        self.usage = {
            "input_tokens": input_tokens,
            "output_tokens": 0,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
        }
        self.done = False

    # -- framing helpers ---------------------------------------------------
    def _start(self) -> Iterator[bytes]:
        self.started = True
        yield _sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": self.model,
                    "content": [],
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": self.usage,
                },
            },
        )

    def _close_block(self) -> Iterator[bytes]:
        if self.open_kind is not None:
            yield _sse("content_block_stop", {"type": "content_block_stop", "index": self.index})
            self.open_kind = None

    def _open(self, kind: str, block: dict) -> Iterator[bytes]:
        yield from self._close_block()
        self.index += 1
        self.open_kind = kind
        yield _sse(
            "content_block_start",
            {"type": "content_block_start", "index": self.index, "content_block": block},
        )

    # -- main feed ---------------------------------------------------------
    def feed(self, chunk: dict) -> Iterator[bytes]:
        if self.done:
            return
        if not self.started:
            yield from self._start()

        if chunk.get("usage"):
            real = _usage(chunk["usage"])
            # Keep the estimate only if the upstream reported nothing at all. input_tokens alone
            # may legitimately be 0 once the whole prefix is served from cache, so the fallback
            # must not key on it -- that would double-count a fully cached step.
            if not any(
                (
                    real["input_tokens"],
                    real["cache_read_input_tokens"],
                    real["cache_creation_input_tokens"],
                )
            ):
                real["input_tokens"] = self.usage["input_tokens"]
            self.usage = real
        choice = (chunk.get("choices") or [{}])[0]
        delta = choice.get("delta") or {}

        if delta.get("reasoning_content"):
            if self.open_kind != "thinking":
                yield from self._open(
                    "thinking", {"type": "thinking", "thinking": "", "signature": ""}
                )
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self.index,
                    "delta": {"type": "thinking_delta", "thinking": delta["reasoning_content"]},
                },
            )

        if delta.get("content"):
            if self.open_kind != "text":
                yield from self._open("text", {"type": "text", "text": ""})
            yield _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self.index,
                    "delta": {"type": "text_delta", "text": delta["content"]},
                },
            )

        for tc in delta.get("tool_calls") or []:
            slot = tc.get("index", 0)
            fn = tc.get("function") or {}
            if slot not in self.tool_slot:
                yield from self._open(
                    "tool",
                    {
                        "type": "tool_use",
                        "id": tc.get("id") or f"call_{uuid.uuid4().hex[:24]}",
                        "name": fn.get("name") or "",
                        "input": {},
                    },
                )
                self.tool_slot[slot] = self.index
            if fn.get("arguments"):
                yield _sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self.tool_slot[slot],
                        "delta": {"type": "input_json_delta", "partial_json": fn["arguments"]},
                    },
                )

        if choice.get("finish_reason"):
            self.stop_reason = STOP_REASON.get(choice["finish_reason"], "end_turn")

    def finish(self) -> Iterator[bytes]:
        if self.done:
            return
        self.done = True
        if not self.started:
            yield from self._start()
        yield from self._close_block()
        # report the upstream's exact counts here, superseding the message_start estimate
        yield _sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": self.stop_reason, "stop_sequence": None},
                "usage": dict(self.usage),
            },
        )
        yield _sse("message_stop", {"type": "message_stop"})

    @staticmethod
    def ping() -> bytes:
        return _sse("ping", {"type": "ping"})

    @staticmethod
    def error(message: str) -> bytes:
        return _sse(
            "error",
            {"type": "error", "error": {"type": "overloaded_error", "message": message[:400]}},
        )


def iter_openai_sse(raw: Iterator[bytes]) -> Iterator[dict | None]:
    """Yield parsed OpenAI SSE payloads; None marks [DONE]."""
    buf = b""
    for piece in raw:
        buf += piece
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            line = line.strip()
            if not line or not line.startswith(b"data:"):
                continue
            payload = line[5:].strip()
            if payload == b"[DONE]":
                yield None
                return
            try:
                yield json.loads(payload)
            except ValueError:
                continue
