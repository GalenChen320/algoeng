#!/usr/bin/env python3
"""Host-side LLM gateway proxy for AlgoEng agent runs.

The proxy limits concurrent requests, retries transient failures and sends
a bearer token from the host. Only the configured protocol is exposed.
"""

from __future__ import annotations

import argparse
import asyncio
import ipaddress
import json
import os
import random
import re
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algoeng_harness.anthropic_bridge import (  # noqa: E402
    StreamTranslator,
    estimate_input_tokens,
    from_openai,
    to_openai,
)
from algoeng_harness.launch import runtime_identity  # noqa: E402
from algoeng_harness.run_config import CACHE_TRIAL_HEADER, RunConfig  # noqa: E402

TRANSIENT_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}
TRANSIENT_BODY = re.compile(
    r"no deployments available|try again in|too many concurrent|rate.?limit|overloaded|"
    r"temporarily unavailable|please retry|capacity|"
    r"service unavailable",
    re.I,
)


def read_key(path: Path) -> str:
    from dotenv import dotenv_values

    value = dotenv_values(path, interpolate=False).get("ALGOENG_API_KEY")
    if not value or any(c.isspace() for c in value):
        raise SystemExit("Provide ALGOENG_API_KEY in the selected .env file")
    return value


class KeyStore:
    """Re-reads the key file whenever it changes, so rotating the token needs no restart
    (restarting would break the agents' in-flight streams)."""

    def __init__(self, path: Path):
        self.path = path
        self._key = read_key(path)
        self._mtime = path.stat().st_mtime

    def get(self) -> str:
        try:
            mtime = self.path.stat().st_mtime
        except OSError:
            return self._key
        if mtime != self._mtime:
            try:
                new = read_key(self.path)
            except SystemExit:
                return self._key  # file mid-edit / emptied: keep the last good key
            if new != self._key:
                print("model_proxy: gateway configuration reloaded", flush=True)
            self._mtime, self._key = mtime, new
        return self._key


class Breaker:
    """Global backoff shared by every in-flight request.

    The gateway cools a deployment down when it is hit during a bad spell and then answers
    "No deployments available ... cooldown_list=[...]" to everyone. Retrying hard keeps it in
    that state, so on any transient failure all callers pause together -- honouring the
    "Try again in N seconds" hint when the gateway provides one.
    """

    def __init__(self, base: float, max_: float):
        self._base, self._max = base, max_
        self._until = 0.0
        self._streak = 0
        self._lock = asyncio.Lock()

    @property
    def paused_for(self) -> float:
        return max(0.0, self._until - time.monotonic())

    async def wait(self) -> None:
        while (left := self.paused_for) > 0:
            await asyncio.sleep(min(left, 1.0))

    async def fail(self, hint_sec: float | None) -> float:
        async with self._lock:
            self._streak += 1
            delay = hint_sec if hint_sec else min(self._base * self._streak, self._max)
            delay = min(max(delay, 1.0), self._max)
            self._until = max(self._until, time.monotonic() + delay)
            return delay

    async def ok(self) -> None:
        async with self._lock:
            self._streak = 0


RETRY_HINT = re.compile(r"try again in (\d+(?:\.\d+)?)\s*second", re.I)


class Limiter:
    """Global concurrency cap + token bucket, shared by every trial."""

    def __init__(self, concurrency: int, rpm: float):
        self._sem = asyncio.Semaphore(concurrency)
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def __aenter__(self):
        await self._sem.acquire()
        try:
            return await self._pace()
        except BaseException:
            self._sem.release()
            raise

    async def _pace(self):
        if self._interval:
            while True:
                async with self._lock:
                    now = time.monotonic()
                    if now >= self._next:
                        self._next = max(now, self._next) + self._interval
                        return self
                    wait = self._next - now
                await asyncio.sleep(wait)
        return self

    async def __aexit__(self, *exc):
        self._sem.release()


def build_app(
    args: argparse.Namespace, keys: KeyStore, upstream_client: httpx.AsyncClient | None = None
) -> FastAPI:
    config = args.run_config
    config.validate()
    identity = runtime_identity(
        config,
        args.upstream,
        str(args.key_file),
        args.concurrency,
        args.rpm,
        cache_task_id=args.cache_task_id,
    )
    allowed_nets = [
        ipaddress.ip_network(c.strip()) for c in (args.allow_from or "").split(",") if c.strip()
    ]
    if not allowed_nets:
        raise ValueError("Set an explicit proxy allowlist")
    limiter = Limiter(args.concurrency, args.rpm)
    breaker = Breaker(args.breaker_base, args.breaker_max)
    client = upstream_client or httpx.AsyncClient(
        base_url=args.upstream.rstrip("/"),
        timeout=httpx.Timeout(connect=30.0, read=args.read_timeout, write=60.0, pool=None),
        trust_env=False,
    )

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await client.aclose()

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)

    stats = {"requests": 0, "retries": 0, "failed": 0, "started": time.time()}
    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_lock = asyncio.Lock()

    async def record(row: dict) -> None:
        async with log_lock:
            with log_path.open("a") as f:
                f.write(json.dumps(row) + "\n")

    @app.middleware("http")
    async def guard(request: Request, call_next):
        """Limit proxy requests to known methods, paths and client networks."""
        path = request.url.path
        api_paths = {
            "responses": {"/v1/responses"},
            "chat": {"/v1/chat/completions"},
            "messages": {"/v1/messages", "/v1/messages/count_tokens"},
        }[config.protocol]
        if path not in {"/healthz", *api_paths}:
            return JSONResponse({"error": "not found"}, status_code=404)
        if request.method != ("GET" if path == "/healthz" else "POST"):
            return JSONResponse({"error": "method not allowed"}, status_code=405)
        host = request.client.host if request.client else ""
        if allowed_nets:
            try:
                ok = any(ipaddress.ip_address(host) in n for n in allowed_nets)
            except ValueError:
                ok = False
            if not ok:
                return JSONResponse({"error": "forbidden"}, status_code=403)
        return await call_next(request)

    @app.get("/healthz")
    async def healthz():
        return {
            "ok": True,
            "upstream": args.upstream,
            "concurrency": args.concurrency,
            "rpm": args.rpm,
            "paused_for": round(breaker.paused_for, 1),
            "uptime_sec": round(time.time() - stats["started"]),
            "runtime_identity": identity,
            "configuration": config.public(),
            "cache_task_id": args.cache_task_id,
            **stats,
        }

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request):
        """Served locally: the gateway has no such route, and a 404 leaves Claude Code with no
        way to measure its context (its own compaction thresholds depend on it)."""
        try:
            parsed = json.loads(await request.body() or b"{}")
            if not isinstance(parsed, dict) or not isinstance(parsed.get("messages", []), list):
                raise ValueError("invalid token-count request")
            n = estimate_input_tokens(parsed)
        except (ValueError, TypeError, AttributeError):
            return JSONResponse({"error": "invalid token-count request"}, status_code=400)
        await record(
            {
                "t": time.strftime("%H:%M:%S"),
                "path": "v1/messages/count_tokens",
                "status": 200,
                "attempt": 0,
                "local": True,
                "input_tokens": n,
                "sec": 0.0,
            }
        )
        return JSONResponse({"input_tokens": n})

    @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "PATCH", "DELETE"])
    async def forward(path: str, request: Request):
        body = await request.body()
        try:
            parsed = json.loads(body)
            if not isinstance(parsed, dict):
                raise ValueError("request must be a JSON object")
            bridge = config.protocol == "messages"
            chat = config.protocol in {"messages", "chat"}
            wire_body = config.apply_request(
                to_openai(parsed) if bridge else parsed, "chat" if chat else "responses"
            )
            if chat and wire_body.get("stream"):
                wire_body["stream_options"] = {
                    **(wire_body.get("stream_options") or {}),
                    "include_usage": True,
                }
        except (ValueError, TypeError, AttributeError) as exc:
            return JSONResponse(
                {"error": {"type": "invalid_request_error", "message": str(exc)}}, status_code=400
            )
        wants_stream = bool(parsed.get("stream"))
        model = config.model
        ctid = ""
        if args.cache_task_id:
            trial_ids = request.headers.getlist(CACHE_TRIAL_HEADER)
            if len(trial_ids) != 1 or not re.fullmatch(r"[0-9a-f]{32}", trial_ids[0]):
                return JSONResponse(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": f"trial attribution requires one valid {CACHE_TRIAL_HEADER} header from the trial driver",
                        }
                    },
                    status_code=400,
                )
            ctid = trial_ids[0]
        key = keys.get()
        headers = {"Content-Type": "application/json", "Authorization": "Bearer " + key}
        cache_binding = {"ctid": ctid}
        upstream_path = "/v1/chat/completions" if chat else "/v1/responses"
        send_body = json.dumps(wire_body).encode()

        stats["requests"] += 1
        t0 = time.monotonic()
        deadline = t0 + args.deadline
        last: tuple[int, str] = (502, "proxy: no attempt made")

        async def attempt_once(attempt: int):
            """-> ('ok', response) | ('transient'|'fatal', status, text)"""
            await breaker.wait()
            async with limiter:
                req = client.build_request(
                    request.method, upstream_path, content=send_body, headers=headers, params=None
                )
                try:
                    resp = await client.send(req, stream=True)
                except (httpx.TransportError, httpx.TimeoutException) as e:
                    await breaker.fail(None)
                    return "transient", 503, f"proxy: {type(e).__name__}: {e}"
                if resp.status_code < 400:
                    await breaker.ok()
                    return "ok", resp
                text = (await resp.aread()).decode("utf-8", "replace").replace(key, "[redacted]")
                await resp.aclose()
                transient = resp.status_code in TRANSIENT_STATUS or (
                    resp.status_code in (400, 403) and bool(TRANSIENT_BODY.search(text))
                )
                if transient:
                    hint = RETRY_HINT.search(text)
                    await breaker.fail(float(hint.group(1)) if hint else None)
                if attempt == 1 or attempt % args.log_every == 0 or not transient:
                    await record(
                        {
                            **cache_binding,
                            "t": time.strftime("%H:%M:%S"),
                            "path": path,
                            "model": model,
                            "status": resp.status_code,
                            "attempt": attempt,
                            "retrying": transient,
                            "bytes": len(body),
                            "stream": wants_stream,
                            "sec": round(time.monotonic() - t0, 2),
                            "error": text[:300],
                        }
                    )
                return ("transient" if transient else "fatal"), resp.status_code, text

        async def ok_record(attempt: int, usage: dict | None = None) -> None:
            await record(
                {
                    **cache_binding,
                    "t": time.strftime("%H:%M:%S"),
                    "path": path,
                    "model": model,
                    "status": 200,
                    "attempt": attempt,
                    "bytes": len(body),
                    "stream": wants_stream,
                    "ctid": ctid,
                    "usage": usage,
                    "configuration": config.public(),
                    "runtime_identity": identity,
                    "sec": round(time.monotonic() - t0, 2),
                    "timing": "complete_response",
                }
            )

        # --- streaming: commit to 200 immediately and keep the SSE channel alive while retrying.
        # Without this the client sees a silent socket for the whole retry window and gives up
        # (Claude Code aborts with ECONNRESET); the real API also opens with an `event: ping`.
        if wants_stream:
            ping = StreamTranslator.ping() if bridge else b": keep-alive\n\n"

            async def heartbeat(awaitable):
                task = asyncio.ensure_future(awaitable)
                try:
                    while not task.done():
                        done, _ = await asyncio.wait({task}, timeout=args.ping_sec)
                        if not done:
                            yield None
                    yield task.result()
                finally:
                    if not task.done():
                        task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

            async def sse():
                nonlocal last
                resp = None
                try:
                    async with asyncio.timeout(args.deadline):
                        for attempt in range(1, args.max_attempts + 1):
                            out = None
                            async for item in heartbeat(attempt_once(attempt)):
                                if item is None:
                                    yield ping
                                else:
                                    out = item
                            if out[0] != "ok":
                                last = (out[1], out[2])
                                if out[0] == "fatal":
                                    break
                                stats["retries"] += 1
                                async for _ in heartbeat(asyncio.sleep(_delay(attempt, args))):
                                    yield ping
                                continue
                            resp = out[1]
                            tr = StreamTranslator(
                                config.client_model, estimate_input_tokens(parsed)
                            )
                            lines = resp.aiter_lines().__aiter__()
                            end_of_stream = object()
                            completed = False
                            usage = None
                            while True:
                                try:
                                    async for line in heartbeat(anext(lines, end_of_stream)):
                                        if line is end_of_stream:
                                            raise StopAsyncIteration
                                        if line is None:
                                            yield ping
                                            continue
                                        if not line.startswith("data:"):
                                            if not bridge:
                                                yield (line + "\n").encode()
                                            continue
                                        payload = line[5:].strip()
                                        if payload == "[DONE]":
                                            if chat:
                                                completed = True
                                            if not bridge:
                                                yield (line + "\n").encode()
                                            continue
                                        chunk = json.loads(payload)
                                        if chunk.get("error") or chunk.get("type") in {
                                            "error",
                                            "response.failed",
                                        }:
                                            raise ValueError("upstream returned a streaming error")
                                        if chat:
                                            if chunk.get("usage"):
                                                usage = chunk["usage"]
                                            if bridge:
                                                for frame in tr.feed(chunk):
                                                    yield frame
                                            else:
                                                yield (line + "\n").encode()
                                            if (chunk.get("choices") or [{}])[0].get(
                                                "finish_reason"
                                            ):
                                                completed = True
                                        else:
                                            if chunk.get("type") in {
                                                "response.completed",
                                                "response.incomplete",
                                            }:
                                                completed = True
                                                usage = (chunk.get("response") or {}).get("usage")
                                            yield (line + "\n").encode()
                                except StopAsyncIteration:
                                    break
                            if not completed:
                                raise ValueError("upstream stream ended without a terminal event")
                            if bridge:
                                for frame in tr.finish():
                                    yield frame
                            await ok_record(attempt, usage)
                            return
                except asyncio.CancelledError:
                    await record(
                        {
                            **cache_binding,
                            "t": time.strftime("%H:%M:%S"),
                            "path": path,
                            "model": model,
                            "status": 499,
                            "abandoned": True,
                            "runtime_identity": identity,
                        }
                    )
                    raise
                except (TimeoutError, httpx.HTTPError, ValueError) as exc:
                    last = (502, f"{type(exc).__name__}: {exc}")
                finally:
                    if resp is not None:
                        await resp.aclose()
                stats["failed"] += 1
                status, text = last
                await record(
                    {
                        **cache_binding,
                        "t": time.strftime("%H:%M:%S"),
                        "path": path,
                        "model": model,
                        "status": status,
                        "failed": True,
                        "stream": True,
                        "sec": round(time.monotonic() - t0, 2),
                        "error": str(text)[:300],
                    }
                )
                if bridge:
                    yield StreamTranslator.error(str(text))
                else:
                    err = {"type": "error", "code": "upstream_error", "message": str(text)[:300]}
                    yield b"event: error\ndata: " + json.dumps(err).encode() + b"\n\n"

            return StreamingResponse(
                sse(), media_type="text/event-stream", headers={"cache-control": "no-cache"}
            )

        for attempt in range(1, args.max_attempts + 1):
            if time.monotonic() > deadline:
                break
            if await request.is_disconnected():
                # the agent gave up (or its container was torn down): stop burning quota
                await record(
                    {
                        **cache_binding,
                        "t": time.strftime("%H:%M:%S"),
                        "path": path,
                        "model": model,
                        "status": 499,
                        "attempt": attempt,
                        "abandoned": True,
                        "sec": round(time.monotonic() - t0, 2),
                    }
                )
                return JSONResponse(
                    {
                        "type": "error",
                        "error": {"type": "api_error", "message": "client disconnected"},
                    },
                    status_code=499,
                )
            out = await attempt_once(attempt)
            if out[0] == "ok":
                resp = out[1]
                try:
                    raw = await resp.aread()
                    payload = json.loads(raw)
                    if not isinstance(payload, dict) or payload.get("error"):
                        raise ValueError("upstream returned an invalid response")
                    await ok_record(attempt, payload.get("usage"))
                    return JSONResponse(
                        from_openai(payload, config.client_model) if bridge else payload
                    )
                except ValueError:
                    stats["failed"] += 1
                    return JSONResponse(
                        {"error": {"type": "api_error", "message": "invalid upstream JSON"}},
                        status_code=502,
                    )
                finally:
                    await resp.aclose()
            last = (out[1], out[2])
            if out[0] == "fatal":
                break
            stats["retries"] += 1
            await asyncio.sleep(_delay(attempt, args))

        stats["failed"] += 1
        status, text = last
        await record(
            {
                **cache_binding,
                "t": time.strftime("%H:%M:%S"),
                "path": path,
                "model": model,
                "status": status,
                "failed": True,
                "sec": round(time.monotonic() - t0, 2),
                "error": str(text)[:300],
            }
        )
        try:
            payload = json.loads(text)
        except ValueError:
            payload = {"type": "error", "error": {"type": "api_error", "message": str(text)[:500]}}
        # Report exhausted retries as 529 (overloaded): agents treat it as retryable, 400 not.
        return JSONResponse(
            payload, status_code=529 if status in TRANSIENT_STATUS or status == 400 else status
        )

    return app


def _delay(attempt: int, args: argparse.Namespace) -> float:
    return min(args.base_delay * (2 ** (attempt - 1)), args.max_delay) * (0.5 + random.random())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--upstream", required=True)
    ap.add_argument("--key-file", type=Path, required=True)
    ap.add_argument("--concurrency", type=int, default=8, help="max in-flight upstream requests")
    ap.add_argument("--rpm", type=float, default=150, help="token-bucket rate, 0 = unlimited")
    # The gateway can report "No deployments available" for minutes on end. An agent has hours,
    # so it is far better to keep retrying than to surface an error it cannot recover from --
    # but gently, see Breaker.
    ap.add_argument("--max-attempts", type=int, default=60)
    ap.add_argument("--base-delay", type=float, default=4.0)
    ap.add_argument("--max-delay", type=float, default=30.0)
    ap.add_argument(
        "--breaker-base",
        type=float,
        default=5.0,
        help="global pause after a transient failure, grows with the failure streak",
    )
    ap.add_argument("--breaker-max", type=float, default=60.0)
    ap.add_argument("--deadline", type=float, default=1800.0, help="total seconds per request")
    ap.add_argument("--read-timeout", type=float, default=600.0)
    ap.add_argument("--log", required=True)
    ap.add_argument("--log-every", type=int, default=10, help="log every Nth retry attempt")
    ap.add_argument(
        "--ping-sec",
        type=float,
        default=5.0,
        help="SSE keep-alive interval while retrying a streaming request",
    )
    ap.add_argument(
        "--allow-from", default=os.environ.get("ALGOENG_PROXY_ALLOW_FROM", "127.0.0.1/32")
    )
    ap.set_defaults(cache_task_id=True)
    args = ap.parse_args()
    try:
        args.run_config = RunConfig.from_env(os.environ)
    except ValueError as exc:
        ap.error(str(exc))

    address = ipaddress.IPv4Address(args.host)
    if not address.is_private or address.is_unspecified or not 1 <= args.concurrency <= 50:
        ap.error("Use a private interface address and 1 to 50 concurrent requests")
    networks = [ipaddress.ip_network(n.strip()) for n in args.allow_from.split(",") if n.strip()]
    if not networks or not all(n.is_private for n in networks):
        ap.error("Allow only trusted private CIDRs")
    args.allow_from += "," + str(address) + "/32"
    keys = KeyStore(args.key_file)
    print(
        f"model_proxy: {args.host}:{args.port} -> {args.upstream} "
        f"(concurrency {args.concurrency}, {args.rpm}/min) "
        f"configuration={json.dumps(args.run_config.public())}",
        flush=True,
    )
    uvicorn.run(
        build_app(args, keys),
        host=args.host,
        port=args.port,
        log_level="warning",
        access_log=False,
        proxy_headers=False,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
