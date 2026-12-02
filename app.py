"""aiohttp web server for the Sports Voice Chatbot (Gemini AI + Voice + Accuracy Tracker)."""

from __future__ import annotations

import atexit
import os
from pathlib import Path
import socket
import subprocess
import time
from typing import Any, Callable

import aiohttp
from aiohttp import web

from gemini_client import (
    DEFAULT_MODEL,
    FALLBACK_MODELS,
    GeminiAPIError,
    generate_sports_reply,
    list_gemini_models,
)
from nlp_engine import BENCHMARK_CASES, answer_local, score_benchmark_answer

BASE_DIR = Path(__file__).resolve().parent
PUBLIC_DIR = BASE_DIR / "public"
ENV_PATH = BASE_DIR / ".env"
PID_FILE = BASE_DIR / ".server.pid"

HTTP_SESSION_KEY = web.AppKey("http_session", aiohttp.ClientSession)
CHAT_IMPL_KEY = web.AppKey("chat_impl", Any)
LIST_MODELS_IMPL_KEY = web.AppKey("list_models_impl", Any)


def load_env_file(env_path: Path = ENV_PATH) -> dict[str, str]:
    out: dict[str, str] = {}
    if not env_path.exists():
        return out
    for line in env_path.read_text(encoding="utf-8").splitlines():
        trimmed = line.strip()
        if not trimmed or trimmed.startswith("#") or "=" not in trimmed:
            continue
        k, v = trimmed.split("=", 1)
        k = k.strip()
        v = v.strip()
        if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
            v = v[1:-1]
        out[k] = v
    return out


def get_runtime_env() -> dict[str, Any]:
    file_env = load_env_file()
    return {
        "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY") or file_env.get("GEMINI_API_KEY") or "",
        "GEMINI_MODEL": os.environ.get("GEMINI_MODEL") or file_env.get("GEMINI_MODEL") or DEFAULT_MODEL,
        "PORT": int(os.environ.get("PORT") or file_env.get("PORT") or 3000),
    }


def save_api_key_to_env(api_key: str, model: str) -> None:
    existing = load_env_file()
    merged = {
        **existing,
        "GEMINI_API_KEY": api_key,
        "GEMINI_MODEL": model or existing.get("GEMINI_MODEL") or DEFAULT_MODEL,
        "PORT": existing.get("PORT") or "3000",
    }
    ENV_PATH.write_text("\n".join(f"{k}={v}" for k, v in merged.items()) + "\n", encoding="utf-8")


def _resolve_api_key(body_key: Any) -> str:
    runtime = get_runtime_env()
    if isinstance(body_key, str) and body_key.strip():
        return body_key.strip()
    return str(runtime["GEMINI_API_KEY"] or "")


def compute_benchmark_summary(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    passed_count = sum(1 for r in results if r.get("passed"))
    avg_score = sum(r.get("score", 0.0) for r in results) / total if total else 0.0
    avg_conf = sum(r.get("confidence", 0.0) for r in results) / total if total else 0.0
    avg_latency = round(sum(r.get("latencyMs", 0.0) for r in results) / total) if total else 0

    by_sport: dict[str, dict[str, Any]] = {}
    for sport in ("cricket", "football", "basketball"):
        items = [r for r in results if r.get("sport") == sport]
        sport_pass = sum(1 for r in items if r.get("passed"))
        sport_score = sum(r.get("score", 0.0) for r in items) / len(items) if items else 0.0
        by_sport[sport] = {
            "total": len(items),
            "passed": sport_pass,
            "accuracyPct": round(sport_score * 100, 1),
            "passRatePct": round((sport_pass / len(items)) * 100, 1) if items else 0.0,
        }

    return {
        "total": total,
        "passed": passed_count,
        "accuracyPct": round(avg_score * 100, 1),
        "passRatePct": round((passed_count / total) * 100, 1) if total else 0.0,
        "avgConfidencePct": round(avg_conf, 1),
        "avgLatencyMs": avg_latency,
        "bySport": by_sport,
    }


async def _read_json(request: web.Request) -> dict[str, Any]:
    if not request.can_read_body:
        return {}
    try:
        data = await request.json()
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


async def handle_index(_request: web.Request) -> web.FileResponse:
    return web.FileResponse(PUBLIC_DIR / "index.html")


async def handle_health(_request: web.Request) -> web.Response:
    env = get_runtime_env()
    return web.json_response(
        {
            "ok": True,
            "backend": "aiohttp",
            "hasServerKey": bool(env["GEMINI_API_KEY"]),
            "defaultModel": env["GEMINI_MODEL"],
        }
    )


async def handle_get_config(_request: web.Request) -> web.Response:
    env = get_runtime_env()
    return web.json_response(
        {
            "backend": "aiohttp",
            "hasServerKey": bool(env["GEMINI_API_KEY"]),
            "defaultModel": env["GEMINI_MODEL"],
            "fallbackModels": FALLBACK_MODELS,
            "benchmarkCount": len(BENCHMARK_CASES),
        }
    )


async def handle_post_config(request: web.Request) -> web.Response:
    body = await _read_json(request)
    key = str(body.get("apiKey") or "").strip()
    model = str(body.get("model") or DEFAULT_MODEL).strip()
    if not key:
        return web.json_response({"error": "API key cannot be empty when saving to .env"}, status=400)
    save_api_key_to_env(key, model)
    return web.json_response({"ok": True, "hasServerKey": True, "defaultModel": model})


async def handle_models(request: web.Request) -> web.Response:
    body = await _read_json(request)
    api_key = _resolve_api_key(body.get("apiKey"))
    list_impl = request.app[LIST_MODELS_IMPL_KEY]
    session = request.app[HTTP_SESSION_KEY]
    try:
        result = await list_impl(session, api_key)
        return web.json_response(result)
    except GeminiAPIError as err:
        return web.json_response({"error": str(err)}, status=err.status)
    except Exception as err:
        return web.json_response({"error": str(err)}, status=500)


async def handle_chat(request: web.Request) -> web.Response:
    body = await _read_json(request)
    message = str(body.get("message") or "").strip()
    if not message:
        return web.json_response({"error": "Message is required."}, status=400)

    mode = "local" if body.get("mode") == "local" else "gemini"
    selected_sport = body.get("selectedSport") or None

    if mode == "local":
        started = time.perf_counter()
        local_reply = answer_local(message, selected_sport)
        return web.json_response(
            {
                **local_reply,
                "model": "local-nlp-kb",
                "latencyMs": round((time.perf_counter() - started) * 1000),
            }
        )

    api_key = _resolve_api_key(body.get("apiKey"))
    if not api_key:
        if body.get("allowLocalFallback"):
            fallback = answer_local(message, selected_sport)
            return web.json_response(
                {
                    **fallback,
                    "model": "local-nlp-fallback",
                    "latencyMs": 1,
                    "notice": (
                        "Answered with Offline Local KB because no Gemini API key is set yet. "
                        "Paste your free Gemini API key above to get full ChatGPT-style sports answers."
                    ),
                }
            )
        return web.json_response(
            {
                "error": (
                    "No Gemini API key configured yet. Paste your free Gemini API key in the bar above "
                    "(or in ⚙️ Settings) so your questions go directly through Gemini, or switch Engine to "
                    "'Local NLP (Offline)'."
                ),
                "needsApiKey": True,
            },
            status=400,
        )

    model = str(body.get("model") or get_runtime_env()["GEMINI_MODEL"] or DEFAULT_MODEL)
    chat_impl = request.app[CHAT_IMPL_KEY]
    session = request.app[HTTP_SESSION_KEY]
    try:
        reply = await chat_impl(
            session,
            api_key=api_key,
            model=model,
            message=message,
            selected_sport=selected_sport,
            history=body.get("history") if isinstance(body.get("history"), list) else [],
            voice_mode=body.get("voiceMode") is not False,
        )
        return web.json_response(reply)
    except GeminiAPIError as err:
        return web.json_response({"error": str(err)}, status=err.status)
    except Exception as err:
        return web.json_response({"error": str(err)}, status=500)


async def handle_evaluate(request: web.Request) -> web.Response:
    body = await _read_json(request)
    mode = "local" if body.get("mode") == "local" else "gemini"
    try:
        limit = max(1, min(len(BENCHMARK_CASES), int(body.get("limit") or len(BENCHMARK_CASES))))
    except (TypeError, ValueError):
        limit = len(BENCHMARK_CASES)
    custom_cases = body.get("customCases") if isinstance(body.get("customCases"), list) else []
    cases_to_run = [*BENCHMARK_CASES[:limit], *custom_cases]

    if mode == "gemini":
        api_key = _resolve_api_key(body.get("apiKey"))
        if not api_key:
            return web.json_response(
                {
                    "error": (
                        "A Gemini API key is required to evaluate the Gemini model. "
                        "Add your free key in Settings or switch evaluation mode to Local NLP."
                    )
                },
                status=400,
            )

        model = str(body.get("model") or get_runtime_env()["GEMINI_MODEL"] or DEFAULT_MODEL)
        chat_impl = request.app[CHAT_IMPL_KEY]
        session = request.app[HTTP_SESSION_KEY]
        results: list[dict[str, Any]] = []

        for tc in cases_to_run:
            started = time.perf_counter()
            try:
                reply = await chat_impl(
                    session,
                    api_key=api_key,
                    model=model,
                    message=tc["question"],
                    selected_sport=tc.get("sport"),
                    history=[],
                    voice_mode=False,
                )
                graded = score_benchmark_answer(reply["text"], tc)
                results.append(
                    {
                        "id": tc.get("id"),
                        "sport": tc.get("sport"),
                        "question": tc["question"],
                        "expectedAnswer": tc.get("expectedAnswer", ""),
                        "modelAnswer": reply["text"],
                        "confidence": reply.get("confidence", 0),
                        "latencyMs": reply.get("latencyMs") or round((time.perf_counter() - started) * 1000),
                        **graded,
                    }
                )
            except GeminiAPIError as err:
                results.append(
                    {
                        "id": tc.get("id"),
                        "sport": tc.get("sport"),
                        "question": tc["question"],
                        "expectedAnswer": tc.get("expectedAnswer", ""),
                        "modelAnswer": f"Error: {err}",
                        "confidence": 0,
                        "latencyMs": round((time.perf_counter() - started) * 1000),
                        "score": 0.0,
                        "passed": False,
                        "matchedGroups": 0,
                        "totalGroups": len(tc.get("requiredGroups") or []),
                        "missing": ["API error"],
                        "error": str(err),
                    }
                )
                if err.status in (401, 403, 429):
                    break

        return web.json_response(
            {
                "mode": "gemini",
                "model": model,
                "summary": compute_benchmark_summary(results),
                "results": results,
            }
        )

    # Local NLP baseline evaluation
    results = []
    for tc in cases_to_run:
        started = time.perf_counter()
        reply = answer_local(tc["question"], tc.get("sport"))
        graded = score_benchmark_answer(reply["text"], tc)
        results.append(
            {
                "id": tc.get("id"),
                "sport": tc.get("sport"),
                "question": tc["question"],
                "expectedAnswer": tc.get("expectedAnswer", ""),
                "modelAnswer": reply["text"],
                "confidence": reply.get("confidence", 0),
                "latencyMs": round((time.perf_counter() - started) * 1000),
                **graded,
            }
        )

    return web.json_response(
        {
            "mode": "local",
            "model": "local-nlp-kb",
            "summary": compute_benchmark_summary(results),
            "results": results,
        }
    )


async def _on_startup(app: web.Application) -> None:
    app[HTTP_SESSION_KEY] = aiohttp.ClientSession()


async def _on_cleanup(app: web.Application) -> None:
    session = app.get(HTTP_SESSION_KEY)
    if session and not session.closed:
        await session.close()


def create_app(
    *,
    chat_impl: Callable[..., Any] = generate_sports_reply,
    list_models_impl: Callable[..., Any] = list_gemini_models,
) -> web.Application:
    app = web.Application()
    app[CHAT_IMPL_KEY] = chat_impl
    app[LIST_MODELS_IMPL_KEY] = list_models_impl
    app.on_startup.append(_on_startup)
    app.on_cleanup.append(_on_cleanup)

    app.router.add_get("/", handle_index)
    app.router.add_get("/api/health", handle_health)
    app.router.add_get("/api/config", handle_get_config)
    app.router.add_post("/api/config", handle_post_config)
    app.router.add_post("/api/models", handle_models)
    app.router.add_post("/api/chat", handle_chat)
    app.router.add_post("/api/evaluate", handle_evaluate)
    app.router.add_static("/", PUBLIC_DIR, show_index=False)
    return app


def _is_port_free(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.bind((host, port))
        except OSError:
            return False
    return True


def _stop_previous_server(pid_file: Path = PID_FILE) -> None:
    if not pid_file.exists():
        return
    try:
        old_pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        pid_file.unlink(missing_ok=True)
        return

    if old_pid <= 0 or old_pid == os.getpid():
        return

    if os.name == "nt":
        probe = subprocess.run(
            ["tasklist", "/FI", f"PID eq {old_pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            check=False,
        )
        if "python" in probe.stdout.lower():
            subprocess.run(
                ["taskkill", "/PID", str(old_pid), "/F"],
                capture_output=True,
                check=False,
            )
    else:
        import signal

        try:
            os.kill(old_pid, signal.SIGTERM)
        except OSError:
            pass

    pid_file.unlink(missing_ok=True)
    # Give the OS a moment to release the listening socket
    deadline = time.monotonic() + 2.5
    while time.monotonic() < deadline:
        if _is_port_free(get_runtime_env()["PORT"]):
            break
        time.sleep(0.1)


def choose_port(preferred_port: int, max_offset: int = 10) -> int:
    for offset in range(max_offset + 1):
        candidate = preferred_port + offset
        if _is_port_free(candidate):
            return candidate
    return preferred_port


def _register_pid_file(pid_file: Path = PID_FILE) -> None:
    pid_file.write_text(str(os.getpid()), encoding="utf-8")

    def _cleanup() -> None:
        try:
            if pid_file.exists() and pid_file.read_text(encoding="utf-8").strip() == str(os.getpid()):
                pid_file.unlink(missing_ok=True)
        except OSError:
            pass

    atexit.register(_cleanup)


if __name__ == "__main__":
    env = get_runtime_env()
    _stop_previous_server()
    preferred = env["PORT"]
    port = choose_port(preferred)
    if port != preferred:
        print(f"Port {preferred} is in use by another program; using free port {port} instead.")
    _register_pid_file()
    print(f"Sports Voice Chatbot (aiohttp) running at http://localhost:{port}", flush=True)
    try:
        web.run_app(
            create_app(),
            host=["127.0.0.1", "::1"],
            port=port,
            reuse_address=True,
            print=None,
        )
    except OSError as exc:
        print(f"Could not bind port {port}: {exc}")
        raise SystemExit(1) from exc
