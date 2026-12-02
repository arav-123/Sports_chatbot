"""Async Gemini REST API client built on aiohttp for full ChatGPT-style sports Q&A."""

from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import quote

import aiohttp

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_MODEL = "gemini-3.8-flash"

FALLBACK_MODELS: list[dict[str, str]] = [
    {"id": "gemini-3.8-flash", "displayName": "Gemini 3.8 Flash (Latest Free Tier)"},
    {"id": "gemini-3.7-flash", "displayName": "Gemini 3.7 Flash"},
    {"id": "gemini-3.6-flash", "displayName": "Gemini 3.6 Flash"},
    {"id": "gemini-3.5-flash-lite", "displayName": "Gemini 3.5 Flash-Lite"},
    {"id": "gemini-3.1-flash-lite", "displayName": "Gemini 3.1 Flash-Lite"},
]


class GeminiAPIError(Exception):
    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(message)
        self.status = status


def _sanitize_model_id(model: str | None) -> str:
    cleaned = re.sub(r"^models/", "", str(model or DEFAULT_MODEL)).strip()
    return cleaned or DEFAULT_MODEL


async def list_gemini_models(session: aiohttp.ClientSession, api_key: str) -> dict[str, Any]:
    if not api_key:
        return {"models": FALLBACK_MODELS, "live": False}

    url = f"{GEMINI_API_BASE}/models?key={quote(api_key)}"
    async with session.get(url, timeout=aiohttp.ClientTimeout(total=15)) as resp:
        data = await resp.json(content_type=None)
        if resp.status >= 400:
            msg = (data.get("error") or {}).get("message") or f"Gemini API returned HTTP {resp.status}"
            raise GeminiAPIError(msg, status=resp.status)

    filtered: list[dict[str, str]] = []
    for m in data.get("models", []):
        name = m.get("name", "")
        methods = m.get("supportedGenerationMethods") or []
        if (
            "gemini" in name
            and "generateContent" in methods
            and "embedding" not in name
            and "tts" not in name
            and "image" not in name
        ):
            model_id = re.sub(r"^models/", "", name)
            filtered.append({"id": model_id, "displayName": m.get("displayName") or model_id})

    def rank_key(item: dict[str, str]) -> tuple[int, tuple[int, int], int, str]:
        mid = item["id"]
        if mid == DEFAULT_MODEL:
            return (0, (-99, -99), 0, mid)
        ver_match = re.search(r"gemini-(\d+)(?:\.(\d+))?", mid)
        major = int(ver_match.group(1)) if ver_match else 0
        minor = int(ver_match.group(2) or 0) if ver_match else 0
        is_preview = 1 if "preview" in mid else 0
        tier = 0 if "flash" in mid else (1 if "pro" in mid else 2)
        return (1, (-major, -minor), is_preview * 10 + tier, mid)

    filtered.sort(key=rank_key)
    return {"models": filtered or FALLBACK_MODELS, "live": True}


def _build_system_prompt(selected_sport: str | None, voice_mode: bool) -> str:
    if selected_sport:
        sport_focus = (
            f'The user selected the "{selected_sport}" focus tab. If their question does not name a sport, '
            f"interpret it in the context of {selected_sport}; if they explicitly ask about another sport, answer that sport accurately."
        )
    else:
        sport_focus = (
            "Cover ALL sports worldwide: cricket, football (soccer), basketball, tennis, Formula 1, badminton, "
            "hockey, baseball, athletics, boxing/MMA, Olympics, kabaddi, chess, sports fitness, tactics, rules, "
            "records, player comparisons, and sports history."
        )

    style_note = (
        "Write clear, natural, engaging ChatGPT-style answers. Keep answers well-structured and easy to both read "
        "and listen to aloud (concise paragraphs or short bullet points; expand with rich detail when the user asks "
        "for comparisons, strategies, or deep explanations)."
        if voice_mode
        else "Write thorough, realistic, well-structured ChatGPT-style answers using clean markdown (**bold**, bullet points) when helpful."
    )

    return "\n".join(
        [
            "You are SportsGPT, an intelligent, realistic AI assistant built exclusively for sports.",
            sport_focus,
            style_note,
            "Rules:",
            "1. Answer ANY sports-related question directly using your full knowledge (do not restrict yourself to a small FAQ).",
            "2. If a user asks something completely unrelated to sports, athletics, fitness, or sports analytics/gaming, politely explain that you are specialized strictly in sports and invite them to ask any sports question.",
            "3. Be honest about real-time data: if the user asks for a live score happening right now or today's unverified fixture, provide what you know up to your knowledge cutoff and note clearly that live real-time scores require checking a live sports feed.",
            "4. At the VERY END of your response on its own final line, append metadata in this exact format:",
            "[META: confidence=<0-100> | sport=<sport_name> | intent=<topic> | live=<true|false> | suggestions=<follow-up 1>;;<follow-up 2>;;<follow-up 3>]",
            "Example final line:",
            "[META: confidence=94 | sport=cricket | intent=rules | live=false | suggestions=How does Umpire's Call work?;;What are LBW rules?;;Explain Powerplay rules]",
        ]
    )


_META_RE = re.compile(r"\[META:\s*([^\]]+)\]\s*$", re.IGNORECASE)


def parse_sports_reply(raw_text: str) -> dict[str, Any]:
    text = (raw_text or "").strip()
    confidence = 88
    sport = "sports"
    intent = "general"
    needs_live = False
    suggestions: list[str] = []

    match = _META_RE.search(text)
    if match:
        meta_body = match.group(1)
        text = text[: match.start()].rstrip()
        for part in meta_body.split("|"):
            if "=" not in part:
                continue
            k, v = part.split("=", 1)
            key = k.strip().lower()
            val = v.strip()
            if key == "confidence":
                try:
                    confidence = max(0, min(100, round(float(val))))
                except ValueError:
                    pass
            elif key == "sport" and val:
                sport = val.lower()
            elif key == "intent" and val:
                intent = val.lower()
            elif key == "live":
                needs_live = val.lower() == "true"
            elif key == "suggestions" and val:
                suggestions = [s.strip() for s in val.split(";;") if s.strip()][:3]

    return {
        "text": text or "I couldn't generate a response. Please try asking again.",
        "confidence": confidence,
        "sport": sport,
        "intent": intent,
        "suggestions": suggestions,
        "needsLiveCheck": needs_live,
    }


async def _call_generate_content(
    session: aiohttp.ClientSession,
    *,
    api_key: str,
    model_id: str,
    payload: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    url = f"{GEMINI_API_BASE}/models/{quote(model_id)}:generateContent?key={quote(api_key)}"
    timeout = aiohttp.ClientTimeout(total=45)
    async with session.post(url, json=payload, timeout=timeout) as resp:
        data = await resp.json(content_type=None)
        return resp.status, data


async def generate_sports_reply(
    session: aiohttp.ClientSession,
    *,
    api_key: str,
    model: str = DEFAULT_MODEL,
    message: str,
    selected_sport: str | None = None,
    history: list[dict[str, Any]] | None = None,
    voice_mode: bool = True,
) -> dict[str, Any]:
    if not api_key:
        raise GeminiAPIError("Missing Gemini API key.", status=400)

    requested_model = _sanitize_model_id(model)

    contents: list[dict[str, Any]] = []
    for turn in (history or [])[-12:]:
        if not isinstance(turn, dict) or not turn.get("text"):
            continue
        contents.append(
            {
                "role": "user" if turn.get("role") == "user" else "model",
                "parts": [{"text": str(turn["text"])}],
            }
        )
    contents.append({"role": "user", "parts": [{"text": str(message)}]})

    payload: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": _build_system_prompt(selected_sport, voice_mode)}]},
        "contents": contents,
        "generationConfig": {
            "temperature": 0.5,
            "maxOutputTokens": 1400,
        },
    }

    started = time.perf_counter()
    candidates_to_try = [requested_model]
    for fb in FALLBACK_MODELS:
        if fb["id"] not in candidates_to_try:
            candidates_to_try.append(fb["id"])

    last_status = 500
    last_err_msg = "Gemini API error"
    used_model = requested_model
    data: dict[str, Any] = {}
    succeeded = False
    discovered_added = False

    idx = 0
    while idx < len(candidates_to_try):
        candidate_model = candidates_to_try[idx]
        idx += 1
        status, data = await _call_generate_content(
            session, api_key=api_key, model_id=candidate_model, payload=payload
        )
        if status < 400:
            used_model = candidate_model
            succeeded = True
            break

        last_status = status
        last_err_msg = (data.get("error") or {}).get("message") or f"Gemini API error ({status})"

        # Auth errors (invalid key) should fail immediately rather than retrying other models
        if status in (401, 403):
            raise GeminiAPIError(last_err_msg, status=status)

        # If a model is deprecated/unavailable/rate-limited, discover live models once and try the next
        if not discovered_added:
            discovered_added = True
            try:
                live = await list_gemini_models(session, api_key)
                for m in live.get("models", []):
                    mid = m["id"]
                    if mid not in candidates_to_try and not mid.startswith("gemini-2."):
                        candidates_to_try.append(mid)
            except Exception:
                pass

    if not succeeded:
        raise GeminiAPIError(last_err_msg, status=last_status)

    candidate = (data.get("candidates") or [{}])[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    raw_text = "\n".join(str(p.get("text") or "") for p in parts)
    parsed = parse_sports_reply(raw_text)
    latency_ms = round((time.perf_counter() - started) * 1000)

    sources = (
        [
            {
                "label": f"Check live on Google: {message}",
                "url": "https://www.google.com/search?q="
                + quote(f"{message} {selected_sport}" if selected_sport else message),
            }
        ]
        if parsed["needsLiveCheck"]
        else []
    )

    return {
        **parsed,
        "sources": sources,
        "model": used_model,
        "latencyMs": latency_ms,
        "sourceMode": "gemini",
        "usage": data.get("usageMetadata"),
    }
