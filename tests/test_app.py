"""Unit and aiohttp integration tests for the Sports Voice Chatbot."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from aiohttp.test_utils import AioHTTPTestCase

from app import choose_port, create_app
from gemini_client import parse_sports_reply
from nlp_engine import BENCHMARK_CASES, analyse_query, answer_local, score_benchmark_answer


class TestNLPAndScoring(unittest.TestCase):
    def test_parse_sports_reply_extracts_meta_cleanly(self) -> None:
        raw = (
            "DRS uses ball-tracking and UltraEdge.\n"
            "[META: confidence=93 | sport=cricket | intent=rules | live=false | suggestions=How does Umpire's Call work?;;What is UltraEdge?]"
        )
        parsed = parse_sports_reply(raw)
        self.assertEqual(parsed["text"], "DRS uses ball-tracking and UltraEdge.")
        self.assertEqual(parsed["confidence"], 93)
        self.assertEqual(parsed["sport"], "cricket")
        self.assertEqual(parsed["suggestions"], ["How does Umpire's Call work?", "What is UltraEdge?"])

        plain = parse_sports_reply("Plain natural answer without meta line.")
        self.assertEqual(plain["text"], "Plain natural answer without meta line.")
        self.assertEqual(plain["confidence"], 88)

    def test_choose_port_skips_occupied_port(self) -> None:
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            busy_port = s.getsockname()[1]
            chosen = choose_port(busy_port, max_offset=5)
            self.assertNotEqual(chosen, busy_port)
            self.assertGreater(chosen, busy_port)
    def test_analyse_query_detects_sport_intent_and_live(self) -> None:
        r1 = analyse_query("Explain cricket rules please")
        self.assertEqual(r1["sport"], "cricket")
        self.assertEqual(r1["intent"], "rules")
        self.assertFalse(r1["live"])

        r2 = analyse_query("Who won the latest football match tonight?")
        self.assertEqual(r2["sport"], "football")
        self.assertTrue(r2["live"])

    def test_answer_local_returns_kb_and_confidence(self) -> None:
        res = answer_local("Tell me about basketball records")
        self.assertEqual(res["sport"], "basketball")
        self.assertEqual(res["intent"], "records")
        self.assertIn("Wilt Chamberlain", res["text"])
        self.assertGreaterEqual(res["confidence"], 60)
        self.assertLessEqual(res["confidence"], 100)

    def test_score_benchmark_answer_avoids_substring_false_positives(self) -> None:
        tc = next(c for c in BENCHMARK_CASES if c["id"] == "bb-2")
        good = score_benchmark_answer(
            "A free throw is worth 1 point, a regular shot gives 2 points, and beyond the arc is 3 points.",
            tc,
        )
        self.assertTrue(good["passed"])
        self.assertEqual(good["score"], 1.0)

        bad = score_benchmark_answer("In 1991 nobody scored 20 or 30 points.", tc)
        self.assertFalse(bad["passed"])
        self.assertEqual(bad["score"], 0.0)


class TestAiohttpServer(AioHTTPTestCase):
    async def get_application(self):
        async def mock_chat(_session, *, message: str, **_kwargs):
            text = (
                "Wilt Chamberlain scored 100 points in a single NBA game in 1962."
                if "100" in message
                else "Cricket is played by two teams of 11 players with 6 legal balls in an over."
            )
            return {
                "text": text,
                "confidence": 94,
                "sport": "cricket",
                "intent": "rules",
                "suggestions": ["Cricket tournaments"],
                "sources": [],
                "model": "gemini-2.5-flash-mock",
                "latencyMs": 35,
                "sourceMode": "gemini",
            }

        return create_app(chat_impl=mock_chat)

    async def test_routes_and_evaluation(self) -> None:
        resp = await self.client.get("/api/health")
        self.assertEqual(resp.status, 200)
        health = await resp.json()
        self.assertTrue(health["ok"])
        self.assertEqual(health["backend"], "aiohttp")

        html_resp = await self.client.get("/")
        self.assertEqual(html_resp.status, 200)
        html_text = await html_resp.text()
        self.assertIn("SportsGPT Voice Assistant", html_text)

        with patch("app.get_runtime_env", return_value={"GEMINI_API_KEY": "", "GEMINI_MODEL": "gemini-3.8-flash", "PORT": 3000}):
            nokey_resp = await self.client.post(
                "/api/chat", json={"message": "Who won Wimbledon?", "mode": "gemini", "apiKey": ""}
            )
            self.assertEqual(nokey_resp.status, 400)
            nokey_data = await nokey_resp.json()
            self.assertTrue(nokey_data.get("needsApiKey"))

        local_resp = await self.client.post(
            "/api/chat", json={"message": "Explain cricket rules", "mode": "local"}
        )
        self.assertEqual(local_resp.status, 200)
        local_data = await local_resp.json()
        self.assertEqual(local_data["sport"], "cricket")
        self.assertIn("11", local_data["text"])

        gem_resp = await self.client.post(
            "/api/chat",
            json={
                "message": "Explain cricket rules",
                "mode": "gemini",
                "apiKey": "test-key",
                "model": "gemini-2.5-flash",
            },
        )
        self.assertEqual(gem_resp.status, 200)
        gem_data = await gem_resp.json()
        self.assertEqual(gem_data["model"], "gemini-2.5-flash-mock")
        self.assertEqual(gem_data["confidence"], 94)

        eval_local = await self.client.post("/api/evaluate", json={"mode": "local", "limit": 6})
        self.assertEqual(eval_local.status, 200)
        eval_local_data = await eval_local.json()
        self.assertEqual(eval_local_data["summary"]["total"], 6)
        self.assertGreater(eval_local_data["summary"]["accuracyPct"], 0)

        eval_gem = await self.client.post(
            "/api/evaluate",
            json={
                "mode": "gemini",
                "limit": 2,
                "apiKey": "test-key",
                "model": "gemini-2.5-flash",
            },
        )
        self.assertEqual(eval_gem.status, 200)
        eval_gem_data = await eval_gem.json()
        self.assertEqual(eval_gem_data["summary"]["total"], 2)
        self.assertEqual(eval_gem_data["summary"]["avgConfidencePct"], 94)


if __name__ == "__main__":
    unittest.main()
