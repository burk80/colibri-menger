#!/usr/bin/env python3
"""Menger B1.4 gateway: the pilot context is 1024.

chat_context_env must never hand the engine a Q36_MAXT above the
ceiling (it refuses at open) nor report a larger context, however
much RAM chat_context would widen it to; an operator value below
the ceiling stands, above it clamps. And a default-sized request
(max_tokens = the whole context) must work on a non-empty prompt:
Engine.generate retries the CONTEXT_EXCEEDED once at the room the
frame names, while a prompt filling the context still refuses.
Only the default/omitted budget earns that retry: an explicit
max_tokens the context cannot hold (beside the prompt, or past
the whole context in generation_options) is CONTEXT_EXCEEDED,
never retry-clamped -- proven on the HTTP path, streaming and
Anthropic included.
"""
import json
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402
from family_registry import family_by_id  # noqa: E402


def menger_dir(tmp):
    Path(tmp, "manifest.json").write_text("{}")
    Path(tmp, "nonexpert.safetensors").write_bytes(b"x")
    return tmp


class MengerGatewayContextTest(unittest.TestCase):
    def setUp(self):
        self.family = family_by_id("qwen36")

    def test_context_capped_at_1024(self):
        with tempfile.TemporaryDirectory() as tmp:
            menger_dir(tmp)
            env = {}
            context = openai_server.chat_context_env(
                env, self.family, tmp)
            self.assertEqual(context, 1024)
            self.assertEqual(env["Q36_MAXT"], "1024")

    def test_operator_above_ceiling_clamped(self):
        with tempfile.TemporaryDirectory() as tmp:
            menger_dir(tmp)
            env = {"Q36_MAXT": "32768"}
            context = openai_server.chat_context_env(
                env, self.family, tmp)
            self.assertEqual(context, 1024)
            self.assertEqual(env["Q36_MAXT"], "1024")

    def test_operator_below_ceiling_stands(self):
        with tempfile.TemporaryDirectory() as tmp:
            menger_dir(tmp)
            env = {"Q36_MAXT": "512"}
            context = openai_server.chat_context_env(
                env, self.family, tmp)
            self.assertEqual(context, 512)
            self.assertEqual(env["Q36_MAXT"], "512")

    def test_coli_menger_zero_is_not_menger(self):
        with tempfile.TemporaryDirectory() as tmp:
            menger_dir(tmp)
            self.assertFalse(openai_server._is_menger_dir(
                tmp, {"COLI_MENGER": "0"}))
            self.assertTrue(openai_server._is_menger_dir(tmp, {}))

    def _engine_stub(self, outcomes):
        engine = object.__new__(openai_server.Engine)
        engine.menger = True
        calls = []

        def once(prompt, max_tokens, temperature, top_p, on_text,
                 *args, **kwargs):
            calls.append(max_tokens)
            outcome = outcomes[len(calls) - 1]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        engine._generate_once = once
        return engine, calls

    def _context_error(self, used, limit):
        error = openai_server.APIError(
            400, "too long", "messages", "context_length_exceeded")
        error.context = (used, limit)
        return error

    def test_default_max_tokens_retries_at_room(self):
        engine, calls = self._engine_stub(
            [self._context_error(100, 1024), {"ok": True}])
        result = engine.generate("hi", 1024, 0.0, 1.0, lambda t: None)
        self.assertEqual(result, {"ok": True})
        self.assertEqual(calls, [1024, 924])

    def test_prompt_filling_context_still_refuses(self):
        engine, calls = self._engine_stub(
            [self._context_error(1024, 1024)])
        with self.assertRaises(openai_server.APIError):
            engine.generate("hi", 1024, 0.0, 1.0, lambda t: None)
        self.assertEqual(calls, [1024])

    def test_non_menger_never_retries(self):
        engine, calls = self._engine_stub(
            [self._context_error(100, 1024), {"ok": True}])
        engine.menger = False
        with self.assertRaises(openai_server.APIError):
            engine.generate("hi", 1024, 0.0, 1.0, lambda t: None)
        self.assertEqual(calls, [1024])

    def test_explicit_max_tokens_never_retry_clamps(self):
        # The client named 1024 beside a 100-token prompt: the
        # CONTEXT_EXCEEDED stands, no silent cut to the 924 room.
        engine, calls = self._engine_stub(
            [self._context_error(100, 1024), {"ok": True}])
        with self.assertRaises(openai_server.APIError) as caught:
            engine.generate("hi", 1024, 0.0, 1.0, lambda t: None,
                            max_tokens_explicit=True)
        self.assertEqual(caught.exception.code,
                         "context_length_exceeded")
        self.assertEqual(calls, [1024])

    def test_generation_options_explicit_past_context_refuses(self):
        opts = openai_server.generation_options
        # explicit past the pilot context: CONTEXT_EXCEEDED at the
        # gateway, whichever spelling named the budget
        for body, param in (({"max_tokens": 2000}, "max_tokens"),
                            ({"max_completion_tokens": 2000},
                             "max_completion_tokens")):
            with self.assertRaises(openai_server.APIError) as caught:
                opts(body, 1024, context_limit=1024)
            self.assertEqual(caught.exception.status, 400)
            self.assertEqual(caught.exception.code,
                             "context_length_exceeded")
            self.assertEqual(caught.exception.param, param)
        # explicit at the ceiling passes here; the engine decides
        # beside the actual prompt (and never retry-clamps it)
        self.assertEqual(
            opts({"max_tokens": 1024}, 1024, context_limit=1024)[0],
            1024)
        # omitted/null is the operator default, not explicit
        self.assertFalse(openai_server.max_tokens_explicit({}))
        self.assertFalse(
            openai_server.max_tokens_explicit({"max_tokens": None}))
        self.assertTrue(openai_server.max_tokens_explicit(
            {"max_completion_tokens": None, "max_tokens": 5}))
        self.assertEqual(opts({}, 1024, context_limit=1024)[0], 1024)
        self.assertEqual(
            opts({"max_tokens": None}, 1024, context_limit=1024)[0],
            1024)
        # no pilot context (every other engine): the #260 clamp stands
        self.assertEqual(opts({"max_tokens": 2000}, 1024)[0], 1024)

    # ---- the HTTP path: body -> generation_options -> Engine ----

    def _http_engine(self):
        """A real Engine.generate (the retry gate) over a stubbed
        wire: a 100-token prompt in a 1024 context, so any budget
        past the 924 room refuses CONTEXT_EXCEEDED before ACCEPT."""
        engine = object.__new__(openai_server.Engine)
        engine.menger = True
        engine.context_limit = 1024
        engine.supports_logprobs_echo = False
        engine.supports_seed = False
        engine.vision = False
        calls = []

        def once(prompt, max_tokens, temperature, top_p, on_text,
                 *args, **kwargs):
            calls.append(max_tokens)
            if 100 + max_tokens > 1024:
                raise self._context_error(100, 1024)
            on_text("ok")
            return {"prompt_tokens": 100, "completion_tokens": 1,
                    "length_limited": False}

        engine._generate_once = once
        return engine, calls

    def _post(self, base, path, body):
        request = urllib.request.Request(
            base + path, data=json.dumps(body).encode(),
            headers={"Authorization": "Bearer " + "test-key",
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=5) as resp:
                return resp.status, json.loads(resp.read())
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read())

    def test_http_explicit_vs_omitted_max_tokens(self):
        engine, calls = self._http_engine()
        server = openai_server.APIServer(
            ("127.0.0.1", 0), engine, "test-model", "test-key", 1024)
        thread = threading.Thread(target=server.serve_forever,
                                  args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(thread.join, timeout=2)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(server.scheduler.close)
        base = f"http://127.0.0.1:{server.server_port}"

        # omitted: the default 1024 retry-clamps to the 924 room
        status, _body = self._post(
            base, "/v1/completions", {"model": "test-model", "prompt": "hi"})
        self.assertEqual(status, 200)
        self.assertEqual(calls, [1024, 924])

        # explicit 1024 beside the prompt: 400, exactly one attempt
        calls.clear()
        status, body = self._post(
            base, "/v1/completions",
            {"model": "test-model", "prompt": "hi", "max_tokens": 1024})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"],
                         "context_length_exceeded")
        self.assertEqual(calls, [1024])

        # explicit under the ceiling but past the room: same refusal
        calls.clear()
        status, body = self._post(
            base, "/v1/completions",
            {"model": "test-model", "prompt": "hi", "max_completion_tokens": 1000})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"],
                         "context_length_exceeded")
        self.assertEqual(calls, [1000])

        # explicit past the whole context: refused in
        # generation_options, the engine is never called
        calls.clear()
        status, body = self._post(
            base, "/v1/completions",
            {"model": "test-model", "prompt": "hi", "max_tokens": 2000})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"],
                         "context_length_exceeded")
        self.assertEqual(calls, [])

        # explicit exactly at the room fits, one attempt
        status, _body = self._post(
            base, "/v1/completions",
            {"model": "test-model", "prompt": "hi", "max_tokens": 924})
        self.assertEqual(status, 200)
        self.assertEqual(calls, [924])

        # streaming explicit: a clean 400 before any SSE, no retry
        calls.clear()
        status, body = self._post(
            base, "/v1/completions",
            {"model": "test-model", "prompt": "hi", "max_tokens": 1024, "stream": True})
        self.assertEqual(status, 400)
        self.assertEqual(body["error"]["code"],
                         "context_length_exceeded")
        self.assertEqual(calls, [1024])

        # Anthropic's max_tokens is required, hence explicit too
        calls.clear()
        status, _body = self._post(
            base, "/v1/messages",
            {"model": "test-model", "max_tokens": 1024,
             "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertEqual(calls, [1024])


if __name__ == "__main__":
    unittest.main(verbosity=2)
