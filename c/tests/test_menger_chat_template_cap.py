#!/usr/bin/env python3
"""Menger B1.3 yellow: the gateway's qwen36 chat-flavour pick reads
chat_template.jinja / tokenizer_config.json from the model directory.
In a Menger directory those files are identity-bound and capped at
4 MiB by the engine; the gateway must not read them unbounded first.
An over-cap template carrying a flavour marker is skipped (flavour
stays the family's own, the engine refuses the directory at open);
a within-cap one still names its flavour.
"""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import openai_server  # noqa: E402

MARKER = "interact with a computer to solve tasks"  # qwen3_coder


class ChatTemplateCapTest(unittest.TestCase):
    def test_within_cap_template_names_flavor(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "chat_template.jinja").write_text(MARKER)
            self.assertEqual(
                openai_server.detect_chat_flavor("qwen36", tmp),
                "qwen3_coder")

    def test_over_cap_template_is_skipped_not_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "chat_template.jinja").write_text(
                MARKER + "x" * (openai_server._CHAT_TEMPLATE_READ_CAP + 1))
            self.assertIsNone(
                openai_server.detect_chat_flavor("qwen36", tmp))

    def test_over_cap_tokenizer_config_is_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "tokenizer_config.json").write_text(
                MARKER + "x" * (openai_server._CHAT_TEMPLATE_READ_CAP + 1))
            self.assertIsNone(
                openai_server.detect_chat_flavor("qwen36", tmp))


if __name__ == "__main__":
    unittest.main(verbosity=2)
