"""Unit tests for tools/llm_complete.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

# parents[0]=tests/unit/tools  parents[1]=tests/unit  parents[2]=tests  parents[3]=Dialectic
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT / "mcp-servers" / "llm-chat"))


class TestLlmCompleteArgParsing(unittest.TestCase):
    """Test argument parsing in llm_complete.py."""

    def _run(self, argv, mock_call_llm_return=("OK", None)):
        from tools import llm_complete
        with patch.object(llm_complete, "call_llm", return_value=mock_call_llm_return), \
             patch.object(llm_complete, "load_env", return_value=[]):
            return llm_complete.main(argv)

    def test_prompt_arg_succeeds(self):
        rc = self._run(["--prompt", "hello"])
        self.assertEqual(rc, 0)

    def test_missing_prompt_raises_system_exit(self):
        from tools import llm_complete
        with patch.object(llm_complete, "load_env", return_value=[]):
            with self.assertRaises(SystemExit):
                llm_complete.main([])

    def test_smoke_flag_exits_zero_on_non_empty_response(self):
        rc = self._run(["--prompt", "Reply OK", "--smoke"], mock_call_llm_return=("OK", None))
        self.assertEqual(rc, 0)

    def test_smoke_flag_exits_one_on_empty_response(self):
        rc = self._run(["--prompt", "Reply OK", "--smoke"], mock_call_llm_return=("", None))
        self.assertEqual(rc, 1)

    def test_error_from_call_llm_exits_one(self):
        rc = self._run(["--prompt", "hi"], mock_call_llm_return=(None, "connection refused"))
        self.assertEqual(rc, 1)

    def test_output_file_is_written(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_file = os.path.join(tmpdir, "result.md")
            from tools import llm_complete
            with patch.object(llm_complete, "call_llm", return_value=("Great result!", None)), \
                 patch.object(llm_complete, "load_env", return_value=[]):
                rc = llm_complete.main(["--prompt", "summarise", "--output", out_file])
            self.assertEqual(rc, 0)
            content = Path(out_file).read_text()
            self.assertIn("Great result!", content)
            self.assertIn("# LLM Research Output", content)

    def test_prompt_file_is_read(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write("my file prompt\n")
            f.flush()
            tmp_path = f.name

        try:
            captured = {}

            from tools import llm_complete

            def fake_call_llm(messages, model, **kw):
                captured["prompt"] = messages[-1]["content"]
                return ("done", None)

            with patch.object(llm_complete, "call_llm", side_effect=fake_call_llm), \
                 patch.object(llm_complete, "load_env", return_value=[]):
                rc = llm_complete.main(["--prompt-file", tmp_path])

            self.assertEqual(rc, 0)
            self.assertEqual(captured["prompt"], "my file prompt")
        finally:
            os.unlink(tmp_path)

    def test_system_prompt_passed_in_messages(self):
        captured = {}

        from tools import llm_complete

        def fake_call_llm(messages, model, **kw):
            captured["messages"] = messages
            return ("ok", None)

        with patch.object(llm_complete, "call_llm", side_effect=fake_call_llm), \
             patch.object(llm_complete, "load_env", return_value=[]):
            llm_complete.main(["--prompt", "user prompt", "--system", "you are helpful"])

        self.assertEqual(captured["messages"][0]["role"], "system")
        self.assertEqual(captured["messages"][0]["content"], "you are helpful")
        self.assertEqual(captured["messages"][1]["role"], "user")


class TestLlmCompleteEnvLoading(unittest.TestCase):
    """Test that load_env is called and env-file arg is forwarded."""

    def test_env_file_arg_passed_to_load_env(self):
        from tools import llm_complete

        captured = {}

        def fake_load(env_file=None):
            captured["env_file"] = env_file
            return []

        with patch.object(llm_complete, "load_env", side_effect=fake_load), \
             patch.object(llm_complete, "call_llm", return_value=("ok", None)):
            llm_complete.main(["--prompt", "hi", "--env-file", "/tmp/custom.env"])

        self.assertEqual(captured["env_file"], "/tmp/custom.env")


if __name__ == "__main__":
    unittest.main()
