"""Unit tests for tools/env_loader.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# Make sure repo root is on sys.path
# parents[0]=tests/unit/tools  parents[1]=tests/unit  parents[2]=tests  parents[3]=Dialectic
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT))

from tools.env_loader import load_env, _parse_env_file  # noqa: E402


class TestParseEnvFile(unittest.TestCase):
    """Unit tests for the internal _parse_env_file parser."""

    def _write_tmp(self, content: str) -> Path:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False)
        tmp.write(content)
        tmp.flush()
        return Path(tmp.name)

    def test_simple_key_value(self):
        path = self._write_tmp("FOO=bar\n")
        result = _parse_env_file(path)
        self.assertEqual(result["FOO"], "bar")

    def test_double_quoted_value(self):
        path = self._write_tmp('GREETING="hello world"\n')
        result = _parse_env_file(path)
        self.assertEqual(result["GREETING"], "hello world")

    def test_single_quoted_value(self):
        path = self._write_tmp("MSG='single quotes'\n")
        result = _parse_env_file(path)
        self.assertEqual(result["MSG"], "single quotes")

    def test_export_prefix_stripped(self):
        path = self._write_tmp("export MY_VAR=exported\n")
        result = _parse_env_file(path)
        self.assertEqual(result["MY_VAR"], "exported")

    def test_comments_ignored(self):
        path = self._write_tmp("# this is a comment\nKEY=value\n")
        result = _parse_env_file(path)
        self.assertNotIn("# this is a comment", result)
        self.assertEqual(result["KEY"], "value")

    def test_blank_lines_ignored(self):
        path = self._write_tmp("\n\n  \nKEY=value\n")
        result = _parse_env_file(path)
        self.assertEqual(result["KEY"], "value")
        self.assertEqual(len(result), 1)

    def test_lines_without_equals_ignored(self):
        path = self._write_tmp("NOT_A_PAIR\nKEY=ok\n")
        result = _parse_env_file(path)
        self.assertNotIn("NOT_A_PAIR", result)
        self.assertEqual(result["KEY"], "ok")

    def test_value_with_embedded_equals(self):
        path = self._write_tmp("TOKEN=abc=def=ghi\n")
        result = _parse_env_file(path)
        self.assertEqual(result["TOKEN"], "abc=def=ghi")

    def test_empty_value(self):
        path = self._write_tmp("EMPTY=\n")
        result = _parse_env_file(path)
        self.assertEqual(result["EMPTY"], "")

    def test_missing_file_returns_empty_dict(self):
        result = _parse_env_file(Path("/nonexistent/path/.env"))
        self.assertEqual(result, {})

    def test_multiple_entries(self):
        path = self._write_tmp(
            "A=1\n"
            "# comment\n"
            "B=2\n"
            "export C=3\n"
        )
        result = _parse_env_file(path)
        self.assertEqual(result, {"A": "1", "B": "2", "C": "3"})


class TestLoadEnv(unittest.TestCase):
    """Tests for the load_env() public function."""

    def _write_tmp_env(self, content: str) -> Path:
        tmp = tempfile.NamedTemporaryFile(mode="w", suffix=".env", delete=False)
        tmp.write(content)
        tmp.flush()
        return Path(tmp.name)

    def test_load_sets_variable_in_environ(self):
        path = self._write_tmp_env("_TEST_UNIQUE_VAR_ZQXJ=hello_world\n")
        try:
            os.environ.pop("_TEST_UNIQUE_VAR_ZQXJ", None)
            loaded = load_env(path)
            self.assertIn("_TEST_UNIQUE_VAR_ZQXJ", loaded)
            self.assertEqual(os.environ["_TEST_UNIQUE_VAR_ZQXJ"], "hello_world")
        finally:
            os.environ.pop("_TEST_UNIQUE_VAR_ZQXJ", None)

    def test_existing_env_var_is_not_overridden_by_default(self):
        path = self._write_tmp_env("_TEST_NO_OVERRIDE=from_file\n")
        try:
            os.environ["_TEST_NO_OVERRIDE"] = "from_shell"
            loaded = load_env(path)
            self.assertNotIn("_TEST_NO_OVERRIDE", loaded)
            self.assertEqual(os.environ["_TEST_NO_OVERRIDE"], "from_shell")
        finally:
            os.environ.pop("_TEST_NO_OVERRIDE", None)

    def test_override_true_replaces_existing(self):
        path = self._write_tmp_env("_TEST_OVERRIDE=from_file\n")
        try:
            os.environ["_TEST_OVERRIDE"] = "from_shell"
            load_env(path, override=True)
            self.assertEqual(os.environ["_TEST_OVERRIDE"], "from_file")
        finally:
            os.environ.pop("_TEST_OVERRIDE", None)

    def test_missing_file_returns_empty_list(self):
        loaded = load_env("/does/not/exist/.env")
        self.assertEqual(loaded, [])

    def test_dialectic_env_file_var_takes_precedence(self):
        path = self._write_tmp_env("_TEST_DIALECTIC_VAR=from_envfile\n")
        os.environ.pop("_TEST_DIALECTIC_VAR", None)
        # Check value inside the patch.dict context since patch.dict restores os.environ on exit.
        with patch.dict(os.environ, {"DIALECTIC_ENV_FILE": str(path)}):
            loaded = load_env()
            self.assertIn("_TEST_DIALECTIC_VAR", loaded)
            self.assertEqual(os.environ["_TEST_DIALECTIC_VAR"], "from_envfile")

    def test_returns_list_of_set_var_names(self):
        path = self._write_tmp_env("_TEST_ALPHA=1\n_TEST_BETA=2\n")
        try:
            os.environ.pop("_TEST_ALPHA", None)
            os.environ.pop("_TEST_BETA", None)
            loaded = load_env(path)
            self.assertIn("_TEST_ALPHA", loaded)
            self.assertIn("_TEST_BETA", loaded)
        finally:
            os.environ.pop("_TEST_ALPHA", None)
            os.environ.pop("_TEST_BETA", None)

    def test_explicit_path_overrides_dialectic_env_file(self):
        path_a = self._write_tmp_env("_TEST_EXPL=from_a\n")
        path_b = self._write_tmp_env("_TEST_EXPL=from_b\n")
        os.environ.pop("_TEST_EXPL", None)
        # Check inside the context: patch.dict restores environ on exit, removing added keys.
        with patch.dict(os.environ, {"DIALECTIC_ENV_FILE": str(path_b)}):
            loaded = load_env(path_a)  # explicit path_a must win over DIALECTIC_ENV_FILE
            self.assertIn("_TEST_EXPL", loaded)
            self.assertEqual(os.environ["_TEST_EXPL"], "from_a")


if __name__ == "__main__":
    unittest.main()
