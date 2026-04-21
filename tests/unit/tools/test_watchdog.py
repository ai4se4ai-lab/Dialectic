#!/usr/bin/env python3
"""Unit tests for tools/watchdog.py.

Tests the task registration/unregistration, status writing, summary generation,
and path helpers — without spawning real processes.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

# parents[0]=tests/unit/tools  parents[1]=tests/unit  parents[2]=tests  parents[3]=Dialectic
_REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_REPO_ROOT / "tools"))
import watchdog  # noqa: E402


def _task_json(name="train_loop", type_="training", session="s1"):
    return json.dumps({"name": name, "type": type_, "session": session})


class TestGetPaths(unittest.TestCase):
    """Test that get_paths returns a correctly structured dict."""

    def test_paths_structure(self):
        base = "/tmp/aris-test"
        paths = watchdog.get_paths(base)
        self.assertEqual(paths["base"], Path(base))
        self.assertTrue(str(paths["pid"]).endswith("watchdog.pid"))
        self.assertTrue(str(paths["tasks"]).endswith("tasks.json"))
        self.assertEqual(paths["alerts"].name, "alerts.log")
        self.assertEqual(paths["status"].name, "status")


class TestRegisterTask(unittest.TestCase):
    """Test task registration via register_task()."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_register_creates_task_entry(self):
        watchdog.register_task(self.tmp, _task_json("train_loop"))
        paths = watchdog.get_paths(self.tmp)
        tasks = json.loads(paths["tasks"].read_text())
        names = [t["name"] for t in tasks]
        self.assertIn("train_loop", names)

    def test_register_multiple_tasks(self):
        watchdog.register_task(self.tmp, _task_json("job_a"))
        watchdog.register_task(self.tmp, _task_json("job_b"))
        paths = watchdog.get_paths(self.tmp)
        tasks = json.loads(paths["tasks"].read_text())
        names = [t["name"] for t in tasks]
        self.assertIn("job_a", names)
        self.assertIn("job_b", names)

    def test_register_overwrites_existing(self):
        watchdog.register_task(self.tmp, json.dumps({"name": "task", "type": "training", "session": "s1"}))
        watchdog.register_task(self.tmp, json.dumps({"name": "task", "type": "download", "session": "s2"}))
        paths = watchdog.get_paths(self.tmp)
        tasks = json.loads(paths["tasks"].read_text())
        task_entries = [t for t in tasks if t["name"] == "task"]
        self.assertEqual(len(task_entries), 1)
        self.assertEqual(task_entries[0]["type"], "download")


class TestUnregisterTask(unittest.TestCase):
    """Test task removal via unregister_task()."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def test_unregister_removes_task(self):
        watchdog.register_task(self.tmp, _task_json("to_remove"))
        watchdog.unregister_task(self.tmp, "to_remove")
        paths = watchdog.get_paths(self.tmp)
        tasks = json.loads(paths["tasks"].read_text())
        names = [t["name"] for t in tasks]
        self.assertNotIn("to_remove", names)

    def test_unregister_nonexistent_is_safe(self):
        watchdog.unregister_task(self.tmp, "ghost_task")


class TestSessionAlive(unittest.TestCase):
    """Test session_alive detects running screen/tmux sessions."""

    @patch("watchdog.subprocess.run")
    def test_screen_session_alive(self, mock_run):
        from unittest.mock import MagicMock
        result = MagicMock()
        result.stdout = "my_session"
        mock_run.return_value = result
        self.assertTrue(watchdog.session_alive("my_session", session_type="screen"))

    @patch("watchdog.subprocess.run")
    def test_screen_session_dead(self, mock_run):
        from unittest.mock import MagicMock
        result = MagicMock()
        result.stdout = "other_session"
        mock_run.return_value = result
        self.assertFalse(watchdog.session_alive("my_session", session_type="screen"))

    @patch("watchdog.subprocess.run")
    def test_tmux_session_alive(self, mock_run):
        from unittest.mock import MagicMock
        result = MagicMock()
        result.returncode = 0
        mock_run.return_value = result
        self.assertTrue(watchdog.session_alive("my_session", session_type="tmux"))

    @patch("watchdog.subprocess.run")
    def test_tmux_session_dead(self, mock_run):
        from unittest.mock import MagicMock
        result = MagicMock()
        result.returncode = 1
        mock_run.return_value = result
        self.assertFalse(watchdog.session_alive("my_session", session_type="tmux"))


class TestWriteStatus(unittest.TestCase):
    """Test status file writing."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.status_dir = Path(self.tmp) / "status"
        self.status_dir.mkdir()

    def test_write_creates_file(self):
        path = self.status_dir / "job_a.json"
        watchdog.write_status(path, {"task": "job_a", "status": "OK"})
        self.assertTrue(path.exists())

    def test_write_content_is_readable(self):
        path = self.status_dir / "job_b.json"
        watchdog.write_status(path, {"task": "job_b", "status": "OK", "note": "running"})
        data = json.loads(path.read_text())
        self.assertEqual(data["status"], "OK")

    def test_dead_status_writes_alert(self):
        path = self.status_dir / "job_c.json"
        alerts_file = Path(self.tmp) / "alerts.log"
        watchdog.write_status(path, {"task": "job_c", "status": "DEAD", "msg": "crashed"})
        self.assertTrue(alerts_file.exists())
        self.assertIn("DEAD", alerts_file.read_text())


class TestWriteSummary(unittest.TestCase):
    """Test summary file generation."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.status_dir = Path(self.tmp) / "status"
        self.status_dir.mkdir()

    def test_empty_status_dir_produces_summary(self):
        summary = watchdog.write_summary(self.status_dir)
        self.assertIsInstance(summary, str)

    def test_summary_includes_task_name(self):
        path = self.status_dir / "my_training.json"
        path.write_text(json.dumps({"task": "my_training", "status": "OK", "type": "training"}))
        summary = watchdog.write_summary(self.status_dir)
        self.assertIn("my_training", summary)

    def test_summary_file_written(self):
        watchdog.write_summary(self.status_dir)
        self.assertTrue((self.status_dir / "summary.txt").exists())


if __name__ == "__main__":
    unittest.main()
