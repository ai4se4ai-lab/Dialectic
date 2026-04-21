#!/usr/bin/env python3
"""Unit tests for the MiniMax Chat MCP Server."""

import os
import unittest
from unittest.mock import patch, MagicMock


class TestClampTemperature(unittest.TestCase):
    """Test temperature clamping for MiniMax API constraints."""

    def test_clamp_none_returns_none(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertIsNone(clamp_temperature(None))

    def test_clamp_zero_returns_min(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature(0.0), 0.01)

    def test_clamp_negative_returns_min(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature(-1.0), 0.01)

    def test_clamp_above_one_returns_one(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature(2.0), 1.0)
        self.assertAlmostEqual(clamp_temperature(1.5), 1.0)

    def test_clamp_valid_passes_through(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature(0.5), 0.5)
        self.assertAlmostEqual(clamp_temperature(0.7), 0.7)
        self.assertAlmostEqual(clamp_temperature(1.0), 1.0)
        self.assertAlmostEqual(clamp_temperature(0.01), 0.01)

    def test_clamp_string_number(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature("0.5"), 0.5)
        self.assertAlmostEqual(clamp_temperature("0"), 0.01)
        self.assertAlmostEqual(clamp_temperature("2.0"), 1.0)

    def test_clamp_boundary_just_above_zero(self):
        from tests.support.minimax_helpers import clamp_temperature
        self.assertAlmostEqual(clamp_temperature(0.001), 0.001)


class TestDefaultConfig(unittest.TestCase):
    """Test default configuration values."""

    def test_default_base_url(self):
        self.assertEqual(
            os.environ.get("MINIMAX_BASE_URL", "https://api.minimax.io/v1"),
            "https://api.minimax.io/v1",
        )

    def test_default_model(self):
        self.assertEqual(os.environ.get("MINIMAX_MODEL", "MiniMax-M2.7"), "MiniMax-M2.7")


class TestHandleRequest(unittest.TestCase):
    """Test JSON-RPC request handling logic."""

    def test_initialize_response(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertEqual(resp["id"], 1)
        self.assertEqual(resp["result"]["protocolVersion"], "2024-11-05")
        self.assertIn("tools", resp["result"]["capabilities"])
        self.assertEqual(resp["result"]["serverInfo"]["name"], "minimax-chat")

    def test_ping_response(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping", "params": {}})
        self.assertEqual(resp["id"], 2)
        self.assertEqual(resp["result"], {})

    def test_tools_list_response(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}})
        tools = resp["result"]["tools"]
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "minimax_chat")
        self.assertIn("MiniMax-M2.7", tools[0]["description"])
        model_schema = tools[0]["inputSchema"]["properties"]["model"]
        self.assertIn("MiniMax-M2.7", model_schema["enum"])
        self.assertIn("MiniMax-M2.7-highspeed", model_schema["enum"])
        self.assertIn("MiniMax-M2.5", model_schema["enum"])
        self.assertIn("temperature", tools[0]["inputSchema"]["properties"])

    def test_notification_returns_none(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self.assertIsNone(resp)

    def test_unknown_method(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({"jsonrpc": "2.0", "id": 5, "method": "unknown/method", "params": {}})
        self.assertIn("error", resp)
        self.assertEqual(resp["error"]["code"], -32601)

    def test_unknown_tool(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({
            "jsonrpc": "2.0", "id": 6, "method": "tools/call",
            "params": {"name": "unknown_tool", "arguments": {}}
        })
        self.assertIn("error", resp)

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "")
    def test_tool_call_no_api_key(self):
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({
            "jsonrpc": "2.0", "id": 7, "method": "tools/call",
            "params": {"name": "minimax_chat", "arguments": {"prompt": "test"}}
        })
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("MINIMAX_API_KEY", resp["result"]["content"][0]["text"])

    @patch("tests.support.minimax_helpers.call_minimax")
    def test_tool_call_success(self, mock_call):
        mock_call.return_value = ("Hello from MiniMax!", None)
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({
            "jsonrpc": "2.0", "id": 8, "method": "tools/call",
            "params": {
                "name": "minimax_chat",
                "arguments": {"prompt": "Say hello", "model": "MiniMax-M2.7-highspeed", "temperature": 0.5}
            }
        })
        self.assertFalse(resp["result"].get("isError", False))
        self.assertEqual(resp["result"]["content"][0]["text"], "Hello from MiniMax!")

    @patch("tests.support.minimax_helpers.call_minimax")
    def test_tool_call_api_error(self, mock_call):
        mock_call.return_value = (None, "API timeout")
        from tests.support.minimax_helpers import handle_request
        resp = handle_request({
            "jsonrpc": "2.0", "id": 10, "method": "tools/call",
            "params": {"name": "minimax_chat", "arguments": {"prompt": "test"}}
        })
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("API timeout", resp["result"]["content"][0]["text"])


class TestCallMinimax(unittest.TestCase):
    """Test the MiniMax API call function."""

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "")
    def test_missing_api_key(self):
        from tests.support.minimax_helpers import call_minimax
        content, error = call_minimax([{"role": "user", "content": "test"}])
        self.assertIsNone(content)
        self.assertIn("MINIMAX_API_KEY", error)

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("httpx.Client")
    def test_successful_api_call(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": [{"message": {"content": "Hello!"}}]}
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax
        content, error = call_minimax([{"role": "user", "content": "test"}], model="MiniMax-M2.7", temperature=0.7)
        self.assertEqual(content, "Hello!")
        self.assertIsNone(error)
        payload = mock_client.post.call_args[1]["json"]
        self.assertEqual(payload["model"], "MiniMax-M2.7")
        self.assertAlmostEqual(payload["temperature"], 0.7)

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("httpx.Client")
    def test_api_error_status(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 401
        mock_response.text = "Unauthorized"
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax
        content, error = call_minimax([{"role": "user", "content": "test"}])
        self.assertIsNone(content)
        self.assertIn("401", error)

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("httpx.Client")
    def test_temperature_clamping_in_call(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax
        call_minimax([{"role": "user", "content": "test"}], temperature=0.0)
        self.assertAlmostEqual(mock_client.post.call_args[1]["json"]["temperature"], 0.01)

        call_minimax([{"role": "user", "content": "test"}], temperature=2.0)
        self.assertAlmostEqual(mock_client.post.call_args[1]["json"]["temperature"], 1.0)

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("tests.support.minimax_helpers.MINIMAX_BASE_URL", "https://api.minimax.io/v1")
    @patch("httpx.Client")
    def test_correct_api_url(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax
        call_minimax([{"role": "user", "content": "test"}])
        self.assertIn("api.minimax.io", mock_client.post.call_args[0][0])


class TestModelSupport(unittest.TestCase):
    """Test model selection support."""

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("httpx.Client")
    def test_default_model_is_m27(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax, DEFAULT_MODEL
        self.assertEqual(DEFAULT_MODEL, "MiniMax-M2.7")
        call_minimax([{"role": "user", "content": "test"}])
        self.assertEqual(mock_client.post.call_args[1]["json"]["model"], "MiniMax-M2.7")

    @patch("tests.support.minimax_helpers.MINIMAX_API_KEY", "test-key")
    @patch("httpx.Client")
    def test_m27_highspeed_model(self, mock_client_cls):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"choices": [{"message": {"content": "OK"}}]}
        mock_client = MagicMock()
        mock_client.__enter__ = MagicMock(return_value=mock_client)
        mock_client.__exit__ = MagicMock(return_value=False)
        mock_client.post.return_value = mock_response
        mock_client_cls.return_value = mock_client

        from tests.support.minimax_helpers import call_minimax
        call_minimax([{"role": "user", "content": "test"}], model="MiniMax-M2.7-highspeed")
        self.assertEqual(mock_client.post.call_args[1]["json"]["model"], "MiniMax-M2.7-highspeed")


if __name__ == "__main__":
    unittest.main()
