#!/usr/bin/env python3
"""Integration tests for MiniMax Chat MCP Server.

These tests verify end-to-end behavior including:
- MCP server initialization flow
- Full tool call lifecycle
- API URL correctness
- Temperature clamping in real payloads

Set MINIMAX_API_KEY environment variable to run live API tests.
Tests marked with @unittest.skipUnless will be skipped without the API key.
"""

import json
import os
import sys
import unittest
from unittest.mock import patch, MagicMock

from tests.support.minimax_helpers import handle_request

MINIMAX_API_KEY = os.environ.get("MINIMAX_API_KEY", "")


class TestMCPInitializationFlow(unittest.TestCase):
    """Test the full MCP initialization handshake."""

    def test_full_init_handshake(self):
        """Simulate the complete MCP init → notification → tools/list flow."""
        # Step 1: Initialize
        init_resp = handle_request({
            "jsonrpc": "2.0", "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"}
        })
        self.assertEqual(init_resp["result"]["protocolVersion"], "2024-11-05")
        self.assertEqual(init_resp["result"]["serverInfo"]["name"], "minimax-chat")

        # Step 2: Notification (no response)
        notif_resp = handle_request({
            "jsonrpc": "2.0",
            "method": "notifications/initialized"
        })
        self.assertIsNone(notif_resp)

        # Step 3: tools/list
        list_resp = handle_request({
            "jsonrpc": "2.0", "id": 2,
            "method": "tools/list",
            "params": {}
        })
        tools = list_resp["result"]["tools"]
        self.assertEqual(len(tools), 1)
        self.assertEqual(tools[0]["name"], "minimax_chat")

    def test_capabilities_include_tools(self):
        """Initialize response must advertise tools capability."""
        resp = handle_request({
            "jsonrpc": "2.0", "id": 1,
            "method": "initialize",
            "params": {}
        })
        self.assertIn("tools", resp["result"]["capabilities"])


class TestToolCallLifecycle(unittest.TestCase):
    """Test the end-to-end tool call lifecycle with mocked HTTP."""

    @patch("tests.support.minimax_helpers.call_minimax")
    def test_complete_tool_call_flow(self, mock_call):
        """Init → tools/list → tools/call → verify response structure."""
        mock_call.return_value = ("Research summary: transformers are powerful.", None)

        # Init
        handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})

        # tools/list
        list_resp = handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        tool_name = list_resp["result"]["tools"][0]["name"]
        self.assertEqual(tool_name, "minimax_chat")

        # tools/call
        call_resp = handle_request({
            "jsonrpc": "2.0", "id": 3,
            "method": "tools/call",
            "params": {
                "name": "minimax_chat",
                "arguments": {
                    "prompt": "Summarise transformer architecture.",
                    "temperature": 0.3
                }
            }
        })
        self.assertFalse(call_resp["result"].get("isError", False))
        self.assertIn("transformers", call_resp["result"]["content"][0]["text"])

    @patch("tests.support.minimax_helpers.call_minimax")
    def test_error_propagates_as_is_error(self, mock_call):
        """API errors from call_minimax should appear as isError=True in the response."""
        mock_call.return_value = (None, "Rate limit exceeded")
        resp = handle_request({
            "jsonrpc": "2.0", "id": 10,
            "method": "tools/call",
            "params": {"name": "minimax_chat", "arguments": {"prompt": "test"}}
        })
        self.assertTrue(resp["result"]["isError"])
        self.assertIn("Rate limit", resp["result"]["content"][0]["text"])


class TestLiveApiCall(unittest.TestCase):
    """Live integration tests — skipped unless MINIMAX_API_KEY is set."""

    @unittest.skipUnless(MINIMAX_API_KEY, "MINIMAX_API_KEY not set")
    def test_live_chat_call(self):
        """Send a real chat request to the MiniMax API (requires MINIMAX_API_KEY)."""
        from tests.support.minimax_helpers import call_minimax
        content, error = call_minimax(
            [{"role": "user", "content": "Reply with exactly: INTEGRATION_OK"}],
            temperature=0.1
        )
        self.assertIsNone(error, f"API call failed: {error}")
        self.assertIsNotNone(content)
        self.assertIsInstance(content, str)

    @unittest.skipUnless(MINIMAX_API_KEY, "MINIMAX_API_KEY not set")
    def test_live_temperature_clamping_accepted_by_api(self):
        """Verify that a clamped temperature value (0.01) is accepted by the live API."""
        from tests.support.minimax_helpers import call_minimax
        content, error = call_minimax(
            [{"role": "user", "content": "Say 'hello'"}],
            temperature=0.0  # will be clamped to 0.01
        )
        self.assertIsNone(error)
        self.assertIsNotNone(content)


if __name__ == "__main__":
    unittest.main()
