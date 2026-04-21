#!/usr/bin/env python3
"""Unit tests for LLM_INSECURE_NO_AUTH behaviour in call_llm.

These tests verify the two auth paths:
- With API key:           Authorization: Bearer <key> header is sent.
- Insecure / Ollama mode: no Authorization header when LLM_INSECURE_NO_AUTH=1
                          and LLM_API_KEY is empty.
- Missing key + no flag:  immediate error without an HTTP call.
"""

import unittest
from unittest.mock import MagicMock, patch


def _make_ok_mock(content: str = "OK"):
    """Return a mock httpx.Client context manager that replies 200."""
    mock_response = MagicMock()
    mock_response.status_code = 200
    mock_response.json.return_value = {
        "choices": [{"message": {"content": content}}]
    }
    mock_client = MagicMock()
    mock_client.__enter__ = MagicMock(return_value=mock_client)
    mock_client.__exit__ = MagicMock(return_value=False)
    mock_client.post.return_value = mock_response
    return mock_client


class TestBearerAuth(unittest.TestCase):
    """Verify Authorization header behaviour when a key is present."""

    @patch("tests.support.llm_chat_helpers.API_KEY", "sk-test-abc123")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", False)
    @patch("httpx.Client")
    def test_bearer_token_sent_when_key_is_set(self, mock_client_cls):
        """call_llm must include Authorization: Bearer <key> when API_KEY is non-empty."""
        mock_client = _make_ok_mock()
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        content, error = call_llm([{"role": "user", "content": "hi"}])

        self.assertIsNone(error)
        headers = mock_client.post.call_args[1]["headers"]
        self.assertIn("Authorization", headers)
        self.assertEqual(headers["Authorization"], "Bearer sk-test-abc123")

    @patch("tests.support.llm_chat_helpers.API_KEY", "sk-another-key")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", True)
    @patch("httpx.Client")
    def test_bearer_token_sent_even_when_insecure_flag_set_with_key(self, mock_client_cls):
        """When both a key AND the insecure flag are set, the key still takes precedence."""
        mock_client = _make_ok_mock()
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        content, error = call_llm([{"role": "user", "content": "hi"}])

        self.assertIsNone(error)
        headers = mock_client.post.call_args[1]["headers"]
        self.assertIn("Authorization", headers)
        self.assertIn("sk-another-key", headers["Authorization"])


class TestInsecureNoAuth(unittest.TestCase):
    """Verify call_llm works without a key when LLM_INSECURE_NO_AUTH=1."""

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", True)
    @patch("httpx.Client")
    def test_no_auth_header_when_insecure_flag_set(self, mock_client_cls):
        """Authorization header must be absent in insecure mode with empty API key."""
        mock_client = _make_ok_mock("Ollama says hi")
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        content, error = call_llm([{"role": "user", "content": "hello"}])

        self.assertIsNone(error)
        self.assertIn("Ollama says hi", content)

        headers = mock_client.post.call_args[1]["headers"]
        self.assertNotIn("Authorization", headers)

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", True)
    @patch("httpx.Client")
    def test_insecure_mode_still_sends_content_type(self, mock_client_cls):
        """Content-Type must still be set in insecure mode."""
        mock_client = _make_ok_mock()
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        call_llm([{"role": "user", "content": "hi"}])

        headers = mock_client.post.call_args[1]["headers"]
        self.assertEqual(headers.get("Content-Type"), "application/json")

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", True)
    @patch("httpx.Client")
    def test_insecure_mode_passes_model_in_payload(self, mock_client_cls):
        """Model name must appear in the request payload in insecure mode."""
        mock_client = _make_ok_mock()
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        call_llm([{"role": "user", "content": "hi"}], model="llama3.2")

        payload = mock_client.post.call_args[1]["json"]
        self.assertEqual(payload["model"], "llama3.2")


class TestMissingAuth(unittest.TestCase):
    """Verify that missing key + no flag returns an error without making HTTP calls."""

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", False)
    @patch("httpx.Client")
    def test_no_key_no_flag_returns_error_immediately(self, mock_client_cls):
        """call_llm must fail fast (no HTTP attempt) when key is missing and flag is off."""
        from tests.support.llm_chat_helpers import call_llm
        content, error = call_llm([{"role": "user", "content": "hi"}])

        self.assertIsNone(content)
        self.assertIsNotNone(error)
        self.assertIn("LLM_API_KEY", error)
        # Confirm no HTTP call was made
        mock_client_cls.assert_not_called()

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", False)
    def test_handle_request_returns_is_error_on_no_key(self):
        """tools/call should surface auth error as isError=True when key is absent."""
        from tests.support.llm_chat_helpers import handle_request
        resp = handle_request({
            "jsonrpc": "2.0", "id": 99, "method": "tools/call",
            "params": {"name": "chat", "arguments": {"prompt": "hello"}}
        })
        self.assertTrue(resp["result"]["isError"])
        text = resp["result"]["content"][0]["text"]
        self.assertIn("LLM_API_KEY", text)


class TestInsecureEndpointUrl(unittest.TestCase):
    """Verify the endpoint URL is constructed correctly for local Ollama."""

    @patch("tests.support.llm_chat_helpers.API_KEY", "")
    @patch("tests.support.llm_chat_helpers.INSECURE_NO_AUTH", True)
    @patch("tests.support.llm_chat_helpers.BASE_URL", "http://gpu-node-01:11434/v1")
    @patch("httpx.Client")
    def test_uses_custom_base_url(self, mock_client_cls):
        """call_llm must POST to the configured LLM_BASE_URL."""
        mock_client = _make_ok_mock()
        mock_client_cls.return_value = mock_client

        from tests.support.llm_chat_helpers import call_llm
        call_llm([{"role": "user", "content": "hi"}])

        posted_url = mock_client.post.call_args[0][0]
        self.assertIn("gpu-node-01:11434", posted_url)
        self.assertTrue(posted_url.endswith("/chat/completions"))


if __name__ == "__main__":
    unittest.main()
