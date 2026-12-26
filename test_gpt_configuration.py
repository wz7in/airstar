import contextlib
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import httpx
import openai

import gpt


class GPTConfigurationTests(unittest.TestCase):
    def test_missing_key_does_not_create_a_client_or_send_a_request(self):
        with patch.object(gpt, "GPT_API_KEY", ""), patch("gpt.openai.OpenAI") as factory:
            result = gpt.ask_gpt5mini("Describe the scene")

        self.assertIn("GPT_API_KEY is not configured", result)
        factory.assert_not_called()

    def test_configured_gateway_receives_the_model_and_completion_budget(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="  A box  "))]
        )
        with patch.multiple(gpt, GPT_API_KEY="test-key", GPT_BASE_URL="https://example.invalid/v1", GPT_MODEL="test-model"), \
                patch("gpt.openai.OpenAI") as factory, contextlib.redirect_stdout(io.StringIO()):
            factory.return_value.__enter__.return_value = client
            result = gpt.ask_gpt5mini("Describe the scene", max_tokens=2048)

        self.assertEqual(result, "A box")
        factory.assert_called_once_with(api_key="test-key", base_url="https://example.invalid/v1")
        request = client.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "test-model")
        self.assertEqual(request["max_completion_tokens"], 2048)
        self.assertEqual(request["reasoning_effort"], "high")

    def test_empty_response_is_reported_without_attribute_errors(self):
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
        )
        with patch.object(gpt, "GPT_API_KEY", "test-key"), patch("gpt.openai.OpenAI") as factory, \
                contextlib.redirect_stdout(io.StringIO()):
            factory.return_value.__enter__.return_value = client
            result = gpt.ask_gpt5mini("Describe the scene")

        self.assertIn("no response text", result)

    def test_connection_and_unexpected_errors_do_not_expose_the_key(self):
        key = "private-test-credential"
        failures = [
            RuntimeError("Request rejected: " + key),
            openai.APIConnectionError(message="Connection failed: " + key, request=httpx.Request("POST", "https://example.invalid/v1")),
        ]
        for failure in failures:
            with self.subTest(error=type(failure).__name__), patch.object(gpt, "GPT_API_KEY", key), \
                    patch("gpt.openai.OpenAI", side_effect=failure), contextlib.redirect_stdout(io.StringIO()):
                result = gpt.ask_gpt5mini("Describe the scene")

            self.assertNotIn(key, result)
            self.assertIn("[redacted]", result)


if __name__ == "__main__":
    unittest.main()
