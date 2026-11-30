import unittest
from types import SimpleNamespace
from unittest.mock import patch

from gateway import LLMGateway, PIISanitizer


class FakeEmbeddings:
    def __init__(self, vectors=None):
        self.vectors = vectors or {}

    def embed_query(self, query):
        return self.vectors.get(query, [0.0, 1.0])


class GatewayTests(unittest.TestCase):
    def test_masks_email_and_card_and_reports_flags(self):
        sanitized, flags = PIISanitizer.mask_sensitive_data(
            "Email alice@example.com and card 4111-2222-3333-4444"
        )
        self.assertEqual(
            sanitized,
            "Email [REDACTED_EMAIL] and card [REDACTED_CARD]",
        )
        self.assertEqual(
            flags,
            ["PII: Email Detected", "PII: Payment Card Detected"],
        )

    def test_sends_sanitized_prompt_to_upstream_llm(self):
        prompt = "Email alice@example.com and card 4111-2222-3333-4444"
        sanitized_prompt = "Email [REDACTED_EMAIL] and card [REDACTED_CARD]"
        with patch("gateway.OpenAIEmbeddings", return_value=FakeEmbeddings()):
            with patch("gateway.ChatOpenAI") as llm_factory:
                llm_factory.return_value.invoke.return_value = SimpleNamespace(
                    content="Please reset your password."
                )
                gateway = LLMGateway()
                result = gateway.route_request(prompt)
        llm_factory.return_value.invoke.assert_called_once_with(sanitized_prompt)
        self.assertEqual(
            result["security_flags"],
            ["PII: Email Detected", "PII: Payment Card Detected"],
        )
        self.assertEqual(result["sanitized_input"], sanitized_prompt)

    def test_semantically_similar_prompt_uses_cached_answer(self):
        first_prompt = "How do I reset my password?"
        similar_prompt = "How can I reset my password?"
        embeddings = FakeEmbeddings(
            {first_prompt: [1.0, 0.0], similar_prompt: [0.99, 0.05]}
        )
        with patch("gateway.OpenAIEmbeddings", return_value=embeddings):
            with patch("gateway.ChatOpenAI") as llm_factory:
                llm_factory.return_value.invoke.return_value = SimpleNamespace(
                    content="Use the password reset page."
                )
                gateway = LLMGateway()
                first_result = gateway.route_request(first_prompt)
                cached_result = gateway.route_request(similar_prompt)
        self.assertEqual(first_result["source"], "UPSTREAM_LLM_INVOCATION")
        self.assertEqual(cached_result["source"], "SEMANTIC_CACHE_HIT")
        self.assertEqual(cached_result["response"], "Use the password reset page.")
        self.assertEqual(cached_result["cost_usd"], 0.0)
        llm_factory.return_value.invoke.assert_called_once()

    def test_unrelated_prompt_does_not_use_cached_answer(self):
        first_prompt = "How do I reset my password?"
        unrelated_prompt = "Write a sorting algorithm."
        embeddings = FakeEmbeddings(
            {first_prompt: [1.0, 0.0], unrelated_prompt: [0.0, 1.0]}
        )
        with patch("gateway.OpenAIEmbeddings", return_value=embeddings):
            with patch("gateway.ChatOpenAI") as llm_factory:
                llm_factory.return_value.invoke.return_value = SimpleNamespace(
                    content="A mocked answer."
                )
                gateway = LLMGateway()
                gateway.route_request(first_prompt)
                result = gateway.route_request(unrelated_prompt)
        self.assertEqual(result["source"], "UPSTREAM_LLM_INVOCATION")
        self.assertEqual(llm_factory.return_value.invoke.call_count, 2)


if __name__ == "__main__":
    unittest.main()
