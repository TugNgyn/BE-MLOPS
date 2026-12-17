"""Regression: reasoning tokens must not consume the chat answer budget."""

import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from learnguard_backend.services.briefs import AdvisorBriefService, STATUS_FALLBACK_REVIEW
from learnguard_backend.services.chat import AdvisorChatService, INVALID_REPLY_TEXT
from learnguard_backend.services.llm import LiteLLMClient, LLMConfigurationError, LLMService
from learnguard_backend.settings import BackendSettings


CONTEXT = {
    "student_key": "synthetic-profile",
    "risk_score": 0.85,
    "threshold": 0.6,
    "uncertainty": 0.2,
    "status": "scored",
    "cutoff_day": 27,
    "top_signals": [{"feature_name": "n_clicks_before_cutoff", "observed_value": 15, "contribution": 0.35}],
    "features": {"n_clicks_before_cutoff": 15},
}


def completion(content, finish="stop"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[]), finish_reason=finish)],
        model="GLM-5.3-Flash",
        usage=SimpleNamespace(prompt_tokens=5000, completion_tokens=400, total_tokens=5400),
        _hidden_params={},
    )


class ReasoningBudgetTests(unittest.TestCase):
    def test_chat_gets_reasoning_headroom_and_low_effort(self):
        answer = json.dumps({"direct_answer": "Số click là 15; cần cố vấn xác minh thêm.", "cited_features": ["n_clicks_before_cutoff"], "next_step_suggestion": ""})

        def respond(**kwargs):
            # A reasoning model needs room to finish before producing the JSON answer.
            return completion(answer) if kwargs["max_tokens"] >= 2000 else completion("", "length")

        provider = SimpleNamespace(completion=Mock(side_effect=respond), token_counter=Mock(return_value=5000))
        client = LiteLLMClient("openai/GLM-5.3-Flash", max_output_tokens=8192,
                              reasoning_token_reserve=4096, reasoning_effort="low")
        records = []
        with patch.dict(sys.modules, {"litellm": provider}):
            result = AdvisorChatService(llm=LLMService(client)).reply(
                1, "Tại sao hồ sơ này rủi ro cao?", [], CONTEXT, on_call=records.append,
            )
        sent = provider.completion.call_args.kwargs
        self.assertEqual(sent["max_tokens"], 4996)  # 900 answer + 4096 reasoning tokens
        self.assertEqual(sent["extra_body"], {"reasoning_effort": "low"})
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertNotEqual(result[3], "fallback")
        self.assertTrue(result[1])
        self.assertEqual(records[0].status, "ok")

    def test_budget_honors_cap_and_nonreasoning_models_keep_small_budget(self):
        client = LiteLLMClient("openai/GLM-5.3-Flash", max_output_tokens=4200,
                              reasoning_token_reserve=4096, reasoning_effort="low")
        clone = client.with_response_budget(800)
        self.assertEqual(clone.max_output_tokens, 4200)
        self.assertEqual(clone.reasoning_effort, "low")
        self.assertEqual(clone.reasoning_token_reserve, 4096)
        self.assertEqual(LiteLLMClient("openai/gpt-4o-mini").with_response_budget(500).max_output_tokens, 500)
        self.assertEqual(LiteLLMClient("model", max_output_tokens=100).with_response_budget(500).max_output_tokens, 100)
        for bad in [0, -1, True, 1.2]:
            with self.subTest(bad=bad), self.assertRaises(LLMConfigurationError):
                client.with_response_budget(bad)

    def test_reasoning_settings_reach_client(self):
        env = {"LLM_MODEL": "openai/GLM-5.3-Flash", "LLM_MAX_OUTPUT_TOKENS": "8192",
               "LLM_REASONING_EFFORT": "low", "LLM_REASONING_TOKEN_RESERVE": "4096"}
        with patch.dict(os.environ, env, clear=True), patch("learnguard_backend.settings.load_dotenv"):
            client = LiteLLMClient.from_settings(BackendSettings.from_environment())
        self.assertEqual(client.reasoning_effort, "low")
        self.assertEqual(client.reasoning_token_reserve, 4096)
        for value in ["-1", "8192", "oops"]:
            with self.subTest(value=value), patch.dict(os.environ, env | {"LLM_REASONING_TOKEN_RESERVE": value}, clear=True), patch("learnguard_backend.settings.load_dotenv"):
                with self.assertRaises(ValueError):
                    BackendSettings.from_environment()

    def test_fallback_does_not_inherit_primary_reasoning_parameter(self):
        client = LiteLLMClient("openai/GLM-5.3-Flash", reasoning_effort="low",
                              reasoning_token_reserve=4096, fallback_model="ollama/qwen2.5:3b")
        self.assertIsNone(client.fallback_client.reasoning_effort)
        self.assertEqual(client.fallback_client.reasoning_token_reserve, 0)

    def test_truncated_content_is_never_accepted_even_if_json_parses(self):
        payload = json.dumps({"direct_answer": "Câu trả lời chưa hoàn tất", "cited_features": []})
        response = SimpleNamespace(content=payload, finish_reason="length", model="test/model", usage=None)
        fake = SimpleNamespace(complete=Mock(return_value=response), model_name="test/model")
        records = []
        reply = AdvisorChatService(llm=fake).reply(1, "Xin chào", [], CONTEXT, on_call=records.append)
        self.assertEqual(reply[0], INVALID_REPLY_TEXT)
        self.assertEqual(records[0].status, "validation_failed")

        response.content = json.dumps({"summary": "Tóm tắt chưa hoàn tất"})
        result = AdvisorBriefService(llm=fake).generate(1, context=CONTEXT)
        self.assertEqual(result.status, STATUS_FALLBACK_REVIEW)
        final = AdvisorChatService(llm=fake).finalize(1, [], CONTEXT)
        self.assertEqual(final.status, STATUS_FALLBACK_REVIEW)


if __name__ == "__main__":
    unittest.main()
