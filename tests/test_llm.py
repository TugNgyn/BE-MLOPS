import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
import openai

import learnguard_backend.settings as settings_module
from learnguard_backend.services.llm import (
    LiteLLMClient,
    LLMConfigurationError,
    LLMFailoverError,
    LLMQueueTimeoutError,
    LLMResponseError,
    LLMService,
    get_llm_service,
)
from learnguard_backend.settings import BackendSettings


class LiteLLMClientTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = LiteLLMClient(
            "openai/gpt-4o-mini",
            api_key="test-key",
            timeout_seconds=12,
            max_retries=1,
        )
        self.messages = [{"role": "user", "content": "Hello"}]
        self.response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Hi", tool_calls=None),
                    finish_reason="stop",
                )
            ],
            model="openai/gpt-4o-mini",
            usage=SimpleNamespace(
                prompt_tokens=4,
                completion_tokens=2,
                total_tokens=6,
            ),
            _hidden_params={"response_cost": 0.0001},
        )

    def test_reasoning_effort_environment_validation(self) -> None:
        with patch.object(settings_module, "load_dotenv"):
            for value in ("low", "medium", "high", "none", "", None, "invalid"):
                with self.subTest(value=value), patch.dict("os.environ", {}, clear=True):
                    if value is not None:
                        with patch.dict("os.environ", {"LLM_REASONING_EFFORT": value}):
                            if value == "invalid":
                                with self.assertRaisesRegex(ValueError, "LLM_REASONING_EFFORT"):
                                    BackendSettings.from_environment()
                            else:
                                self.assertEqual(
                                    BackendSettings.from_environment().llm_reasoning_effort,
                                    value or None,
                                )
                    else:
                        self.assertIsNone(BackendSettings.from_environment().llm_reasoning_effort)

    def test_reasoning_effort_on_clone_and_not_fallback(self) -> None:
        provider = SimpleNamespace(
            completion=unittest.mock.Mock(side_effect=[RuntimeError("failed"), self.response]),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        settings = BackendSettings(
            llm_model="openai/GLM-5.3-Flash", llm_reasoning_effort="low",
            llm_fallback_model="ollama/fallback",
        )
        client = LiteLLMClient.from_settings(settings).with_max_tokens(200)
        with patch.dict(sys.modules, {"litellm": provider}):
            client.complete(self.messages, tools=[{"type": "function"}], extra_body={"other": 1})
        primary, fallback = provider.completion.call_args_list
        self.assertEqual(primary.kwargs["extra_body"], {"other": 1, "reasoning_effort": "low"})
        self.assertEqual(primary.kwargs["max_tokens"], 200)
        self.assertEqual(fallback.kwargs["extra_body"], {"other": 1})

    def test_reasoning_effort_unset_is_absent(self) -> None:
        provider = SimpleNamespace(
            completion=unittest.mock.Mock(return_value=self.response),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        with patch.dict(sys.modules, {"litellm": provider}):
            self.client.complete(self.messages)
        self.assertNotIn("extra_body", provider.completion.call_args.kwargs)
        self.assertNotIn("reasoning_effort", provider.completion.call_args.kwargs)

    def test_litellm_forwards_reasoning_effort_in_http_body(self) -> None:
        import json

        bodies = []

        def respond(request):
            bodies.append(json.loads(request.content))
            return httpx.Response(200, json={
                "id": "test", "object": "chat.completion", "created": 0,
                "model": "GLM-5.3-Flash",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "{}"},
                             "finish_reason": "stop"}],
            })

        transport = httpx.MockTransport(respond)
        with httpx.Client(transport=transport) as http_client:
            api_client = openai.OpenAI(
                api_key="test", base_url="http://test.invalid/v1", http_client=http_client,
            )
            client = LiteLLMClient("openai/GLM-5.3-Flash", reasoning_effort="low")
            client.complete(self.messages, client=api_client)
        self.assertEqual(bodies[0]["reasoning_effort"], "low")

    def test_complete_normalizes_response_and_forwards_options(self) -> None:
        provider = SimpleNamespace(
            completion=unittest.mock.Mock(return_value=self.response),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        with patch.dict(sys.modules, {"litellm": provider}):
            result = self.client.complete(self.messages, temperature=0.2)

        self.assertEqual(result.content, "Hi")
        self.assertEqual(result.model, "openai/gpt-4o-mini")
        self.assertEqual(result.usage.total_tokens, 6)
        self.assertEqual(result.cost_usd, 0.0001)
        provider.completion.assert_called_once_with(
            model="openai/gpt-4o-mini",
            messages=self.messages,
            timeout=12,
            num_retries=1,
            max_tokens=1000,
            api_key="test-key",
            temperature=0.2,
        )
        provider.token_counter.assert_called_once_with(
            model="openai/gpt-4o-mini", messages=self.messages
        )

    def test_complete_uses_fallback_when_primary_provider_fails(self) -> None:
        fallback_response_data = vars(self.response).copy()
        fallback_response_data["model"] = "ollama/qwen2.5:3b"
        fallback_response = SimpleNamespace(**fallback_response_data)
        provider = SimpleNamespace(
            completion=unittest.mock.Mock(
                side_effect=[RuntimeError("primary unavailable"), fallback_response]
            ),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient(
            "openai/gpt-4o-mini",
            fallback_model="ollama/qwen2.5:3b",
            fallback_api_base="http://localhost:11434",
            fallback_timeout_seconds=120,
        )
        with patch.dict(sys.modules, {"litellm": provider}):
            result = client.complete(self.messages)

        self.assertEqual(result.content, "Hi")
        self.assertEqual(result.model, "ollama/qwen2.5:3b")
        self.assertEqual(provider.completion.call_count, 2)
        self.assertEqual(
            provider.completion.call_args_list[1].kwargs["api_base"],
            "http://localhost:11434",
        )
        self.assertEqual(
            provider.completion.call_args_list[1].kwargs["timeout"], 120
        )

    def test_complete_reports_error_when_both_providers_fail(self) -> None:
        provider = SimpleNamespace(
            completion=unittest.mock.Mock(
                side_effect=[RuntimeError("primary unavailable"), RuntimeError("fallback unavailable")]
            ),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient(
            "openai/gpt-4o-mini",
            fallback_model="ollama/qwen2.5:3b",
        )
        with patch.dict(sys.modules, {"litellm": provider}), self.assertRaises(LLMFailoverError) as error:
            client.complete(self.messages)

        self.assertIsInstance(error.exception.__cause__, RuntimeError)
        self.assertEqual(str(error.exception.primary_error), "primary unavailable")
        self.assertEqual(provider.completion.call_count, 2)

    def test_rejects_empty_messages_and_reserved_options(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least one"):
            self.client.complete([])
        with self.assertRaisesRegex(ValueError, "cannot override: model"):
            self.client.complete(self.messages, model="other/model")
        with self.assertRaisesRegex(ValueError, "cannot override: max_tokens"):
            self.client.complete(self.messages, max_tokens=10000)

    def test_rejects_missing_model_and_malformed_response(self) -> None:
        with self.assertRaises(LLMConfigurationError):
            LiteLLMClient("")

        with self.assertRaises(LLMConfigurationError):
            LiteLLMClient("model", timeout_seconds=float("inf"))
        with self.assertRaises(LLMConfigurationError):
            LiteLLMClient("model", max_retries=1.5)

        with self.assertRaises(LLMResponseError):
            self.client._normalize_response(SimpleNamespace(choices=[]), 0)

    def test_reads_llm_settings_from_environment(self) -> None:
        with patch.dict(
            "os.environ",
            {
                "LLM_MODEL": "openai/gpt-4o-mini",
                "LLM_API_KEY": "test-key",
                "LLM_TIMEOUT_SECONDS": "10",
                "LLM_MAX_RETRIES": "3",
                "LLM_MAX_INPUT_TOKENS": "7000",
                "LLM_MAX_OUTPUT_TOKENS": "900",
                "LLM_REASONING_EFFORT": "low",
                "LLM_REASONING_TOKEN_RESERVE": "200",
                "LLM_FALLBACK_MODEL": "ollama/qwen2.5:3b",
                "LLM_FALLBACK_API_BASE": "http://localhost:11434",
                "LLM_FALLBACK_API_KEY": "ollama",
                "LLM_FALLBACK_TIMEOUT_SECONDS": "180",
            },
            clear=True,
        ):
            settings = BackendSettings.from_environment()

        self.assertEqual(settings.llm_model, "openai/gpt-4o-mini")
        self.assertEqual(settings.llm_api_key, "test-key")
        self.assertEqual(settings.llm_timeout_seconds, 10)
        self.assertEqual(settings.llm_max_retries, 3)
        self.assertEqual(settings.llm_max_input_tokens, 7000)
        self.assertEqual(settings.llm_max_output_tokens, 900)
        self.assertEqual(settings.llm_reasoning_effort, "low")
        self.assertEqual(settings.llm_reasoning_token_reserve, 200)
        self.assertEqual(settings.llm_fallback_model, "ollama/qwen2.5:3b")
        self.assertEqual(settings.llm_fallback_api_base, "http://localhost:11434")
        self.assertEqual(settings.llm_fallback_api_key, "ollama")
        self.assertEqual(settings.llm_fallback_timeout_seconds, 180)
        client = LiteLLMClient.from_settings(settings)
        self.assertIsNotNone(client.fallback_client)
        self.assertEqual(client.fallback_client.model, "ollama/qwen2.5:3b")
        self.assertEqual(client.fallback_client.timeout_seconds, 180)

    def test_loads_dotenv_file_without_overriding_process_environment(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            env_file = Path(temp_dir) / ".env"
            env_file.write_text(
                "LLM_MODEL=openrouter/example:free\nLLM_API_KEY=file-key\n",
                encoding="utf-8",
            )
            with (
                patch.object(settings_module, "ENV_FILE", env_file),
                patch.dict("os.environ", {"LLM_MODEL": "openrouter/process-model"}, clear=True),
            ):
                settings = BackendSettings.from_environment()

        self.assertEqual(settings.llm_model, "openrouter/process-model")
        self.assertEqual(settings.llm_api_key, "file-key")

    def test_rejects_input_over_token_limit_before_provider_call(self) -> None:
        provider = SimpleNamespace(
            token_counter=unittest.mock.Mock(return_value=8001),
            completion=unittest.mock.Mock(),
        )
        with patch.dict(sys.modules, {"litellm": provider}), self.assertRaisesRegex(ValueError, "limit is 8000"):
            self.client.complete(self.messages)

        provider.completion.assert_not_called()

    def test_queue_timeout_error_subclasses_llm_response_error(self) -> None:
        self.assertTrue(issubclass(LLMQueueTimeoutError, LLMResponseError))
        self.assertTrue(issubclass(LLMQueueTimeoutError, RuntimeError))

    def test_concurrency_configuration_validation(self) -> None:
        for bad_max in (0, -1, True):
            with self.assertRaises(LLMConfigurationError):
                LiteLLMClient("openai/gpt-4o-mini", max_concurrent_calls=bad_max)
        for bad_timeout in (-0.1, float("nan"), float("inf"), True):
            with self.assertRaises(LLMConfigurationError):
                LiteLLMClient("openai/gpt-4o-mini", queue_timeout_seconds=bad_timeout)

    def test_complete_bounds_concurrency_and_raises_queue_timeout(self) -> None:
        import threading

        entered = threading.Event()
        release = threading.Event()
        call_count = 0
        lock = threading.Lock()

        def slow_completion(**_kwargs):
            nonlocal call_count
            with lock:
                call_count += 1
            entered.set()
            release.wait(timeout=2.0)
            return self.response

        provider = SimpleNamespace(
            completion=slow_completion,
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient(
            "openai/gpt-4o-mini",
            max_concurrent_calls=1,
            queue_timeout_seconds=0.05,
        )
        clone = client.with_max_tokens(200)

        with patch.dict(sys.modules, {"litellm": provider}):
            worker_result: list[object] = []

            def run_first() -> None:
                worker_result.append(client.complete(self.messages))

            thread = threading.Thread(target=run_first)
            thread.start()
            self.assertTrue(entered.wait(timeout=1.0))

            try:
                with self.assertRaises(LLMQueueTimeoutError):
                    clone.complete(self.messages)
            finally:
                release.set()
                thread.join(timeout=2.0)

            self.assertEqual(len(worker_result), 1)
            self.assertEqual(call_count, 1)
            # Slot was released cleanly; a subsequent call succeeds.
            resumed = clone.complete(self.messages)
            self.assertEqual(resumed.content, "Hi")
            self.assertEqual(call_count, 2)


class AsyncLiteLLMClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_async_reasoning_effort(self) -> None:
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"), finish_reason="stop")],
            model="openai/GLM-5.3-Flash", usage=None, _hidden_params={},
        )
        provider = SimpleNamespace(
            acompletion=unittest.mock.AsyncMock(return_value=response),
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient("openai/GLM-5.3-Flash", reasoning_effort="low")
        with patch.dict(sys.modules, {"litellm": provider}):
            await client.acomplete([{"role": "user", "content": "Hi"}])
        self.assertEqual(provider.acompletion.call_args.kwargs["extra_body"], {"reasoning_effort": "low"})

    async def test_acomplete_normalizes_response(self) -> None:
        message = SimpleNamespace(content="Async reply", tool_calls=[])
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            model="anthropic/claude-3-5-sonnet",
            usage=None,
            _hidden_params={},
        )

        async def acompletion(**_kwargs):
            return response

        provider = SimpleNamespace(
            acompletion=acompletion,
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient("anthropic/claude-3-5-sonnet")
        with patch.dict(sys.modules, {"litellm": provider}):
            result = await client.acomplete([{"role": "user", "content": "Hello"}])

        self.assertEqual(result.content, "Async reply")
        self.assertIsNone(result.cost_usd)

    async def test_acomplete_uses_fallback_when_primary_provider_fails(self) -> None:
        fallback_response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Fallback reply", tool_calls=[]),
                    finish_reason="stop",
                )
            ],
            model="ollama/qwen2.5:3b",
            usage=None,
            _hidden_params={},
        )
        calls = 0

        async def acompletion(**_kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("primary unavailable")
            return fallback_response

        provider = SimpleNamespace(
            acompletion=acompletion,
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient(
            "openai/gpt-4o-mini",
            fallback_model="ollama/qwen2.5:3b",
        )
        with patch.dict(sys.modules, {"litellm": provider}):
            result = await client.acomplete([{"role": "user", "content": "Hello"}])

        self.assertEqual(result.content, "Fallback reply")
        self.assertEqual(result.model, "ollama/qwen2.5:3b")
        self.assertEqual(calls, 2)

    async def test_acomplete_bounds_concurrency_and_raises_queue_timeout(self) -> None:
        import asyncio

        entered = asyncio.Event()
        release = asyncio.Event()
        response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok", tool_calls=[]), finish_reason="stop")],
            model="openai/gpt-4o-mini",
            usage=None,
            _hidden_params={},
        )

        async def slow_acompletion(**_kwargs):
            entered.set()
            await release.wait()
            return response

        provider = SimpleNamespace(
            acompletion=slow_acompletion,
            token_counter=unittest.mock.Mock(return_value=4),
        )
        client = LiteLLMClient(
            "openai/gpt-4o-mini",
            max_concurrent_calls=1,
            queue_timeout_seconds=0.05,
        )
        with patch.dict(sys.modules, {"litellm": provider}):
            task = asyncio.create_task(client.acomplete([{"role": "user", "content": "Hello"}]))
            await entered.wait()
            try:
                with self.assertRaises(LLMQueueTimeoutError):
                    await client.acomplete([{"role": "user", "content": "Second"}])
            finally:
                release.set()
                await task


class LLMServiceTests(unittest.TestCase):
    def tearDown(self) -> None:
        get_llm_service.cache_clear()

    def test_service_delegates_sync_calls_to_client(self) -> None:
        client = unittest.mock.Mock(spec=LiteLLMClient)
        expected = SimpleNamespace(content="Generated")
        client.complete.return_value = expected
        service = LLMService(client)
        messages = [{"role": "user", "content": "Hello"}]

        result = service.complete(messages, temperature=0.3)

        self.assertIs(result, expected)
        client.complete.assert_called_once_with(messages, temperature=0.3)

    def test_factory_returns_a_shared_configured_service(self) -> None:
        with patch.object(
            LiteLLMClient,
            "from_environment",
            return_value=LiteLLMClient("openai/gpt-4o-mini"),
        ) as configured_client:
            first = get_llm_service()
            second = get_llm_service()

        self.assertIs(first, second)
        configured_client.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
