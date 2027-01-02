import asyncio
import base64
import functools
import json
import os
import queue
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import chain
from threading import Thread
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest
from opentelemetry.proto.trace.v1.trace_pb2 import Span as OtlpSpan
from opentelemetry.sdk.trace import TracerProvider

from litellm.integrations.langfuse.langfuse_otel import LangfuseOtelLogger
from litellm.integrations.opentelemetry import OpenTelemetry, OpenTelemetryConfig
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.utils import StandardCallbackDynamicParams


class TestLangfuseOtelIntegration:
    def test_get_langfuse_otel_config_with_required_env_vars(self):
        """Test that config is created correctly with required environment variables."""
        # Clean environment of any Langfuse-related variables
        env_vars_to_clean = [
            "LANGFUSE_HOST",
            "OTEL_EXPORTER_OTLP_ENDPOINT",
            "OTEL_EXPORTER_OTLP_HEADERS",
        ]
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
            },
            clear=False,
        ):
            # Remove any existing Langfuse variables
            for var in env_vars_to_clean:
                if var in os.environ:
                    del os.environ[var]

            config = LangfuseOtelLogger.get_langfuse_otel_config()

            assert isinstance(config, OpenTelemetryConfig)
            assert config.exporter == "otlp_http"
            assert "Authorization=Basic" in config.headers
            # Note: We no longer set os.environ explicitly to avoid leakage
            # assert os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") == "https://us.cloud.langfuse.com/api/public/otel"
            # assert "Authorization=Basic" in os.environ.get("OTEL_EXPORTER_OTLP_HEADERS", "")

    def test_get_langfuse_otel_config_missing_keys(self):
        """Test that ValueError is raised when required keys are missing."""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(
                ValueError,
                match="LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY must be set",
            ):
                LangfuseOtelLogger.get_langfuse_otel_config()

    def test_get_langfuse_otel_config_with_eu_host(self):
        """Test config with EU host."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://cloud.langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_get_langfuse_otel_config_with_custom_host(self):
        """Test config with custom host."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://my-langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_get_langfuse_otel_config_with_host_no_protocol(self):
        """Test config with custom host without protocol."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "my-langfuse.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            # Endpoint assertion removed as side effect is gone
            assert isinstance(config, OpenTelemetryConfig)

    def test_set_langfuse_otel_attributes(self):
        """Test that set_langfuse_otel_attributes calls the Arize utils function."""
        from litellm.integrations.langfuse.langfuse_otel_attributes import (
            LangfuseLLMObsOTELAttributes,
        )

        mock_span = MagicMock()
        mock_kwargs = {"test": "kwargs"}
        mock_response = {"test": "response"}

        with patch(
            "litellm.integrations.arize._utils.set_attributes"
        ) as mock_set_attributes:
            LangfuseOtelLogger.set_langfuse_otel_attributes(
                mock_span, mock_kwargs, mock_response
            )

            mock_set_attributes.assert_called_once_with(
                mock_span, mock_kwargs, mock_response, LangfuseLLMObsOTELAttributes
            )
            mock_span.set_attribute.assert_any_call(
                "langfuse.observation.type", "generation"
            )

    def test_set_langfuse_environment_attribute(self):
        """Test that Langfuse environment is set correctly when environment variable is present."""
        mock_span = MagicMock()
        mock_kwargs = {"test": "kwargs"}
        test_env = "staging"

        with patch.dict(os.environ, {"LANGFUSE_TRACING_ENVIRONMENT": test_env}):
            with patch(
                "litellm.integrations.arize._utils.safe_set_attribute"
            ) as mock_safe_set_attribute:
                LangfuseOtelLogger._set_langfuse_specific_attributes(
                    mock_span, mock_kwargs, {}
                )

                # safe_set_attribute(span, key, value) → positional args
                mock_safe_set_attribute.assert_called_once_with(
                    mock_span, "langfuse.environment", test_env
                )

    def test_set_langfuse_environment_attribute_prefers_dynamic_param(self):
        """Per-key/team langfuse_environment beats the deployment env var."""

        class _RecordingSpan:
            def __init__(self):
                self.attributes = {}

            def set_attribute(self, key, value):
                self.attributes[key] = value

        span = _RecordingSpan()
        mock_kwargs = {
            "standard_callback_dynamic_params": {
                "langfuse_environment": "team-a-env"
            }
        }

        with patch.dict(
            os.environ, {"LANGFUSE_TRACING_ENVIRONMENT": "deployment-wide"}
        ):
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                span, mock_kwargs, {}
            )

        assert span.attributes["langfuse.environment"] == "team-a-env"

    def test_extract_langfuse_metadata_basic(self):
        """Ensure metadata is correctly pulled from litellm_params."""
        metadata_in = {"generation_name": "my-gen", "custom": "data"}
        kwargs = {"litellm_params": {"metadata": metadata_in}}
        extracted = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)
        assert extracted == metadata_in

    def test_extract_langfuse_metadata_with_header_enrichment(self, monkeypatch):
        """_extract_langfuse_metadata should call LangFuseLogger.add_metadata_from_header when available."""
        import sys
        import types

        # Build a stub module + class on-the-fly
        stub_module = types.ModuleType("litellm.integrations.langfuse.langfuse")

        class StubLFLogger:
            @staticmethod
            def add_metadata_from_header(litellm_params, metadata):
                # Echo back existing metadata plus a marker
                return {**metadata, "enriched": True}

        stub_module.LangFuseLogger = StubLFLogger  # type: ignore

        # Register stub in sys.modules so import inside method succeeds.
        # Use monkeypatch so the real module is restored after the test runs,
        # preventing sys.modules corruption that would break patch() targets in
        # later tests (the patch would hit the stub while the real module's
        # globals remain unpatched).
        monkeypatch.setitem(sys.modules, "litellm.integrations.langfuse.langfuse", stub_module)  # type: ignore

        kwargs = {"litellm_params": {"metadata": {"foo": "bar"}}}
        extracted = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)
        assert extracted.get("foo") == "bar"
        assert extracted.get("enriched") is True

    def test_set_langfuse_specific_attributes_metadata(self):
        """Verify every supported metadata key maps to the correct OTEL attribute and complex types are JSON-serialised."""
        # Build a sample metadata payload covering all mappings
        metadata = {
            "generation_name": "gen-name",
            "generation_id": "gen-id",
            "parent_observation_id": "parent-id",
            "version": "v1",
            "mask_input": True,
            "mask_output": False,
            "trace_user_id": "user-123",
            "session_id": "sess-456",
            "tags": ["tagA", "tagB"],
            "trace_name": "trace-name",
            "trace_id": "trace-id",
            "trace_metadata": {"k": "v"},
            "trace_version": "t-ver",
            "trace_release": "rel-1",
            "existing_trace_id": "existing-id",
            "update_trace_keys": ["key1", "key2"],
            "debug_langfuse": True,
        }
        kwargs = {"litellm_params": {"metadata": metadata}}

        # Capture calls to safe_set_attribute
        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                MagicMock(), kwargs, None
            )

            # Build expected calls manually for clarity
            from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

            expected = {
                LangfuseSpanAttributes.GENERATION_NAME.value: "gen-name",
                LangfuseSpanAttributes.GENERATION_ID.value: "gen-id",
                LangfuseSpanAttributes.PARENT_OBSERVATION_ID.value: "parent-id",
                LangfuseSpanAttributes.VERSION.value: "t-ver",
                LangfuseSpanAttributes.MASK_INPUT.value: True,
                LangfuseSpanAttributes.MASK_OUTPUT.value: False,
                LangfuseSpanAttributes.TRACE_USER_ID.value: "user-123",
                LangfuseSpanAttributes.SESSION_ID.value: "sess-456",
                # Lists / dicts should be JSON strings
                LangfuseSpanAttributes.TAGS.value: json.dumps(["tagA", "tagB"]),
                LangfuseSpanAttributes.TRACE_NAME.value: "trace-name",
                LangfuseSpanAttributes.TRACE_ID.value: "traceid",  # stripped dashes
                LangfuseSpanAttributes.TRACE_METADATA.value: json.dumps({"k": "v"}),
                LangfuseSpanAttributes.RELEASE.value: "rel-1",
                LangfuseSpanAttributes.EXISTING_TRACE_ID.value: "existing-id",
                LangfuseSpanAttributes.UPDATE_TRACE_KEYS.value: json.dumps(
                    ["key1", "key2"]
                ),
                LangfuseSpanAttributes.DEBUG_LANGFUSE.value: True,
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: call.args[2]  # (span, key, value)
                for call in mock_safe_set_attribute.call_args_list
            }

            assert (
                actual == expected
            ), "Mismatch between expected and actual OTEL attribute mapping."

    @pytest.mark.parametrize(
        "metadata, expected_version",
        [
            (
                {"version": "v-observation", "trace_version": "v-trace"},
                "v-trace",
            ),
            ({"trace_version": "v-trace"}, "v-trace"),
            ({"version": "v-observation"}, "v-observation"),
            ({"version": "v-observation", "trace_version": ""}, ""),
            ({}, None),
        ],
        ids=[
            "trace-version-wins-as-documented",
            "trace-only",
            "observation-version-is-the-fallback",
            "empty-trace-version-is-not-absent",
            "neither-key-emits-nothing",
        ],
    )
    def test_version_emitted_on_langfuse_v4_key(self, metadata, expected_version):
        kwargs = {"litellm_params": {"metadata": {"trace_release": "rel-9", **metadata}}}

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                MagicMock(), kwargs, None
            )

        emitted = {
            call.args[1]: call.args[2] for call in mock_safe_set_attribute.call_args_list
        }

        if expected_version is None:
            assert "langfuse.version" not in emitted
        else:
            assert emitted["langfuse.version"] == expected_version
        assert emitted["langfuse.release"] == "rel-9"
        for retired_key in (
            "langfuse.generation.version",
            "langfuse.trace.version",
            "langfuse.trace.release",
        ):
            assert retired_key not in emitted

    def test_set_langfuse_specific_attributes_with_content(self):
        """Test that _set_langfuse_specific_attributes correctly sets observation.output with regular content response."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from litellm.types.utils import Choices, ModelResponse

        # Create response with content
        response_obj = ModelResponse(
            id="chatcmpl-test",
            model="gpt-4o",
            choices=[
                Choices(
                    finish_reason="stop",
                    message={
                        "role": "assistant",
                        "content": "The weather in Tokyo is sunny.",
                    },
                )
            ],
        )

        kwargs = {
            "messages": [{"role": "user", "content": "What's the weather in Tokyo?"}],
        }

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                MagicMock(), kwargs, response_obj
            )

            expect_output = {
                LangfuseSpanAttributes.OBSERVATION_INPUT.value: [
                    {"role": "user", "content": "What's the weather in Tokyo?"}
                ],
                LangfuseSpanAttributes.OBSERVATION_OUTPUT.value: {
                    "role": "assistant",
                    "content": "The weather in Tokyo is sunny.",
                },
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: json.loads(call.args[2])
                for call in mock_safe_set_attribute.call_args_list
            }

            assert (
                actual == expect_output
            ), "Mismatch in observation input/output OTEL attributes."

    def test_set_langfuse_specific_attributes_with_tool_calls(self):
        """Test that _set_langfuse_specific_attributes correctly sets observation.output with tool calls in Langfuse format."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from litellm.types.utils import (
            ChatCompletionMessageToolCall,
            Choices,
            Function,
            ModelResponse,
        )

        # Create response with tool calls
        response_obj = ModelResponse(
            id="chatcmpl-test",
            model="gpt-4o",
            choices=[
                Choices(
                    finish_reason="tool_calls",
                    message={
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            ChatCompletionMessageToolCall(
                                function=Function(
                                    arguments='{"location":"Tokyo"}', name="get_weather"
                                ),
                                id="call_123",
                                type="function",
                            )
                        ],
                    },
                )
            ],
        )

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                MagicMock(), {}, response_obj
            )

            expected = {
                LangfuseSpanAttributes.OBSERVATION_OUTPUT.value: [
                    {
                        "id": "chatcmpl-test",
                        "name": "get_weather",
                        "arguments": {"location": "Tokyo"},
                        "call_id": "call_123",
                        "type": "function_call",
                    }
                ]
            }

            # Flatten the actual calls into {key: value}
            actual = {
                call.args[1]: json.loads(call.args[2])
                for call in mock_safe_set_attribute.call_args_list
            }
            assert (
                actual == expected
            ), "Mismatch in observation output OTEL attribute for tool calls."

    def test_construct_dynamic_otel_headers_with_langfuse_keys(self):
        """Test that construct_dynamic_otel_headers creates proper auth headers when langfuse keys are provided."""
        from litellm.types.utils import StandardCallbackDynamicParams

        # Create dynamic params with langfuse keys
        dynamic_params = StandardCallbackDynamicParams(
            langfuse_public_key="test_public_key", langfuse_secret_key="test_secret_key"
        )

        logger = LangfuseOtelLogger()
        result = logger.construct_dynamic_otel_headers(dynamic_params)

        # Should return a dict with otlp_auth_headers
        assert result is not None
        assert "Authorization" in result

        # The auth header should contain the basic auth format
        auth_header = result["Authorization"]
        assert auth_header.startswith("Basic ")

        # Verify the header format by decoding
        import base64

        # Extract the base64 part from "Authorization=Basic <base64>"
        base64_part = auth_header.replace("Basic ", "")
        decoded = base64.b64decode(base64_part).decode()

        assert decoded == "test_public_key:test_secret_key"

    def test_construct_dynamic_otel_headers_empty_params(self):
        """Test that construct_dynamic_otel_headers returns empty dict when no langfuse keys are provided."""
        from litellm.types.utils import StandardCallbackDynamicParams

        # Create dynamic params without langfuse keys
        dynamic_params = StandardCallbackDynamicParams()

        logger = LangfuseOtelLogger()
        result = logger.construct_dynamic_otel_headers(dynamic_params)

        # Should return an empty dict
        assert result == {}

    def test_get_langfuse_otel_config_with_otel_host_priority(self):
        """LANGFUSE_OTEL_HOST should take priority over LANGFUSE_HOST."""
        with patch.dict(
            os.environ,
            {
                "LANGFUSE_PUBLIC_KEY": "test_public_key",
                "LANGFUSE_SECRET_KEY": "test_secret_key",
                "LANGFUSE_HOST": "https://should-not-be-used.com",
                "LANGFUSE_OTEL_HOST": "https://otel-host.com",
            },
            clear=False,
        ):
            config = LangfuseOtelLogger.get_langfuse_otel_config()
            assert isinstance(config, OpenTelemetryConfig)
            # Endpoint assertion removed as side effect is gone


def _exported_auth_headers(exporter):
    import requests_mock
    from opentelemetry.sdk.trace.export import SpanExportResult

    with requests_mock.Mocker() as collector:
        collector.post(requests_mock.ANY, status_code=200)
        assert exporter.export(()) is SpanExportResult.SUCCESS
    return [
        (
            request.url,
            {name: request.headers[name] for name in ("Authorization", "x-langfuse-ingestion-version")},
        )
        for request in collector.request_history
    ]


class TestLangfuseOtelKeyDynamicConfig:
    """Key/team-scoped Langfuse credentials must define the full export target
    (OTLP endpoint + auth), not just auth headers on the init-time exporter."""

    CLEAN_ENV_VARS = [
        "LANGFUSE_PUBLIC_KEY",
        "LANGFUSE_SECRET_KEY",
        "LANGFUSE_HOST",
        "LANGFUSE_OTEL_HOST",
        "OTEL_EXPORTER",
        "OTEL_EXPORTER_OTLP_PROTOCOL",
        "OTEL_ENDPOINT",
        "OTEL_EXPORTER_OTLP_ENDPOINT",
        "OTEL_HEADERS",
        "OTEL_EXPORTER_OTLP_HEADERS",
    ]

    def _clean_env(self):
        cleaned = {k: v for k, v in os.environ.items() if k not in self.CLEAN_ENV_VARS}
        return patch.dict(os.environ, cleaned, clear=True)

    def _dynamic_params(self, **overrides):
        from litellm.types.utils import StandardCallbackDynamicParams

        params = {
            "langfuse_public_key": "key_public",
            "langfuse_secret_key": "key_secret",
            "langfuse_host": "https://langfuse.example.com",
        }
        params.update(overrides)
        return StandardCallbackDynamicParams(**{k: v for k, v in params.items() if v is not None})

    def test_construct_dynamic_otel_config_with_key_credentials(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params())

        assert config is not None
        assert config.exporter == "otlp_http"
        assert config.endpoint == "https://langfuse.example.com/api/public/otel"

        import base64

        expected_auth = base64.b64encode(b"key_public:key_secret").decode()
        assert config.headers == f"Authorization=Basic {expected_auth},x-langfuse-ingestion-version=4"

    def test_construct_dynamic_otel_config_host_without_protocol(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host="langfuse.example.com"))

        assert config is not None
        assert config.endpoint == "https://langfuse.example.com/api/public/otel"

    def test_construct_dynamic_otel_config_defaults_to_us_cloud(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host=None))

        assert config is not None
        assert config.endpoint == "https://us.cloud.langfuse.com/api/public/otel"

    def test_construct_dynamic_otel_config_falls_back_to_env_host(self):
        with self._clean_env():
            with patch.dict(os.environ, {"LANGFUSE_HOST": "https://env-host.example.com"}):
                logger = LangfuseOtelLogger()
                config = logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_host=None))

        assert config is not None
        assert config.endpoint == "https://env-host.example.com/api/public/otel"

    def test_construct_dynamic_otel_config_requires_both_keys(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()

            assert logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_secret_key=None)) is None
            assert logger.construct_dynamic_otel_config(self._dynamic_params(langfuse_public_key=None)) is None

    def test_key_dynamic_params_create_otlp_exporter_without_global_env(self):
        """Without global LANGFUSE_* env vars, a request carrying key-scoped Langfuse
        credentials must get a tracer exporting via OTLP HTTP to that key's host."""
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        with self._clean_env():
            logger = LangfuseOtelLogger()
            assert logger.OTEL_EXPORTER == "console"

            tracer = logger.get_tracer_to_use_for_request(
                {"standard_callback_dynamic_params": self._dynamic_params()}
            )

        assert tracer is not logger.tracer
        assert len(logger._tracer_provider_cache) == 1

        provider = next(iter(logger._tracer_provider_cache.values())).provider
        span_processors = provider._active_span_processor._span_processors
        assert len(span_processors) == 1
        assert isinstance(span_processors[0], BatchSpanProcessor)

        exporter = span_processors[0].span_exporter
        assert isinstance(exporter, OTLPSpanExporter)
        import base64

        expected_auth = base64.b64encode(b"key_public:key_secret").decode()
        assert _exported_auth_headers(exporter) == [
            (
                "https://langfuse.example.com/api/public/otel/v1/traces",
                {"Authorization": f"Basic {expected_auth}", "x-langfuse-ingestion-version": "4"},
            )
        ]

    def test_key_dynamic_params_reuse_cached_provider(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            kwargs = {"standard_callback_dynamic_params": self._dynamic_params()}
            logger.get_tracer_to_use_for_request(kwargs)
            logger.get_tracer_to_use_for_request(kwargs)

        assert len(logger._tracer_provider_cache) == 1

    def test_no_dynamic_params_keeps_default_tracer(self):
        with self._clean_env():
            logger = LangfuseOtelLogger()
            tracer = logger.get_tracer_to_use_for_request({})

        assert tracer is logger.tracer
        assert logger._tracer_provider_cache == {}

    def test_key_credentials_never_passed_to_debug_logger(self):
        """The span-processor debug logs must receive a redacted header value, so the
        key-scoped Langfuse secret never enters a log record regardless of downstream
        handler configuration, while the exporter still gets the real header."""
        import base64

        from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
            OTLPSpanExporter,
        )

        from litellm.integrations import opentelemetry as otel_module

        secret = base64.b64encode(b"key_public:key_secret").decode()

        recorded_arguments = []

        def _spy(message, *args, **kwargs):
            recorded_arguments.append(" ".join(str(part) for part in (message, *args)))

        with self._clean_env():
            logger = LangfuseOtelLogger()
            with patch.object(otel_module.verbose_logger, "debug", side_effect=_spy):
                logger.get_tracer_to_use_for_request(
                    {"standard_callback_dynamic_params": self._dynamic_params()}
                )

        logged = "\n".join(recorded_arguments)
        assert "initializing span processor" in logged
        assert secret not in logged
        assert f"Basic {secret}" not in logged

        provider = next(iter(logger._tracer_provider_cache.values())).provider
        exporter = provider._active_span_processor._span_processors[0].span_exporter
        assert isinstance(exporter, OTLPSpanExporter)
        assert _exported_auth_headers(exporter) == [
            (
                "https://langfuse.example.com/api/public/otel/v1/traces",
                {"Authorization": f"Basic {secret}", "x-langfuse-ingestion-version": "4"},
            )
        ]


class TestLangfuseOtelResponsesAPI:
    """Test suite for Langfuse OTEL integration with ResponsesAPI"""

    def test_langfuse_otel_with_responses_api(self):
        """Test that Langfuse OTEL logger works with ResponsesAPI responses and logs metadata."""
        # Create a mock ResponsesAPIResponse
        mock_response = ResponsesAPIResponse(
            id="response-123",
            created_at=1234567890,
            output=[
                {
                    "type": "message",
                    "content": [{"type": "text", "text": "Hello from responses API"}],
                }
            ],
            parallel_tool_calls=False,
            tool_choice="auto",
            tools=[],
            top_p=1.0,
        )

        # Create kwargs with metadata that should be logged
        test_metadata = {
            "user_id": "test123",
            "session_id": "abc456",
            "custom_field": "test_value",
            "generation_name": "responses_test_generation",
            "trace_name": "responses_api_trace",
        }

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "gpt-4o",
            "optional_params": {},
            "litellm_params": {"metadata": test_metadata},
        }

        mock_span = MagicMock()

        from litellm.integrations.langfuse.langfuse_otel_attributes import (
            LangfuseLLMObsOTELAttributes,
        )

        with patch(
            "litellm.integrations.arize._utils.set_attributes"
        ) as mock_set_attributes:
            with patch(
                "litellm.integrations.arize._utils.safe_set_attribute"
            ) as mock_safe_set_attribute:
                logger = LangfuseOtelLogger()
                logger.set_langfuse_otel_attributes(mock_span, kwargs, mock_response)

                # Verify that set_attributes was called for general attributes
                mock_set_attributes.assert_called_once_with(
                    mock_span, kwargs, mock_response, LangfuseLLMObsOTELAttributes
                )

                # Verify that Langfuse-specific attributes were set
                mock_safe_set_attribute.assert_any_call(
                    mock_span, "langfuse.generation.name", "responses_test_generation"
                )
                mock_safe_set_attribute.assert_any_call(
                    mock_span, "langfuse.trace.name", "responses_api_trace"
                )

    def test_responses_api_metadata_extraction(self):
        """Test that metadata is correctly extracted from ResponsesAPI kwargs."""
        # Clean up any existing module mocks
        import sys

        if "litellm.integrations.langfuse.langfuse" in sys.modules:
            sys.modules["litellm.integrations.langfuse.langfuse"]

        test_metadata = {
            "user_id": "responses_user_123",
            "session_id": "responses_session_456",
            "custom_metadata": {"key": "value"},
            "generation_name": "responses_generation",
            "trace_id": "custom_trace_id",
        }

        kwargs = {
            "call_type": "responses",
            "model": "gpt-4o",
            "litellm_params": {"metadata": test_metadata},
        }

        extracted_metadata = LangfuseOtelLogger._extract_langfuse_metadata(kwargs)

        # Verify all expected metadata was extracted (may have additional fields from header enrichment)
        for key, value in test_metadata.items():
            assert extracted_metadata[key] == value

        assert extracted_metadata["user_id"] == "responses_user_123"
        assert extracted_metadata["generation_name"] == "responses_generation"
        assert extracted_metadata["trace_id"] == "custom_trace_id"

    def test_responses_api_langfuse_specific_attributes(self):
        """Test that ResponsesAPI metadata maps correctly to Langfuse OTEL attributes."""
        metadata = {
            "generation_name": "responses_gen",
            "generation_id": "resp_gen_123",
            "trace_name": "responses_trace",
            "trace_user_id": "resp_user_456",
            "session_id": "resp_session_789",
            "tags": ["responses", "api", "test"],
            "trace_metadata": {"source": "responses_api", "version": "1.0"},
        }

        kwargs = {"call_type": "responses", "litellm_params": {"metadata": metadata}}

        mock_span = MagicMock()

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, {})

            # Verify specific attributes were set
            from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

            expected_calls = [
                (
                    mock_span,
                    LangfuseSpanAttributes.GENERATION_NAME.value,
                    "responses_gen",
                ),
                (mock_span, LangfuseSpanAttributes.GENERATION_ID.value, "resp_gen_123"),
                (mock_span, LangfuseSpanAttributes.TRACE_NAME.value, "responses_trace"),
                (
                    mock_span,
                    LangfuseSpanAttributes.TRACE_USER_ID.value,
                    "resp_user_456",
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.SESSION_ID.value,
                    "resp_session_789",
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.TAGS.value,
                    json.dumps(["responses", "api", "test"]),
                ),
                (
                    mock_span,
                    LangfuseSpanAttributes.TRACE_METADATA.value,
                    json.dumps({"source": "responses_api", "version": "1.0"}),
                ),
            ]

            for expected_call in expected_calls:
                mock_safe_set_attribute.assert_any_call(*expected_call)

    def test_responses_api_with_output(self):
        """Test Langfuse OTEL logger with Responses API output (reasoning + message)."""
        from openai.types.responses import (
            ResponseReasoningItem,
            ResponseOutputMessage,
            ResponseOutputText,
        )
        from openai.types.responses.response_reasoning_item import Summary
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        # Create Responses API response with reasoning and message
        response_obj = ResponsesAPIResponse(
            id="response-456",
            created_at=1625247600,
            output=[
                ResponseReasoningItem(
                    id="reasoning-001",
                    type="reasoning",
                    summary=[
                        Summary(
                            text="Let me analyze this problem step by step...",
                            type="summary_text",
                        )
                    ],
                ),
                ResponseOutputMessage(
                    id="msg-001",
                    type="message",
                    role="assistant",
                    status="completed",
                    content=[
                        ResponseOutputText(
                            annotations=[],
                            text="The weather in San Francisco is sunny, 20°C.",
                            type="output_text",
                        )
                    ],
                ),
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [
                {"role": "user", "content": "What's the weather in San Francisco?"}
            ],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                mock_span, kwargs, response_obj
            )

            # Verify observation output was set
            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should be set"
            output_json = output_calls[0].args[2]
            output_data = json.loads(output_json)

            # Verify output contains reasoning and message
            assert isinstance(output_data, list)
            assert len(output_data) == 2

            # Verify reasoning summary
            assert output_data[0]["role"] == "reasoning_summary"
            assert (
                output_data[0]["content"]
                == "Let me analyze this problem step by step..."
            )

            # Verify message
            assert output_data[1]["role"] == "assistant"
            assert (
                output_data[1]["content"]
                == "The weather in San Francisco is sunny, 20°C."
            )

    def test_responses_api_with_function_calls(self):
        """Test Langfuse OTEL logger with Responses API function_call output."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes
        from openai.types.responses import ResponseFunctionToolCall

        # Create Responses API response with function call
        response_obj = ResponsesAPIResponse(
            id="response-789",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-123",
                    type="function_call",
                    name="get_weather",
                    call_id="call-abc",
                    arguments='{"location": "San Francisco", "unit": "celsius"}',
                    status="completed",
                )
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [
                {"role": "user", "content": "What's the weather in San Francisco?"}
            ],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with patch(
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(
                mock_span, kwargs, response_obj
            )

            # Verify observation output was set
            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should be set"
            output_json = output_calls[0].args[2]
            output_data = json.loads(output_json)

            # Verify output contains function call
            assert isinstance(output_data, list)
            assert len(output_data) == 1

            # Verify function call details
            assert output_data[0]["type"] == "function_call"
            assert output_data[0]["id"] == "fc-123"
            assert output_data[0]["name"] == "get_weather"
            assert output_data[0]["call_id"] == "call-abc"
            assert output_data[0]["arguments"]["location"] == "San Francisco"
            assert output_data[0]["arguments"]["unit"] == "celsius"

    def test_responses_api_function_call_with_redacted_arguments(self):
        """Sentinel arguments (invalid JSON) must not kill the whole observation output."""
        from openai.types.responses import ResponseFunctionToolCall

        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        response_obj = ResponsesAPIResponse(
            id="response-redacted",
            created_at=1625247700,
            output=[
                ResponseFunctionToolCall(
                    id="fc-redacted",
                    type="function_call",
                    name="get_weather",
                    call_id="call-redacted",
                    arguments="redacted-by-litellm",
                    status="completed",
                )
            ],
        )

        kwargs = {
            "call_type": "responses",
            "messages": [{"role": "user", "content": "What's the weather?"}],
            "model": "gpt-4o",
            "optional_params": {},
        }

        mock_span = MagicMock()

        with patch(  # test-quality-ok: the span attribute sink is the observable boundary; sibling tests in this class stub the same seam
            "litellm.integrations.arize._utils.safe_set_attribute"
        ) as mock_safe_set_attribute:
            LangfuseOtelLogger._set_langfuse_specific_attributes(mock_span, kwargs, response_obj)

            output_calls = [
                call
                for call in mock_safe_set_attribute.call_args_list
                if call.args[1] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
            ]

            assert len(output_calls) > 0, "observation.output should still be set"
            output_data = json.loads(output_calls[0].args[2])
            assert output_data[0]["name"] == "get_weather"
            assert output_data[0]["arguments"] == {}

    _SECRET: Final = "prompt-derived-secret"

    @staticmethod
    def _logged_output(response_obj: object) -> str:
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        span: Final = MagicMock()
        LangfuseOtelLogger._set_observation_output(span=span, response_obj=response_obj)
        outputs: Final = [
            call.args[1]
            for call in span.set_attribute.call_args_list
            if call.args[0] == LangfuseSpanAttributes.OBSERVATION_OUTPUT.value
        ]
        assert len(outputs) == 1
        return outputs[0]

    def test_responses_api_output_keeps_items_without_a_text_rendering(self):
        """A reply whose items have no rendering, such as a Compact reply, logs their type and id instead of nothing."""
        from openai.types.responses import ResponseCompactionItem, ResponseReasoningItem

        compaction: Final = ResponseCompactionItem(id="cmp_1", type="compaction", encrypted_content="opaque-state")
        reasoning: Final = ResponseReasoningItem(id="rs_1", type="reasoning", summary=[], encrypted_content="opaque")
        response_obj: Final = ResponsesAPIResponse.model_construct(
            id="resp_items", created_at=1, output=[compaction, reasoning]
        )

        assert json.loads(self._logged_output(response_obj)) == [
            {"type": "compaction", "id": compaction.id},
            {"type": "reasoning", "id": reasoning.id},
        ]

    def test_responses_api_output_renders_custom_tool_calls_and_dict_items(self):
        """Custom tool calls and dict items render, and items without a rendering add nothing beside them."""
        from openai.types.responses import ResponseCompactionItem, ResponseCustomToolCall, ResponseReasoningItem

        custom_call: Final = ResponseCustomToolCall(
            call_id="call_1", input="*** Begin Patch", name="apply_patch", type="custom_tool_call"
        )
        dict_message: Final = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "done", "annotations": []}],
        }
        response_obj: Final = ResponsesAPIResponse.model_construct(
            id="resp_items",
            created_at=1,
            output=[
                ResponseCompactionItem(id="cmp_1", type="compaction", encrypted_content="opaque-state"),
                custom_call,
                ResponseReasoningItem(id="rs_1", type="reasoning", summary=[], encrypted_content="opaque"),
                dict_message,
            ],
        )

        assert json.loads(self._logged_output(response_obj)) == [
            {
                "id": custom_call.id,
                "name": custom_call.name,
                "call_id": custom_call.call_id,
                "type": "custom_tool_call",
                "input": custom_call.input,
            },
            {"role": "assistant", "content": "done"},
        ]

    def _assert_redacted_output_holds_no_secret(self, output: list[object], expected_entries: list[str]) -> None:
        from litellm.litellm_core_utils.redact_messages import perform_redaction

        response_obj: Final = ResponsesAPIResponse.model_construct(id="resp_redacted", created_at=1, output=output)
        logged: Final = self._logged_output(perform_redaction({}, response_obj))

        assert self._SECRET not in logged
        assert [entry.get("type", entry.get("role")) for entry in json.loads(logged)] == expected_entries

    def test_redacted_items_without_a_rendering_log_no_prompt_derived_field(self):
        """Stubs carry only a string type and id, so fields the redactor leaves in place never reach the trace."""
        from openai.types.responses import ResponseCodeInterpreterToolCall, ResponseFunctionWebSearch
        from openai.types.responses.response_function_web_search import ActionSearch
        from openai.types.responses.response_output_item import McpCall

        self._assert_redacted_output_holds_no_secret(
            [
                ResponseCodeInterpreterToolCall(
                    id="ci_1",
                    type="code_interpreter_call",
                    status="completed",
                    container_id="c_1",
                    code=self._SECRET,
                    outputs=None,
                ),
                ResponseFunctionWebSearch(
                    id="ws_1",
                    type="web_search_call",
                    status="completed",
                    action=ActionSearch(type="search", query=self._SECRET),
                ),
                McpCall(
                    id="mcp_1",
                    type="mcp_call",
                    name="lookup",
                    server_label="srv",
                    arguments=self._SECRET,
                    output=self._SECRET,
                ),
            ],
            ["code_interpreter_call", "web_search_call", "mcp_call"],
        )

    def test_a_chat_reply_is_logged_over_stubs_of_items_without_a_rendering(self):
        """A reply with a chat choice and only unrendered output items logs the chat reply, not the item stubs."""
        chat_choice: Final = {"message": {"role": "assistant", "content": "visible chat reply"}}
        compaction: Final = {"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque"}
        rendered: Final = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "item"}]}

        assert json.loads(self._logged_output({"choices": [chat_choice], "output": [compaction]})) == {
            "role": "assistant",
            "content": "visible chat reply",
        }
        assert json.loads(self._logged_output({"choices": [chat_choice], "output": [compaction, rendered]})) == [
            {"role": "assistant", "content": "item"}
        ]
        assert json.loads(self._logged_output({"choices": [{"message": {}}], "output": [compaction]})) == [
            {"type": "compaction", "id": "cmp_1"}
        ]

    @staticmethod
    def _thinking_reply(*, tool_call: bool) -> object:
        from litellm.types.utils import ChatCompletionMessageToolCall, Choices, Function, ModelResponse

        call: Final = ChatCompletionMessageToolCall(function=Function(arguments="{}", name="lookup"), id="call_1")
        tool_calls: Final = [call] if tool_call else None
        return ModelResponse(
            id="msg_1",
            choices=[
                Choices(
                    message={
                        "role": "assistant",
                        "content": "the answer",
                        "reasoning_content": "the thinking",
                        "thinking_blocks": [{"type": "thinking", "thinking": "the thinking", "signature": "sig"}],
                        "tool_calls": tool_calls,
                    }
                )
            ],
        )

    def test_a_chat_reply_logs_its_thinking_beside_its_text(self):
        """A reply the caller got with thinking, such as a /v1/messages reply, logs the thinking with the text."""
        assert json.loads(self._logged_output(self._thinking_reply(tool_call=False))) == {
            "role": "assistant",
            "content": "the answer",
            "reasoning_content": "the thinking",
        }

    def test_a_chat_reply_with_tool_calls_logs_its_text_and_thinking_before_them(self):
        """Text and thinking that come with tool calls are logged before the calls, not dropped for them."""
        assert json.loads(self._logged_output(self._thinking_reply(tool_call=True))) == [
            {"role": "assistant", "content": "the answer", "reasoning_content": "the thinking"},
            {"id": "msg_1", "name": "lookup", "call_id": "call_1", "type": "function_call", "arguments": {}},
        ]

    def test_a_chat_refusal_is_logged(self):
        """A chat refusal the caller got is logged as the reply, as Responses refusal parts are."""
        refused: Final = {"choices": [{"message": {"role": "assistant", "content": None, "refusal": "no"}}]}

        assert json.loads(self._logged_output(refused)) == {"role": "assistant", "refusal": "no"}

    @staticmethod
    def _openai_refusal() -> object:
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_model_response_object,
        )
        from litellm.types.utils import ModelResponse

        message: Final = {"role": "assistant", "content": None, "refusal": "the refusal"}
        return convert_to_model_response_object(
            response_object={
                "id": "chatcmpl_1",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o",
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
            model_response_object=ModelResponse(),
        )

    def test_a_chat_refusal_as_litellm_hands_it_to_the_caller_is_logged(self):
        """LiteLLM gives the caller an OpenAI chat refusal in its message's provider_specific_fields."""
        assert json.loads(self._logged_output(self._openai_refusal())) == {
            "role": "assistant",
            "refusal": "the refusal",
        }

    @staticmethod
    def _redacted(response_obj: object) -> object:
        from litellm.litellm_core_utils.redact_messages import perform_redaction

        return perform_redaction({}, response_obj)

    def test_a_redacted_chat_refusal_is_not_logged(self):
        assert "the refusal" not in self._logged_output(self._redacted(self._openai_refusal()))

    def test_responses_reasoning_text_and_refusal_parts_are_logged(self):
        """A reasoning item's text parts and a message's refusal part reach the trace with the summary and text."""
        response_obj: Final[dict[str, object]] = {
            "output": [
                {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [{"type": "summary_text", "text": "the summary"}],
                    "content": [{"type": "reasoning_text", "text": "the thinking"}],
                },
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "output_text", "text": "the answer", "annotations": []},
                        {"type": "refusal", "refusal": "no"},
                    ],
                },
            ]
        }

        assert json.loads(self._logged_output(response_obj)) == [
            {"role": "reasoning_summary", "content": "the summary"},
            {"role": "reasoning", "content": "the thinking"},
            {"role": "assistant", "content": "the answer", "refusal": "no"},
        ]

    def test_a_redacted_chat_reply_logs_no_thinking(self):
        """LiteLLM's redaction of a reply with thinking and tool calls leaves none of their text in the trace."""
        logged: Final = self._logged_output(self._redacted(self._thinking_reply(tool_call=True)))

        assert "the thinking" not in logged
        assert "the answer" not in logged

    def test_an_item_stub_keeps_only_a_string_type_and_id(self):
        """A status or id that is not a string, such as an object left after redaction, never reaches the trace."""
        logged: Final = self._logged_output(
            {
                "output": [
                    {"type": "compaction", "id": "cmp_1", "status": {"debug": self._SECRET}},
                    {"type": "image_generation_call", "id": {"debug": self._SECRET}, "status": "completed"},
                ]
            }
        )

        assert json.loads(logged) == [{"type": "compaction", "id": "cmp_1"}, {"type": "image_generation_call"}]

    def test_a_reply_without_choices_or_output_items_logs_no_output(self):
        """A reply with no chat choice and no output item sets no observation output, not even null."""
        from litellm.types.integrations.langfuse_otel import LangfuseSpanAttributes

        span: Final = MagicMock()
        LangfuseOtelLogger._set_observation_output(
            span=span, response_obj={"id": "resp_1", "choices": [], "output": []}
        )

        assert LangfuseSpanAttributes.OBSERVATION_OUTPUT.value not in {
            call.args[0] for call in span.set_attribute.call_args_list
        }

    def test_redacted_rendered_items_log_no_prompt_derived_field(self):
        """Rendered fields of typed and dict items, and typed parts inside dict items, are all redacted."""
        from openai.types.responses import ResponseCustomToolCall, ResponseOutputText
        from openai.types.responses.response_reasoning_item import Summary

        self._assert_redacted_output_holds_no_secret(
            [
                ResponseCustomToolCall(
                    call_id="call_1", input=self._SECRET, name="apply_patch", type="custom_tool_call"
                ),
                {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": self._SECRET}]},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [ResponseOutputText(type="output_text", text=self._SECRET, annotations=[])],
                },
                {"type": "reasoning", "id": "rs_1", "summary": [Summary(type="summary_text", text=self._SECRET)]},
            ],
            ["custom_tool_call", "assistant", "assistant", "reasoning_summary"],
        )

    @staticmethod
    def _output_in_shape(shape: str, secret: str) -> object:
        from openai.types.responses import ResponseCustomToolCall, ResponseOutputMessage, ResponseReasoningItem
        from openai.types.responses.response_reasoning_item import Summary

        typed_items: Final = [
            ResponseCustomToolCall(call_id="call_1", input=secret, name="apply_patch", type="custom_tool_call"),
            ResponseOutputMessage.model_construct(
                id="msg_1",
                type="message",
                role="assistant",
                status="completed",
                content=[{"type": "output_text", "text": secret, "annotations": []}],
            ),
            ResponseReasoningItem.model_construct(
                id="rs_1", type="reasoning", summary=[{"type": "summary_text", "text": secret}]
            ),
        ]
        items_with_tuple_parts: Final = (
            {"type": "custom_tool_call", "call_id": "call_2", "name": "apply_patch", "input": secret},
            {"type": "message", "role": "assistant", "content": ({"type": "output_text", "text": secret},)},
            {"type": "reasoning", "id": "rs_2", "summary": (Summary(type="summary_text", text=secret),)},
        )
        match shape:
            case "typed_items_in_a_dict_result":
                return {"id": "resp_dict", "output": typed_items}
            case "tuple_output_and_parts_in_a_dict_result":
                return {"id": "resp_dict", "output": items_with_tuple_parts}
            case "typed_items_with_dict_parts_in_a_response":
                return ResponsesAPIResponse.model_construct(id="resp_typed", created_at=1, output=typed_items)
            case _:
                return ResponsesAPIResponse.model_construct(
                    id="resp_typed", created_at=1, output=list(items_with_tuple_parts)
                )

    @pytest.mark.parametrize(
        "shape",
        [
            "typed_items_in_a_dict_result",
            "tuple_output_and_parts_in_a_dict_result",
            "typed_items_with_dict_parts_in_a_response",
            "dict_items_with_tuple_parts_in_a_response",
        ],
    )
    def test_redaction_covers_every_output_shape_the_renderer_reads(self, shape: str):
        """Redaction reads the output list, items, and parts as the renderer does, and leaves the original alone."""
        from litellm.constants import REDACTED_BY_LITELLM
        from litellm.litellm_core_utils.redact_messages import perform_redaction

        original: Final = self._output_in_shape(shape, self._SECRET)
        assert self._logged_output(original).count(self._SECRET) == 3

        redacted: Final = self._logged_output(perform_redaction({}, original))

        assert self._SECRET not in redacted
        assert redacted.count(REDACTED_BY_LITELLM) == 3
        assert self._logged_output(original).count(self._SECRET) == 3

    def test_standard_logging_object_redaction_covers_typed_items(self):
        """The standard logging payload's response goes through the same redaction as the callback result."""
        from litellm.constants import REDACTED_BY_LITELLM
        from litellm.litellm_core_utils.redact_messages import perform_redaction

        model_call_details: Final = {
            "standard_logging_object": {"response": self._output_in_shape("typed_items_in_a_dict_result", self._SECRET)}
        }

        perform_redaction(model_call_details, None)

        redacted: Final = self._logged_output(model_call_details["standard_logging_object"]["response"])
        assert self._SECRET not in redacted
        assert redacted.count(REDACTED_BY_LITELLM) == 3

    def _assert_redacted(self, response: object) -> None:
        from litellm.constants import REDACTED_BY_LITELLM

        rendered: Final = self._logged_output(response)
        assert self._SECRET not in rendered
        assert rendered.count(REDACTED_BY_LITELLM) == 3

    def _assert_unredacted(self, response: object) -> None:
        assert self._logged_output(response).count(self._SECRET) == 3

    @pytest.mark.parametrize("slot", ["complete_streaming_response", "async_complete_streaming_response"])
    def test_redaction_covers_streaming_responses_held_as_dicts(self, slot: str):
        """A streaming response held as a dict is redacted in either slot, in place and for a logger that opted out."""
        from litellm.integrations.custom_logger import CustomLogger
        from litellm.litellm_core_utils.redact_messages import (
            perform_redaction,
            redact_streaming_responses_for_custom_logger,
        )

        shared: Final = {"stream": True, slot: self._output_in_shape("typed_items_in_a_dict_result", self._SECRET)}
        opted_out: Final = redact_streaming_responses_for_custom_logger(shared, CustomLogger(message_logging=False))
        enabled: Final = redact_streaming_responses_for_custom_logger(shared, CustomLogger())

        self._assert_redacted(opted_out[slot])
        self._assert_unredacted(enabled[slot])
        self._assert_unredacted(shared[slot])

        perform_redaction(shared, None)

        self._assert_redacted(shared[slot])

    def test_redaction_covers_output_next_to_empty_choices(self):
        """A result holding both choices and output has its output redacted too, and the original is left alone."""
        from litellm.litellm_core_utils.redact_messages import perform_redaction

        original: Final = {"choices": [], **self._output_in_shape("typed_items_in_a_dict_result", self._SECRET)}

        self._assert_redacted(perform_redaction({}, original))
        self._assert_unredacted(original)

    def test_custom_logger_payload_redaction_covers_typed_items(self):
        """With message logging off, a logger redacts typed items in the payload response and leaves the original."""
        from litellm.integrations.custom_logger import CustomLogger

        original: Final = {"choices": [], **self._output_in_shape("typed_items_in_a_dict_result", self._SECRET)}
        model_call_details: Final = {"standard_logging_object": {"response": original}}

        logger: Final = CustomLogger(turn_off_message_logging=True)
        redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(model_call_details)

        self._assert_redacted(redacted["standard_logging_object"]["response"])
        self._assert_unredacted(original)


LANGFUSE_ENV_ONLY: Final = {
    key: value
    for key, value in os.environ.items()
    if not key.startswith(("LANGFUSE_", "OTEL_"))
}


def _decoded_basic_auth(header: str) -> str:
    assert header.startswith("Basic ")
    return base64.b64decode(header.removeprefix("Basic ")).decode()


def test_langfuse_otel_env_config_headers_carry_v4_ingestion_and_basic_auth() -> None:
    with patch.dict(
        os.environ, {**LANGFUSE_ENV_ONLY, "LANGFUSE_PUBLIC_KEY": "pk-lf-123", "LANGFUSE_SECRET_KEY": "sk-lf-123"}, clear=True
    ):
        logger: Final = LangfuseOtelLogger()
    headers: Final = OpenTelemetry._get_headers_dictionary(logger.config.headers)
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert _decoded_basic_auth(headers["Authorization"]) == "pk-lf-123:sk-lf-123"


def test_langfuse_otel_dynamic_headers_carry_v4_ingestion_and_basic_auth() -> None:
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        logger: Final = LangfuseOtelLogger()
    headers: Final = logger.construct_dynamic_otel_headers(
        StandardCallbackDynamicParams(langfuse_public_key="pk-lf-dynamic", langfuse_secret_key="sk-lf-dynamic")
    )
    assert headers is not None
    assert headers["x-langfuse-ingestion-version"] == "4"
    assert _decoded_basic_auth(headers["Authorization"]) == "pk-lf-dynamic:sk-lf-dynamic"


def test_langfuse_otel_does_not_start_proxy_request_span() -> None:
    langfuse_provider: Final = TracerProvider()
    generic_provider: Final = TracerProvider()
    with patch.dict(os.environ, LANGFUSE_ENV_ONLY, clear=True):
        langfuse_logger: Final = LangfuseOtelLogger(tracer_provider=langfuse_provider)
        generic_logger: Final = OpenTelemetry(
            config=OpenTelemetryConfig(exporter="console", skip_set_global=True), tracer_provider=generic_provider
        )
    started_at: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    request_headers: Final = {"Authorization": "Bearer test"}
    try:
        assert (
            langfuse_logger.create_litellm_proxy_request_started_span(start_time=started_at, headers=request_headers)
            is None
        )
        assert (
            generic_logger.create_litellm_proxy_request_started_span(start_time=started_at, headers=request_headers)
            is not None
        )
    finally:
        langfuse_provider.shutdown()
        generic_provider.shutdown()


HOST_SPAN_ATTRIBUTE_COUNT_LIMIT: Final = 32
HOST_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT: Final = 8


@dataclass(frozen=True, slots=True)
class _OtlpCollector:
    url: str
    spans: "queue.Queue[OtlpSpan]"


class _OtlpSpanHandler(BaseHTTPRequestHandler):
    def __init__(self, *args: object, spans: "queue.Queue[OtlpSpan]", **kwargs: object) -> None:
        self._spans: Final = spans
        super().__init__(*args, **kwargs)

    def do_POST(self) -> None:
        request: Final = ExportTraceServiceRequest.FromString(self.rfile.read(int(self.headers["Content-Length"])))
        scopes: Final = chain.from_iterable(resource.scope_spans for resource in request.resource_spans)
        for span in chain.from_iterable(scope.spans for scope in scopes):
            self._spans.put(span)
        self.send_response(200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.fixture
def otlp_collector() -> Iterator[_OtlpCollector]:
    spans: Final[queue.Queue[OtlpSpan]] = queue.Queue()
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(_OtlpSpanHandler, spans=spans))
    thread: Final = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield _OtlpCollector(url=f"http://127.0.0.1:{server.server_port}", spans=spans)
    server.shutdown()
    server.server_close()
    thread.join(timeout=5)


async def _exported_generation(collector: _OtlpCollector, logger: LangfuseOtelLogger) -> OtlpSpan:
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    for _ in range(100):
        await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=30)
        providers = (logger._tracer_provider, *(cached.provider for cached in logger._tracer_provider_cache.values()))
        assert all(provider.force_flush(5000) for provider in providers)
        while not collector.spans.empty():
            span = collector.spans.get_nowait()
            if span.name == "litellm_request":
                return span
        await asyncio.sleep(0.1)
    pytest.fail("no litellm_request span reached the collector")


@pytest.mark.asyncio
@pytest.mark.parametrize("credentials", ["environment", "key", "config"])
async def test_reply_with_many_tool_calls_keeps_every_span_attribute(
    monkeypatch: pytest.MonkeyPatch, otlp_collector: _OtlpCollector, credentials: str
):
    import litellm

    for name in ("LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY", "LANGFUSE_HOST", "LANGFUSE_OTEL_HOST"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_COUNT_LIMIT", str(HOST_SPAN_ATTRIBUTE_COUNT_LIMIT))
    monkeypatch.setenv("OTEL_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT", str(HOST_SPAN_ATTRIBUTE_VALUE_LENGTH_LIMIT))
    if credentials == "environment":
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "env_public")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "env_secret")
        monkeypatch.setenv("LANGFUSE_OTEL_HOST", otlp_collector.url)
    key_params: Final[Mapping[str, str]] = (
        {"langfuse_public_key": "key_public", "langfuse_secret_key": "key_secret", "langfuse_host": otlp_collector.url}
        if credentials == "key"
        else {}
    )
    config: Final = (
        OpenTelemetryConfig(exporter="otlp_http", endpoint=f"{otlp_collector.url}/api/public/otel")
        if credentials == "config"
        else None
    )
    logger: Final = LangfuseOtelLogger(config=config, callback_name="langfuse_otel")
    tool_calls: Final = [
        {"id": f"call_{index}", "type": "function", "function": {"name": "read", "arguments": f'{{"file": {index}}}'}}
        for index in range(HOST_SPAN_ATTRIBUTE_COUNT_LIMIT)
    ]
    monkeypatch.setattr(litellm, "callbacks", [logger])

    reply: Final = await litellm.acompletion(
        model="gpt-5.4-mini",
        messages=[{"role": "user", "content": "read the files"}],
        mock_response="",
        mock_tool_calls=tool_calls,
        **key_params,
    )

    span: Final = await _exported_generation(otlp_collector, logger)
    attributes: Final = {attribute.key: attribute.value.string_value for attribute in span.attributes}
    assert span.dropped_attributes_count == 0
    assert attributes["llm.response.id"] == reply.id
    assert attributes["llm.request.type"] == "acompletion"
    assert {
        attributes[f"llm.output_messages.0.message.tool_calls.{index}.tool_call.id"] for index in range(len(tool_calls))
    } == {tool_call["id"] for tool_call in tool_calls}
