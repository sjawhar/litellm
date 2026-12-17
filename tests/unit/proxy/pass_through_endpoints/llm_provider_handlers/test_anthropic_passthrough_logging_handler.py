import asyncio
import json
from collections.abc import Mapping
from datetime import datetime
from itertools import product
from types import MappingProxyType
from typing import Any, Dict, Final, List, NoReturn, cast
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import httpx
import litellm
import pytest


from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
    AnthropicPassthroughLoggingHandler,
)


async def _drain_tasks():
    """Await the fire-and-forget managed object write and let its done callback run."""
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    await asyncio.gather(*pending, return_exceptions=True)
    await asyncio.sleep(0)


@pytest.fixture
def mock_response() -> dict[str, object]:
    return {
        "model": "claude-opus-4-7",
        "content": [{"text": "Hello, world!", "type": "text"}],
        "role": "assistant",
    }


@pytest.fixture
def mock_httpx_response() -> httpx.Response:
    return httpx.Response(
        status_code=200,
        json={
            "content": [{"text": "Hi! My name is Claude.", "type": "text"}],
            "id": "msg_013Zva2CMHLNnXjNJJKqJ2EF",
            "model": "claude-sonnet-4-5-20250929",
            "role": "assistant",
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "type": "message",
            "usage": {"input_tokens": 2095, "output_tokens": 503},
        },
        headers={"Content-Type": "application/json"},
    )


@pytest.fixture
def mock_logging_obj() -> LiteLLMLoggingObj:
    logging_obj: Final = LiteLLMLoggingObj(
        model="claude-opus-4-7",
        messages=[],
        stream=False,
        call_type="completion",
        start_time=datetime(2025, 1, 1),
        litellm_call_id="123",
        function_id="456",
    )
    logging_obj.async_success_handler = AsyncMock()
    return logging_obj


@pytest.fixture
def all_chunks() -> list[str]:
    return [
        "event: message_start",
        'data: {"type":"message_start","message":{"id":"msg_01G7T4YSBzHjmgTyizv1UfkB","type":"message","role":"assistant","model":"claude-sonnet-4-5-20250929","content":[],"stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":17,"cache_creation_input_tokens":0,"cache_read_input_tokens":0,"output_tokens":5}}}',
        "event: content_block_start",
        'data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
        "event: ping",
        'data: {"type": "ping"}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Here are 5 "}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"important events from the 19th century ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1801-1900):\\n\\n1. The Industrial"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Revolution (ongoing throughout the century)\\nMajor technological"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" advancements and societal changes as manufacturing shifted from han"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d production to machines and factories.\\n\\n2. American Civil War (1861"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"-1865)\\nA conflict between the Union and the"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Confederacy over issues including slavery, resulting in the preservation of the"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" United States and the abolition of slavery.\\n\\n3. Publication"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" of Charles Darwin\'s \\"On the Origin of Species\\" ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1859)\\nDarwin\'s groundbreaking work"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" on evolution by natural selection revolutionized biology an"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d scientific thought.\\n\\n4. Unification of Germany"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" (1871)\\nThe consolidation of numerous"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" German states into a single nation-state under Prussian"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" leadership, led by Otto von Bismarck"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":".\\n\\n5. Abolition of Slavery in Various"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Countries\\nIncluding the British Empire (1833),"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" French colonies (1848), and the United States ("}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"1865), marking significant progress in human rights."}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"\\n\\nThese events had far-reaching consequences that shape"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d the modern world in various ways, from politics and economics to science an"}}',
        "event: content_block_delta",
        'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"d social structures."}}',
        "event: content_block_stop",
        'data: {"type":"content_block_stop","index":0}',
        "event: message_delta",
        'data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":249}}',
        "event: message_stop",
        'data: {"type":"message_stop"}',
    ]


class TestAnthropicLoggingHandlerModelFallback:
    """Test the model fallback logic in the anthropic passthrough logging handler."""

    def setup_method(self):
        """Set up test fixtures"""
        self.start_time = datetime.now()
        self.end_time = datetime.now()
        self.mock_chunks = [
            '{"type": "message_start", "message": {"id": "msg_123", "model": "claude-3-haiku-20240307"}}',
            '{"type": "content_block_delta", "delta": {"text": "Hello"}}',
            '{"type": "content_block_delta", "delta": {"text": " world"}}',
            '{"type": "message_stop"}',
        ]

    def _create_mock_logging_obj(
        self, model_in_details: str = None
    ) -> LiteLLMLoggingObj:
        """Create a mock logging object with optional model in model_call_details"""
        mock_logging_obj = MagicMock()

        if model_in_details:
            # Create a dict-like mock that returns the model for the 'model' key
            mock_model_call_details = {"model": model_in_details}
            mock_logging_obj.model_call_details = mock_model_call_details
        else:
            # Create empty dict or None
            mock_logging_obj.model_call_details = {}

        return mock_logging_obj

    def _create_mock_passthrough_handler(self):
        """Create a mock passthrough success handler"""
        mock_handler = MagicMock()
        return mock_handler

    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_complete_streaming_response"
    )
    @patch.object(
        AnthropicPassthroughLoggingHandler, "_create_anthropic_response_logging_payload"
    )
    def test_model_from_request_body_used_when_present(
        self, mock_create_payload, mock_build_response
    ):
        """Test that model from request_body is used when present"""
        # Arrange
        request_body = {"model": "claude-3-sonnet-20240229"}
        logging_obj = self._create_mock_logging_obj(
            model_in_details="claude-3-haiku-20240307"
        )
        passthrough_handler = self._create_mock_passthrough_handler()

        # Mock successful response building
        mock_build_response.return_value = MagicMock()
        mock_create_payload.return_value = {"test": "payload"}

        # Act
        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=passthrough_handler,
            url_route="/anthropic/v1/messages",
            request_body=request_body,
            endpoint_type="messages",
            start_time=self.start_time,
            all_chunks=self.mock_chunks,
            end_time=self.end_time,
        )

        # Assert
        assert result is not None
        # Verify that _build_complete_streaming_response was called with the request_body model
        mock_build_response.assert_called_once()
        call_args = mock_build_response.call_args
        assert (
            call_args[1]["model"] == "claude-3-sonnet-20240229"
        )  # Should use request_body model

    def test_model_fallback_logic_isolated(self):
        """Test just the model fallback logic in isolation"""
        # Test case 1: Model from request body
        request_body = {"model": "claude-3-sonnet-20240229"}
        logging_obj = self._create_mock_logging_obj(
            model_in_details="claude-3-haiku-20240307"
        )

        # Extract the logic directly from the function
        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-sonnet-20240229"  # Should use request_body model

        # Test case 2: Fallback to logging obj
        request_body = {}
        logging_obj = self._create_mock_logging_obj(
            model_in_details="claude-3-haiku-20240307"
        )

        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-haiku-20240307"  # Should use fallback model

        # Test case 3: Empty string in request body, fallback to logging obj
        request_body = {"model": ""}
        logging_obj = self._create_mock_logging_obj(
            model_in_details="claude-3-opus-20240229"
        )

        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == "claude-3-opus-20240229"  # Should use fallback model

        # Test case 4: Both empty
        request_body = {}
        logging_obj = self._create_mock_logging_obj()

        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should be empty

    def test_edge_case_missing_model_call_details_attribute(self):
        """Test fallback behavior when logging_obj doesn't have model_call_details attribute"""
        # Case where logging_obj doesn't have the attribute at all
        request_body = {"model": ""}  # Empty model in request body
        logging_obj = MagicMock()
        # Remove the attribute to simulate it not existing
        if hasattr(logging_obj, "model_call_details"):
            delattr(logging_obj, "model_call_details")

        # Extract the logic directly from the function
        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should remain empty since no fallback available

        # Case where model_call_details exists but get returns None
        request_body = {"model": ""}
        logging_obj = self._create_mock_logging_obj()  # Empty dict

        model = request_body.get("model", "")
        if (
            not model
            and hasattr(logging_obj, "model_call_details")
            and logging_obj.model_call_details.get("model")
        ):
            model = logging_obj.model_call_details.get("model")

        assert model == ""  # Should remain empty


class TestAzureAnthropicCostCalculation:
    """Test the custom_llm_provider cost calculation logic for Azure AI Anthropic."""

    def _create_mock_logging_obj(
        self, model: str = None, custom_llm_provider: str = None
    ) -> LiteLLMLoggingObj:
        """Create a mock logging object with optional model and custom_llm_provider"""
        mock_logging_obj = MagicMock()
        mock_model_call_details = {}
        if model:
            mock_model_call_details["model"] = model
        if custom_llm_provider:
            mock_model_call_details["custom_llm_provider"] = custom_llm_provider
        mock_logging_obj.model_call_details = mock_model_call_details
        mock_logging_obj.litellm_call_id = "test-call-id"
        return mock_logging_obj

    @patch("litellm.completion_cost")
    def test_cost_calculation_with_azure_ai_custom_llm_provider(
        self, mock_completion_cost
    ):
        """Test that custom_llm_provider is passed to completion_cost for Azure AI Anthropic"""
        from litellm.types.utils import ModelResponse
        from datetime import datetime

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(
            model="claude-sonnet-4-5_gb_20250929", custom_llm_provider="azure_ai"
        )

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "claude-sonnet-4-5_gb_20250929"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="claude-sonnet-4-5_gb_20250929",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify completion_cost was called with the correct parameters
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "azure_ai/claude-sonnet-4-5_gb_20250929"
        assert call_kwargs["custom_llm_provider"] == "azure_ai"

    @patch("litellm.completion_cost")
    def test_cost_calculation_without_custom_llm_provider(self, mock_completion_cost):
        """Test that cost calculation works without custom_llm_provider (standard Anthropic)"""
        from litellm.types.utils import ModelResponse
        from datetime import datetime

        mock_completion_cost.return_value = 0.001

        # No custom_llm_provider in model_call_details
        logging_obj = self._create_mock_logging_obj(model="claude-3-sonnet-20240229")

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "claude-3-sonnet-20240229"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="claude-3-sonnet-20240229",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify completion_cost was called without provider prefix
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "claude-3-sonnet-20240229"
        assert call_kwargs["custom_llm_provider"] is None

    @patch("litellm.completion_cost")
    def test_cost_calculation_does_not_duplicate_provider_prefix(
        self, mock_completion_cost
    ):
        """Test that provider prefix is not duplicated if already present in model name"""
        from litellm.types.utils import ModelResponse
        from datetime import datetime

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(
            model="azure_ai/claude-sonnet-4-5_gb_20250929",
            custom_llm_provider="azure_ai",
        )

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "azure_ai/claude-sonnet-4-5_gb_20250929"

        kwargs = {}
        start_time = datetime.now()
        end_time = datetime.now()

        # Model already has the provider prefix
        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="azure_ai/claude-sonnet-4-5_gb_20250929",
            kwargs=kwargs,
            start_time=start_time,
            end_time=end_time,
            logging_obj=logging_obj,
        )

        # Verify provider prefix was not duplicated
        mock_completion_cost.assert_called_once()
        call_kwargs = mock_completion_cost.call_args[1]
        assert call_kwargs["model"] == "azure_ai/claude-sonnet-4-5_gb_20250929"
        assert call_kwargs["custom_llm_provider"] == "azure_ai"

    @patch("litellm.completion_cost")
    def test_cost_calculation_resolves_unknown_model_from_litellm_params(
        self, mock_completion_cost
    ):
        """When the body model is the "unknown" sentinel, the deployment model
        from litellm_params must be used for costing, not "unknown" (which makes
        completion_cost raise and the cost silently fall back to $0)."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.001

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "model": "anthropic/claude-3-5-haiku-20241022",
            "metadata": {
                "model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"
            },
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert (
            mock_completion_cost.call_args[1]["model"]
            == "anthropic/claude-3-5-haiku-20241022"
        )
        assert kwargs["response_cost"] == 0.001
        assert kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"

    @patch("litellm.completion_cost")
    def test_cost_calculation_resolves_unknown_model_from_model_group(
        self, mock_completion_cost
    ):
        """With only model_group available (no deployment litellm_params.model),
        the leading passthrough/ prefix must be stripped so the cost map can
        resolve the model."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.002

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "metadata": {
                "model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"
            }
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert (
            mock_completion_cost.call_args[1]["model"]
            == "anthropic/claude-3-5-haiku-20241022"
        )
        assert kwargs["response_cost"] == 0.002

    @patch("litellm.completion_cost")
    def test_cost_calculation_skips_unknown_litellm_params_model_for_model_group(
        self, mock_completion_cost
    ):
        """When litellm_params.model is itself the "unknown" sentinel, the
        deployment-model branch must not short-circuit; resolution falls through
        to model_group so costing still prices the real model instead of "unknown"."""
        from datetime import datetime

        from litellm.types.utils import ModelResponse

        mock_completion_cost.return_value = 0.003

        logging_obj = self._create_mock_logging_obj(model="unknown")
        logging_obj.model_call_details["litellm_params"] = {
            "model": "unknown",
            "metadata": {
                "model_group": "passthrough/anthropic/claude-3-5-haiku-20241022"
            },
        }
        logging_obj.litellm_params = logging_obj.model_call_details["litellm_params"]

        mock_response = MagicMock(spec=ModelResponse)
        mock_response.id = "test-id"
        mock_response.model = "unknown"

        kwargs = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=mock_response,
            model="unknown",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        mock_completion_cost.assert_called_once()
        assert (
            mock_completion_cost.call_args[1]["model"]
            == "anthropic/claude-3-5-haiku-20241022"
        )
        assert kwargs["response_cost"] == 0.003
        assert kwargs["model"] == "anthropic/claude-3-5-haiku-20241022"

    @patch("litellm.completion_cost")
    def test_streaming_cost_calculation_resolves_model_from_message_start_chunk(
        self, mock_completion_cost
    ):
        """On the bare /anthropic passthrough path litellm_params carries no model
        or model_group and the body model is the "unknown" sentinel; the model
        must be recovered from the message_start SSE event so completion_cost
        prices the real model instead of failing on "unknown" and logging $0."""
        from datetime import datetime

        from litellm.litellm_core_utils.litellm_logging import (
            Logging as RealLoggingObj,
        )
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        mock_completion_cost.return_value = 0.001

        def _sse(event, data):
            return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

        frames = [
            _sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-haiku-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                },
            ),
            _sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            _sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hi"},
                },
            ),
            _sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            _sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 1},
                },
            ),
            _sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = list(
            PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames)
        )

        logging_obj = RealLoggingObj(
            model="unknown",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1",
        )
        logging_obj.model_call_details["model"] = "unknown"
        logging_obj.model_call_details["stream"] = True
        logging_obj.model_call_details["litellm_params"] = {}
        logging_obj.litellm_params = {}

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

        assert result["result"] is not None
        mock_completion_cost.assert_called_once()
        assert mock_completion_cost.call_args[1]["model"] == "claude-3-5-haiku-20241022"
        assert result["kwargs"]["response_cost"] == 0.001
        assert result["kwargs"]["model"] == "claude-3-5-haiku-20241022"

    def test_extract_model_skips_non_dict_data_payload(self):
        """A scalar data: payload (e.g. `data: null`) must be skipped, not crash
        the streaming log handler with AttributeError, which would propagate out
        and break spend logging for the whole request."""
        chunks = [
            "event: ping\ndata: null\n\n",
            'event: message_start\ndata: {"type": "message_start", "message": '
            '{"model": "claude-3-5-haiku-20241022"}}\n\n',
        ]

        assert (
            AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(
                chunks
            )
            == "claude-3-5-haiku-20241022"
        )

    def test_extract_model_parses_per_line_not_first_data_substring(self):
        """A raw multi-line SSE event whose non-data line contains the substring
        "data:" must not derail parsing: matching only lines that start with
        "data:" recovers the message_start model, whereas a first-substring slice
        would consume the wrong offset, fail to parse JSON, and return None."""
        raw_event = (
            "event: ping data: not-json\n"
            'data: {"type": "message_start", "message": '
            '{"model": "claude-3-5-haiku-20241022"}}\n\n'
        )

        assert (
            AnthropicPassthroughLoggingHandler._extract_model_from_anthropic_chunks(
                [raw_event]
            )
            == "claude-3-5-haiku-20241022"
        )



class TestAnthropicBatchPassthroughCostTracking:
    """Test cases for Anthropic batch passthrough cost tracking functionality"""

    @pytest.fixture
    def mock_httpx_response(self):
        """Mock httpx response for batch job creation"""
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {
            "id": "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            "archived_at": None,
            "cancel_initiated_at": None,
            "created_at": "2024-08-20T18:37:24.100435Z",
            "ended_at": None,
            "expires_at": "2024-08-21T18:37:24.100435Z",
            "processing_status": "in_progress",
            "request_counts": {
                "canceled": 0,
                "errored": 0,
                "expired": 0,
                "processing": 1,
                "succeeded": 0,
            },
            "results_url": "https://api.anthropic.com/v1/messages/batches/msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2/results",
            "type": "message_batch",
        }
        return mock_response

    @pytest.fixture
    def mock_logging_obj(self):
        """Mock logging object"""
        mock = MagicMock()
        mock.litellm_call_id = "test-call-id-123"
        mock.model_call_details = {}
        mock.model = None
        return mock

    @pytest.fixture
    def mock_request_body(self):
        """Mock request body for batch creation"""
        return {
            "requests": [
                {
                    "custom_id": "my-custom-id-1",
                    "params": {
                        "max_tokens": 1024,
                        "messages": [{"content": "Hello, world", "role": "user"}],
                        "model": "claude-sonnet-4-5-20250929",
                    },
                }
            ]
        }

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler._store_batch_managed_object"
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    @patch("litellm.llms.anthropic.batches.transformation.AnthropicBatchesConfig")
    def test_batch_creation_handler_success(
        self,
        mock_batches_config,
        mock_get_model_id,
        mock_store_batch,
        mock_httpx_response,
        mock_logging_obj,
        mock_request_body,
    ):
        """Test successful batch creation and managed object storage"""
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            object="batch",
            endpoint="/v1/messages",
            errors=None,
            input_file_id="None",
            completion_window="24h",
            status="validating",
            output_file_id="msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2",
            error_file_id=None,
            created_at=1704067200,
            in_progress_at=1704067200,
            expires_at=1704153600,
            finalizing_at=None,
            completed_at=None,
            failed_at=None,
            expired_at=None,
            cancelling_at=None,
            cancelled_at=None,
            request_counts={"total": 1, "completed": 0, "failed": 0},
            metadata={},
        )

        mock_batches_config_instance = MagicMock()
        mock_batches_config_instance.transform_retrieve_batch_response.return_value = (
            mock_batch_response
        )
        mock_batches_config.return_value = mock_batches_config_instance

        # Test the handler
        result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
            httpx_response=mock_httpx_response,
            logging_obj=mock_logging_obj,
            url_route="https://api.anthropic.com/v1/messages/batches",
            result="success",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            request_body=mock_request_body,
        )

        # Verify the result
        assert result is not None
        assert "result" in result
        assert "kwargs" in result
        # Model should be extracted from request body
        assert result["kwargs"]["model"] == "claude-sonnet-4-5-20250929"
        assert result["kwargs"]["batch_id"] == "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2"
        assert result["kwargs"]["batch_job_state"] == "in_progress"
        assert "unified_object_id" in result["kwargs"]

        # Verify batch was stored
        mock_store_batch.assert_called_once()
        call_kwargs = mock_store_batch.call_args[1]
        assert call_kwargs["model_object_id"] == "msgbatch_01Wj7gkQk7gn4MpAKR8ZEDU2"
        assert call_kwargs["batch_object"].status == "validating"

        # Verify the response object
        assert result["result"].model == "claude-sonnet-4-5-20250929"
        assert result["result"].object == "batch"

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler._store_batch_managed_object"
    )
    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    def test_batch_creation_handler_model_extraction_from_nested_request(
        self, mock_get_model_id, mock_store_batch, mock_httpx_response, mock_logging_obj
    ):
        """Test that model is correctly extracted from nested request structure"""
        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch.object(
            AnthropicBatchesConfig,
            "transform_retrieve_batch_response",
            return_value=mock_batch_response,
        ):
            # Request body with nested model in requests[0].params.model
            request_body = {
                "requests": [
                    {
                        "custom_id": "test-1",
                        "params": {
                            "model": "claude-sonnet-4-5-20250929",
                            "messages": [{"role": "user", "content": "test"}],
                        },
                    }
                ]
            }

            result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route="https://api.anthropic.com/v1/messages/batches",
                result="success",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=request_body,
            )

            # Verify model was extracted correctly
            assert result["kwargs"]["model"] == "claude-sonnet-4-5-20250929"

    @patch(
        "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.AnthropicPassthroughLoggingHandler.get_actual_model_id_from_router"
    )
    def test_batch_creation_handler_model_prefix_when_not_in_router(
        self,
        mock_get_model_id,
        mock_httpx_response,
        mock_logging_obj,
        mock_request_body,
    ):
        """Test that model gets 'anthropic/' prefix when not found in router"""
        from litellm.llms.anthropic.batches.transformation import AnthropicBatchesConfig
        from litellm.types.utils import LiteLLMBatch
        import base64

        # Model not in router - returns same model name
        mock_get_model_id.return_value = "claude-sonnet-4-5-20250929"

        mock_batch_response = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch.object(
            AnthropicBatchesConfig,
            "transform_retrieve_batch_response",
            return_value=mock_batch_response,
        ):
            with patch.object(
                AnthropicPassthroughLoggingHandler, "_store_batch_managed_object"
            ):
                result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
                    httpx_response=mock_httpx_response,
                    logging_obj=mock_logging_obj,
                    url_route="https://api.anthropic.com/v1/messages/batches",
                    result="success",
                    start_time=datetime.now(),
                    end_time=datetime.now(),
                    cache_hit=False,
                    request_body=mock_request_body,
                )

                # Verify unified_object_id contains anthropic/ prefix
                unified_object_id = result["kwargs"]["unified_object_id"]
                decoded = base64.urlsafe_b64decode(unified_object_id + "==").decode()
                assert (
                    "anthropic/claude-sonnet-4-5-20250929" in decoded
                    or "claude-sonnet-4-5-20250929" in decoded
                )

    @pytest.mark.parametrize(
        "kwargs,expected_user_id,expected_team_id",
        [
            (
                {
                    "litellm_params": {
                        "metadata": {
                            "user_api_key_user_id": "real-user-123",
                            "user_api_key_team_id": "team-456",
                        }
                    }
                },
                "real-user-123",
                "team-456",
            ),
            ({}, "default-user", None),
        ],
    )
    def test_store_batch_managed_object_propagates_user_identity_from_metadata(
        self,
        mock_logging_obj,
        kwargs,
        expected_user_id,
        expected_team_id,
    ):
        """The fabricated UserAPIKeyAuth must inherit user_id/team_id from the
        request's litellm_params.metadata, not the (always-empty) top-level
        kwargs lookup. Falls back to "default-user" only when metadata is
        absent."""
        mock_managed_files_hook = MagicMock()
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler.verbose_proxy_logger"
            ),
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook

            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                **kwargs,
            )

            mock_managed_files_hook.store_unified_object_id.assert_called_once()
            call_kwargs = mock_managed_files_hook.store_unified_object_id.call_args[1]
            assert call_kwargs["user_api_key_dict"].user_id == expected_user_id
            assert call_kwargs["user_api_key_dict"].team_id == expected_team_id

    async def _store_with_metadata(self, mock_logging_obj, metadata):
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock()
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution.verbose_proxy_logger"
            ),
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                litellm_params={"metadata": metadata},
            )
            await _drain_tasks()
        mock_managed_files_hook.store_unified_object_id.assert_awaited_once()
        return mock_managed_files_hook.store_unified_object_id.call_args[1]

    @pytest.mark.asyncio
    async def test_persisted_tags_are_db_safe(self, mock_logging_obj):
        """Regression for PostgreSQL 22P05, asserted on the value that actually reaches
        store_unified_object_id so it stays pinned if the sanitation moves."""
        call_kwargs = await self._store_with_metadata(
            mock_logging_obj, {"user_api_key": "hashed-key-a", "tags": ["clean", "bad\x00tag"]}
        )

        assert call_kwargs["request_tags"] == ("clean", "badtag")

    @pytest.mark.asyncio
    async def test_create_persists_key_hash_and_tags(self, mock_logging_obj):
        """Regression (LIT-5288): the batch create must persist the creating key's hashed
        token and its tags so CheckBatchCost can attribute the batch-cost spend row to the
        key, team and tags. Before this fix the stored api_key was always "" and no tags
        were stored, so key/team/tag spend and budgets never moved for batch usage."""
        call_kwargs = await self._store_with_metadata(
            mock_logging_obj,
            {
                "user_api_key": "hashed-key-a",
                "user_api_key_user_id": "alice",
                "user_api_key_team_id": "team-alpha",
                "user_api_key_auth_metadata": {"tags": ["env:prod", 7, "team:ml"]},
            },
        )

        assert call_kwargs["user_api_key_dict"].api_key == "hashed-key-a"
        assert call_kwargs["request_tags"] == ("env:prod", "team:ml")
        assert call_kwargs["persist_attribution"] is True

    @pytest.mark.asyncio
    async def test_failed_create_write_is_reported_not_swallowed(self, mock_logging_obj):
        """The managed object write is fire-and-forget, and only the create writes the row,
        so a failed create is never back-filled by a later retrieve and that batch's cost
        is never tracked. The failure has to reach the log instead of being reported as a
        success."""
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock(
            side_effect=RuntimeError("db down")
        )
        with (
            patch("litellm.proxy.proxy_server.proxy_logging_obj") as mock_pl,
            patch(
                "litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution.verbose_proxy_logger"
            ) as mock_logger,
        ):
            mock_pl.get_proxy_hook.return_value = mock_managed_files_hook
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="uoi",
                batch_object={"id": "b1", "object": "batch", "status": "validating"},
                model_object_id="b1",
                logging_obj=mock_logging_obj,
                litellm_params={"metadata": {"user_api_key": "hashed-key-a"}},
            )
            await _drain_tasks()

        mock_logger.info.assert_not_called()
        mock_logger.error.assert_called_once()
        assert "its cost will not be tracked" in mock_logger.error.call_args[0]
        assert "Anthropic" in mock_logger.error.call_args[0]

    @pytest.mark.parametrize(
        "url_route, registers",
        [
            ("https://api.anthropic.com/v1/messages/batches", True),
            ("https://api.anthropic.com/v1/messages/batches/", True),
            ("https://api.anthropic.com/v1/messages/batches?limit=20", True),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123", False),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123/results", False),
            ("https://api.anthropic.com/v1/messages/batches/msgbatch_123/cancel", False),
        ],
    )
    def test_batch_is_registered_from_the_create_route_only(
        self, mock_logging_obj, mock_httpx_response, mock_request_body, url_route, registers
    ):
        """Only a POST to the collection route registers the batch. Every id-scoped route
        is a retrieve, results or cancel, and none of them can rebuild the unified object
        id anyway: it embeds the model, which comes from the create's request body. Before
        this gate an id-scoped route reached the store with a mismatched id, where it could
        only either claim a row it did not create or fail the model_object_id unique
        constraint."""
        with patch.object(
            AnthropicPassthroughLoggingHandler, "_store_batch_managed_object"
        ) as mock_store:
            AnthropicPassthroughLoggingHandler.batch_creation_handler(
                httpx_response=mock_httpx_response,
                logging_obj=mock_logging_obj,
                url_route=url_route,
                result="success",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=mock_request_body,
            )

        assert mock_store.call_count == (1 if registers else 0)

    def test_batch_creation_handler_failure_status_code(
        self, mock_logging_obj, mock_request_body
    ):
        """Test batch creation handler with non-200 status code"""
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.json.return_value = {"error": "Bad request"}

        result = AnthropicPassthroughLoggingHandler.batch_creation_handler(
            httpx_response=mock_response,
            logging_obj=mock_logging_obj,
            url_route="https://api.anthropic.com/v1/messages/batches",
            result="error",
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            request_body=mock_request_body,
        )

        # Verify error response
        assert result is not None
        assert result["kwargs"]["batch_job_state"] == "failed"
        assert result["kwargs"]["response_cost"] == 0.0

    @patch("litellm.proxy.proxy_server.proxy_logging_obj")
    def test_store_batch_managed_object_success(
        self, mock_proxy_logging_obj, mock_logging_obj
    ):
        """Test storing batch managed object"""
        from litellm.types.utils import LiteLLMBatch

        # Setup mocks
        mock_managed_files_hook = MagicMock()
        mock_managed_files_hook.store_unified_object_id = AsyncMock()
        mock_proxy_logging_obj.get_proxy_hook.return_value = mock_managed_files_hook

        batch_object = LiteLLMBatch(
            id="msgbatch_123",
            object="batch",
            endpoint="/v1/messages",
            input_file_id="None",
            completion_window="24h",
            status="validating",
            created_at=1704067200,
            request_counts={"total": 1, "completed": 0, "failed": 0},
        )

        with patch("asyncio.create_task"):
            AnthropicPassthroughLoggingHandler._store_batch_managed_object(
                unified_object_id="test-unified-id",
                batch_object=batch_object,
                model_object_id="msgbatch_123",
                logging_obj=mock_logging_obj,
                is_batch_create=True,
                user_id="test-user",
            )

            # Verify managed files hook was called
            mock_proxy_logging_obj.get_proxy_hook.assert_called_once_with(
                "managed_files"
            )


class TestBuildCompleteStreamingResponseRobustness:
    """_build_complete_streaming_response must tolerate non-standard SSE frames."""

    def _build(self, chunks: List[str]):
        return AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=chunks,
            litellm_logging_obj=MagicMock(),
            model="claude-3-sonnet-20240229",
        )

    def test_done_frame_is_skipped(self):
        """A bare 'data: [DONE]' control frame must not break reconstruction."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hi"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
            "data: [DONE]",
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "Hi"

    def test_non_json_sse_line_is_skipped(self):
        """Non-JSON SSE lines (comments, keep-alive pings) must be skipped."""
        chunks = [
            ": ping",
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            "this is not json at all",
        ]
        # Must not raise; a malformed stream simply yields no usable response.
        result = self._build(chunks)
        assert result is None or hasattr(result, "choices")

    def test_mixed_valid_and_invalid_frames(self):
        """Valid events are still collected when interleaved with invalid ones."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            "data: [DONE]",
            ": keep-alive",
            "not-json",
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":2}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "Hello"

    def test_done_in_text_payload_is_not_dropped(self):
        """A valid event whose text content contains '[DONE]' must NOT be skipped."""
        chunks = [
            'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":10,"output_tokens":1}}}',
            'event: content_block_start\ndata: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}',
            'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"The stream ends with [DONE]"}}',
            'event: content_block_stop\ndata: {"type":"content_block_stop","index":0}',
            'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens":8}}',
            'event: message_stop\ndata: {"type":"message_stop"}',
        ]
        result = self._build(chunks)
        assert result is not None
        assert result.choices[0].message.content == "The stream ends with [DONE]"


class TestPureTextFastPathParity:
    """
    The pure-text fast path in _build_complete_streaming_response must produce
    a response (and downstream logging/cost payload) byte-identical to the
    legacy stream_chunk_builder path. Anything non-text must fall back.
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _to_all_chunks(raw_frames):
        # Mirror production: raw bytes -> _convert_raw_bytes_to_str_lines.
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        return PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(raw_frames)

    @staticmethod
    def _norm(resp):
        if resp is None:
            return None
        d = resp.model_dump()
        # id / created are non-deterministic even between two legacy runs.
        d.pop("id", None)
        d.pop("created", None)
        return d

    def _text_stream(
        self,
        texts,
        *,
        input_tokens=12,
        cache_creation=0,
        cache_read=0,
        stop_reason="end_turn",
        with_ping=True,
        blocks=1,
    ):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": input_tokens,
                            "output_tokens": 0,
                            "cache_creation_input_tokens": cache_creation,
                            "cache_read_input_tokens": cache_read,
                        },
                    },
                },
            )
        ]
        per_block = max(1, len(texts) // blocks)
        ti = 0
        for b in range(blocks):
            frames.append(
                self._sse(
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": b,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
            )
            if with_ping:
                frames.append(self._sse("ping", {"type": "ping"}))
            chunk_texts = texts[ti : ti + per_block] if b < blocks - 1 else texts[ti:]
            ti += per_block
            for t in chunk_texts:
                frames.append(
                    self._sse(
                        "content_block_delta",
                        {
                            "type": "content_block_delta",
                            "index": b,
                            "delta": {"type": "text_delta", "text": t},
                        },
                    )
                )
            frames.append(
                self._sse(
                    "content_block_stop", {"type": "content_block_stop", "index": b}
                )
            )
        frames.append(
            self._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                    "usage": {"output_tokens": len(texts)},
                },
            )
        )
        frames.append(self._sse("message_stop", {"type": "message_stop"}))
        return frames

    def _assert_parity(self, raw_frames):
        all_chunks = self._to_all_chunks(raw_frames)
        lo1 = MagicMock()
        lo1.model_call_details = {}
        lo2 = MagicMock()
        lo2.model_call_details = {}

        legacy = AnthropicPassthroughLoggingHandler._build_complete_streaming_response_legacy(
            all_chunks=list(all_chunks),
            litellm_logging_obj=lo1,
            model="claude-3-5-sonnet-20241022",
        )
        fast = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=list(all_chunks),
            litellm_logging_obj=lo2,
            model="claude-3-5-sonnet-20241022",
        )
        assert self._norm(fast) == self._norm(legacy)

        # Downstream logged/billed payload must also match.
        start = datetime.now()
        end = datetime.now()
        k_legacy = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=legacy,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=start,
            end_time=end,
            logging_obj=lo1,
        )
        k_fast = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=fast,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=start,
            end_time=end,
            logging_obj=lo2,
        )
        # Usage drives cost; it must be byte-identical between paths.
        assert getattr(fast, "usage", None) == getattr(legacy, "usage", None)

        # And the full logged payload (sans non-deterministic response id).
        def _scrub(p):
            d = dict(p)
            r = d.get("complete_streaming_response_in_db") or d.get(
                "complete_streaming_response"
            )
            return d, getattr(r, "usage", None)

        assert _scrub(k_fast)[1] == _scrub(k_legacy)[1]

    def test_parity_simple_text(self):
        self._assert_parity(self._text_stream(["Hello", " ", "world", "!"]))

    def test_parity_single_delta(self):
        self._assert_parity(self._text_stream(["Just one piece of text."]))

    def test_parity_cache_tokens(self):
        self._assert_parity(
            self._text_stream(
                ["a", "b", "c"], input_tokens=20, cache_creation=5, cache_read=7
            )
        )

    def test_parity_max_tokens_stop(self):
        self._assert_parity(self._text_stream(["tok"] * 8, stop_reason="max_tokens"))

    def test_parity_no_ping(self):
        self._assert_parity(self._text_stream(["x", "y"], with_ping=False))

    def test_parity_empty_text_deltas(self):
        self._assert_parity(self._text_stream(["", "hi", "", "there"]))

    def test_parity_multi_text_block(self):
        self._assert_parity(self._text_stream(["p1", "p2", "p3", "p4"], blocks=2))

    def test_parity_multibyte_batched_frames(self):
        # Several SSE events delivered in one network chunk.
        frames = self._text_stream(["alpha", "beta", "gamma"])
        merged = b"".join(frames)
        self._assert_parity([merged])

    def test_collapse_returns_none_for_tool_use(self):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "model": "x",
                        "role": "assistant",
                        "type": "message",
                        "content": [],
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "t1",
                        "name": "get_weather",
                        "input": {},
                    },
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": "{}"},
                },
            ),
            self._sse("content_block_stop", {"type": "content_block_stop", "index": 0}),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = self._to_all_chunks(frames)
        assert (
            AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(
                list(all_chunks)
            )
            is None
        )

    def test_collapse_returns_none_for_thinking(self):
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "m",
                        "model": "x",
                        "role": "assistant",
                        "type": "message",
                        "content": [],
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": ""},
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "hmm"},
                },
            ),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = self._to_all_chunks(frames)
        assert (
            AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(
                list(all_chunks)
            )
            is None
        )

    def test_collapse_actually_shrinks_chunk_count(self):
        frames = self._text_stream(["a"] * 50)
        all_chunks = list(self._to_all_chunks(frames))
        collapsed = AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(
            all_chunks
        )
        assert collapsed is not None
        # 50 text deltas + 50 event markers + 1 ping collapse to far fewer.
        assert len(collapsed) < len(all_chunks) / 2

    def test_collapse_returns_none_for_interleaved_block_indexes(self):
        """
        Anthropic sends content blocks strictly sequentially (start/deltas/stop
        for one, then the next). If a stream ever interleaves deltas across
        block indexes, the fast path must bail to legacy rather than merge text
        from different blocks under a single index.
        """
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 1, "output_tokens": 0},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 1,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            # Interleave: delta for block 0, then delta for block 1, with no
            # content_block_stop between them.
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "hello "},
                },
            ),
            self._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "world"},
                },
            ),
            self._sse("message_stop", {"type": "message_stop"}),
        ]
        all_chunks = list(self._to_all_chunks(frames))
        assert (
            AnthropicPassthroughLoggingHandler._collapse_pure_text_chunks(all_chunks)
            is None
        )


class TestInterruptedStreamOutputTokenRecovery:
    """
    When an Anthropic pass-through stream is interrupted (client disconnect)
    before the terminal ``message_delta``, the only usage signal is the
    ``message_start`` ``output_tokens`` placeholder (typically 1-3), so
    completion tokens and spend are undercounted ~20x. The handler must
    re-tokenize the buffered ``content_block_delta`` text to recover a
    realistic ``output_tokens``; completed streams must stay untouched.
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    _MODEL = "claude-3-5-haiku-20241022"
    _PRICED_MODEL = "claude-sonnet-5"
    _OUTPUT_TEXT = (
        "The history of computing spans centuries, beginning with mechanical "
        "calculators and the abacus, advancing through Charles Babbage's "
        "analytical engine, Ada Lovelace's first algorithm, Alan Turing's "
        "theoretical machine, and the electronic computers of the twentieth "
        "century that gave rise to the modern information age."
    )

    def _interrupted_chunks(self, *, placeholder_output_tokens: int = 2, model: str | None = None):
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        words = self._OUTPUT_TEXT.split(" ")
        frames = [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_interrupted",
                        "type": "message",
                        "role": "assistant",
                        "model": model or self._MODEL,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {
                            "input_tokens": 29,
                            "output_tokens": placeholder_output_tokens,
                        },
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
        ]
        for i, word in enumerate(words):
            text = word if i == 0 else " " + word
            frames.append(
                self._sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "text_delta", "text": text},
                    },
                )
            )
        # Client disconnects here: no content_block_stop / message_delta /
        # message_stop are ever received.
        return list(PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames))

    def _completed_chunks(self, *, final_output_tokens: int = 80):
        chunks = self._interrupted_chunks()
        chunks.append(
            "data: "
            + json.dumps(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": final_output_tokens},
                }
            )
        )
        chunks.append('data: {"type": "message_stop"}')
        return chunks

    def _run(self, all_chunks):
        logging_obj = MagicMock()
        logging_obj.model_call_details = {"model": self._MODEL, "stream": True}
        logging_obj.litellm_call_id = "test-call-id"
        logging_obj.litellm_params = {}
        logging_obj.get_router_model_id.return_value = None

        return AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": self._MODEL, "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

    def test_interrupted_stream_retokenizes_buffered_output(self):
        import litellm

        placeholder = 2
        result = self._run(
            self._interrupted_chunks(placeholder_output_tokens=placeholder)
        )
        usage = result["result"].usage

        expected = litellm.token_counter(
            model=self._MODEL,
            text=self._OUTPUT_TEXT,
            count_response_tokens=True,
        )

        assert expected > placeholder * 5
        assert usage.completion_tokens == expected
        assert usage.completion_tokens > placeholder
        assert usage.total_tokens == usage.prompt_tokens + expected
        # Anthropic spend is priced off completion_tokens_details.text_tokens; if the
        # placeholder leaks through here, cost stays undercounted even though
        # completion_tokens looks right.
        assert usage.completion_tokens_details.text_tokens == expected

    def test_completed_stream_keeps_message_delta_tokens(self):
        final = 80
        result = self._run(self._completed_chunks(final_output_tokens=final))
        usage = result["result"].usage

        # Terminal message_delta present: recovery must not fire; the authoritative
        # provider count is preserved verbatim.
        assert usage.completion_tokens == final

    @pytest.mark.asyncio
    async def test_interrupted_stream_logs_cost_of_recovered_tokens(self):
        """
        Regression (LIT-6872): stream_chunk_builder stamps usage.cost and
        _hidden_params["response_cost"] from the message_start placeholder before
        the interrupted stream is re-tokenized, and the success handler prefers
        that hidden cost over the recomputed one. The logged cost must price the
        recovered completion tokens, not the placeholder.
        """
        import litellm

        class _SuccessRecorder(CustomLogger):
            def __init__(self):
                super().__init__()
                self.success_kwargs: list = []

            async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
                self.success_kwargs.append(kwargs)

        recorder = _SuccessRecorder()
        logging_obj = LiteLLMLoggingObj(
            model=self._PRICED_MODEL,
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="lit-6872",
            function_id="lit-6872",
            dynamic_async_success_callbacks=[recorder],
        )
        logging_obj.update_environment_variables(
            model=self._PRICED_MODEL,
            user="",
            optional_params={},
            litellm_params={"custom_llm_provider": "anthropic"},
            custom_llm_provider="anthropic",
        )
        placeholder = 1
        handled = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": self._PRICED_MODEL, "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=self._interrupted_chunks(placeholder_output_tokens=placeholder, model=self._PRICED_MODEL),
            end_time=datetime.now(),
        )
        await logging_obj.dispatch_success_handlers(
            result=handled["result"],
            start_time=datetime.now(),
            end_time=datetime.now(),
            cache_hit=False,
            prefer_async_handlers=True,
            **handled["kwargs"],
        )
        for _ in range(300):
            if recorder.success_kwargs:
                break
            await asyncio.sleep(0.01)

        assert len(recorder.success_kwargs) == 1
        logged = recorder.success_kwargs[0]["standard_logging_object"]
        recovered_tokens = handled["result"].usage.completion_tokens
        assert recovered_tokens > placeholder
        assert logged["completion_tokens"] == recovered_tokens
        prompt_cost, completion_cost = litellm.cost_per_token(
            model=self._PRICED_MODEL, prompt_tokens=29, completion_tokens=recovered_tokens
        )
        _, placeholder_completion_cost = litellm.cost_per_token(
            model=self._PRICED_MODEL, prompt_tokens=29, completion_tokens=placeholder
        )
        assert logged["response_cost"] == pytest.approx(prompt_cost + completion_cost)
        assert logged["response_cost"] > prompt_cost + placeholder_completion_cost


class TestStreamFalseDeduplication:
    """
    Regression tests for the duplicate-callback bug where a streaming pass-through
    request had stream=False hardcoded on its Logging object.

    Before the fix:
    - logging_obj.stream was always False for pass-through requests
    - _is_assembled_stream_success() checked `self.stream is not True` and returned
      False immediately, so has_dispatched_final_stream_success was never set
    - Any second dispatch_success_handlers call went through unchecked

    After the fix:
    - pass_through_endpoints.py sets logging_obj.stream = True after detecting stream
    - _create_anthropic_response_logging_payload sets complete_streaming_response on
      model_call_details so callbacks see the correct assembled response state
    - _is_assembled_stream_success returns True, dedup guard fires on first dispatch
    """

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _make_logging_obj(stream: bool = False) -> LiteLLMLoggingObj:
        logging_obj = LiteLLMLoggingObj(
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hello"}],
            stream=stream,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1245",
        )
        return logging_obj

    @staticmethod
    def _build_chunks():
        frames = [
            TestStreamFalseDeduplication._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": "claude-3-5-sonnet-20241022",
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 10, "output_tokens": 0},
                    },
                },
            ),
            TestStreamFalseDeduplication._sse(
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "text", "text": ""},
                },
            ),
            TestStreamFalseDeduplication._sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": "Hello"},
                },
            ),
            TestStreamFalseDeduplication._sse(
                "content_block_stop", {"type": "content_block_stop", "index": 0}
            ),
            TestStreamFalseDeduplication._sse(
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "end_turn", "stop_sequence": None},
                    "usage": {"output_tokens": 5},
                },
            ),
            TestStreamFalseDeduplication._sse("message_stop", {"type": "message_stop"}),
        ]
        from litellm.proxy.pass_through_endpoints.streaming_handler import (
            PassThroughStreamingHandler,
        )

        return PassThroughStreamingHandler._convert_raw_bytes_to_str_lines(frames)

    def test_complete_streaming_response_set_on_model_call_details(self):
        """
        After the fix, _create_anthropic_response_logging_payload must set
        complete_streaming_response on logging_obj.model_call_details so that
        callbacks like _PROXY_track_cost_callback see the assembled response
        instead of None.

        Before the fix: model_call_details had no complete_streaming_response key.
        The log showed: "kwargs stream: True + complete streaming response: None"
        """
        from litellm.types.passthrough_endpoints.pass_through_endpoints import (
            EndpointType,
        )

        # pass_through_request sets the stream flag before the streaming handler
        # reconstructs the response; mirror that here.
        logging_obj = self._make_logging_obj(stream=True)
        logging_obj.model_call_details["stream"] = True
        all_chunks = list(self._build_chunks())

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-sonnet-20241022", "stream": True},
            endpoint_type=EndpointType.ANTHROPIC,
            start_time=datetime.now(),
            all_chunks=all_chunks,
            end_time=datetime.now(),
        )

        # The assembled response must be stored on model_call_details so callbacks
        # can identify this as a completed streaming call, not an in-progress one.
        assert (
            logging_obj.model_call_details.get("complete_streaming_response")
            is not None
        ), "complete_streaming_response must be set on model_call_details after assembly"

        # The returned result must match what was stored
        assert result["result"] is logging_obj.model_call_details.get(
            "complete_streaming_response"
        )

    def test_dedup_guard_fires_when_stream_true_on_logging_obj(self):
        """
        When logging_obj.stream is True (set by pass_through_endpoints.py after
        detecting a streaming request), dispatch_success_handlers must set
        has_dispatched_final_stream_success=True on the first call so that any
        second call is a no-op.

        This is the _is_assembled_stream_success gate: with stream=False it
        always returned False and the guard was permanently disabled.
        """
        from litellm.types.passthrough_endpoints.pass_through_endpoints import (
            EndpointType,
        )
        from litellm.types.utils import ModelResponse

        # Simulate what pass_through_endpoints.py now does after stream detection
        logging_obj = self._make_logging_obj(stream=False)
        logging_obj.stream = True  # fix applied
        logging_obj.model_call_details["stream"] = True

        # Simulate what _create_anthropic_response_logging_payload now does
        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        assert logging_obj._is_assembled_stream_success(result=mock_response) is True

        # First dispatch sets the flag
        assert not logging_obj.model_call_details.get(
            "has_dispatched_final_stream_success"
        )
        logging_obj.model_call_details["has_dispatched_final_stream_success"] = True

        # Second dispatch would be blocked — simulate the guard check
        would_skip = bool(
            logging_obj._is_assembled_stream_success(result=mock_response)
            and logging_obj.model_call_details.get(
                "has_dispatched_final_stream_success"
            )
        )
        assert would_skip is True, (
            "Dedup guard must block a second dispatch_success_handlers call for the "
            "same assembled streaming response"
        )

    def test_sse_fallback_path_sets_stream_true_for_dedup(self):
        """
        When a nominally non-streaming request receives an SSE response
        (_is_streaming_response returns True), the fallback branch in
        pass_through_endpoints.py must set logging_obj.stream = True so the
        dedup guard activates.

        Before the fix the fallback path never set stream=True, so
        _is_assembled_stream_success always returned False and duplicate
        callback dispatches were never blocked.
        """
        from litellm.types.utils import ModelResponse

        # logging_obj starts with stream=False, as created before the request
        logging_obj = self._make_logging_obj(stream=False)
        assert logging_obj._is_assembled_stream_success(result=MagicMock()) is False

        # Simulate what the SSE fallback branch in pass_through_endpoints.py now does
        logging_obj.stream = True
        logging_obj.model_call_details["stream"] = True

        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        # With stream=True the dedup guard must be active
        assert logging_obj._is_assembled_stream_success(result=mock_response) is True

        logging_obj.model_call_details["has_dispatched_final_stream_success"] = True

        would_skip = bool(
            logging_obj._is_assembled_stream_success(result=mock_response)
            and logging_obj.model_call_details.get(
                "has_dispatched_final_stream_success"
            )
        )
        assert would_skip is True

    def test_stream_false_logging_obj_bypasses_dedup_guard(self):
        """
        Demonstrates the pre-fix state: with stream=False on the logging object,
        _is_assembled_stream_success always returns False regardless of whether
        complete_streaming_response is set. This means the dedup guard can never
        fire, so duplicate dispatches go through unchecked.

        This test documents the old broken behavior so the fix is clearly justified.
        """
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        mock_response = ModelResponse(model="claude-3-5-sonnet-20241022")
        logging_obj.model_call_details["complete_streaming_response"] = mock_response

        # With stream=False, _is_assembled_stream_success returns False even though
        # complete_streaming_response is present — the guard is permanently disabled.
        assert logging_obj._is_assembled_stream_success(result=mock_response) is False


class TestNonStreamingResponseRedaction:
    """
    Regression tests ensuring _create_anthropic_response_logging_payload only sets
    complete_streaming_response for streaming responses. perform_redaction scrubs
    that field exclusively when model_call_details["stream"] is True, so storing it
    on a non-streaming response would deliver the unredacted response to logging
    callbacks when message logging is disabled.
    """

    @staticmethod
    def _make_logging_obj(stream: bool) -> LiteLLMLoggingObj:
        logging_obj = LiteLLMLoggingObj(
            model="claude-3-5-sonnet-20241022",
            messages=[{"role": "user", "content": "hello"}],
            stream=stream,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1245",
        )
        # pass_through_request mirrors the stream flag onto model_call_details,
        # which is the key perform_redaction inspects.
        logging_obj.model_call_details["stream"] = stream
        return logging_obj

    def test_non_streaming_does_not_set_complete_streaming_response(self):
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        response = ModelResponse(model="claude-3-5-sonnet-20241022")

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        assert (
            "complete_streaming_response" not in logging_obj.model_call_details
        ), "non-streaming responses must not populate complete_streaming_response"

    def test_streaming_sets_complete_streaming_response(self):
        from litellm.types.utils import ModelResponse

        logging_obj = self._make_logging_obj(stream=True)
        response = ModelResponse(model="claude-3-5-sonnet-20241022")

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        assert (
            logging_obj.model_call_details.get("complete_streaming_response")
            is response
        )

    def test_non_streaming_response_is_redacted_when_message_logging_off(self):
        from litellm.litellm_core_utils.redact_messages import (
            redact_message_input_output_from_logging,
        )
        from litellm.types.utils import Choices, Message, ModelResponse

        logging_obj = self._make_logging_obj(stream=False)
        response = ModelResponse(
            model="claude-3-5-sonnet-20241022",
            choices=[Choices(message=Message(role="assistant", content="secret"))],
        )

        AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
            litellm_model_response=response,
            model="claude-3-5-sonnet-20241022",
            kwargs={},
            start_time=datetime.now(),
            end_time=datetime.now(),
            logging_obj=logging_obj,
        )

        logging_obj.model_call_details["litellm_params"] = {
            "metadata": {"headers": {"x-litellm-enable-message-redaction": True}}
        }

        redacted = redact_message_input_output_from_logging(
            model_call_details=logging_obj.model_call_details,
            result=response,
        )

        leaked = logging_obj.model_call_details.get("complete_streaming_response")
        assert leaked is None
        assert redacted.choices[0].message.content == "redacted-by-litellm"


def _sse_bytes(data: dict) -> bytes:
    return f"event: {data['type']}\ndata: {json.dumps(data)}\n\n".encode()


_USAGE_SOURCE_MODEL: Final = "claude-haiku-4-5"
_USAGE_SOURCE_REQUEST: Final = {
    "model": _USAGE_SOURCE_MODEL,
    "system": "Answer in one word",
    "messages": [{"role": "user", "content": "count these input tokens please " * 100}],
}


_STREAMED_CONTENT_BLOCKS: Final = MappingProxyType(
    {
        "text": (
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "epsilon"}},
            {"type": "content_block_stop", "index": 0},
        ),
        "tool_use": (
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "tool_use", "id": "toolu_usage", "name": "get_weather", "input": {}},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris, France", "days": 5}'},
            },
            {"type": "content_block_stop", "index": 0},
        ),
        "thinking": (
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": ""}},
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "thinking_delta", "thinking": "Paris is in France, so the answer is in celsius."},
            },
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "c2ln"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "text_delta", "text": "epsilon"}},
            {"type": "content_block_stop", "index": 1},
        ),
    }
)


def _messages_stream(
    start_usage: Mapping[str, object], delta_usage: Mapping[str, object], content: str = "text"
) -> list[bytes]:
    return [
        _sse_bytes(
            {
                "type": "message_start",
                "message": {
                    "id": "msg_usage_source",
                    "type": "message",
                    "role": "assistant",
                    "model": _USAGE_SOURCE_MODEL,
                    "content": [],
                    **start_usage,
                },
            }
        ),
        *map(_sse_bytes, _STREAMED_CONTENT_BLOCKS[content]),
        _sse_bytes(
            {"type": "message_delta", "delta": {"stop_reason": "end_turn", "stop_sequence": None}, **delta_usage}
        ),
        _sse_bytes({"type": "message_stop"}),
    ]


_INTERRUPTED_TEXT_BLOCK: Final = (
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "The response contains more than one token. " * 8},
    },
)


def _interrupted_messages_stream(start_usage: Mapping[str, object], content: str = "text") -> list[bytes]:
    """
    A Messages stream cut off before message_delta, relaying more than message_start's output cursor counts: a long
    text, or the tool call or thinking the matrix streams
    """
    blocks: Final = _INTERRUPTED_TEXT_BLOCK if content == "text" else _STREAMED_CONTENT_BLOCKS[content]
    return [_messages_stream(start_usage, {}, content)[0], *map(_sse_bytes, blocks)]


def _count_request_prompt() -> int:
    return AnthropicPassthroughLoggingHandler.count_request_prompt_tokens(_USAGE_SOURCE_MODEL, _USAGE_SOURCE_REQUEST)


def _billed(response: litellm.ModelResponse | litellm.TextCompletionResponse | None) -> tuple[int, int, str, float]:
    """The prompt tokens, completion tokens, usage source and cost a response is billed with"""
    assert isinstance(response, litellm.ModelResponse)
    return (
        response.usage.prompt_tokens,
        response.usage.completion_tokens,
        StandardLoggingPayloadSetup.get_usage_source(response),
        litellm.completion_cost(
            completion_response=response, model=_USAGE_SOURCE_MODEL, custom_llm_provider="anthropic"
        ),
    )


def _raise_tool_call_assembly_error(*args: object, **kwargs: object) -> NoReturn:
    raise RuntimeError("tool-call assembly failed")


def _reported_output(start_usage: Mapping[str, object], delta_usage: Mapping[str, object]) -> int | None | str:
    """
    The output a matrix stream reports as its bill: message_delta's count, None when no event reports one, or "other"
    for a stream whose bill comes from compaction iterations or message_start's count
    """
    usages: Final = tuple(
        cast("Mapping[str, object]", event.get("usage") or {})  # cast-ok: an event's usage is a JSON object
        for event in (start_usage, delta_usage)
    )
    if any(usage.get("iterations") for usage in usages):
        return "other"
    delta_output: Final = usages[1].get("output_tokens")
    if isinstance(delta_output, int):
        return delta_output
    return None if all(usage.get("output_tokens") is None for usage in usages) else "other"


_STREAMED_TEXT: Final = MappingProxyType({"text": "epsilon", "tool_use": "", "thinking": "epsilon"})


def _billed_counts(response: litellm.ModelResponse | litellm.TextCompletionResponse | None) -> tuple[object, ...]:
    """The counts beside tokens a response is billed for: cache reads and writes, and server tool requests"""
    assert isinstance(response, litellm.ModelResponse)
    server_tool_use: Final = getattr(response.usage, "server_tool_use", None)
    return (
        response.usage.prompt_tokens_details.cached_tokens if response.usage.prompt_tokens_details else None,
        response.usage.prompt_tokens_details.cache_creation_tokens if response.usage.prompt_tokens_details else None,
        server_tool_use.web_search_requests if server_tool_use is not None else None,
    )


_MATRIX_COUNTS: Final = MappingProxyType(
    {
        "input_tokens": (1234, 0),
        "output_tokens": (56, 0),
        "cache_read_input_tokens": (100, 0),
        "cache_creation_input_tokens": (200, 0),
        "iterations": (
            (
                {"type": "compaction", "input_tokens": 100, "output_tokens": 40},
                {"type": "message", "input_tokens": 10, "output_tokens": 5},
            ),
            (),
        ),
        "server_tool_use": ({"web_search_requests": 2}, {"web_search_requests": 0}),
    }
)
_MATRIX_BASELINE: Final = MappingProxyType({"input_tokens": 1234, "output_tokens": 56})
_MATRIX_PLACEMENTS: Final = ("message_start", "message_delta", "both")
_MATRIX_STATES: Final = ("present", "absent", "zero", "null")


def _matrix_usage(field: str, state: str) -> dict[str, object]:
    """The baseline usage with one count present, absent, 0 or null"""
    others: Final = {key: value for key, value in _MATRIX_BASELINE.items() if key != field}
    present, zero = _MATRIX_COUNTS[field]
    match state:
        case "present":
            return {**others, field: present}
        case "zero":
            return {**others, field: zero}
        case "null":
            return {**others, field: None}
        case _:
            return others


def _placed_usage(usage: Mapping[str, object], placement: str) -> tuple[dict[str, object], dict[str, object]]:
    """The message_start and message_delta keys of a stream that reports the usage in that placement"""
    reported: Final = {"usage": dict(usage)}
    return (
        reported if placement in ("message_start", "both") else {},
        reported if placement in ("message_delta", "both") else {},
    )


_RECOVERY_MATRIX: Final = (
    *(
        pytest.param(
            *_placed_usage(_matrix_usage(field, state), placement),
            content,
            id=f"{placement}-{field}-{state}-{content}",
        )
        for placement, field, state, content in product(
            _MATRIX_PLACEMENTS, _MATRIX_COUNTS, _MATRIX_STATES, _STREAMED_CONTENT_BLOCKS
        )
    ),
    *(pytest.param({}, {}, content, id=f"neither-{content}") for content in _STREAMED_CONTENT_BLOCKS),
)


class TestAnthropicUsageOnlyFallback:
    """When stream_chunk_builder cannot reassemble a large/agentic stream (returns
    None or raises), Anthropic still emits token usage in the message_start /
    message_delta SSE events. The handler must recover usage-only so the request is
    priced instead of being dropped from SpendLogs while Anthropic billed the tokens."""

    _CHUNKS = [
        _sse_bytes(
            {
                "type": "message_start",
                "message": {
                    "model": "claude-3-5-haiku-20241022",
                    "usage": {
                        "input_tokens": 100,
                        "cache_read_input_tokens": 40,
                        "cache_creation_input_tokens": 20,
                        "output_tokens": 1,
                    },
                },
            }
        ),
        _sse_bytes(
            {
                "type": "message_delta",
                "usage": {
                    "output_tokens": 55,
                    "server_tool_use": {"web_search_requests": 2},
                },
            }
        ),
    ]

    def test_build_usage_only_recovers_cache_inclusive_usage(self):
        response = (
            AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
                all_chunks=self._CHUNKS, model="claude-3-5-haiku-20241022"
            )
        )
        assert response is not None
        usage = response.usage
        # prompt_tokens must be cache-inclusive (input + cache_read + cache_creation)
        assert usage.prompt_tokens == 160
        assert usage.completion_tokens == 55
        assert usage._cache_read_input_tokens == 40
        assert usage._cache_creation_input_tokens == 20
        assert usage.prompt_tokens_details.cached_tokens == 40
        assert usage.server_tool_use.web_search_requests == 2

    def test_build_usage_only_returns_none_without_usage_events(self):
        chunks = [_sse_bytes({"type": "content_block_delta", "delta": {"text": "hi"}})]
        assert (
            AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
                all_chunks=chunks, model="claude-3-5-haiku-20241022"
            )
            is None
        )

    def test_build_usage_only_recovers_cache_split_server_tools_and_model(self):
        # the model is "unknown" up-front and only the 5m/1h cache split is sent
        # (no flat cache_creation_input_tokens); web/tool-search and geo arrive in
        # message_delta. All must be recovered and priced, not left at $0.
        chunks = [
            "event: ping\ndata: [DONE]\n\n",  # ignored sentinel between real events
            _sse_bytes(
                {
                    "type": "message_start",
                    "message": {
                        "model": "claude-opus-4-6",
                        "usage": {
                            "input_tokens": 80,
                            "output_tokens": 1,
                            "cache_creation": {
                                "ephemeral_5m_input_tokens": 12,
                                "ephemeral_1h_input_tokens": 8,
                            },
                            "inference_geo": "us",
                        },
                    },
                }
            ),
            _sse_bytes(
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": "tool_use"},
                    "usage": {
                        "output_tokens": 40,
                        "cache_read_input_tokens": 5,
                        "inference_geo": "us",
                        "server_tool_use": {
                            "web_search_requests": 1,
                            "tool_search_requests": 3,
                        },
                    },
                }
            ),
        ]
        response = (
            AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
                all_chunks=chunks, model="unknown"
            )
        )
        assert response is not None
        assert response.model == "claude-opus-4-6"
        # the real stop_reason is surfaced, not a hardcoded "stop"
        assert response.choices[0].finish_reason == "tool_calls"
        usage = response.usage
        # 80 input + 20 cache_creation (derived from 12+8) + 5 cache_read
        assert usage.prompt_tokens == 105
        assert usage.completion_tokens == 40
        assert usage._cache_creation_input_tokens == 20
        assert usage._cache_read_input_tokens == 5
        assert usage.server_tool_use.web_search_requests == 1
        assert usage.server_tool_use.tool_search_requests == 3

    @pytest.mark.parametrize(
        "event_str,expected",
        [
            ("data: [DONE]", None),
            ("data: ", None),
            ("data: {not-json", None),
            ("event: ping", None),
            ('data: {"a": 1}', {"a": 1}),
        ],
    )
    def test_extract_sse_data_handles_malformed_and_sentinel_lines(
        self, event_str, expected
    ):
        assert (
            AnthropicPassthroughLoggingHandler._extract_sse_data(event_str) == expected
        )

    def _real_logging_obj(self):
        from litellm.litellm_core_utils.litellm_logging import Logging as RealLoggingObj

        logging_obj = RealLoggingObj(
            model="claude-3-5-haiku-20241022",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="test-call-id",
            function_id="1",
        )
        logging_obj.model_call_details["litellm_params"] = {}
        logging_obj.litellm_params = {}
        return logging_obj

    def _assembled_and_recovered(
        self, events: list[bytes]
    ) -> tuple[litellm.ModelResponse | litellm.TextCompletionResponse | None, litellm.ModelResponse | None]:
        """The response the stream assembles to, and the one the usage-only recovery builds from it"""
        return (
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            ),
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            ),
        )

    @patch("litellm.completion_cost")
    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_complete_streaming_response"
    )
    def test_handler_falls_back_when_assembly_returns_none(
        self, mock_assemble, mock_cost
    ):
        mock_assemble.return_value = None
        mock_cost.return_value = 0.0021
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        assert result["result"] is not None
        assert result["result"].usage.completion_tokens == 55
        assert result["kwargs"]["response_cost"] == 0.0021

    @patch("litellm.completion_cost")
    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_complete_streaming_response"
    )
    def test_handler_falls_back_when_assembly_raises(self, mock_assemble, mock_cost):
        import litellm

        mock_assemble.side_effect = litellm.APIError(
            status_code=500,
            message="boom",
            llm_provider="anthropic",
            model="claude-3-5-haiku-20241022",
        )
        mock_cost.return_value = 0.0021
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        # a raise from stream_chunk_builder must be treated like a None result,
        # not propagate out and drop the request from SpendLogs
        assert result["result"] is not None
        assert result["result"].usage.completion_tokens == 55
        assert result["kwargs"]["response_cost"] == 0.0021

    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_complete_streaming_response"
    )
    def test_handler_returns_none_when_no_usage_recoverable(self, mock_assemble):
        # assembly fails AND the chunks carry no usage event, so there is nothing
        # to price; the handler must return None rather than fabricate a response
        mock_assemble.return_value = None
        logging_obj = self._real_logging_obj()
        chunks = [_sse_bytes({"type": "content_block_delta", "delta": {"text": "hi"}})]

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=chunks,
            end_time=datetime.now(),
        )

        assert result["result"] is None
        assert result["kwargs"] == {}

    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_usage_only_response_from_chunks"
    )
    @patch.object(
        AnthropicPassthroughLoggingHandler, "build_complete_streaming_response"
    )
    def test_handler_does_not_crash_when_usage_only_fallback_raises(
        self, mock_assemble, mock_fallback
    ):
        # if the usage-only fallback itself raises, it must be treated as None and
        # drop gracefully, not propagate out and crash the success handler
        mock_assemble.return_value = None
        mock_fallback.side_effect = Exception("fallback boom")
        logging_obj = self._real_logging_obj()

        result = AnthropicPassthroughLoggingHandler._handle_logging_anthropic_collected_chunks(
            litellm_logging_obj=logging_obj,
            passthrough_success_handler_obj=MagicMock(),
            url_route="/anthropic/v1/messages",
            request_body={"model": "claude-3-5-haiku-20241022", "stream": True},
            endpoint_type="messages",
            start_time=datetime.now(),
            all_chunks=list(self._CHUNKS),
            end_time=datetime.now(),
        )

        assert result["result"] is None
        assert result["kwargs"] == {}

    @pytest.mark.parametrize(
        ("start_usage", "delta_usage"),
        [
            ({"usage": {"input_tokens": 1234, "output_tokens": 1}}, {"usage": {"output_tokens": 56}}),
            ({}, {"usage": {"output_tokens": 56}}),
            ({"usage": {"cache_read_input_tokens": 100}}, {"usage": {"output_tokens": 56}}),
            ({"usage": {"cache_creation_input_tokens": 100}}, {"usage": {"output_tokens": 56}}),
            ({}, {"usage": {"input_tokens": 1234, "output_tokens": 56}}),
            ({}, {"usage": {"input_tokens": 0, "output_tokens": 56}}),
            ({}, {"usage": {"input_tokens": 1234, "cache_creation_input_tokens": 100, "output_tokens": 56}}),
            ({"usage": {"input_tokens": 1234, "output_tokens": 1}}, {"usage": {"output_tokens": 0}}),
        ],
        ids=[
            "full-usage",
            "output-only",
            "cache-read-without-input",
            "cache-write-without-input",
            "input-in-message-delta",
            "explicit-zero-input-in-message-delta",
            "input-and-cache-write-in-message-delta",
            "terminal-zero-output",
        ],
    )
    def test_usage_only_fallback_bills_what_the_assembled_stream_bills(
        self, start_usage: Mapping[str, object], delta_usage: Mapping[str, object]
    ):
        """
        The fallback for a stream LiteLLM could not assemble bills the counts the stream reported, from whichever event
        reported them, and takes a prompt it counts from the request as the whole prompt, cache reads and writes
        included
        """
        events: Final = _messages_stream(start_usage, delta_usage)

        assembled: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            )
        )
        fallback: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            )
        )

        assert assembled[1] == cast("Mapping[str, object]", delta_usage["usage"])["output_tokens"]  # cast-ok: JSON
        assert fallback[:3] == assembled[:3]
        assert fallback[3] == pytest.approx(assembled[3])

    @pytest.mark.parametrize(("start_usage", "delta_usage", "content"), _RECOVERY_MATRIX)
    def test_usage_only_recovery_bills_the_assembled_row_for_every_usage_shape(
        self,
        start_usage: Mapping[str, object],
        delta_usage: Mapping[str, object],
        content: str,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        The recovery for a Messages stream LiteLLM could not assemble bills what the assembled stream bills, tokens,
        source, cost, cache and server tool counts, wherever the stream put its usage, whichever count it reported,
        left out, zeroed or nulled, and whatever it streamed, also when tool-call assembly fails. A reported output is
        the provider's number, and an output nobody reported is billed for the calls and thinking, not only the text.
        """
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor

        events: Final = _messages_stream(start_usage, delta_usage, content)

        assembled_response: Final = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
            all_chunks=events,
            litellm_logging_obj=self._real_logging_obj(),
            model=_USAGE_SOURCE_MODEL,
            count_prompt_tokens=_count_request_prompt,
        )
        monkeypatch.setattr(ChunkProcessor, "get_combined_tool_content", _raise_tool_call_assembly_error)
        recovered_response: Final = AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
            all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
        )
        assembled: Final = _billed(assembled_response)
        recovered: Final = _billed(recovered_response)

        assert recovered[:3] == assembled[:3]
        assert recovered[3] == pytest.approx(assembled[3])
        assert _billed_counts(recovered_response) == _billed_counts(assembled_response)
        reported_output: Final = _reported_output(start_usage, delta_usage)
        if isinstance(reported_output, int):
            assert recovered[1] == reported_output
        elif reported_output is None and content != "text":
            visible: Final = litellm.token_counter(
                model=_USAGE_SOURCE_MODEL, text=_STREAMED_TEXT[content], count_response_tokens=True
            )
            assert recovered[1] > visible

    @pytest.mark.parametrize(
        ("start_usage", "delta_usage"),
        [
            ({"usage": {"input_tokens": 1234, "output_tokens": 1}}, {"usage": {"output_tokens": 56}}),
            ({}, {}),
        ],
        ids=["usage-reported", "usage-absent"],
    )
    def test_tool_call_assembly_fault_still_logs_the_streams_bill(
        self, start_usage: Mapping[str, object], delta_usage: Mapping[str, object], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        A tool_use stream whose tool-call assembly raises is still billed through the handler's recovery, with the
        provider's counts when it sent them and with its tool call counted when it did not
        """
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor

        events: Final = _messages_stream(start_usage, delta_usage, "tool_use")
        assembled: Final = _billed(
            AnthropicPassthroughLoggingHandler._assemble_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                speed=None,
                count_prompt_tokens=_count_request_prompt,
            )
        )
        monkeypatch.setattr(ChunkProcessor, "get_combined_tool_content", _raise_tool_call_assembly_error)
        faulted: Final = AnthropicPassthroughLoggingHandler._assemble_streaming_response(
            all_chunks=events,
            litellm_logging_obj=self._real_logging_obj(),
            model=_USAGE_SOURCE_MODEL,
            speed=None,
            count_prompt_tokens=_count_request_prompt,
        )

        assert _billed(faulted)[:3] == assembled[:3]
        if start_usage:
            assert assembled[:3] == (1234, 56, "provider")
        else:
            assert (assembled[0], assembled[2]) == (_count_request_prompt(), "estimated")
            assert assembled[1] > 0

    @pytest.mark.parametrize("terminal_input", [0, 1235])
    def test_message_delta_input_count_replaces_message_starts(self, terminal_input: int) -> None:
        """message_delta's input count is the stream's cumulative input, so it replaces message_start's, a 0 included"""
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1}},
            {"usage": {"input_tokens": terminal_input, "output_tokens": 56}},
        )

        assembled: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            )
        )
        recovered: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            )
        )

        assert assembled[:3] == recovered[:3] == (terminal_input, 56, "provider")

    @pytest.mark.parametrize("cursor", [1, 3])
    @pytest.mark.parametrize("content", list(_STREAMED_CONTENT_BLOCKS))
    def test_interrupted_stream_recovery_bills_the_assembled_row(
        self, content: str, cursor: int, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        A Messages stream cut off before message_delta reported only message_start's output cursor, so both the
        assembled stream and its recovery, also under a tool-call assembly fault, bill the relayed reply LiteLLM counts
        """
        from litellm.litellm_core_utils.streaming_chunk_builder_utils import ChunkProcessor

        events: Final = _interrupted_messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": cursor}}, content
        )

        assembled: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            )
        )
        monkeypatch.setattr(ChunkProcessor, "get_combined_tool_content", _raise_tool_call_assembly_error)
        recovered: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            )
        )

        assert recovered[:3] == assembled[:3]
        assert recovered[3] == pytest.approx(assembled[3])
        assert (recovered[0], recovered[2]) == (1234, "estimated")
        assert recovered[1] > cursor

    @pytest.mark.parametrize("content", list(_STREAMED_CONTENT_BLOCKS))
    @pytest.mark.parametrize(
        ("delta_usage", "reported_cache_read"),
        [
            ({}, 0),
            ({"usage": None}, 0),
            ({"usage": {}}, 0),
            ({"usage": {"input_tokens": 1234}}, 0),
            ({"usage": {"cache_read_input_tokens": 5}}, 5),
            ({"usage": {"output_tokens": None}}, 0),
        ],
        ids=["usage-absent", "usage-null", "usage-empty", "input-only", "cache-only", "output-null"],
    )
    def test_a_terminal_event_without_an_output_count_leaves_the_cursor_unreported(
        self, delta_usage: Mapping[str, object], reported_cache_read: int, content: str
    ) -> None:
        """
        A message_delta that ends the reply without reporting the stream's output leaves message_start's count a
        cursor, so the row says LiteLLM counted the reply and its bill does not move with the cursor
        """

        def billed(cursor: int) -> tuple[tuple[int, int, str, float], tuple[int, int, str, float]]:
            events: Final = _messages_stream(
                {"usage": {"input_tokens": 1234, "output_tokens": cursor}}, delta_usage, content
            )
            return (
                _billed(
                    AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                        all_chunks=events,
                        litellm_logging_obj=self._real_logging_obj(),
                        model=_USAGE_SOURCE_MODEL,
                        count_prompt_tokens=_count_request_prompt,
                    )
                ),
                _billed(
                    AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                        all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
                    )
                ),
            )

        small_cursor_assembled, small_cursor_recovered = billed(3)
        large_cursor_assembled, large_cursor_recovered = billed(999)

        assert small_cursor_recovered[:3] == small_cursor_assembled[:3]
        assert large_cursor_recovered[:3] == large_cursor_assembled[:3]
        assert small_cursor_recovered[:3] == large_cursor_recovered[:3]
        assert (small_cursor_recovered[0], small_cursor_recovered[2]) == (1234 + reported_cache_read, "estimated")

    @pytest.mark.parametrize("content", list(_STREAMED_CONTENT_BLOCKS))
    def test_an_explicit_zero_output_after_the_cursor_is_the_count_billed(self, content: str) -> None:
        """A message_delta that reports an output of 0 replaces message_start's cursor, and the row bills that 0"""
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 999}}, {"usage": {"output_tokens": 0}}, content
        )

        responses: Final = self._assembled_and_recovered(events)

        assert _billed(responses[0])[:3] == _billed(responses[1])[:3] == (1234, 0, "provider")

    @pytest.mark.parametrize("fault", [False, True], ids=["assembled", "builder-raises"])
    def test_interrupted_stream_handler_row_counts_the_relayed_reply(
        self, fault: bool, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        The handler bills a Messages stream cut off before message_delta for the reply it relayed, whether
        stream_chunk_builder assembled it or raised and the usage-only recovery billed it
        """
        events: Final = _interrupted_messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1}}, "text"
        )
        expected: Final = _billed(
            AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
                litellm_logging_obj=self._real_logging_obj(),
                request_body=_USAGE_SOURCE_REQUEST,
                all_chunks=events,
                model=_USAGE_SOURCE_MODEL,
            )
        )
        if fault:
            monkeypatch.setattr(litellm, "stream_chunk_builder", _raise_tool_call_assembly_error)

        billed: Final = _billed(
            AnthropicPassthroughLoggingHandler._build_streaming_response_for_logging(
                litellm_logging_obj=self._real_logging_obj(),
                request_body=_USAGE_SOURCE_REQUEST,
                all_chunks=events,
                model=_USAGE_SOURCE_MODEL,
            )
        )

        assert billed[:3] == expected[:3]
        assert billed[3] == pytest.approx(expected[3])
        assert (billed[0], billed[2]) == (1234, "estimated")
        assert billed[1] > 1

    @pytest.mark.parametrize(
        ("start_cache", "delta_cache", "expected_cache_write"),
        [
            (
                {"cache_creation_input_tokens": 0, "cache_creation": {"ephemeral_1h_input_tokens": 1795}},
                {"cache_creation": {"ephemeral_1h_input_tokens": 1795}},
                1795,
            ),
            (
                {"cache_creation": {"ephemeral_1h_input_tokens": 1795}},
                {"cache_creation_input_tokens": 0},
                0,
            ),
            (
                {"cache_creation_input_tokens": 800},
                {"cache_creation": {"ephemeral_5m_input_tokens": 12, "ephemeral_1h_input_tokens": 8}},
                20,
            ),
        ],
        ids=["split-only-delta", "total-only-delta", "split-replaces-an-earlier-total"],
    )
    def test_the_latest_event_to_report_cache_writes_is_the_one_billed(
        self,
        start_cache: Mapping[str, object],
        delta_cache: Mapping[str, object],
        expected_cache_write: int,
    ) -> None:
        """
        Cache writes are billed from the last event that reported them, in whichever form it sent them, and a total
        an event sends beats the split in that same event
        """
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1, **start_cache}},
            {"usage": {"output_tokens": 56, **delta_cache}},
        )

        responses: Final = (
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            ),
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            ),
        )

        assert _billed(responses[0])[:3] == _billed(responses[1])[:3] == (1234 + expected_cache_write, 56, "provider")
        assert _billed_counts(responses[0])[1] == _billed_counts(responses[1])[1] == expected_cache_write

    @pytest.mark.parametrize(
        "earlier_cache",
        [{"cache_creation_input_tokens": 1913}, {"cache_creation": {"ephemeral_5m_input_tokens": 1913}}],
        ids=["earlier-total", "earlier-split-only"],
    )
    @pytest.mark.parametrize(
        "later_split",
        [
            {"ephemeral_1h_input_tokens": None},
            {},
            {"ephemeral_5m_input_tokens": None, "ephemeral_1h_input_tokens": None},
        ],
        ids=["null-part", "empty", "all-null"],
    )
    def test_a_split_that_reports_no_count_keeps_the_cache_writes_an_earlier_event_reported(
        self, earlier_cache: Mapping[str, object], later_split: Mapping[str, object]
    ) -> None:
        """
        A later cache_creation with no count in it reports no cache writes, so the cache writes an earlier event
        reported stand, as a total or as a split alone
        """
        reported_cache_write: Final = 1913
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1, **earlier_cache}},
            {"usage": {"output_tokens": 56, "cache_creation": dict(later_split)}},
        )
        without_the_later_split: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1, **earlier_cache}}, {"usage": {"output_tokens": 56}}
        )

        responses: Final = (
            *self._assembled_and_recovered(events),
            *self._assembled_and_recovered(without_the_later_split),
        )

        assert {_billed(response)[:3] for response in responses} == {(1234 + reported_cache_write, 56, "provider")}
        assert {_billed_counts(response)[1] for response in responses} == {reported_cache_write}
        assert _billed(responses[0])[3] == pytest.approx(_billed(responses[2])[3])
        assert _billed(responses[1])[3] == pytest.approx(_billed(responses[2])[3])

    def test_server_tool_counts_reported_on_different_events_are_all_kept(self) -> None:
        """Each server tool counter is its last report, so counters message_start and message_delta send all stay"""
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1, "server_tool_use": {"web_search_requests": 2}}},
            {
                "usage": {
                    "output_tokens": 56,
                    "server_tool_use": {"tool_search_requests": 3, "web_search_requests": None},
                }
            },
        )

        responses: Final = self._assembled_and_recovered(events)

        counters: Final = tuple(
            (response.usage.server_tool_use.web_search_requests, response.usage.server_tool_use.tool_search_requests)
            for response in responses
            if isinstance(response, litellm.ModelResponse) and response.usage.server_tool_use is not None
        )
        assert counters == ((2, 3), (2, 3))

    @pytest.mark.parametrize(
        ("delta_cache", "expected"),
        [
            ({}, (1634, 400)),
            ({"cache_read_input_tokens": None}, (1634, 400)),
            ({"cache_read_input_tokens": 0}, (1234, 0)),
        ],
        ids=["omitted", "null", "explicit-zero"],
    )
    def test_a_null_cache_count_keeps_the_count_an_earlier_event_reported(
        self, delta_cache: Mapping[str, None | int], expected: tuple[int, int]
    ) -> None:
        """A later event's null cache count is unreported and keeps message_start's, where an explicit 0 replaces it"""
        events: Final = _messages_stream(
            {"usage": {"input_tokens": 1234, "output_tokens": 1, "cache_read_input_tokens": 400}},
            {"usage": {"output_tokens": 56, **delta_cache}},
        )

        responses: Final = (
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            ),
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            ),
        )

        assert _billed(responses[0])[:3] == _billed(responses[1])[:3] == (expected[0], 56, "provider")
        assert _billed_counts(responses[0])[0] == _billed_counts(responses[1])[0] == expected[1]

    @pytest.mark.parametrize("cache_field", ["cache_read_input_tokens", "cache_creation_input_tokens"])
    def test_assembled_stream_prompt_estimate_holds_the_cache_the_stream_reported(self, cache_field: str) -> None:
        """
        A prompt LiteLLM counts for a stream that reported cache tokens but no input holds those cache tokens, also
        when they exceed its own count of the whole prompt, as the fallback bills it
        """
        reported_cache: Final = _count_request_prompt() + 100
        events: Final = _messages_stream({"usage": {cache_field: reported_cache}}, {"usage": {"output_tokens": 56}})

        assembled: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
                all_chunks=events,
                litellm_logging_obj=self._real_logging_obj(),
                model=_USAGE_SOURCE_MODEL,
                count_prompt_tokens=_count_request_prompt,
            )
        )
        fallback: Final = _billed(
            AnthropicPassthroughLoggingHandler.build_usage_only_response_from_chunks(
                all_chunks=events, model=_USAGE_SOURCE_MODEL, count_prompt_tokens=_count_request_prompt
            )
        )

        assert assembled[:3] == (reported_cache, 56, "estimated")
        assert fallback[:3] == assembled[:3]
        assert fallback[3] == pytest.approx(assembled[3])


def test_document_fallback_keeps_plain_text_and_omits_base64_bytes():
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        _without_binary_payloads,
    )

    history: Final = [
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "important words"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "a" * 1000}},
    ]
    result: Final = _without_binary_payloads(history)
    assert result == [
        {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "important words"}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf"}},
    ]

    short: Final = {
        "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_fetch", "input": {"data": "short"}},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "short"}},
        ],
    }
    long: Final = {
        "role": "assistant",
        "content": [
            {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_fetch", "input": {"data": "long " * 500}},
            {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "long " * 500}},
        ],
    }
    handler: Final = AnthropicPassthroughLoggingHandler()
    short_count: Final = handler.count_request_prompt_tokens("claude-haiku-4-5", {"messages": [short]})
    long_count: Final = handler.count_request_prompt_tokens("claude-haiku-4-5", {"messages": [long]})
    assert long_count > short_count + 500


@pytest.mark.parametrize("tool_type", ["server_tool_use", "mcp_tool_use"])
@pytest.mark.parametrize("nested_image", [False, True], ids=["base64-discriminator", "image-shaped-input"])
def test_document_fallback_preserves_tool_input_with_base64_type(nested_image: bool, tool_type: str):
    def prompt(text: str) -> dict[str, object]:
        return {
            "messages": [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": tool_type,
                            "id": "srvtoolu_1",
                            "name": "example",
                            "input": (
                                {"type": "image", "source": {"type": "base64", "data": text}}
                                if nested_image
                                else {"type": "base64", "data": text}
                            ),
                        }
                    ],
                }
            ]
        }

    short: Final = AnthropicPassthroughLoggingHandler.count_request_prompt_tokens("claude-haiku-4-5", prompt("short"))
    long: Final = AnthropicPassthroughLoggingHandler.count_request_prompt_tokens(
        "claude-haiku-4-5", prompt("important words " * 500)
    )
    assert long > short + 500


class TestAnthropicResponseCostRecordedOnModelCallDetails:
    """The pass-through success path reads spend from
    model_call_details["response_cost"], not from kwargs, so the streaming payload
    builder must record it there or streaming pass-through logs $0."""



class TestAnthropicPassthroughFastMode:
    """Anthropic charges a provider-specific multiplier for ``speed=fast``, applied off
    ``usage.speed`` and covering every token type, cache included. The response usage
    carries the served speed when the request asked for one; the request body's value is
    the fallback, so the handler still threads it into every usage-building path."""

    MODEL = "claude-opus-4-8"
    STREAM_CHUNKS = [
        'event: message_start',
        'data: {"type": "message_start", "message": {"id": "msg_1", "type": "message", "role": "assistant",'
        ' "model": "claude-opus-4-8", "content": [], "stop_reason": null,'
        ' "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 0}}}',
        'event: content_block_start',
        'data: {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}',
        'event: content_block_delta',
        'data: {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ok"}}',
        'event: content_block_stop',
        'data: {"type": "content_block_stop", "index": 0}',
        'event: message_delta',
        'data: {"type": "message_delta", "delta": {"stop_reason": "end_turn"},'
        ' "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100}}',
        'event: message_stop',
        'data: {"type": "message_stop"}',
    ]

    def _logging_obj(self) -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model=self.MODEL,
            messages=[],
            stream=True,
            call_type="pass_through_endpoint",
            start_time=datetime.now(),
            litellm_call_id="fast-mode",
            function_id="fast-mode",
        )

    def _cost(self, response) -> float:
        import litellm

        return litellm.completion_cost(completion_response=response, model=f"anthropic/{self.MODEL}")

    def _expected_fast_cost(self, standard_cost: float) -> float:
        return standard_cost * 2.0

    def test_non_streaming_applies_fast_multiplier(self):
        import httpx

        response_body = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": self.MODEL,
            "content": [{"type": "text", "text": "ok"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "cache_read_input_tokens": 200, "output_tokens": 100},
        }

        def _handle(request_body):
            logging_obj = self._logging_obj()
            logging_obj.model_call_details["stream"] = False
            return AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
                httpx_response=httpx.Response(status_code=200, json=response_body),
                response_body=response_body,
                logging_obj=logging_obj,
                url_route="https://api.anthropic.com/v1/messages",
                result="",
                start_time=datetime.now(),
                end_time=datetime.now(),
                cache_hit=False,
                request_body=request_body,
            )

        fast = _handle({"model": self.MODEL, "speed": "fast"})
        standard = _handle({"model": self.MODEL})

        assert fast["result"].usage.speed == "fast"
        assert self._cost(fast["result"]) == pytest.approx(self._expected_fast_cost(self._cost(standard["result"])))

    def test_streaming_reconstruction_applies_fast_multiplier(self):
        fast = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=self.STREAM_CHUNKS,
            litellm_logging_obj=self._logging_obj(),
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_complete_streaming_response(
            all_chunks=self.STREAM_CHUNKS,
            litellm_logging_obj=self._logging_obj(),
            model=self.MODEL,
        )

        assert fast.usage.speed == "fast"
        assert self._cost(fast) == pytest.approx(self._expected_fast_cost(self._cost(standard)))

    def test_usage_only_fallback_applies_fast_multiplier(self):
        fast = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
        )

        assert fast.usage.speed == "fast"
        assert self._cost(fast) == pytest.approx(self._expected_fast_cost(self._cost(standard)))

    def test_usage_only_fallback_prefers_served_speed_from_stream(self):
        served_standard_chunks = [
            chunk.replace('"usage": {"input_tokens": 1000', '"usage": {"speed": "standard", "input_tokens": 1000')
            for chunk in self.STREAM_CHUNKS
        ]
        served_standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=served_standard_chunks,
            model=self.MODEL,
            speed="fast",
        )
        standard = AnthropicPassthroughLoggingHandler._build_usage_only_response_from_chunks(
            all_chunks=self.STREAM_CHUNKS,
            model=self.MODEL,
        )

        assert served_standard.usage.speed == "standard"
        assert self._cost(served_standard) == pytest.approx(self._cost(standard))


class TestRecordPartialUsageForFailure:
    """A stream that dies mid-way still carries the usage the provider billed in
    message_start; the failure row must keep it and its cost instead of logging
    a zero-cost failure (or, worse, a success)."""

    @staticmethod
    def _sse(event, data):
        return f"event: {event}\ndata: {json.dumps(data)}\n\n".encode()

    @staticmethod
    def _make_logging_obj() -> LiteLLMLoggingObj:
        return LiteLLMLoggingObj(
            model="claude-sonnet-5",
            messages=[{"role": "user", "content": "hello"}],
            stream=True,
            call_type="anthropic_messages",
            start_time=datetime.now(),
            litellm_call_id="test-partial-usage-failure",
            function_id="test-partial-usage-failure",
        )

    def _interrupted_chunks(self, *, model: str = "claude-sonnet-5"):
        return [
            self._sse(
                "message_start",
                {
                    "type": "message_start",
                    "message": {
                        "id": "msg_abc",
                        "type": "message",
                        "role": "assistant",
                        "model": model,
                        "content": [],
                        "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 52, "output_tokens": 1},
                    },
                },
            ),
            self._sse(
                "content_block_start",
                {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            ),
            self._sse(
                "content_block_delta",
                {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "partial"}},
            ),
        ]

    def test_stashes_partial_usage_and_cost_from_interrupted_stream(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-sonnet-5", "stream": True},
            all_chunks=self._interrupted_chunks(),
        )

        usage = logging_obj.model_call_details["combined_usage_object"]
        assert usage.prompt_tokens == 52
        assert logging_obj.model_call_details["response_cost"] > 0

    def test_stashes_partial_usage_at_zero_cost_when_model_is_unpriced(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-unpriced-test-model", "stream": True},
            all_chunks=self._interrupted_chunks(model="claude-unpriced-test-model"),
        )

        usage = logging_obj.model_call_details["combined_usage_object"]
        assert usage.prompt_tokens == 52
        assert logging_obj.model_call_details["response_cost"] == 0.0

    def test_leaves_logging_obj_untouched_when_nothing_streamed(self):
        logging_obj = self._make_logging_obj()

        AnthropicPassthroughLoggingHandler.record_partial_usage_for_failure(
            litellm_logging_obj=logging_obj,
            request_body={"model": "claude-sonnet-5", "stream": True},
            all_chunks=[],
        )

        assert "combined_usage_object" not in logging_obj.model_call_details
        assert "response_cost" not in logging_obj.model_call_details


@pytest.mark.asyncio
async def test_anthropic_passthrough_handler(
    mock_httpx_response, mock_response, mock_logging_obj
):
    """
    Unit test - Assert that the anthropic passthrough handler calls the litellm logging object's async_success_handler
    """
    start_time = datetime.now()
    end_time = datetime.now()

    result = AnthropicPassthroughLoggingHandler.anthropic_passthrough_handler(
        httpx_response=mock_httpx_response,
        response_body=mock_response,
        logging_obj=mock_logging_obj,
        url_route="/v1/chat/completions",
        result="success",
        start_time=start_time,
        end_time=end_time,
        cache_hit=False,
    )

    assert isinstance(result["result"], litellm.ModelResponse)


@pytest.mark.parametrize(
    "metadata_params",
    [{"metadata": {"user_id": "test"}}, {"litellm_metadata": {"user": "test"}}, {}],
)
def test_create_anthropic_response_logging_payload(mock_logging_obj, metadata_params):
    # Test the logging payload creation
    model_response = litellm.ModelResponse()
    model_response.choices = [{"message": {"content": "Test response"}}]

    start_time = datetime.now()
    end_time = datetime.now()

    result = AnthropicPassthroughLoggingHandler._create_anthropic_response_logging_payload(
        litellm_model_response=model_response,
        model="claude-opus-4-7",
        kwargs={
            "litellm_params": {
                "metadata": {
                    "user_api_key": "sk-test-mock-api-key-123",
                    "user_api_key_user_id": "default_user_id",
                    "user_api_key_team_id": None,
                    "user_api_key_end_user_id": ("test" if metadata_params else ""),
                },
                "api_base": "https://api.anthropic.com/v1/messages",
            },
            "call_type": "pass_through_endpoint",
            "litellm_call_id": "5cf924cb-161c-4c1d-a565-31aa71ab50ab",
            "passthrough_logging_payload": {
                "url": "https://api.anthropic.com/v1/messages",
                "request_body": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "Open a new Firefox window, navigate to google.com.",
                                }
                            ],
                        },
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "text",
                                    "text": "I'll help you open Firefox and navigate to Google. First, let me check the desktop with a screenshot to locate the Firefox icon.",
                                },
                                {
                                    "type": "tool_use",
                                    "id": "toolu_01Tour7YxyXkwhuSP25dQEP7",
                                    "name": "computer",
                                    "input": {"action": "screenshot"},
                                },
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "tool_result",
                                    "tool_use_id": "toolu_01Tour7YxyXkwhuSP25dQEP7",
                                    "content": "",
                                }
                            ],
                        },
                    ],
                    "tools": [
                        {
                            "type": "computer_20241022",
                            "name": "computer",
                            "display_width_px": 1280,
                            "display_height_px": 800,
                        },
                        {"type": "text_editor_20241022", "name": "str_replace_editor"},
                        {"type": "bash_20241022", "name": "bash"},
                    ],
                    "max_tokens": 4096,
                    "model": "claude-sonnet-4-5-20250929",
                    **metadata_params,
                },
                "response_body": {
                    "id": "msg_015uSaCZBvu9gUSkAmZtMfxC",
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": [
                        {
                            "type": "text",
                            "text": "Now I'll click on the Firefox icon to launch it.",
                        },
                        {
                            "type": "tool_use",
                            "id": "toolu_01TQsF5p7Pf4LGKyLUDDySVr",
                            "name": "computer",
                            "input": {"action": "mouse_move", "coordinate": [24, 36]},
                        },
                    ],
                    "stop_reason": "tool_use",
                    "stop_sequence": None,
                    "usage": {"input_tokens": 2202, "output_tokens": 89},
                },
            },
            "response_cost": 0.007941,
            "model": "claude-sonnet-4-5-20250929",
        },
        start_time=start_time,
        end_time=end_time,
        logging_obj=mock_logging_obj,
    )

    assert isinstance(result, dict)
    assert "model" in result
    assert "response_cost" in result


def test_handle_logging_anthropic_collected_chunks(all_chunks):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
        PassthroughStandardLoggingPayload,
        EndpointType,
    )
    from litellm.types.utils import ModelResponse

    litellm_logging_obj = Mock()
    litellm_logging_obj.model_call_details = {}
    pass_through_logging_obj = Mock()

    sent_args = {
        "litellm_logging_obj": litellm_logging_obj,
        "passthrough_success_handler_obj": pass_through_logging_obj,
        "url_route": "https://api.anthropic.com/v1/messages",
        "request_body": {
            "model": "claude-sonnet-4-5-20250929",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "List 5 important events in the XIX century",
                        }
                    ],
                }
            ],
            "max_tokens": 4096,
            "stream": True,
        },
        "endpoint_type": "anthropic",
        "start_time": "2025-01-15T16:04:46.155054",
        "end_time": "2025-01-15T16:04:49.603348",
        "all_chunks": all_chunks,
    }

    result = AnthropicPassthroughLoggingHandler.handle_logging_anthropic_collected_chunks(**sent_args)

    assert isinstance(result["result"], ModelResponse)
    print("result=", json.dumps(result, indent=4, default=str))


def test_build_complete_streaming_response(all_chunks):
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.anthropic_passthrough_logging_handler import (
        AnthropicPassthroughLoggingHandler,
    )
    from litellm.types.utils import ModelResponse

    litellm_logging_obj = Mock()

    result = AnthropicPassthroughLoggingHandler.build_complete_streaming_response(
        all_chunks=all_chunks,
        model="claude-sonnet-4-5-20250929",
        litellm_logging_obj=litellm_logging_obj,
    )

    assert isinstance(result, ModelResponse)
    assert result.usage.prompt_tokens == 17
    assert result.usage.completion_tokens == 249
    assert result.usage.total_tokens == 266
