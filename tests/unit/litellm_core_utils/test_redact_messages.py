"""
Tests for litellm.litellm_core_utils.redact_messages.should_redact_message_logging

Covers the proxy flow where headers arrive in litellm_params["metadata"]["headers"]
but litellm_params["litellm_metadata"] is None.
"""

import asyncio
import copy
import importlib
import io
import json
import os
import pickle
import sys
import threading
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime
from functools import partial, reduce
from types import MappingProxyType, SimpleNamespace
from typing import Final, NoReturn, Optional, Union
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio
from openai.types.responses import ResponseOutputText
from openai.types.responses.response_reasoning_item import Summary
from pydantic import BaseModel, JsonValue

import litellm
from litellm.constants import LOGGING_WORKER_MAX_TIME_PER_COROUTINE, REDACTED_BY_LITELLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.litellm_core_utils.redact_messages import (
    DEEPCOPY_REFUSALS,
    perform_redaction,
    redact_message_input_output_from_custom_logger,
    redact_streaming_responses_for_custom_logger,
    redacted_response_copy,
    redacted_standard_logging_payload,
    should_redact_message_logging,
)
from litellm.responses.main import mock_responses_api_response
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import (
    ModelResponse,
    ResponsesAPIResponse,
    StandardLoggingPayload,
    TextCompletionResponse,
)
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.fixture(autouse=True)
def _reset_global_redaction():
    """Ensure the global setting is off for every test."""
    original = litellm.turn_off_message_logging
    litellm.turn_off_message_logging = False
    yield
    litellm.turn_off_message_logging = original


def _make_model_call_details(
    metadata_headers=None,
    litellm_metadata=None,
    metadata=None,
    standard_callback_dynamic_params=None,
):
    """Build a model_call_details dict that mimics real proxy/SDK flows."""
    litellm_params = {}
    if metadata is not None:
        litellm_params["metadata"] = metadata
    elif metadata_headers is not None:
        litellm_params["metadata"] = {"headers": metadata_headers}
    else:
        litellm_params["metadata"] = {}

    # get_litellm_params always sets this key (even when value is None)
    litellm_params["litellm_metadata"] = litellm_metadata

    details = {"litellm_params": litellm_params}
    if standard_callback_dynamic_params is not None:
        details["standard_callback_dynamic_params"] = standard_callback_dynamic_params
    return details


class TestShouldRedactMessageLogging:
    """Unit tests for should_redact_message_logging()."""

    # ---- proxy flow: headers in metadata, litellm_metadata is None ----

    def test_enable_redaction_via_x_header_proxy_flow(self):
        """x-litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_enable_redaction_via_old_header_proxy_flow(self):
        """litellm-enable-message-redaction header should enable redaction
        even when litellm_metadata is None (proxy path)."""
        details = _make_model_call_details(
            metadata_headers={"litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    def test_disable_redaction_via_header_proxy_flow(self):
        """Core helper still honors the explicit disable-redaction header."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_disable_redaction_via_header_when_global_off(self):
        """litellm-disable-message-redaction is still honored when global redaction is off."""
        details = _make_model_call_details(
            metadata_headers={"litellm-disable-message-redaction": "true"},
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    # ---- SDK direct-call flow: headers in litellm_metadata ----

    def test_enable_redaction_via_header_in_litellm_metadata(self):
        """Headers inside litellm_metadata (SDK direct call) should work."""
        details = _make_model_call_details(
            litellm_metadata={"headers": {"x-litellm-enable-message-redaction": "true"}},
        )
        assert should_redact_message_logging(details) is True

    # ---- no headers at all ----

    def test_no_headers_defaults_to_global_off(self):
        """Without headers, falls back to global setting (False)."""
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_no_headers_global_on(self):
        """Without headers, respects global turn_off_message_logging=True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True

    # ---- dynamic params take precedence ----

    def test_dynamic_param_enables_redaction(self):
        """Dynamic turn_off_message_logging=True should enable redaction."""
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": True},
        )
        assert should_redact_message_logging(details) is True

    def test_dynamic_param_false_overrides_header(self):
        """Dynamic turn_off_message_logging=False should take precedence over enable header."""
        details = _make_model_call_details(
            metadata_headers={"x-litellm-enable-message-redaction": "true"},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    def test_dynamic_param_false_overrides_global_redaction(self):
        """Dynamic turn_off_message_logging=False should take precedence."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata_headers={},
            litellm_metadata=None,
            standard_callback_dynamic_params={"turn_off_message_logging": False},
        )
        assert should_redact_message_logging(details) is False

    # ---- non-dict metadata safety ----

    def test_both_metadata_fields_none(self):
        """When both litellm_metadata and metadata are None, should not raise."""
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is False

    def test_both_metadata_fields_none_global_on(self):
        """When both metadata fields are None but global is on, should still return True."""
        litellm.turn_off_message_logging = True
        details = _make_model_call_details(
            metadata=None,
            litellm_metadata=None,
        )
        assert should_redact_message_logging(details) is True


class TestPerformRedaction:
    def test_redacts_standard_logging_and_responses_api_dicts(self):
        details = {
            "messages": [{"role": "user", "content": "sensitive input"}],
            "prompt": "sensitive prompt",
            "input": "sensitive input",
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive input"}],
                "response": {
                    "output": [
                        {"text": "top-level text"},
                        {"content": [{"text": "nested text"}]},
                        {"type": "reasoning", "summary": [{"text": "reasoning"}]},
                    ],
                    "usage": {"total_tokens": 1},
                },
            },
        }
        result = {
            "output": [
                {"text": "top-level result"},
                {"content": [{"text": "nested result"}]},
                {"type": "reasoning", "summary": [{"text": "reasoning result"}]},
            ],
            "usage": {"total_tokens": 1},
        }

        redacted = perform_redaction(details, result)

        assert details["messages"] == [{"role": "user", "content": "redacted-by-litellm"}]
        assert details["prompt"] == ""
        assert details["input"] == ""

        logged_response = details["standard_logging_object"]["response"]
        assert logged_response["usage"] == {"total_tokens": 1}
        assert logged_response["output"][0]["text"] == "redacted-by-litellm"
        assert logged_response["output"][1]["content"][0]["text"] == ("redacted-by-litellm")
        assert logged_response["output"][2]["summary"][0]["text"] == ("redacted-by-litellm")

        assert redacted["usage"] == {"total_tokens": 1}
        assert redacted["output"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"
        assert redacted["output"][2]["summary"][0]["text"] == "redacted-by-litellm"
        assert result["output"][0]["text"] == "top-level result"

    def test_redacts_model_response_dict_choices(self):
        result = {
            "choices": [
                {
                    "message": {
                        "content": "message content",
                        "reasoning_content": "message reasoning",
                        "thinking_blocks": ["thinking"],
                        "audio": {"data": "audio"},
                    }
                },
                {
                    "delta": {
                        "content": "delta content",
                        "reasoning_content": "delta reasoning",
                        "thinking_blocks": ["delta thinking"],
                        "audio": {"data": "audio"},
                    }
                },
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = redacted["choices"][1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_standard_logging_model_response_dict_choices(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "message content",
                                "reasoning_content": "message reasoning",
                                "thinking_blocks": ["thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                        {
                            "delta": {
                                "content": "delta content",
                                "reasoning_content": "delta reasoning",
                                "thinking_blocks": ["delta thinking"],
                                "audio": {"data": "audio"},
                            }
                        },
                    ]
                }
            }
        }

        perform_redaction(details, None)

        choices = details["standard_logging_object"]["response"]["choices"]
        message = choices[0]["message"]
        assert message["content"] == "redacted-by-litellm"
        assert message["reasoning_content"] == "redacted-by-litellm"
        assert message["thinking_blocks"] is None
        assert message["audio"] is None

        delta = choices[1]["delta"]
        assert delta["content"] == "redacted-by-litellm"
        assert delta["reasoning_content"] == "redacted-by-litellm"
        assert delta["thinking_blocks"] is None
        assert delta["audio"] is None

    def test_redacts_text_completion_choices_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "object": "text_completion",
                    "choices": [
                        {"text": " Paris.", "finish_reason": "stop", "index": 0},
                        {"text": "\n\nBlue", "finish_reason": "length", "index": 1},
                    ],
                }
            }
        }

        perform_redaction(details, None)

        assert details["standard_logging_object"]["response"]["choices"] == [
            {"text": "redacted-by-litellm", "finish_reason": "stop", "index": 0},
            {"text": "redacted-by-litellm", "finish_reason": "length", "index": 1},
        ]

    def test_redacts_object_choices_inside_model_response_dict(self):
        result = {
            "choices": [
                litellm.Choices(
                    message=litellm.Message(
                        content="message content",
                        role="assistant",
                        reasoning_content="message reasoning",
                    )
                )
            ]
        }

        redacted = perform_redaction({}, result)

        choice = redacted["choices"][0]
        assert choice.message.content == "redacted-by-litellm"
        assert choice.message.reasoning_content == "redacted-by-litellm"

    def test_redacts_a_chat_refusal_like_the_content_beside_it(self):
        """A refusal repeats what the caller asked for, so a redacted reply keeps none of it, also where LiteLLM moved
        it into the message's provider_specific_fields."""
        from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items

        nested: Final = {
            "role": "assistant",
            "content": None,
            "provider_specific_fields": {"refusal": "nested refusal"},
        }
        result: Final = {
            "choices": [
                {"message": {"role": "assistant", "content": None, "refusal": "message refusal"}},
                {"delta": {"refusal": "delta refusal"}},
                {"message": nested},
                litellm.Choices(message=litellm.Message(content=None, role="assistant", refusal="object refusal")),
                litellm.utils.StreamingChoices(delta=litellm.utils.Delta(refusal="object delta refusal")),
            ]
        }

        choices: Final = stream_item_items(perform_redaction({}, result), "choices")
        holders: Final = (
            stream_item_field(choices[0], "message"),
            stream_item_field(choices[1], "delta"),
            stream_item_field(stream_item_field(choices[2], "message"), "provider_specific_fields"),
            stream_item_field(choices[3], "message"),
            stream_item_field(choices[4], "delta"),
        )
        assert [stream_item_field(holder, "refusal") for holder in holders] == ["redacted-by-litellm"] * 5
        assert stream_item_field(holders[0], "content") is None

    def test_redacts_the_reasoning_a_provider_reply_keeps_in_provider_specific_fields(self):
        """LiteLLM copies a provider message's `reasoning` and `thinking_blocks` into its provider_specific_fields."""
        from litellm.litellm_core_utils.llm_response_utils.convert_dict_to_response import (
            convert_to_model_response_object,
        )

        thinking: Final = [{"type": "thinking", "thinking": "secret thinking", "signature": "sig"}]
        message: Final = {"role": "assistant", "content": "answer", "reasoning": "secret reasoning"}
        choice: Final = {"index": 0, "finish_reason": "stop", "message": {**message, "thinking_blocks": thinking}}
        reply: Final = convert_to_model_response_object(
            response_object={"id": "chatcmpl-1", "choices": [choice]},
            model_response_object=litellm.ModelResponse(),
        )
        kept: Final = reply.model_dump_json()
        assert "secret reasoning" in kept and "secret thinking" in kept, "the control: LiteLLM keeps both"

        assert "secret" not in perform_redaction({}, reply).model_dump_json()

    def test_redacts_tool_call_arguments_in_model_response_dict(self):
        """Assistant tool call arguments must not leak when redaction is on."""
        result = {
            "choices": [
                {
                    "message": {
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                        "function_call": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        message = redacted["choices"][0]["message"]
        assert message["content"] is None
        tool_call = message["tool_calls"][0]
        assert tool_call["function"]["arguments"] == "redacted-by-litellm"
        assert tool_call["function"]["name"] == "get_weather"
        assert message["function_call"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_streaming_delta_dict(self):
        result = {
            "choices": [
                {
                    "delta": {
                        "content": None,
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    }
                }
            ]
        }

        redacted = perform_redaction({}, result)

        delta = redacted["choices"][0]["delta"]
        assert delta["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_on_model_response_object(self):
        result = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "sensitive-city"}',
                                },
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_call = redacted.choices[0].message.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"
        assert tool_call.function.name == "get_weather"
        assert result.choices[0].message.tool_calls[0].function.arguments == ('{"city": "sensitive-city"}')

    def test_redacts_tool_call_arguments_on_streaming_response_object(self):
        """Reproduces the Stream=True path where tool calls arrive as deltas."""
        streaming_choice = litellm.utils.StreamingChoices(
            delta=litellm.utils.Delta(
                content=None,
                role="assistant",
                tool_calls=[
                    {
                        "index": 0,
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "sensitive-city"}',
                        },
                    }
                ],
            )
        )
        streaming_response = SimpleNamespace(choices=[streaming_choice])
        details = {
            "stream": True,
            "complete_streaming_response": streaming_response,
        }

        perform_redaction(details, None)

        tool_call = streaming_response.choices[0].delta.tool_calls[0]
        assert tool_call.function.arguments == "redacted-by-litellm"

    def test_redacts_tool_call_arguments_in_standard_logging_object(self):
        details = {
            "standard_logging_object": {
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "get_weather",
                                            "arguments": '{"city": "sensitive-city"}',
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                }
            }
        }

        perform_redaction(details, None)

        message = details["standard_logging_object"]["response"]["choices"][0]["message"]
        assert message["tool_calls"][0]["function"]["arguments"] == "redacted-by-litellm"

    def test_redacts_responses_api_function_call_arguments_dict(self):
        result = {
            "output": [
                {
                    "type": "function_call",
                    "name": "get_weather",
                    "arguments": '{"city": "sensitive-city"}',
                    "call_id": "call_1",
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["arguments"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "get_weather"

    def test_redacts_responses_api_custom_tool_call_input_dict(self):
        result = {
            "output": [
                {"type": "custom_tool_call", "name": "grep", "input": "-r secret-token", "call_id": "call_1"},
                {"type": "function_call", "name": "get_weather", "input": "not-a-custom-input", "call_id": "call_2"},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["input"] == "redacted-by-litellm"
        assert redacted["output"][0]["name"] == "grep"
        assert redacted["output"][1] == {"type": "function_call", "name": "get_weather", "call_id": "call_2"}

    def test_redacts_responses_api_refusal_parts_dict(self):
        result = {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [
                        {"type": "refusal", "refusal": "I cannot share the secret"},
                        {"type": "output_text", "text": "ok"},
                    ],
                }
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0]["content"][0]["refusal"] == "redacted-by-litellm"
        assert redacted["output"][0]["content"][0]["type"] == "refusal"
        assert redacted["output"][0]["content"][1]["text"] == "redacted-by-litellm"

    def test_redacts_every_tool_call_in_multi_element_list(self):
        result = litellm.ModelResponse(
            id="resp-multi",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            },
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "get_time", "arguments": '{"tz": "b"}'},
                            },
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        tool_calls = redacted.choices[0].message.tool_calls
        assert tool_calls[0].function.arguments == "redacted-by-litellm"
        assert tool_calls[1].function.arguments == "redacted-by-litellm"

    def test_preserves_none_content_on_tool_call_only_message(self):
        result = litellm.ModelResponse(
            id="resp-none",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content=None,
                        role="assistant",
                        tool_calls=[
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "get_weather", "arguments": '{"city": "a"}'},
                            }
                        ],
                    )
                )
            ],
            model="gpt-4o",
        )

        redacted = perform_redaction({}, result)

        assert redacted.choices[0].message.content is None

    def test_redacts_responses_api_function_call_arguments(self):
        output_item: Final = {
            "type": "function_call",
            "name": "get_weather",
            "arguments": '{"city": "sensitive-city"}',
            "call_id": "call_1",
        }

        redacted: Final = redacted_response_copy({"output": [output_item]})

        assert redacted["output"] == [{**output_item, "arguments": "redacted-by-litellm"}]

    def test_redacts_responses_api_custom_tool_call_input(self):
        output_item: Final = {
            "type": "custom_tool_call",
            "name": "grep",
            "input": "-r secret-token",
            "call_id": "call_1",
        }

        redacted: Final = redacted_response_copy({"output": [output_item]})

        assert redacted["output"] == [{**output_item, "input": "redacted-by-litellm"}]

    def test_redacts_responses_api_refusal_parts(self):
        output_item: Final = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "refusal", "refusal": "I cannot share the secret"}],
        }

        redacted: Final = redacted_response_copy({"output": [output_item]})

        assert redacted["output"][0]["content"] == [{"type": "refusal", "refusal": "redacted-by-litellm"}]

    def test_output_items_without_a_redaction_rule_keep_only_their_naming_fields(self):
        """An item or part type the redactor has no rule for keeps only the fields that name it."""
        output: Final = [
            {
                "type": "mcp_call",
                "id": "mcp_1",
                "name": "lookup",
                "server_label": "docs",
                "arguments": "secret",
                "status": {"detail": "secret"},
            },
            {"type": "message", "role": "assistant", "content": [{"type": "output_audio", "transcript": "secret"}]},
        ]

        redacted: Final = perform_redaction({}, {"output": output})

        assert redacted["output"] == [
            {"type": "mcp_call", "id": "mcp_1", "name": "lookup", "server_label": "docs"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_audio"}]},
        ]

    def test_object_output_items_that_are_not_models_are_replaced_by_the_marker(self):
        output_item: Final = SimpleNamespace(type="message", role="assistant", text="secret")

        redacted: Final = redacted_response_copy(SimpleNamespace(output=[output_item]))

        assert redacted.output == ["redacted-by-litellm"]

    def test_preserves_none_text_in_responses_output_and_leaves_the_input_alone(self):
        none_item: Final = {"type": "message", "text": None, "content": [{"type": "output_text", "text": None}]}
        real_item: Final = {"type": "message", "text": "real", "content": [{"type": "output_text", "text": "part"}]}
        original: Final = copy.deepcopy([none_item, real_item])

        redacted: Final = perform_redaction({}, {"output": [none_item, real_item]})

        assert redacted["output"] == [
            none_item,
            {
                "type": "message",
                "text": "redacted-by-litellm",
                "content": [{"type": "output_text", "text": "redacted-by-litellm"}],
            },
        ]
        assert [none_item, real_item] == original

    def test_redacts_string_response_output_items(self):
        result = {
            "output": [
                "non-dict output item",
                {"content": [{"text": "nested result"}]},
            ]
        }

        redacted = perform_redaction({}, result)

        assert redacted["output"][0] == "redacted-by-litellm"
        assert result["output"][0] == "non-dict output item"
        assert redacted["output"][1]["content"][0]["text"] == "redacted-by-litellm"

    @pytest.mark.parametrize("output", ["string output secret", {"text": "object output secret"}])
    def test_non_list_responses_output_is_replaced_by_the_marker(self, output: object):
        assert perform_redaction({}, {"output": output})["output"] == "redacted-by-litellm"

    def test_non_list_message_content_is_replaced_by_the_marker(self):
        redacted: Final = perform_redaction({}, {"output": [{"type": "message", "content": "content secret"}]})

        assert redacted["output"] == [{"type": "message", "content": "redacted-by-litellm"}]

    def test_redacts_responses_api_response_object(self):
        response = mock_responses_api_response("sensitive output")

        redacted = perform_redaction({}, response)

        assert redacted.output[0].content[0].text == "redacted-by-litellm"
        assert response.output[0].content[0].text == "sensitive output"

    @pytest.mark.parametrize(
        "redact",
        [lambda response: perform_redaction({}, response), redacted_response_copy],
        ids=["perform_redaction", "streaming_response_copy"],
    )
    def test_redacts_dict_items_inside_responses_api_response_object(self, redact):
        message: Final = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "sensitive output"}],
        }
        function_call: Final = {
            "type": "function_call",
            "name": "get_weather",
            "arguments": '{"city": "sensitive-city"}',
        }
        typed_part: Final = ResponseOutputText(type="output_text", text="sensitive typed output", annotations=[])
        typed_summary: Final = Summary(type="summary_text", text="sensitive reasoning")
        response: Final = ResponsesAPIResponse.model_construct(
            id="resp_dicts",
            created_at=1,
            output=[
                message,
                function_call,
                {"type": "message", "role": "assistant", "content": [typed_part]},
                {"type": "reasoning", "id": "rs_1", "summary": [typed_summary]},
            ],
        )

        redacted: Final = redact(response)

        assert redacted.output[0]["content"][0]["text"] == "redacted-by-litellm"
        assert redacted.output[1]["arguments"] == "redacted-by-litellm"
        assert redacted.output[1]["name"] == "get_weather"
        assert redacted.output[2]["content"][0].text == "redacted-by-litellm"
        assert redacted.output[3]["summary"][0].text == "redacted-by-litellm"
        assert message["content"][0]["text"] == "sensitive output"
        assert typed_part.text == "sensitive typed output"
        assert typed_summary.text == "sensitive reasoning"

    def test_redacts_vertex_provider_metadata_in_standard_logging_response(self):
        details = {
            "standard_logging_object": {
                "messages": [{"role": "user", "content": "sensitive prompt"}],
                "response": {
                    "choices": [
                        {
                            "message": {
                                "content": "sensitive answer",
                                "role": "assistant",
                            }
                        }
                    ],
                    "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                    "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                },
            }
        }

        perform_redaction(details, None)

        response = details["standard_logging_object"]["response"]
        assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
        assert response["vertex_ai_grounding_metadata"] == []
        assert response["vertex_ai_url_context_metadata"] == []

    def test_redacts_vertex_provider_metadata_on_streaming_model_response(self):
        response = litellm.ModelResponse(
            id="resp-1",
            choices=[
                litellm.Choices(
                    message=litellm.Message(
                        content="sensitive answer",
                        role="assistant",
                    )
                )
            ],
            model="gemini-2.5-flash",
        )
        setattr(
            response,
            "vertex_ai_grounding_metadata",
            [{"webSearchQueries": ["sensitive search term"]}],
        )
        response._hidden_params["vertex_ai_grounding_metadata"] = [{"webSearchQueries": ["sensitive search term"]}]

        details = {
            "stream": True,
            "complete_streaming_response": response,
        }

        perform_redaction(details, response)

        assert response.choices[0].message.content == "redacted-by-litellm"
        assert getattr(response, "vertex_ai_grounding_metadata") == []
        assert "vertex_ai_grounding_metadata" not in response._hidden_params

    def test_redacts_vertex_provider_metadata_from_metadata_hidden_params(self):
        """Streaming success_handler copies _hidden_params into metadata before redaction."""
        details = {
            "stream": True,
            "litellm_params": {
                "metadata": {
                    "hidden_params": {
                        "response_cost": 0.01,
                        "vertex_ai_grounding_metadata": [{"webSearchQueries": ["sensitive search term"]}],
                        "vertex_ai_url_context_metadata": [{"urlMetadata": [{"retrievedUrl": "https://example.com"}]}],
                        "vertex_ai_safety_ratings": [{"category": "HARM"}],
                        "vertex_ai_citation_metadata": [{"citations": ["source"]}],
                    }
                }
            },
        }

        perform_redaction(details, None)

        hidden_params = details["litellm_params"]["metadata"]["hidden_params"]
        assert hidden_params["response_cost"] == 0.01
        assert "vertex_ai_grounding_metadata" not in hidden_params
        assert "vertex_ai_url_context_metadata" not in hidden_params
        assert "vertex_ai_safety_ratings" not in hidden_params
        assert "vertex_ai_citation_metadata" not in hidden_params

    def test_redact_async_complete_streaming_response(self):
        """Test that async_complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["async_complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_redact_complete_streaming_response(self):
        """Test that complete_streaming_response is properly redacted."""
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None)

        redacted_response = model_call_details["complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"

    def test_streaming_responses_untouched_when_disabled(self):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        model_call_details = {
            "messages": [{"role": "user", "content": "hi"}],
            "prompt": "hi",
            "input": "hi",
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }

        perform_redaction(model_call_details, result=None, redact_streaming_responses=False)

        assert response_obj.choices[0].message.content == "secret content"

    def test_unredactable_result_is_not_deepcopied(self):
        """A result shape no branch can redact must not be deepcopied.

        Binary/HTTP response bodies (batch output, file content, audio) hold an
        unpicklable ``_thread.lock``. Copying one raises TypeError inside
        ``Logging.success_handler``, which aborts the handler body at the redaction call so
        everything after it is skipped. The copy is also pointless: an unrecognized shape
        returns the placeholder and the copy is discarded.

        The lock is the assertion. If a deepcopy is ever reintroduced ahead of the type
        check, this raises instead of returning.
        """

        class _BinaryResponseBody:
            def __init__(self) -> None:
                self.text = "batch output bytes"
                self._client_lock = threading.Lock()

        body = _BinaryResponseBody()

        redacted = perform_redaction({"litellm_params": {}}, body)

        assert redacted == {"text": "redacted-by-litellm"}

    def test_recognized_shapes_still_redact_a_copy(self):
        """The type gate must not change behaviour for shapes that were already handled."""
        original = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )

        redacted = perform_redaction({"litellm_params": {}}, original)

        assert redacted.choices[0].message.content == "redacted-by-litellm"
        assert original.choices[0].message.content == "secret content"

        embedding = litellm.EmbeddingResponse(data=[{"embedding": [1.0, 2.0]}])
        assert perform_redaction({"litellm_params": {}}, embedding).data == []

        as_dict = {"choices": [{"message": {"role": "assistant", "content": "secret content"}}]}
        assert (
            perform_redaction({"litellm_params": {}}, as_dict)["choices"][0]["message"]["content"]
            == "redacted-by-litellm"
        )


class TestRedactStreamingResponsesForCustomLogger:
    def _model_call_details(self):
        response_obj = litellm.ModelResponse(
            choices=[litellm.Choices(message=litellm.Message(content="secret content", role="assistant"))]
        )
        return {
            "stream": True,
            "async_complete_streaming_response": response_obj,
        }, response_obj

    def test_opted_out_logger_gets_redacted_copy(self):
        model_call_details, response_obj = self._model_call_details()
        opted_out_logger = CustomLogger(message_logging=False)

        redacted_details = redact_streaming_responses_for_custom_logger(
            model_call_details=model_call_details, custom_logger=opted_out_logger
        )

        redacted_response = redacted_details["async_complete_streaming_response"]
        assert redacted_response.choices[0].message.content == "redacted-by-litellm"
        assert response_obj.choices[0].message.content == "secret content"
        assert model_call_details["async_complete_streaming_response"] is response_obj

    def test_compliant_logger_gets_shared_response(self):
        model_call_details, response_obj = self._model_call_details()
        compliant_logger = CustomLogger()

        result_details = redact_streaming_responses_for_custom_logger(
            model_call_details=model_call_details, custom_logger=compliant_logger
        )

        assert result_details is model_call_details
        assert response_obj.choices[0].message.content == "secret content"


@pytest.mark.parametrize("callback_only", [False, True])
def test_classifier_audit_redaction_removes_both_fields_and_source_carrier(callback_only: bool) -> None:
    audit: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
    }
    standard_payload: Final = {
        **audit,
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    details: Final = {
        "standard_logging_object": standard_payload,
        "litellm_params": {
            "proxy_server_request": {"body": {}, "originating_request_masked": audit["originating_request_masked"]}
        },
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if callback_only:
        redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(details)
        assert "classifier_input" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["standard_logging_object"]
        assert "originating_request_masked" not in redacted["litellm_params"]["proxy_server_request"]
        assert details["standard_logging_object"]["classifier_input"] == audit["classifier_input"]
        assert (
            details["litellm_params"]["proxy_server_request"]["originating_request_masked"]
            == audit["originating_request_masked"]
        )
    else:
        perform_redaction(details, result=None)
        assert "classifier_input" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["standard_logging_object"]
        assert "originating_request_masked" not in details["litellm_params"]["proxy_server_request"]

    assert standard_payload["classifier_input"] == audit["classifier_input"]
    assert standard_payload["originating_request_masked"] == audit["originating_request_masked"]
    assert standard_payload["messages"][0]["content"] == "private prompt"
    assert standard_payload["response"]["choices"][0]["message"]["content"] == "private answer"


@pytest.mark.parametrize("excluded", [False, True])
def test_classifier_callback_redaction_preserves_exclusions(monkeypatch: pytest.MonkeyPatch, excluded: bool) -> None:
    monkeypatch.setattr(
        litellm, "standard_logging_payload_excluded_fields", ["messages", "response"] if excluded else []
    )
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "originating_request_masked": {"input": "private source"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    redacted: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )
    stored: Final = redacted["standard_logging_object"]
    assert "classifier_input" not in stored
    assert "originating_request_masked" not in stored
    assert stored["model"] == "classifier"
    assert ("messages" not in stored) is excluded
    assert ("response" not in stored) is excluded
    if not excluded:
        assert stored["messages"][0]["content"] == "redacted-by-litellm"
        assert stored["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"

    failure_payload: Final = redacted_standard_logging_payload(payload)
    assert "classifier_input" not in failure_payload
    assert "originating_request_masked" not in failure_payload
    assert failure_payload["messages"][0]["content"] == "redacted-by-litellm"
    assert failure_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert payload["classifier_input"] == {"system": "private rubric"}
    assert payload["response"]["choices"][0]["message"]["content"] == "private answer"


class _SelfRedactingLogger(CustomLogger):
    def redacts_messages_itself(self) -> bool:
        return True


@pytest.mark.parametrize("logger", [CustomLogger(), _SelfRedactingLogger()], ids=["default", "redacts_itself"])
def test_field_exclusion_alone_leaves_messages_and_responses_intact(
    monkeypatch: pytest.MonkeyPatch, logger: CustomLogger
) -> None:
    monkeypatch.setattr(litellm, "standard_logging_payload_excluded_fields", ["model"])
    payload: Final = {
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
        "model": "classifier",
    }
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert stored == {"messages": payload["messages"], "response": payload["response"]}


def test_a_callback_that_redacts_itself_keeps_its_messages_but_not_the_classifier_audit() -> None:
    payload: Final = {
        "classifier_input": {"system": "private rubric"},
        "messages": [{"role": "user", "content": "private prompt"}],
        "response": {"choices": [{"message": {"content": "private answer"}}]},
    }
    logger: Final = _SelfRedactingLogger()
    logger.turn_off_message_logging = True
    stored: Final = logger.redact_standard_logging_payload_from_model_call_details(
        {"standard_logging_object": payload}
    )["standard_logging_object"]
    assert "classifier_input" not in stored
    assert stored["messages"] == payload["messages"]
    assert stored["response"] == payload["response"]


def test_perform_redaction_drops_the_served_output_texts_from_the_callback_kwargs() -> None:
    from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY

    details: Final = {"litellm_params": {}, SERVED_OUTPUT_TEXTS_KEY: ("Card: <CREDIT_CARD>",)}
    perform_redaction(details, None)
    assert SERVED_OUTPUT_TEXTS_KEY not in details


@pytest.mark.parametrize("callback_only", (False, True))
@pytest.mark.parametrize("with_standard_payload", (False, True))
def test_baseline_snapshots_are_redacted_without_mutating_request_state(
    callback_only: bool, with_standard_payload: bool
) -> None:
    snapshot: Final[Mapping[str, JsonValue]] = MappingProxyType({"system": "private system"})
    route: Final = BaselineRouteStamp("router", "baseline", "deployment", snapshot)
    metadata: Final = {"_autorouter_baseline_route": route, "session_id": "session"}
    params: Final = {"metadata": metadata, "litellm_metadata": metadata}
    details: Final = {
        "litellm_params": params,
        **({"standard_logging_object": {"model": "model"}} if with_standard_payload else {}),
    }
    logger: Final = CustomLogger()
    logger.turn_off_message_logging = True
    if not callback_only:
        perform_redaction(details, None)
    redacted: Final = (
        logger.redact_standard_logging_payload_from_model_call_details(details) if callback_only else details
    )
    expected: Final = BaselineRouteStamp(route.router_name, route.baseline_model, route.baseline_deployment_id)
    assert redacted["litellm_params"] == {
        key: {"_autorouter_baseline_route": expected, "session_id": "session"}
        for key in ("metadata", "litellm_metadata")
    }
    assert route.request_parameters is snapshot
    assert params["metadata"]["_autorouter_baseline_route"] is route
    assert params["litellm_metadata"]["_autorouter_baseline_route"] is route
    if callback_only:
        assert details["litellm_params"] is params


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest_asyncio.fixture(loop_scope="function")
async def drain_logging_worker(isolate_litellm_state: None) -> AsyncIterator[None]:
    yield
    await asyncio.wait_for(GLOBAL_LOGGING_WORKER.flush(), timeout=LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS)


LOGGING_WORKER_DRAIN_TIMEOUT_SECONDS: Final = LOGGING_WORKER_MAX_TIME_PER_COROUTINE + 5.0


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm state to the true defaults captured at conftest import time,
    then restores after the test. This prevents module-level mutations (e.g.
    `litellm.num_retries = 3` at the top of test_langfuse_e2e_test.py) from
    leaking across tests within the same xdist worker.
    """
    from litellm.litellm_core_utils import litellm_logging as ll_logging
    from litellm.proxy.management_helpers import audit_logs as ll_audit_logs

    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])
    yield
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    ll_logging._in_memory_loggers.clear()
    ll_audit_logs._audit_log_callback_cache.clear()
    for attr in _LIST_ATTRS:
        if attr in _DEFAULTS:
            default = _DEFAULTS[attr]
            setattr(litellm, attr, default.copy() if isinstance(default, list) else default)
    for attr in _SCALAR_ATTRS:
        if attr in _DEFAULTS:
            setattr(litellm, attr, _DEFAULTS[attr])


_LIST_ATTRS = (
    "callbacks",
    "success_callback",
    "failure_callback",
    "_async_success_callback",
    "_async_failure_callback",
    "service_callback",
    "pre_call_rules",
    "post_call_rules",
)

_SCALAR_ATTRS = (
    "set_verbose",
    "cache",
    "num_retries",
    "num_retries_per_request",
    "turn_off_message_logging",
    "redact_messages_in_exceptions",
    "redact_user_api_key_info",
    "s3_callback_params",
    "s3_audit_callback_params",
    "datadog_params",
    "vector_store_registry",
)

_DEFAULTS: dict = {}


@pytest.fixture(scope="module")
def setup_and_teardown():
    """
    Module-scoped setup. Reloads litellm only in single-process mode
    (skipped under xdist to avoid cross-worker interference).
    """
    import litellm

    worker_id = os.environ.get("PYTEST_XDIST_WORKER", None)
    if worker_id is None:
        importlib.reload(litellm)
        try:
            if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
                import litellm.proxy.proxy_server

                importlib.reload(litellm.proxy.proxy_server)
        except Exception:
            pass
        if hasattr(litellm, "in_memory_llm_clients_cache"):
            litellm.in_memory_llm_clients_cache.flush_cache()
    yield


class TestCustomLogger(CustomLogger):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.logged_standard_logging_payload: Optional[StandardLoggingPayload] = None
        self.response_obj: Optional[Union[ModelResponse, TextCompletionResponse, ResponsesAPIResponse]] = None

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        standard_logging_payload = kwargs.get("standard_logging_object", None)
        self.logged_standard_logging_payload = standard_logging_payload
        self.response_obj = response_obj


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_global_redaction_on():
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_on(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.parametrize(
    "dynamic_turn_off, expect_redacted",
    [(True, True), (False, False)],
)
@pytest.mark.asyncio
async def test_dynamic_turn_off_message_logging_overrides_global_off(dynamic_turn_off, expect_redacted):
    litellm.turn_off_message_logging = False
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]
    await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        turn_off_message_logging=dynamic_turn_off,
        mock_response="hello",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    expected_response_content = "redacted-by-litellm" if expect_redacted else "hello"
    expected_message_content = "redacted-by-litellm" if expect_redacted else "hi"
    assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == expected_response_content
    assert standard_logging_payload["messages"][0]["content"] == expected_message_content


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_custom_logger_streaming():
    """Test redaction of responses for custom logger callbacks"""
    from litellm.litellm_core_utils.litellm_logging import Logging

    class LoggingWithoutSyncSuccessHandler(Logging):
        def success_handler(self, result=None, start_time=None, end_time=None, cache_hit=None, **kwargs):
            pass

    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()

    try:
        litellm_logging_obj = LoggingWithoutSyncSuccessHandler(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            call_type="acompletion",
            litellm_call_id="1234",
            start_time=datetime.now(),
            function_id="1234",
            dynamic_async_success_callbacks=[test_custom_logger],
        )

        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
            litellm_logging_obj=litellm_logging_obj,
        )

        # Consume the stream to trigger logging
        chunks = []
        async for chunk in response:
            chunks.append(chunk)

        await asyncio.sleep(1)
        async_complete_streaming_response = test_custom_logger.response_obj
        assert async_complete_streaming_response is not None
        assert async_complete_streaming_response.choices[0].message.content == "redacted-by-litellm"
    finally:
        litellm.turn_off_message_logging = False


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_streaming_redaction_scoped_to_opted_out_logger():
    """One logger opting out of message logging must not blank the response for other loggers"""
    litellm.turn_off_message_logging = False
    opted_out_logger = TestCustomLogger(message_logging=False)
    compliant_logger = TestCustomLogger()
    litellm.callbacks = [opted_out_logger, compliant_logger]

    try:
        response = await litellm.acompletion(
            model="gpt-5-mini",
            messages=[{"role": "user", "content": "hi"}],
            mock_response="hello",
            stream=True,
        )
        async for _ in response:
            pass

        await asyncio.sleep(1)
        assert opted_out_logger.response_obj is not None
        assert opted_out_logger.response_obj.choices[0].message.content == "redacted-by-litellm"
        assert compliant_logger.response_obj is not None
        assert compliant_logger.response_obj.choices[0].message.content == "hello"
    finally:
        litellm.callbacks = []


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The response is now the full ResponsesAPIResponse object with transformed usage
    assert isinstance(standard_logging_payload["response"], dict)
    assert "usage" in standard_logging_payload["response"]
    # Check that usage has been transformed to chat completion format
    assert "prompt_tokens" in standard_logging_payload["response"]["usage"]
    assert "completion_tokens" in standard_logging_payload["response"]["usage"]

    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that output content is redacted
    assert "output" in standard_logging_payload["response"]
    output_items = standard_logging_payload["response"]["output"]
    for output_item in output_items:
        if "content" in output_item and isinstance(output_item["content"], list):
            for content_item in output_item["content"]:
                if "text" in content_item:
                    assert content_item["text"] == "redacted-by-litellm", (
                        f"Expected redacted text but got: {content_item['text']}"
                    )
    assert "This is a test response" not in json.dumps(standard_logging_payload)
    print(
        "logged standard logging payload for ResponsesAPIResponse",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_stream():
    """Test redaction with ResponsesAPIResponse format"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger(turn_off_message_logging=True)
    litellm.callbacks = [test_custom_logger]

    mocked_response_payload = mock_responses_api_response("This is a test response").model_dump()

    async def mock_post(self, url, headers, timeout, stream=False, **kwargs):
        stream_content = (
            "data: "
            + json.dumps(
                {
                    "type": "response.completed",
                    "response": mocked_response_payload,
                }
            )
            + "\n\ndata: [DONE]\n\n"
        )
        return httpx.Response(
            status_code=200,
            content=stream_content,
            request=httpx.Request("POST", url),
        )

    with patch(
        "litellm.llms.custom_httpx.http_handler.AsyncHTTPHandler.post",
        new=mock_post,
    ):
        response = await litellm.aresponses(
            model="gpt-5-mini",
            input="hi",
            stream=True,
        )

    # Consume the stream
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    # Wait for async success callback to fire (streaming logs run via asyncio.create_task)
    await asyncio.sleep(0.5)  # Let event loop schedule the create_task'd success handler
    for _ in range(100):  # Up to 10 seconds total
        if test_custom_logger.logged_standard_logging_payload is not None:
            break
        await asyncio.sleep(0.1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify redaction in ResponsesAPIResponse format
    # The streaming response is in ModelResponse format (choices), not ResponsesAPIResponse format (output)
    assert isinstance(standard_logging_payload["response"], dict)
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"

    # Verify that response content is redacted (ModelResponse format)
    if "choices" in standard_logging_payload["response"]:
        # ModelResponse format
        assert standard_logging_payload["response"]["choices"][0]["message"]["content"] == "redacted-by-litellm"
    elif "output" in standard_logging_payload["response"]:
        # ResponsesAPIResponse format
        output_items = standard_logging_payload["response"]["output"]
        for output_item in output_items:
            if "content" in output_item and isinstance(output_item["content"], list):
                for content_item in output_item["content"]:
                    if "text" in content_item:
                        assert content_item["text"] == "redacted-by-litellm", (
                            f"Expected redacted text but got: {content_item['text']}"
                        )
    print(
        "logged standard logging payload for ResponsesAPIResponse stream",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_responses_api_with_reasoning_summary():
    """Test that reasoning summary in ResponsesAPIResponse output is properly redacted"""
    import litellm
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    response = litellm.ResponsesAPIResponse(
        id="resp_123",
        created_at=1234567890,
        output=[
            {
                "type": "reasoning",
                "id": "rs_123",
                "summary": [
                    {
                        "type": "summary_text",
                        "text": "This is a detailed reasoning summary that should be redacted",
                    }
                ],
            },
            {
                "type": "message",
                "id": "msg_123",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": "This is the actual message content",
                        "annotations": [],
                    }
                ],
            },
        ],
        reasoning={"effort": "low", "summary": "auto"},
    )

    model_call_details = {
        "messages": [{"role": "user", "content": "test"}],
        "prompt": "test prompt",
        "input": "test input",
    }

    redacted_result = perform_redaction(model_call_details, response)

    assert isinstance(redacted_result, litellm.ResponsesAPIResponse), (
        "Redaction should preserve the ResponsesAPIResponse type"
    )

    reasoning_item = redacted_result.output[0]
    assert reasoning_item.summary[0].text == "redacted-by-litellm", "Reasoning summary text should be redacted"

    message_item = redacted_result.output[1]
    assert message_item.content[0].text == "redacted-by-litellm", "Message content text should be redacted"

    assert redacted_result.reasoning is None, "Top-level reasoning field should be None"

    assert model_call_details["messages"][0]["content"] == "redacted-by-litellm", "Input messages should be redacted"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_coroutine_objects():
    """Test that redaction handles coroutine objects correctly without pickle errors"""
    from litellm.litellm_core_utils.redact_messages import perform_redaction

    # Test with a coroutine object (simulating streaming response)
    async def mock_async_generator():
        yield {"text": "test response"}

    coroutine = mock_async_generator()

    # This should not raise a pickle error
    result = perform_redaction({}, coroutine)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an async function
    async def mock_async_function():
        return "test"

    async_func = mock_async_function()
    result = perform_redaction({}, async_func)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __aiter__ method (async generator)
    class MockAsyncGenerator:
        def __aiter__(self):
            return self

        async def __anext__(self):
            raise StopAsyncIteration

    mock_gen = MockAsyncGenerator()
    result = perform_redaction({}, mock_gen)
    assert result == {"text": "redacted-by-litellm"}

    # Test with an object that has __anext__ method (async iterator)
    class MockAsyncIterator:
        def __anext__(self):
            raise StopAsyncIteration

    mock_iter = MockAsyncIterator()
    result = perform_redaction({}, mock_iter)
    assert result == {"text": "redacted-by-litellm"}


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_streaming_response():
    """Test that redaction works correctly with streaming responses that return coroutines"""
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # This simulates the scenario where a streaming response returns a coroutine
    # that would normally cause the pickle error
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="hello",
    )

    # Consume the stream to trigger logging
    chunks = []
    async for chunk in response:
        chunks.append(chunk)

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that redaction worked without pickle errors
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"
    print(
        "logged standard logging payload for streaming with coroutine handling",
        json.dumps(standard_logging_payload, indent=2),
    )


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_disable_redaction_header_responses_api():
    """
    Test that LiteLLM-Disable-Message-Redaction header works for Responses API.

    This test verifies the fix for the issue where the header wasn't respected
    because Responses API uses 'litellm_metadata' instead of 'metadata'.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # Pass the header via litellm_metadata (as the proxy does for Responses API)
    response = await litellm.aresponses(
        model="gpt-5-mini",
        input="hi",
        mock_response="This is a test response",
        litellm_metadata={"headers": {"litellm-disable-message-redaction": "true"}},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    # Verify that the direct SDK path still honors the explicit header.
    print(
        "logged standard logging payload for ResponsesAPI with disable header",
        json.dumps(standard_logging_payload, indent=2, default=str),
    )

    response = standard_logging_payload["response"]
    assert response["output"][0]["content"][0]["text"] == "This is a test response"
    assert standard_logging_payload["messages"][0]["content"] == "hi"


@pytest.mark.usefixtures("_vcr_outcome_gate", "drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
async def test_redaction_with_metadata_completion_api():
    """
    Test redaction behavior with metadata field for Completion API.

    This test verifies that get_metadata_variable_name_from_kwargs properly
    selects the appropriate metadata field for header detection.
    """
    litellm.turn_off_message_logging = True
    test_custom_logger = TestCustomLogger()
    litellm.callbacks = [test_custom_logger]

    # When metadata is passed, the system uses get_metadata_variable_name_from_kwargs
    # to determine which field to check. No headers means redaction should happen
    # based on the global setting (litellm.turn_off_message_logging = True)
    response = await litellm.acompletion(
        model="gpt-5-mini",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="hello",
        metadata={},
    )

    await asyncio.sleep(1)
    standard_logging_payload = test_custom_logger.logged_standard_logging_payload
    assert standard_logging_payload is not None

    print(
        "logged standard logging payload for Completion API with metadata",
        json.dumps(standard_logging_payload, indent=2),
    )

    # Verify the helper function works correctly - with get_metadata_variable_name_from_kwargs,
    # the system checks the appropriate field for headers
    response = standard_logging_payload["response"]
    assert response["choices"][0]["message"]["content"] == "redacted-by-litellm"
    assert standard_logging_payload["messages"][0]["content"] == "redacted-by-litellm"


@pytest.mark.parametrize("mode", ["perform_redaction", "custom_logger"])
def test_retried_request_body_is_redacted_when_message_logging_is_off(mode: str) -> None:
    secret: Final = "-".join(("prompt", "only", "the", "caller", "sent"))
    recovered: Final[list[dict[str, object]]] = [
        {
            "attempt": 1,
            "status_code": 400,
            "trigger": "thinking_strip",
            "error_type": "invalid_request_error",
            "error_message": f"provider echoed {secret}",
        }
    ]
    details: Final[dict[str, object]] = {
        "messages": [{"role": "user", "content": secret}],
        "retried_request_body": {"model": "claude-sonnet-5-5", "messages": [{"role": "user", "content": secret}]},
        "recovered_provider_errors": recovered,
        "standard_logging_object": {
            "messages": [{"role": "user", "content": secret}],
            "recovered_provider_errors": recovered,
        },
    }
    expected_recovered: Final = [{**recovered[0], "error_message": "redacted-by-litellm"}]

    if mode == "custom_logger":
        redact_message_input_output_from_custom_logger(
            litellm_logging_obj=SimpleNamespace(model_call_details=details),
            result=None,
            custom_logger=CustomLogger(message_logging=False),
        )
    else:
        perform_redaction(details, None, redact_streaming_responses=True)

    assert details["retried_request_body"] == "redacted-by-litellm"
    assert details["recovered_provider_errors"] == expected_recovered
    slo: Final = details["standard_logging_object"]
    assert isinstance(slo, Mapping)
    assert slo["recovered_provider_errors"] == expected_recovered
    assert secret not in json.dumps(details)


SECRET: Final = "secret-marker-7f3a"
_LOGGED_AT: Final = datetime(2027, 1, 1)


class _StandardLoggingRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged: tuple[object, ...] = ()

    def log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, kwargs.get("standard_logging_object"))

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.logged = (*self.logged, kwargs.get("standard_logging_object"))


async def _deliver_success(call_type: str, served: object, loggers: list[CustomLogger], *, sync: bool) -> None:
    from litellm.litellm_core_utils.litellm_logging import Logging

    logging_obj: Final = Logging(
        model="gpt-5.6",
        messages=[{"role": "user", "content": SECRET}],
        stream=False,
        call_type=call_type,
        start_time=_LOGGED_AT,
        litellm_call_id=call_type,
        function_id=call_type,
        dynamic_success_callbacks=loggers if sync else None,
        dynamic_async_success_callbacks=None if sync else loggers,
    )
    logging_obj.update_environment_variables(
        model="gpt-5.6",
        user=None,
        optional_params={},
        litellm_params={"litellm_call_id": call_type, "metadata": {}},
        custom_llm_provider="openai",
    )
    if sync:
        logging_obj.success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)
        return
    await logging_obj.async_success_handler(result=served, start_time=_LOGGED_AT, end_time=_LOGGED_AT)


def _responses_result_echoing_a_lazily_validated_allowed_tools_list() -> ResponsesAPIResponse:
    return ResponsesAPIResponse.model_validate(
        {
            **mock_responses_api_response(SECRET).model_dump(),
            "tool_choice": {"type": "allowed_tools", "mode": "auto", "tools": ["get_weather"]},
        }
    )


def _responses_result_nested_past_the_recursion_limit() -> ResponsesAPIResponse:
    nested: Final = reduce(lambda inner, _: {"next": inner}, range(sys.getrecursionlimit()), {})
    return ResponsesAPIResponse.model_validate({**mock_responses_api_response(SECRET).model_dump(), "metadata": nested})


def _chat_result_carrying(uncopyable: object) -> ModelResponse:
    served: Final = ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": SECRET}}],
        usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    )
    served._hidden_params = {**served._hidden_params, "session": uncopyable}
    return served


def _chat_result_carrying_a_mappingproxy() -> ModelResponse:
    return _chat_result_carrying(MappingProxyType({"id": "rt"}))


class _TextRefusingCopies(str):
    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise TypeError("this text refuses copying")


def _chat_result_with_an_extra_field_refusing_copies() -> ModelResponse:
    return ModelResponse(
        choices=[{"index": 0, "message": {"role": "assistant", "content": SECRET}}],
        usage={"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
        session=_TextRefusingCopies("rt"),
    )


@dataclass(frozen=True, slots=True)
class _RefusesCopying:
    refusal: type[Exception]

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise self.refusal("this value refuses copying")


def _chat_result_holding_a_response_that_points_back_at_itself() -> ModelResponse:
    looped: Final = ModelResponse()
    looped._hidden_params = {"response": looped}
    served: Final = _chat_result_carrying_a_mappingproxy()
    served._hidden_params = {**served._hidden_params, "looped": looped}
    return served


@pytest.mark.usefixtures("drain_logging_worker", "isolate_litellm_state", "setup_and_teardown")
@pytest.mark.asyncio
@pytest.mark.parametrize("sync", [pytest.param(True, id="sync"), pytest.param(False, id="async")])
@pytest.mark.parametrize(
    ("call_type", "build_served"),
    [
        pytest.param("aresponses", _responses_result_echoing_a_lazily_validated_allowed_tools_list, id="iterator"),
        pytest.param("acompletion", _chat_result_carrying_a_mappingproxy, id="mappingproxy"),
        pytest.param("acompletion", _chat_result_with_an_extra_field_refusing_copies, id="extra-field"),
        pytest.param("acompletion", _chat_result_holding_a_response_that_points_back_at_itself, id="cycle"),
        pytest.param("aresponses", _responses_result_nested_past_the_recursion_limit, id="too-deep"),
        *(
            pytest.param("acompletion", partial(_chat_result_carrying, _RefusesCopying(refusal)), id=refusal.__name__)
            for refusal in (pickle.PicklingError, AttributeError, NotImplementedError)
        ),
        pytest.param(
            "acompletion", partial(_chat_result_carrying, {(key for key in ()): "rt"}), id="uncopyable-dict-key"
        ),
    ],
)
@pytest.mark.timeout(30)
async def test_turning_off_message_logging_still_logs_a_response_deepcopy_refuses(
    call_type: str,
    build_served: Callable[[], ResponsesAPIResponse | ModelResponse],
    sync: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", True)
    served: Final = build_served()
    logged: Final = _StandardLoggingRecorder()

    await _deliver_success(call_type, served, [logged], sync=sync)

    (standard_logging_object,) = logged.logged
    assert isinstance(standard_logging_object, dict)
    assert served.usage is not None
    assert standard_logging_object["total_tokens"] == served.usage.total_tokens
    assert SECRET not in str(standard_logging_object["response"])
    assert SECRET in served.model_dump_json(exclude={"metadata"})


@pytest.mark.parametrize("key", ["complete_streaming_response", "async_complete_streaming_response"])
def test_an_opted_out_callback_gets_a_redacted_copy_of_a_streamed_response_deepcopy_refuses(key: str) -> None:
    streamed: Final = _chat_result_carrying_a_mappingproxy()

    redacted: Final = redact_streaming_responses_for_custom_logger(
        {"stream": True, key: streamed}, CustomLogger(message_logging=False)
    )

    logged_response: Final = redacted[key]
    assert isinstance(logged_response, ModelResponse)
    assert SECRET not in logged_response.model_dump_json()
    assert logged_response.usage == streamed.usage
    assert SECRET in streamed.model_dump_json()


def test_a_redacted_standard_logging_payload_shares_only_the_value_deepcopy_refuses() -> None:
    read_only: Final = MappingProxyType({"id": "rt"})
    payload: Final = {
        "messages": [{"role": "user", "content": SECRET}],
        "response": {"choices": [{"message": {"role": "assistant", "content": SECRET}}], "session": read_only},
    }

    redacted: Final = redacted_standard_logging_payload(payload)

    assert SECRET not in str(redacted)
    assert redacted["response"]["session"] is read_only
    assert redacted["response"] is not payload["response"]
    assert SECRET in str(payload)


@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result"])
def test_redaction_never_writes_into_an_item_the_copy_fallback_shares(path: str) -> None:
    """An output item that holds a value deepcopy refuses is copied around that value, so redaction masks the copy
    and leaves the caller's item as it was."""
    item: Final = SimpleNamespace(type="mcp_call", id="mcp_1", output=SECRET, opaque=threading.Lock())
    usage: Final = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    reply: Final = {"id": "resp_1", "output": [item], "usage": usage}

    logged: Final = (
        redact_streaming_responses_for_custom_logger(
            {"stream": True, "complete_response": reply}, CustomLogger(message_logging=False)
        )["complete_response"]
        if path == "opted_out_logger"
        else perform_redaction({}, reply)
    )

    assert (item.output, reply["output"][0] is item, reply["usage"]) == (SECRET, True, usage)
    assert logged["output"][0] is not item
    assert SECRET not in repr(logged)
    assert logged["usage"] == usage


def _redacted_on(path: str, reply: object) -> object:
    match path:
        case "opted_out_logger":
            return redact_streaming_responses_for_custom_logger(
                {"stream": True, "complete_response": reply}, CustomLogger(message_logging=False)
            )["complete_response"]
        case "callback_result":
            return perform_redaction({}, reply)
        case _:
            return redacted_standard_logging_payload({"response": reply})["response"]


class _SdkObject:
    def __init__(self, **fields: object) -> None:
        vars(self).update(fields)


class _SdkObjectThatRefusesCopy(_SdkObject):
    def __deepcopy__(self, memo: dict[int, object]) -> "_SdkObjectThatRefusesCopy":
        raise TypeError("this object cannot be copied")


class _HiddenParamsThatRefuseCopy(dict[str, object]):
    def __deepcopy__(self, memo: dict[int, object]) -> "_HiddenParamsThatRefuseCopy":
        raise TypeError("this object cannot be copied")


def _text_stream(**fields: object) -> io.TextIOWrapper:
    stream: Final = io.TextIOWrapper(io.BytesIO())
    vars(stream).update(fields)
    return stream


@pytest.mark.parametrize(
    "build_opaque",
    [
        pytest.param(_text_stream, id="stream"),
        pytest.param(partial(_text_stream, flag=True), id="stream_with_an_attribute"),
        pytest.param(partial(_SdkObjectThatRefusesCopy, flag=True), id="object_that_refuses_copy"),
    ],
)
@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result", "payload"])
def test_redaction_copies_the_output_beside_a_value_deepcopy_refuses(
    path: str, build_opaque: Callable[[], object]
) -> None:
    opaque: Final = build_opaque()
    fields_before: Final = dict(vars(opaque))
    item: Final = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": SECRET}]}
    usage: Final = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    reply: Final = {"id": "resp_1", "output": [item], "usage": usage, "opaque": opaque}

    logged: Final = _redacted_on(path, reply)

    assert isinstance(logged, dict)
    assert (item["content"][0]["text"], reply["opaque"] is opaque, vars(opaque)) == (SECRET, True, fields_before)
    assert SECRET not in repr(logged["output"])
    assert logged["usage"] == usage


def _reply_holding(place: str, held: object) -> object:
    match place:
        case "output":
            return {"id": "resp_1", "output": [{"type": "mcp_call", "id": "mcp_1", "output": held}]}
        case "instructions":
            return {"id": "resp_1", "output": [], "instructions": held}
        case _:
            message: Final = litellm.Message(role="assistant", content=None)
            message.tool_calls = [held]
            return ModelResponse(id="chat_1", choices=[litellm.Choices(index=0, message=message)])


@pytest.mark.parametrize(
    ("place", "held"),
    [
        pytest.param("output", _SdkObjectThatRefusesCopy(text=SECRET), id="output_value"),
        pytest.param("instructions", _SdkObjectThatRefusesCopy(text=SECRET), id="instructions"),
        pytest.param(
            "tool_call",
            _SdkObjectThatRefusesCopy(id="call_1", type="function", function=SimpleNamespace(arguments=SECRET)),
            id="tool_call",
        ),
    ],
)
@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result", "payload"])
def test_redaction_never_shares_a_value_it_masks(path: str, place: str, held: object) -> None:
    held_before: Final = repr(vars(held))

    with suppress(*DEEPCOPY_REFUSALS):
        _redacted_on(path, _reply_holding(place, held))

    assert repr(vars(held)) == held_before


@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result", "payload"])
def test_redaction_never_shares_the_hidden_params_it_edits(path: str) -> None:
    hidden: Final = _HiddenParamsThatRefuseCopy(vertex_ai_grounding_metadata=[SECRET])
    reply: Final = {"id": "resp_1", "output": [], "_hidden_params": hidden}

    with suppress(*DEEPCOPY_REFUSALS):
        _redacted_on(path, reply)

    assert dict(hidden) == {"vertex_ai_grounding_metadata": [SECRET]}


class _FunctionThatRefusesCopy:
    __slots__ = ()

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise TypeError("this function cannot be copied")


class _FunctionInASlot(_FunctionThatRefusesCopy):
    __slots__ = "arguments"

    def __init__(self) -> None:
        self.arguments: str = SECRET


class _FunctionInAnInheritedSlot(_FunctionInASlot):
    __slots__ = ()


class _FunctionWithClassArguments(_FunctionThatRefusesCopy):
    arguments: str = SECRET


class _FunctionOverAnUnsetSlot(_FunctionThatRefusesCopy):
    __slots__ = {"_arguments": "set only once a caller assigns the arguments"}

    @property
    def arguments(self) -> str:
        return SECRET if not hasattr(self, "_arguments") else self._arguments

    @arguments.setter
    def arguments(self, value: str) -> None:
        self._arguments: str = value


class _EmptyFunctionDictThatRefusesCopy(dict[str, object]):
    __slots__ = ()

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise TypeError("this function cannot be copied")


def _typed_chat_reply_calling(function: object) -> dict[str, object]:
    message: Final = litellm.Message(role="assistant", content=None)
    message.tool_calls = [_SdkObject(id="call_1", type="function", function=function)]
    return {"id": "chat_1", "choices": [litellm.Choices(index=0, message=message)]}


def _dict_chat_reply_calling(function: object) -> dict[str, object]:
    call: Final = {"id": "call_1", "type": "function", "function": function}
    return {"id": "chat_1", "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [call]}}]}


@pytest.mark.parametrize(
    ("function", "reply_calling", "arguments"),
    [
        pytest.param(_FunctionInASlot, _typed_chat_reply_calling, SECRET, id="slot"),
        pytest.param(_FunctionInAnInheritedSlot, _typed_chat_reply_calling, SECRET, id="inherited_slot"),
        pytest.param(_FunctionWithClassArguments, _typed_chat_reply_calling, SECRET, id="class_attribute"),
        pytest.param(_FunctionOverAnUnsetSlot, _typed_chat_reply_calling, SECRET, id="property_over_an_unset_slot"),
        pytest.param(_EmptyFunctionDictThatRefusesCopy, _dict_chat_reply_calling, None, id="empty_dict"),
    ],
)
@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result", "payload"])
def test_redaction_never_writes_into_a_tool_call_function_it_cannot_copy(
    path: str,
    function: Callable[[], object],
    reply_calling: Callable[[object], dict[str, object]],
    arguments: str | None,
) -> None:
    held: Final = function()

    with suppress(*DEEPCOPY_REFUSALS):
        _redacted_on(path, reply_calling(held))

    assert stream_item_field(held, "arguments") == arguments


class _SlottedFunction:
    __slots__ = ("arguments", "opaque", "name")

    def __init__(self) -> None:
        self.arguments: str = SECRET
        self.opaque: object = threading.Lock()


@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result", "payload"])
def test_redaction_copies_a_slotted_tool_call_function_around_a_value_deepcopy_refuses(path: str) -> None:
    held: Final = _SlottedFunction()

    logged: Final = _redacted_on(path, _typed_chat_reply_calling(held))

    logged_message: Final = stream_item_field(stream_item_items(logged, "choices")[0], "message")
    logged_function: Final = stream_item_field(stream_item_items(logged_message, "tool_calls")[0], "function")
    assert logged_function is not held
    assert (stream_item_field(logged_function, "arguments"), held.arguments) == (REDACTED_BY_LITELLM, SECRET)


_OUTPUT_ITEMS_WITHOUT_A_RENDERING: Final = (
    {
        "type": "mcp_call",
        "id": "mcp_1",
        "name": "lookup",
        "server_label": "docs",
        "arguments": json.dumps({"q": SECRET}),
        "output": SECRET,
        "error": None,
        "status": "completed",
    },
    {
        "type": "mcp_approval_request",
        "id": "mcpr_1",
        "name": "lookup",
        "server_label": "docs",
        "arguments": json.dumps({"q": SECRET}),
    },
    {
        "type": "mcp_list_tools",
        "id": "mcpl_1",
        "server_label": "docs",
        "tools": [{"name": "lookup", "input_schema": {}, "description": SECRET}],
    },
    {"type": "compaction", "id": "cmp_1", "encrypted_content": SECRET},
    {"type": "image_generation_call", "id": "ig_1", "status": "completed", "result": SECRET, "revised_prompt": SECRET},
    {
        "type": "web_search_call",
        "id": "ws_1",
        "status": "completed",
        "action": {"type": "search", "query": SECRET, "sources": [{"type": "url", "url": f"https://a.test/{SECRET}"}]},
    },
    {
        "type": "code_interpreter_call",
        "id": "ci_1",
        "status": "completed",
        "code": SECRET,
        "container_id": "cntr_1",
        "outputs": [{"type": "logs", "logs": SECRET}],
    },
    {
        "type": "local_shell_call",
        "id": "lsh_1",
        "call_id": "call_lsh",
        "status": "completed",
        "action": {"type": "exec", "command": ["echo", SECRET], "env": {"TOKEN": SECRET}},
    },
    {
        "type": "shell_call",
        "id": "sh_1",
        "call_id": "call_sh",
        "status": "completed",
        "action": {"commands": [f"echo {SECRET}"]},
    },
    {
        "type": "file_search_call",
        "id": "fs_1",
        "status": "completed",
        "queries": [SECRET],
        "results": [{"file_id": "file_1", "filename": "notes.txt", "score": 0.5, "text": SECRET}],
    },
    {
        "type": "apply_patch_call",
        "id": "ap_1",
        "call_id": "call_ap",
        "status": "completed",
        "operation": {"type": "update_file", "path": "a.py", "diff": SECRET},
    },
)
_OUTPUT_ITEMS_WITH_A_RENDERING: Final = (
    {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [
            {
                "type": "output_text",
                "text": SECRET,
                "annotations": [
                    {
                        "type": "url_citation",
                        "url": f"https://a.test/{SECRET}",
                        "title": SECRET,
                        "start_index": 0,
                        "end_index": 1,
                    }
                ],
                "logprobs": [{"token": SECRET, "logprob": -0.1, "bytes": [115], "top_logprobs": []}],
            }
        ],
    },
    {
        "type": "reasoning",
        "id": "rs_1",
        "summary": [{"type": "summary_text", "text": SECRET}],
        "encrypted_content": SECRET,
    },
)
_EVERY_OUTPUT_ITEM: Final = (*_OUTPUT_ITEMS_WITHOUT_A_RENDERING, *_OUTPUT_ITEMS_WITH_A_RENDERING)


def _responses_reply_dict(output: object) -> dict[str, object]:
    return json.loads(json.dumps({"id": "resp_1", "created_at": 0, "instructions": SECRET, "output": output}))


def _identities(output: object) -> list[tuple[object, object]]:
    assert isinstance(output, list)
    return [(item["type"], item["id"]) for item in output]


@pytest.mark.parametrize(
    "redact",
    [
        pytest.param(lambda reply: perform_redaction({}, reply), id="callback-result"),
        pytest.param(lambda reply: redacted_standard_logging_payload({"response": reply})["response"], id="payload"),
        pytest.param(
            lambda reply: redact_streaming_responses_for_custom_logger(
                {"stream": True, "complete_response": reply}, CustomLogger(message_logging=False)
            )["complete_response"],
            id="opted-out-logger",
        ),
    ],
)
def test_redaction_keeps_only_the_names_of_every_output_item(redact: Callable[[object], object]) -> None:
    reply: Final = _responses_reply_dict(_EVERY_OUTPUT_ITEM)

    redacted: Final = redact(reply)

    assert isinstance(redacted, dict)
    assert SECRET not in json.dumps(redacted)
    assert _identities(redacted["output"]) == _identities(reply["output"])
    assert [item.get("name") for item in redacted["output"]] == [item.get("name") for item in reply["output"]]
    assert redacted["output"][-2]["content"][0]["text"] == REDACTED_BY_LITELLM
    assert SECRET in json.dumps(reply)


def _bridged_reply() -> ResponsesAPIResponse:
    from litellm.types.responses.main import (
        GenericResponseOutputItem,
        OutputCodeInterpreterCall,
        OutputCodeInterpreterCallLog,
        OutputText,
        build_web_search_call,
    )

    return ResponsesAPIResponse(
        id="resp_1",
        created_at=0,
        output=[
            GenericResponseOutputItem(
                type="message",
                id="msg_1",
                status="completed",
                role="assistant",
                content=[OutputText(type="output_text", text=SECRET, annotations=[])],
            ),
            OutputCodeInterpreterCall(
                type="code_interpreter_call",
                id="ci_1",
                code=SECRET,
                container_id=None,
                status="completed",
                outputs=[OutputCodeInterpreterCallLog(type="logs", logs=SECRET)],
            ),
            build_web_search_call("tool_1", {"query": SECRET}, None),
        ],
    )


def _item_type(item: object) -> object:
    return item["type"] if isinstance(item, dict) else getattr(item, "type", None)


@pytest.mark.parametrize(
    "build_reply",
    [
        pytest.param(
            lambda: ResponsesAPIResponse.model_validate(_responses_reply_dict(_EVERY_OUTPUT_ITEM)), id="openai"
        ),
        pytest.param(_bridged_reply, id="bridged"),
    ],
)
def test_redaction_of_a_typed_reply_keeps_each_item_type_and_serializes_cleanly(
    build_reply: Callable[[], ResponsesAPIResponse],
) -> None:
    reply: Final = build_reply()

    redacted: Final = perform_redaction({}, reply)

    assert isinstance(redacted, ResponsesAPIResponse)
    assert [_item_type(item) for item in redacted.output] == [_item_type(item) for item in reply.output]
    typed_items: Final = [item for item in redacted.output if isinstance(item, BaseModel)]
    assert [type(item).model_validate(item.model_dump()) for item in typed_items] == typed_items
    assert SECRET not in redacted.model_dump_json(warnings="error")
    assert SECRET in reply.model_dump_json()


@pytest.mark.parametrize(
    "reply",
    [
        pytest.param({"output": SECRET}, id="string-output"),
        pytest.param({"output": [SECRET]}, id="string-item"),
        pytest.param({"output": [{"type": "message", "role": "assistant", "content": SECRET}]}, id="string-content"),
        pytest.param(
            {"output": [{"type": "compaction", "id": "cmp_1", "status": {"debug": SECRET}}]}, id="object-status"
        ),
    ],
)
def test_redaction_covers_output_text_outside_item_fields(reply: dict[str, object]) -> None:
    assert SECRET not in json.dumps(perform_redaction({}, reply))


def test_global_redaction_covers_the_complete_response_a_sync_callback_read() -> None:
    details: Final = {"stream": True, "complete_response": _responses_reply_dict(list(_OUTPUT_ITEMS_WITH_A_RENDERING))}

    perform_redaction(details, None)

    assert SECRET not in json.dumps(details["complete_response"])


def test_tuple_chat_choices_beside_responses_output_are_redacted() -> None:
    """A logged dict whose choices are a tuple is redacted on both sides, like one whose choices are a list."""
    response: Final = {
        **_responses_reply_dict(list(_OUTPUT_ITEMS_WITH_A_RENDERING)),
        "choices": ({"message": {"role": "assistant", "content": SECRET}},),
    }

    assert SECRET not in repr(perform_redaction({}, copy.deepcopy(response)))
    assert SECRET not in repr(redacted_standard_logging_payload({"response": response})["response"])


def _typed_item_with_read_only_field() -> object:
    from openai.types.responses import ResponseCustomToolCall

    return ResponseCustomToolCall.model_construct(
        call_id="call_1",
        input=SECRET,
        name="apply_patch",
        type="custom_tool_call",
        provider_fields=MappingProxyType({"region": "us"}),
    )


@pytest.mark.parametrize("entry_point", ["result", "streaming_slot", "standard_payload"])
def test_typed_item_that_refuses_deepcopy_is_redacted(entry_point: str) -> None:
    """An output item holding an object deepcopy refuses is still redacted, on every entry point."""
    response: Final = {"id": "resp_dict", "output": [_typed_item_with_read_only_field()]}
    match entry_point:
        case "result":
            logged: object = perform_redaction({}, response)
        case "streaming_slot":
            details: Final[dict[str, object]] = {"stream": True, "complete_streaming_response": response}
            perform_redaction(details, None)
            logged = details["complete_streaming_response"]
        case _:
            logged = redacted_standard_logging_payload({"response": response})["response"]

    assert SECRET not in repr(logged)


@pytest.mark.parametrize("slot", ["complete_streaming_response", "complete_response"])
def test_typed_responses_reply_with_choices_in_a_streamed_slot_is_redacted(slot: str) -> None:
    """A typed Responses reply that also carries choices has its output and choices redacted on both paths."""
    from openai.types.responses import ResponseCustomToolCall

    reply: Final = ResponsesAPIResponse(
        id="resp_typed",
        created_at=1,
        output=[ResponseCustomToolCall(call_id="call_1", input=SECRET, name="apply_patch", type="custom_tool_call")],
        choices=[{"index": 0, "message": {"role": "assistant", "content": f"choice {SECRET}"}}],
    )
    shared: Final = {"stream": True, slot: reply}
    opted_out: Final = redact_streaming_responses_for_custom_logger(shared, CustomLogger(message_logging=False))

    assert SECRET not in repr(opted_out[slot])

    perform_redaction(shared, None)

    assert SECRET not in repr(shared[slot])


def test_dict_item_inside_a_typed_responses_reply_is_redacted() -> None:
    reply: Final = ResponsesAPIResponse.model_construct(
        id="resp_typed",
        created_at=1,
        output=[{"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": SECRET}]}],
    )

    assert SECRET not in repr(perform_redaction({}, reply))


def _logged_text(value: object) -> str:
    from pydantic_core import to_jsonable_python

    return json.dumps(to_jsonable_python(value, serialize_unknown=True))


@pytest.mark.parametrize(
    "item",
    [
        pytest.param(
            {"role": "assistant", "content": [{"type": "output_text", "text": SECRET}], "note": SECRET},
            id="item_without_type",
        ),
        pytest.param(
            {"type": "message", "role": "assistant", "content": [{"text": SECRET, "note": SECRET}]},
            id="part_without_type",
        ),
        pytest.param(
            {"type": "message", "role": "assistant", "content": [], "note": SECRET}, id="message_with_unlisted_field"
        ),
        pytest.param({"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": SECRET}, id="reasoning"),
        pytest.param(
            {"type": "message", "role": "assistant", "content": [], "status": {"detail": SECRET}},
            id="naming_field_that_is_not_a_string",
        ),
        pytest.param({"type": "web_search_call", "id": "ws_1", "action": SECRET}, id="scalar_web_search_action"),
        pytest.param(
            {"type": "web_search_call", "id": "ws_1", "action": {"type": "search", "query": "q", "note": SECRET}},
            id="web_search_action_with_unlisted_field",
        ),
    ],
)
@pytest.mark.parametrize("typed", [False, True], ids=["dict_reply", "typed_reply"])
def test_redacted_output_items_keep_only_allowlisted_fields(item: dict[str, object], typed: bool) -> None:
    reply: Final = {"id": "resp_1", "object": "response", "created_at": 1, "output": [item]}
    redacted: Final = perform_redaction({}, ResponsesAPIResponse(**reply) if typed else reply)

    logged: Final = json.loads(_logged_text(redacted))
    assert logged["output"][0].get("type") == item.get("type")
    assert SECRET not in _logged_text(redacted)


@pytest.mark.parametrize("container", [list, tuple])
@pytest.mark.parametrize("typed", [False, True], ids=["dict_reply", "typed_reply"])
def test_redaction_replaces_custom_tool_input_in_chat_choices(typed: bool, container: type) -> None:
    tool_call: Final = {"id": "call_1", "type": "custom", "custom": {"name": "run_shell", "input": SECRET}}
    reply: Final = {
        "id": "resp_1",
        "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": container([tool_call])}}],
    }

    redacted: Final = perform_redaction({}, ModelResponse(**reply) if typed else reply)

    assert SECRET not in _logged_text(redacted)
    assert "run_shell" in _logged_text(redacted)


def _dict_reply_with_an_object_call(kind: str, choice_key: str) -> tuple[dict[str, object], SimpleNamespace]:
    fields: Final = {"name": "run_shell", "input" if kind == "custom" else "arguments": SECRET}
    if kind == "function_call":
        call: Final = SimpleNamespace(**fields)
        return {"id": "chat_1", "choices": [{"index": 0, choice_key: {"role": "assistant", kind: call}}]}, call
    tool_call: Final = SimpleNamespace(id="call_1", type=kind, **{kind: fields})
    message: Final = {"role": "assistant", "tool_calls": (tool_call,)}
    return {"id": "chat_1", "choices": [{"index": 0, choice_key: message}]}, tool_call


def _redacted_through(path: str, reply: object) -> object:
    if path == "result":
        return perform_redaction({}, reply)
    details: Final[dict[str, object]] = {"stream": True, "complete_response": reply}
    perform_redaction(details, None)
    return details["complete_response"]


@pytest.mark.parametrize("choice_key", ["message", "delta"])
@pytest.mark.parametrize("kind", ["custom", "function", "function_call"])
@pytest.mark.parametrize("path", ["result", "complete_response"])
def test_redaction_masks_an_object_tool_call_in_a_dict_reply_and_leaves_the_callers_intact(
    path: str, kind: str, choice_key: str
) -> None:
    reply, call = _dict_reply_with_an_object_call(kind, choice_key)
    payload: Final = call if kind == "function_call" else stream_item_field(call, kind)
    masked_field: Final = "input" if kind == "custom" else "arguments"

    logged: Final = _redacted_through(path, reply)

    assert (SECRET in _logged_text(logged), "run_shell" in _logged_text(logged)) == (False, True)
    assert stream_item_field(payload, masked_field) == SECRET


def test_redaction_logs_the_marker_when_the_reply_refuses_every_copy() -> None:
    from pydantic import BaseModel, ConfigDict

    class _RefusesCopy(BaseModel):
        model_config = ConfigDict(frozen=True)
        kind: str = "blob"

        def __deepcopy__(self, memo: dict[int, object]) -> "_RefusesCopy":
            raise TypeError("this object cannot be copied")

    response: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": SECRET}}])
    response.choices[0].message.provider_specific_fields = {"blob": _RefusesCopy()}

    redacted: Final = perform_redaction({}, response)

    assert redacted == {"text": REDACTED_BY_LITELLM}
    assert response.choices[0].message.content == SECRET


def test_an_opted_out_logger_gets_the_marker_for_a_streamed_reply_that_refuses_every_copy() -> None:
    from pydantic import BaseModel, ConfigDict

    class _RefusesCopy(BaseModel):
        model_config = ConfigDict(frozen=True)
        kind: str = "blob"

        def __deepcopy__(self, memo: dict[int, object]) -> "_RefusesCopy":
            raise TypeError("this object cannot be copied")

    streamed: Final = {"choices": [{"message": {"role": "assistant", "content": SECRET, "blob": _RefusesCopy()}}]}
    payload: Final = {"messages": [{"role": "user", "content": SECRET}], "response": streamed}

    opted_out: Final = redact_streaming_responses_for_custom_logger(
        {"stream": True, "complete_streaming_response": streamed}, CustomLogger(message_logging=False)
    )

    assert opted_out["complete_streaming_response"] == {"text": REDACTED_BY_LITELLM}
    assert redacted_standard_logging_payload(payload)["response"] == {"text": REDACTED_BY_LITELLM}
    assert payload["response"] is streamed


def test_redacting_the_complete_response_slot_leaves_the_reply_it_held_unchanged() -> None:
    reply: Final = ModelResponse(choices=[{"message": {"role": "assistant", "content": SECRET}}])
    details: Final[dict[str, object]] = {"stream": True, "complete_response": reply}

    perform_redaction(details, None)

    assert SECRET not in _logged_text(details["complete_response"])
    assert reply.choices[0].message.content == SECRET


class _CustomToolInSlots:
    __slots__ = ("name", "input")

    def __init__(self) -> None:
        self.name: str = "run_shell"
        self.input: str = SECRET


class _CustomToolInSlotsThatRefusesCopy(_CustomToolInSlots):
    __slots__ = ()

    def __deepcopy__(self, memo: dict[int, object]) -> NoReturn:
        raise TypeError("this object cannot be copied")


def _dict_reply_with_custom_tool(custom: object) -> dict[str, object]:
    tool_call: Final = {"id": "call_1", "type": "custom", "custom": custom}
    return {"id": "resp_1", "choices": [{"index": 0, "message": {"role": "assistant", "tool_calls": [tool_call]}}]}


def test_redaction_replaces_a_custom_tool_object_with_its_name_and_the_marker() -> None:
    custom: Final = _CustomToolInSlots()

    redacted: Final = perform_redaction({}, _dict_reply_with_custom_tool(custom))

    assert custom.input == SECRET
    assert redacted["choices"][0]["message"]["tool_calls"][0]["custom"] == {
        "name": "run_shell",
        "input": REDACTED_BY_LITELLM,
    }


def test_redaction_logs_the_marker_for_a_custom_tool_call_that_refuses_copies() -> None:
    custom: Final = _CustomToolInSlotsThatRefusesCopy()

    redacted: Final = perform_redaction({}, _dict_reply_with_custom_tool(custom))

    assert (custom.input, redacted) == (SECRET, {"text": REDACTED_BY_LITELLM})


def _typed_chat_reply_with_a_tool_call_holding_a_lock(kind: str) -> tuple[ModelResponse, _SdkObject]:
    fields: Final = {"name": "apply_patch", "arguments" if kind == "function" else "input": SECRET}
    call: Final = _SdkObject(id="call_1", type=kind, **{kind: SimpleNamespace(**fields)}, opaque=threading.Lock())
    message: Final = litellm.Message(role="assistant", content=None)
    message.tool_calls = [call]
    choice: Final = litellm.Choices(index=0, message=message, finish_reason="tool_calls")
    return ModelResponse(id="chat_1", choices=[choice]), call


@pytest.mark.parametrize("kind", ["function", "custom"])
@pytest.mark.parametrize("path", ["opted_out_logger", "callback_result"])
def test_redaction_never_writes_into_a_tool_call_the_copy_fallback_shares(path: str, kind: str) -> None:
    reply, call = _typed_chat_reply_with_a_tool_call_holding_a_lock(kind)
    payload: Final = stream_item_field(call, kind)
    masked_field: Final = "arguments" if kind == "function" else "input"

    logged: Final = _redacted_on(path, reply)

    assert isinstance(logged, ModelResponse)
    logged_call: Final = stream_item_items(stream_item_field(logged.choices[0], "message"), "tool_calls")[0]
    assert (stream_item_field(call, kind) is payload, stream_item_field(payload, masked_field)) == (True, SECRET)
    assert logged_call is not call
    assert stream_item_field(stream_item_field(logged_call, kind), masked_field) == REDACTED_BY_LITELLM
