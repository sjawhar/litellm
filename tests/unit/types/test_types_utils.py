import ast
import json
import pathlib
from collections.abc import Iterator, Mapping
from importlib import import_module
from inspect import getmembers
from itertools import chain
from pkgutil import walk_packages
from types import MappingProxyType
from typing import Final, Protocol, TypeGuard, cast, get_args

import pytest
from pydantic import BaseModel, TypeAdapter
from typing_extensions import get_type_hints, is_typeddict

import litellm
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.types.agents import (
    AgentCreateResponse,
    AgentDeleteResult,
    AgentListResponse,
    AgentVersionsResponse,
    LiteLLMSendMessageResponse,
)
from litellm.types.containers.main import ContainerFileObject, ContainerObject
from litellm.types.google_genai.main import GenerateContentResponse
from litellm.types.interactions.generated import (
    CancelInteractionResult,
    DeleteInteractionResult,
    InteractionsAPIResponse,
    InteractionsAPIStreamingResponse,
)
from litellm.types.llms.anthropic import AnthropicOutputTokensDetails, AnthropicResponseUsageBlock, UsageDelta
from litellm.types.llms.anthropic_messages.anthropic_response import AnthropicUsage
from litellm.types.llms.openai import ResponseAPIUsage
from litellm.types.llms.vertex_ai import UsageMetadata
from litellm.types.llms.xai import XAIUsage
from litellm.types.responses.main import DeleteResponseResult
from litellm.types.utils import (
    USAGE_COUNT_FIELDS,
    USAGE_NON_COUNT_FIELDS,
    EmbeddingResponse,
    HiddenParams,
    ImageObject,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    PromptTokensDetails,
    TextCompletionResponse,
    Usage,
    all_litellm_params,
    is_decisions_model_mode,
    reports_a_usage_count,
    text_tokens_without_nested_reasoning,
)


class _DictHiddenParamsAccessor(Protocol):
    @property
    def hidden_params(self) -> dict[str, object]: ...

    @hidden_params.setter
    def hidden_params(self, hidden_params: dict[str, object]) -> None: ...


@pytest.mark.parametrize(
    ("mode", "expected"),
    (("decisions", True), ("evaluation", True), ("chat", False), (None, False)),
)
def test_is_decisions_model_mode(mode: str | None, expected: bool) -> None:
    assert is_decisions_model_mode(mode) is expected


def test_rust_is_a_known_litellm_param():
    assert "rust" in all_litellm_params


def test_hidden_params_response_ms():
    hidden_params = HiddenParams()
    setattr(hidden_params, "_response_ms", 100)
    hidden_params_dict = hidden_params.model_dump()
    assert hidden_params_dict.get("_response_ms") == 100


def test_stream_usage_does_not_import_private_provenance() -> None:
    chunk: Final = ModelResponseStream(
        usage={
            "prompt_tokens": 1,
            "completion_tokens": 1,
            "total_tokens": 2,
            "_unreported_counts": None,
            "_estimated": True,
        }
    )

    assert isinstance(chunk.usage, Usage)
    assert (chunk.usage.prompt_tokens, chunk.usage.completion_tokens, chunk.usage.total_tokens) == (1, 1, 2)
    assert not chunk.usage.is_unreported("prompt_tokens")
    assert chunk.usage.usage_source == "provider"


@pytest.mark.parametrize("response_type", (ModelResponse, ModelResponseStream, EmbeddingResponse))
def test_hidden_params_public_accessor_preserves_identity_and_instance_isolation(
    response_type: type[ModelResponse] | type[ModelResponseStream] | type[EmbeddingResponse],
) -> None:
    response: Final = response_type()
    other_response: Final = response_type()

    assert response.hidden_params is response._hidden_params

    response.hidden_params["public_key"] = "visible"
    assert response._hidden_params["public_key"] == "visible"
    assert response.hidden_params is not other_response.hidden_params
    assert "public_key" not in other_response.hidden_params

    replacement: Final = {"replacement_key": "replacement_value"}
    response.hidden_params = replacement
    assert response._hidden_params is replacement
    assert response.hidden_params is replacement


def test_text_completion_response_hidden_params_setter_preserves_identity() -> None:
    response: Final = TextCompletionResponse(id="response-id", choices=[], created=1, model="model")
    replacement: Final = HiddenParams(model_id="replacement")

    response.hidden_params = replacement

    assert response._hidden_params is replacement
    assert response.hidden_params["model_id"] == "replacement"


def test_image_response_hidden_params_setter_preserves_identity() -> None:
    response: Final = ImageResponse(created=1, data=[])
    replacement: Final = {"response_cost": 0.25}

    response.hidden_params = replacement

    assert response._hidden_params is replacement
    assert response.hidden_params["response_cost"] == 0.25


@pytest.mark.parametrize(
    "response",
    (
        AgentCreateResponse.model_construct(),
        AgentDeleteResult.model_construct(),
        AgentListResponse.model_construct(),
        AgentVersionsResponse.model_construct(),
        LiteLLMSendMessageResponse.model_construct(),
        ContainerObject.model_construct(),
        ContainerFileObject.model_construct(),
        GenerateContentResponse(),
        InteractionsAPIResponse.model_construct(),
        InteractionsAPIStreamingResponse.model_construct(),
        DeleteInteractionResult.model_construct(),
        CancelInteractionResult.model_construct(),
        DeleteResponseResult.model_construct(),
    ),
)
def test_hidden_params_public_accessor_updates_its_backing_storage(
    response: _DictHiddenParamsAccessor,
) -> None:
    current: Final = response.hidden_params
    assert cast(object, getattr(response, HIDDEN_PARAMS_ATTR)) is current

    replacement: Final = {"replacement": "visible"}
    response.hidden_params = replacement
    assert cast(object, getattr(response, HIDDEN_PARAMS_ATTR)) is replacement


def test_chat_completion_delta_tool_call():
    from litellm.types.utils import ChatCompletionDeltaToolCall, Function

    tool = ChatCompletionDeltaToolCall(
        id="call_m87w",
        function=Function(
            arguments='{"location": "San Francisco", "unit": "imperial"}',
            name="get_current_weather",
        ),
        type="function",
        index=0,
    )

    assert "function" in tool


def test_empty_choices():
    from litellm.types.utils import Choices

    Choices()


def test_usage_dump():
    from litellm.types.utils import (
        CompletionTokensDetailsWrapper,
        PromptTokensDetailsWrapper,
        Usage,
    )

    current_usage = Usage(
        completion_tokens=37,
        prompt_tokens=7,
        total_tokens=44,
        completion_tokens_details=CompletionTokensDetailsWrapper(
            accepted_prediction_tokens=None,
            audio_tokens=None,
            reasoning_tokens=0,
            rejected_prediction_tokens=None,
            text_tokens=None,
        ),
        prompt_tokens_details=PromptTokensDetailsWrapper(
            audio_tokens=None,
            cached_tokens=None,
            text_tokens=7,
            image_tokens=None,
            web_search_requests=1,
        ),
        web_search_requests=None,
    )

    assert current_usage.prompt_tokens_details.web_search_requests == 1

    new_usage = Usage(**current_usage.model_dump())
    assert new_usage.prompt_tokens_details.web_search_requests == 1


def test_prompt_tokens_details_maps_nested_cache_creation_input_tokens():
    """Regression (LIT-5757): DashScope nests the Anthropic-spelled
    cache_creation_input_tokens inside prompt_tokens_details. It must populate
    the canonical cache_write_tokens/cache_creation_tokens pair, without
    overriding an explicitly provided canonical value."""
    from litellm.types.utils import PromptTokensDetailsWrapper

    nested: Final = PromptTokensDetailsWrapper(
        cached_tokens=0, text_tokens=2059, cache_creation_input_tokens=2048
    )
    assert nested.cache_write_tokens == 2048
    assert nested.cache_creation_tokens == 2048

    explicit: Final = PromptTokensDetailsWrapper(
        cache_write_tokens=100, cache_creation_input_tokens=2048
    )
    assert explicit.cache_write_tokens == 100
    assert explicit.cache_creation_tokens == 100

    non_int: Final = PromptTokensDetailsWrapper(cache_creation_input_tokens=None)
    assert not hasattr(non_int, "cache_write_tokens")


def test_usage_server_tool_use_dict_is_coerced_and_round_trips():
    from litellm.types.utils import ServerToolUse, Usage

    current_usage = Usage(
        completion_tokens=1,
        prompt_tokens=1,
        total_tokens=2,
        server_tool_use={"web_search_requests": 1},
    )

    assert isinstance(current_usage.server_tool_use, ServerToolUse)
    assert current_usage.server_tool_use.web_search_requests == 1

    new_usage = Usage(**current_usage.model_dump())
    assert isinstance(new_usage.server_tool_use, ServerToolUse)
    assert new_usage.server_tool_use.web_search_requests == 1


def test_usage_converts_server_tool_use_dict():
    from litellm.types.utils import ServerToolUse, Usage

    usage = Usage(
        completion_tokens=2,
        prompt_tokens=1,
        total_tokens=3,
        server_tool_use={"web_search_requests": 4, "tool_search_requests": 1},
    )

    assert isinstance(usage.server_tool_use, ServerToolUse)
    assert usage.server_tool_use.web_search_requests == 4
    assert usage.server_tool_use["web_search_requests"] == 4
    assert usage.server_tool_use.tool_search_requests == 1
    with pytest.raises(KeyError):
        usage.server_tool_use["unknown_metric"]

    round_trip = Usage(**usage.model_dump())
    assert isinstance(round_trip.server_tool_use, ServerToolUse)
    assert round_trip.server_tool_use.web_search_requests == 4
    assert round_trip.server_tool_use["web_search_requests"] == 4
    assert round_trip.server_tool_use.tool_search_requests == 1


def test_usage_completion_tokens_details_text_tokens():
    from litellm.types.utils import Usage

    # Test data from the reported issue
    usage_data = {
        "completion_tokens": 77,
        "prompt_tokens": 11937,
        "total_tokens": 12014,
        "completion_tokens_details": {
            "accepted_prediction_tokens": None,
            "audio_tokens": None,
            "reasoning_tokens": 65,
            "rejected_prediction_tokens": None,
            "text_tokens": 12,
        },
        "prompt_tokens_details": {
            "audio_tokens": None,
            "cached_tokens": None,
            "text_tokens": 11937,
            "image_tokens": None,
        },
    }

    # Create Usage object
    u = Usage(**usage_data)

    # Verify the object has the text_tokens field
    assert hasattr(u.completion_tokens_details, "text_tokens")
    assert u.completion_tokens_details.text_tokens == 12

    # Get model_dump output
    dump_result = u.model_dump()

    # Verify text_tokens is present in the model_dump output
    assert "completion_tokens_details" in dump_result
    assert "text_tokens" in dump_result["completion_tokens_details"]
    assert dump_result["completion_tokens_details"]["text_tokens"] == 12

    # Verify the full completion_tokens_details structure
    expected_completion_details = {
        "accepted_prediction_tokens": None,
        "audio_tokens": None,
        "reasoning_tokens": 65,
        "rejected_prediction_tokens": None,
        "text_tokens": 12,
        "image_tokens": None,
        "video_tokens": None,
    }
    assert dump_result["completion_tokens_details"] == expected_completion_details

    # Verify round-trip serialization works
    new_usage = Usage(**dump_result)
    assert new_usage.completion_tokens_details.text_tokens == 12


def test_chat_completion_token_logprob_null_top_logprobs():
    """
    Test that ChatCompletionTokenLogprob normalizes null top_logprobs to [].

    Some providers return null for top_logprobs when logprobs=true but
    top_logprobs is unset. The OpenAI spec requires top_logprobs to be an array.

    Regression test for https://github.com/BerriAI/litellm/issues/21932
    """
    from litellm.types.utils import ChatCompletionTokenLogprob

    logprob = ChatCompletionTokenLogprob(
        token="Hello",
        bytes=[72, 101, 108, 108, 111],
        logprob=-0.31725305,
        top_logprobs=None,
    )
    assert logprob.top_logprobs == []
    assert isinstance(logprob.top_logprobs, list)


def test_chat_completion_token_logprob_valid_top_logprobs():
    """
    Test that ChatCompletionTokenLogprob still accepts valid top_logprobs arrays.
    """
    from litellm.types.utils import ChatCompletionTokenLogprob, TopLogprob

    logprob = ChatCompletionTokenLogprob(
        token="Hello",
        bytes=[72, 101, 108, 108, 111],
        logprob=-0.31725305,
        top_logprobs=[
            TopLogprob(
                token="Hello", logprob=-0.31725305, bytes=[72, 101, 108, 108, 111]
            ),
            TopLogprob(token="Hi", logprob=-1.3190403, bytes=[72, 105]),
        ],
    )
    assert len(logprob.top_logprobs) == 2
    assert logprob.top_logprobs[0].token == "Hello"


def test_choice_logprobs_with_null_top_logprobs():
    """
    Test that ChoiceLogprobs correctly parses content tokens that have
    null top_logprobs (the full nested parsing path).

    Regression test for https://github.com/BerriAI/litellm/issues/21932
    """
    from litellm.types.utils import ChoiceLogprobs

    logprobs_dict = {
        "content": [
            {
                "token": "Sil",
                "bytes": [83, 105, 108],
                "logprob": -2.1518118381500244,
                "top_logprobs": None,
            },
            {
                "token": "ent",
                "bytes": [101, 110, 116],
                "logprob": -0.13957086205482483,
                "top_logprobs": None,
            },
        ]
    }

    result = ChoiceLogprobs(**logprobs_dict)
    assert result.content is not None
    assert len(result.content) == 2
    for token_logprob in result.content:
        assert token_logprob.top_logprobs == []
        assert isinstance(token_logprob.top_logprobs, list)


def test_chat_completion_token_logprob_invalid_top_logprobs_rejected():
    """
    Test that invalid (non-list, non-null) top_logprobs values are still
    rejected by Pydantic validation. The validator only normalizes null,
    it does not coerce other invalid types.
    """
    from pydantic import ValidationError

    from litellm.types.utils import ChatCompletionTokenLogprob

    with pytest.raises(ValidationError):
        ChatCompletionTokenLogprob(
            token="Hello",
            bytes=[72, 101, 108, 108, 111],
            logprob=-0.31725305,
            top_logprobs="invalid_string",
        )


# ---------------------------------------------------------------------------
# native_finish_reason in provider_specific_fields
# ---------------------------------------------------------------------------


class TestNativeFinishReason:
    """Choices exposes the raw provider finish_reason in provider_specific_fields
    when it differs from the mapped OpenAI-compatible value."""

    def test_provider_reason_exposed_when_mapped(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="end_turn")
        assert choice.finish_reason == "stop"
        assert choice.provider_specific_fields["native_finish_reason"] == "end_turn"

    def test_provider_reason_not_set_when_already_openai(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="stop")
        assert choice.finish_reason == "stop"
        assert not hasattr(choice, "provider_specific_fields")

    def test_provider_reason_merged_with_existing_fields(self):
        from litellm.types.utils import Choices

        choice = Choices(
            finish_reason="max_tokens",
            provider_specific_fields={"citations": [{"url": "http://example.com"}]},
        )
        assert choice.finish_reason == "length"
        assert choice.provider_specific_fields["native_finish_reason"] == "max_tokens"
        assert choice.provider_specific_fields["citations"] == [
            {"url": "http://example.com"}
        ]

    def test_gemini_safety_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="SAFETY")
        assert choice.finish_reason == "content_filter"
        assert choice.provider_specific_fields["native_finish_reason"] == "SAFETY"

    def test_anthropic_tool_use_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="tool_use")
        assert choice.finish_reason == "tool_calls"
        assert choice.provider_specific_fields["native_finish_reason"] == "tool_use"

    def test_max_tokens_reason_exposed(self):
        from litellm.types.utils import Choices

        choice = Choices(finish_reason="MAX_TOKENS")
        assert choice.finish_reason == "length"
        assert choice.provider_specific_fields["native_finish_reason"] == "MAX_TOKENS"


def test_delta_maps_reasoning_to_reasoning_content():
    """
    Test that Delta maps 'reasoning' field to 'reasoning_content'.

    Providers like Cerebras and Groq return delta.reasoning for gpt-oss models,
    but LiteLLM expects delta.reasoning_content.
    """
    from litellm.types.utils import Delta

    # When provider sends 'reasoning' (e.g., Cerebras gpt-oss streaming)
    delta = Delta(content=None, role="assistant", reasoning="thinking step by step")
    assert delta.reasoning_content == "thinking step by step"
    assert not hasattr(
        delta, "reasoning"
    ), "reasoning should not leak as an extra attribute"

    # When provider sends 'reasoning_content' directly (e.g., NIM), it still works
    delta2 = Delta(content="hello", reasoning_content="direct reasoning")
    assert delta2.reasoning_content == "direct reasoning"

    # When both are present, reasoning_content takes precedence
    delta3 = Delta(reasoning_content="from_rc", reasoning="from_r")
    assert delta3.reasoning_content == "from_rc"

    # When neither is present, reasoning_content is not set (OpenAI spec)
    delta4 = Delta(content="hello")
    assert not hasattr(delta4, "reasoning_content")


def test_message_accepts_thinking_block_with_null_signature():
    """Open-source reasoning models (DeepSeek-R1, Qwen, etc.) emit thinking blocks
    without an Anthropic-style signature. Message must accept signature=None so the
    success-logging handler can build the StandardLoggingObject instead of silently
    dropping the log record. Regression for LIT-4007.
    """
    from litellm.types.utils import Choices, Message

    thinking_blocks = [
        {"type": "thinking", "thinking": "step by step reasoning", "signature": None}
    ]

    message = Message(
        content="the answer is 4", role="assistant", thinking_blocks=thinking_blocks
    )
    assert message.thinking_blocks is not None
    assert message.thinking_blocks[0]["signature"] is None
    assert message.thinking_blocks[0]["thinking"] == "step by step reasoning"

    validated = Message.model_validate(
        {
            "role": "assistant",
            "content": "the answer is 4",
            "thinking_blocks": thinking_blocks,
        }
    )
    dumped = validated.model_dump()
    assert dumped["thinking_blocks"][0]["signature"] is None
    assert dumped["thinking_blocks"][0]["thinking"] == "step by step reasoning"

    choice = Choices.model_validate(
        {
            "finish_reason": "stop",
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "the answer is 4",
                "thinking_blocks": thinking_blocks,
            },
        }
    )
    assert choice.message.thinking_blocks is not None
    assert choice.message.thinking_blocks[0]["signature"] is None


def test_delta_serialization_contract():
    """
    Lock the exact per-chunk serialization shape that the streaming path emits.

    Delta is built once per streaming chunk and serialized via
    ModelResponseStream.model_dump(), which defaults to exclude_unset=True.
    The construction therefore has to mark content/role/function_call/
    tool_calls/audio as "set" (so they survive exclude_unset) while keeping
    OpenAI-omitted fields (reasoning_content, thinking_blocks, reasoning_items,
    images, annotations) absent unless explicitly provided. This guards that
    contract for both the default dump and the exclude_unset dump.
    """
    from litellm.types.utils import Delta

    base_keys = {"content", "role", "function_call", "tool_calls", "audio"}

    # Plain content delta: only the OpenAI-compatible keys appear, nothing extra
    delta = Delta(content="hi", role="assistant")
    assert set(delta.model_dump(exclude_unset=True).keys()) == base_keys
    assert set(delta.model_dump().keys()) == base_keys | {"provider_specific_fields"}
    assert delta.model_dump(exclude_unset=True) == {
        "content": "hi",
        "role": "assistant",
        "function_call": None,
        "tool_calls": None,
        "audio": None,
    }

    # Empty delta still emits the base keys (used for the trailing chunk)
    assert set(Delta().model_dump(exclude_unset=True).keys()) == base_keys

    # model_fields_set is part of the contract. The legacy setattr-then-delattr
    # path marked content/role/function_call/tool_calls/audio/images/annotations
    # as set (pydantic's __delattr__ does not clear __pydantic_fields_set__), so
    # images/annotations remain in model_fields_set even though they are omitted
    # from the dump when absent. Lock that exact set so a pydantic change to
    # fields_set handling fails here rather than silently shifting the contract.
    expected_fields_set = base_keys | {"images", "annotations"}
    assert Delta(content="hi", role="assistant").model_fields_set == expected_fields_set
    assert Delta().model_fields_set == expected_fields_set
    assert (
        Delta(
            content="x",
            images=[{"type": "image_url", "image_url": {"url": "http://x"}}],
        ).model_fields_set
        == expected_fields_set
    )

    # Optional fields only show up when provided
    for kwargs, expected_extra in [
        ({"reasoning_content": "t"}, "reasoning_content"),
        (
            {
                "thinking_blocks": [
                    {"type": "thinking", "thinking": "a", "signature": "s"}
                ]
            },
            "thinking_blocks",
        ),
        ({"reasoning_items": []}, "reasoning_items"),
        (
            {"images": [{"type": "image_url", "image_url": {"url": "http://x"}}]},
            "images",
        ),
        (
            {
                "annotations": [
                    {
                        "type": "url_citation",
                        "url_citation": {
                            "start_index": 0,
                            "end_index": 1,
                            "title": "t",
                            "url": "u",
                        },
                    }
                ]
            },
            "annotations",
        ),
    ]:
        present = Delta(content="x", **kwargs)
        assert expected_extra in present.model_dump(exclude_unset=True)
        absent = Delta(content="x")
        assert expected_extra not in absent.model_dump(exclude_unset=True)
        assert not hasattr(absent, expected_extra)

    # tool_calls dicts are coerced and back-filled with index/type
    tc_delta = Delta(
        tool_calls=[{"id": "1", "function": {"name": "f", "arguments": "{}"}}]
    )
    dumped = tc_delta.model_dump(exclude_unset=True)["tool_calls"]
    assert dumped == [
        {
            "id": "1",
            "function": {"arguments": "{}", "name": "f"},
            "type": "function",
            "index": 0,
        }
    ]

    # Extra provider params survive (extra='allow') and, because super().__init__
    # populates them before the base keys are appended, order ahead of "content".
    extra_delta = Delta(content="x", custom_field="v")
    extra_dump = extra_delta.model_dump(exclude_unset=True)
    keys = list(extra_dump.keys())
    assert extra_dump["custom_field"] == "v"
    assert keys.index("custom_field") < keys.index("content")


def test_safe_attribute_model_delattr():
    """
    SafeAttributeModel.__delattr__ must remove a field from the instance so it
    is omitted from model_dump (OpenAI spec), whether the field is a declared
    model field or an extra, and deleting a missing attribute must be a no-op.
    """
    from litellm.types.utils import Message

    # Unset optional declared fields are dropped during __init__ -> absent from dump
    msg = Message(content="hi", role="assistant")
    assert not hasattr(msg, "audio")
    assert not hasattr(msg, "reasoning_content")
    assert "audio" not in msg.model_dump()
    assert "reasoning_content" not in msg.model_dump()

    # Explicitly deleting a present declared field removes it from the dump
    msg2 = Message(content="hi", role="assistant", reasoning_content="because")
    assert msg2.reasoning_content == "because"
    del msg2.reasoning_content
    assert not hasattr(msg2, "reasoning_content")
    assert "reasoning_content" not in msg2.model_dump()

    # Extra fields (extra='allow') are still deletable via the fallback path
    msg3 = Message(content="hi", role="assistant", custom_field=123)
    assert msg3.custom_field == 123
    del msg3.custom_field
    assert not hasattr(msg3, "custom_field")
    assert "custom_field" not in msg3.model_dump()

    # Deleting a non-existent attribute is a silent no-op
    msg4 = Message(content="hi", role="assistant")
    del msg4.does_not_exist


def test_delattr_fast_path_matches_pydantic_exactly():
    """
    The fast path must be observationally identical to pydantic's own
    __delattr__ for a declared field, including model_fields_set membership and
    the exclude_unset dump, both of which the fast path never touches. Deleting
    the same field through the fast path and through pydantic's __delattr__
    (reached by skipping SafeAttributeModel in the MRO) must leave identical
    state, so if a future pydantic release makes __delattr__ mutate
    __pydantic_fields_set__ the two diverge and this fails rather than silently
    shifting the serialization contract.
    """
    from litellm.types.utils import Message, SafeAttributeModel

    def observe(m: Message) -> tuple:
        return (
            hasattr(m, "reasoning_content"),
            "reasoning_content" in m.model_fields_set,
            "reasoning_content" in m.model_dump(),
            "reasoning_content" in m.model_dump(exclude_unset=True),
        )

    fast = Message(content="hi", role="assistant", reasoning_content="x")
    del fast.reasoning_content

    control = Message(content="hi", role="assistant", reasoning_content="x")
    super(SafeAttributeModel, control).__delattr__("reasoning_content")

    assert observe(fast) == observe(control)
    # A deleted field is gone from __dict__ (so absent from both dumps) yet
    # stays in model_fields_set, since neither delete path clears fields_set.
    assert observe(fast) == (False, True, False, False)


def test_delattr_fast_path_missing_attribute_is_noop():
    """
    The declared-field fast path must stay a silent no-op when the object delete
    fails: the field passes the __dict__ membership guard but is already gone by
    the time object.__delattr__ runs. This models a concurrent removal of the same
    field on a shared response object. Previously the fast-path delete ran outside
    the AttributeError handler, so the error leaked onto the Message/Delta/Choices/
    Usage construction hot path instead of being swallowed like the slow path.

    _VanishingDict reports every key as present (passing the guard) while storing
    nothing, so the real object.__delattr__ still raises AttributeError.
    """
    from litellm.types.utils import SafeAttributeModel

    class _VanishingDict(dict):
        def __contains__(self, key: object) -> bool:
            return True

    class _RacyModel(SafeAttributeModel):
        __pydantic_fields__ = {"x": object()}
        model_config: dict = {}

        def __init__(self) -> None:
            self.__dict__ = _VanishingDict()

    racy = _RacyModel()
    assert "x" in racy.__dict__
    assert "x" not in dict.keys(racy.__dict__)

    del racy.x
    del racy.x
def test_chat_completion_tool_call_from_dict_custom():
    from litellm.types.utils import (
        ChatCompletionMessageCustomToolCall,
        ChatCompletionMessageToolCall,
        chat_completion_tool_call_from_dict,
    )

    custom_tc = {
        "id": "call_njxQ",
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": "*** Begin Patch\n*** End Patch\n"},
    }
    parsed = chat_completion_tool_call_from_dict(custom_tc)
    assert isinstance(parsed, ChatCompletionMessageCustomToolCall)
    assert parsed.model_dump() == custom_tc

    func_tc = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    parsed_func = chat_completion_tool_call_from_dict(func_tc)
    assert isinstance(parsed_func, ChatCompletionMessageToolCall)
    assert "custom" not in parsed_func.model_dump()


def test_chat_completion_tool_call_from_dict_custom_strips_null_function():
    from litellm.types.utils import chat_completion_tool_call_from_dict

    sdk_shaped = {
        "id": "call_x",
        "type": "custom",
        "function": None,
        "custom": {"name": "ApplyPatch", "input": ""},
    }
    parsed = chat_completion_tool_call_from_dict(sdk_shaped)
    assert "function" not in parsed.model_dump()


def test_chat_completion_tool_call_from_dict_typeless_custom_payload():
    """A tool-call dict can carry a ``custom`` payload with ``type`` absent or None
    (e.g. rebuilt from streaming deltas, where only the first chunk has ``type``).
    Classifying on ``type == "custom"`` alone sent these to the function branch,
    which raised TypeError (missing ``function``) on a payload the streaming path
    accepts as custom."""
    from litellm.types.utils import ChatCompletionMessageCustomToolCall, chat_completion_tool_call_from_dict

    typeless = {"id": "call_1", "custom": {"name": "ApplyPatch", "input": "*** Begin Patch"}}
    parsed = chat_completion_tool_call_from_dict(typeless)
    assert isinstance(parsed, ChatCompletionMessageCustomToolCall)
    assert parsed.type == "custom"
    assert parsed.custom.name == "ApplyPatch"

    null_typed = {"id": "call_2", "type": None, "custom": {"name": "f", "input": "{}"}}
    assert isinstance(chat_completion_tool_call_from_dict(null_typed), ChatCompletionMessageCustomToolCall)


def test_custom_tool_call_classification_agrees_across_streaming_and_non_streaming():
    """The streaming Delta coercion and the non-streaming from_dict parser must
    classify the same tool-call dict identically, or a provider payload becomes a
    custom tool call mid-stream and something else on the completed message."""
    from litellm.types.utils import (
        ChatCompletionDeltaCustomToolCall,
        ChatCompletionMessageCustomToolCall,
        Delta,
        chat_completion_tool_call_from_dict,
    )

    tool_calls = [
        {"id": "c1", "type": "custom", "custom": {"name": "ApplyPatch", "input": ""}},
        {"id": "c2", "custom": {"name": "ApplyPatch", "input": "x"}},
        {"id": "c3", "type": "function", "function": {"name": "g", "arguments": "{}"}},
    ]
    for tool_call in tool_calls:
        message_parsed = chat_completion_tool_call_from_dict(dict(tool_call))
        delta_parsed = Delta(tool_calls=[dict(tool_call, index=0)]).tool_calls[0]
        assert isinstance(message_parsed, ChatCompletionMessageCustomToolCall) == isinstance(
            delta_parsed, ChatCompletionDeltaCustomToolCall
        )


def test_message_with_mixed_function_and_custom_tool_calls():
    from litellm.types.utils import (
        ChatCompletionMessageCustomToolCall,
        ChatCompletionMessageToolCall,
        Message,
    )

    message = Message(
        content=None,
        role="assistant",
        tool_calls=[
            {"id": "call_c", "type": "custom", "custom": {"name": "ApplyPatch", "input": "patch"}},
            {"id": "call_f", "type": "function", "function": {"name": "f", "arguments": "{}"}},
        ],
    )
    assert isinstance(message.tool_calls[0], ChatCompletionMessageCustomToolCall)
    assert isinstance(message.tool_calls[1], ChatCompletionMessageToolCall)
    dumped = message.model_dump()["tool_calls"]
    assert dumped[0] == {"id": "call_c", "type": "custom", "custom": {"name": "ApplyPatch", "input": "patch"}}
    assert "custom" not in dumped[1]


def test_delta_custom_tool_call_first_and_continuation_chunks():
    from litellm.types.utils import ChatCompletionDeltaCustomToolCall, Delta

    first_chunk_tc = {
        "index": 0,
        "id": "call_TBs",
        "function": None,
        "type": "custom",
        "custom": {"name": "ApplyPatch", "input": ""},
    }
    continuation_tc = {"index": 0, "id": None, "function": None, "type": None, "custom": {"input": "***"}}

    first_delta = Delta(role="assistant", tool_calls=[first_chunk_tc])
    assert isinstance(first_delta.tool_calls[0], ChatCompletionDeltaCustomToolCall)
    first_dump = first_delta.model_dump()["tool_calls"][0]
    assert first_dump["type"] == "custom"
    assert first_dump["custom"] == {"name": "ApplyPatch", "input": ""}
    assert "function" not in first_dump

    continuation_delta = Delta(tool_calls=[continuation_tc])
    cont_dump = continuation_delta.model_dump()["tool_calls"][0]
    assert cont_dump["type"] is None
    assert cont_dump["custom"]["input"] == "***"
    assert "function" not in cont_dump


def test_delta_function_tool_call_unchanged_by_custom_support():
    from litellm.types.utils import ChatCompletionDeltaToolCall, Delta

    delta = Delta(tool_calls=[{"index": 0, "id": "c2", "type": "function", "function": {"name": "g", "arguments": ""}}])
    assert isinstance(delta.tool_calls[0], ChatCompletionDeltaToolCall)
    assert "custom" not in delta.model_dump()["tool_calls"][0]


def test_image_response_keeps_background():
    """https://github.com/BerriAI/litellm/issues/38649"""
    response = ImageResponse(created=1, data=[{"b64_json": "aGk="}], background="transparent", output_format="png")
    assert response.background == "transparent"
    assert response.model_dump()["background"] == "transparent"


def test_image_response_serialization_honors_dump_options():
    response: Final = ImageResponse(
        data=[
            ImageObject(
                url="https://example.com/image.png",
                provider_specific_fields={"width": 1024, "height": 1536, "content_type": "image/png"},
            )
        ]
    )
    expected: Final = [
        {
            "url": "https://example.com/image.png",
            "provider_specific_fields": {"width": 1024, "height": 1536, "content_type": "image/png"},
        }
    ]
    assert response.model_dump(exclude_none=True)["data"] == expected
    assert json.loads(response.model_dump_json(exclude_none=True))["data"] == expected
    assert response.model_dump()["data"][0]["provider_specific_fields"] == expected[0]["provider_specific_fields"]
    assert "url" not in response.model_dump(exclude={"data": {0: {"url"}}})["data"][0]
    assert response.model_dump(include={"data": {"__all__": {"url"}}})["data"] == [
        {"url": "https://example.com/image.png"}
    ]
    assert response.model_dump(include={"data": {0: True}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": {"width": 1024, "height": 1536, "content_type": "image/png"},
        }
    ]
    assert response.model_dump(exclude={"data": {0: True}})["data"] == []

    two_image_response: Final = ImageResponse(
        data=[
            ImageObject(url="https://example.com/image.png"),
            ImageObject(url="https://example.com/second-image.png"),
        ]
    )
    assert two_image_response.model_dump(exclude={"data": {1}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": None,
        }
    ]
    assert two_image_response.model_dump(exclude={"data": {-1}})["data"] == [
        {
            "b64_json": None,
            "revised_prompt": None,
            "url": "https://example.com/image.png",
            "provider_specific_fields": None,
        }
    ]
    assert two_image_response.model_dump(include={"data": {-1: {"url"}}})["data"] == [
        {"url": "https://example.com/second-image.png"}
    ]


@pytest.mark.parametrize(
    ("completion_tokens", "text_tokens", "reasoning_tokens", "other_modality_tokens", "expected_text_tokens"),
    (
        pytest.param(50, 30, 20, 0, 30, id="details_sum_to_completion_is_a_no_op"),
        pytest.param(34, 30, 24, 0, 10, id="strip_is_capped_at_the_over_sum"),
        pytest.param(100, 100, 10, 70, 90, id="only_the_reasoning_share_is_stripped_when_text_over_reports_further"),
        pytest.param(10, 5, 20, 0, 0, id="text_never_goes_negative_when_reasoning_exceeds_it"),
    ),
)
def test_text_tokens_without_nested_reasoning_clamps(
    completion_tokens: int,
    text_tokens: int,
    reasoning_tokens: int,
    other_modality_tokens: int,
    expected_text_tokens: int,
) -> None:
    """The strip never exceeds the reasoning share, the reported text, or the over-sum past completion_tokens."""

    assert (
        text_tokens_without_nested_reasoning(
            completion_tokens=completion_tokens,
            text_tokens=text_tokens,
            reasoning_tokens=reasoning_tokens,
            other_modality_tokens=other_modality_tokens,
        )
        == expected_text_tokens
    )


@pytest.mark.parametrize(
    ("fields", "reports", "source"),
    (
        pytest.param({}, False, "none", id="no_field"),
        pytest.param({"cost": 0.123}, False, "none", id="price_only"),
        pytest.param({"cost": 0}, False, "none", id="whole_price_only"),
        pytest.param({"cost_in_usd_ticks": 37756000}, False, "none", id="price_in_ticks_only"),
        pytest.param({"input_tokens": 0}, True, "provider", id="explicit_zero"),
        pytest.param({"input_tokens": 0, "cost": 0.123}, True, "provider", id="explicit_zero_beside_a_price"),
        pytest.param({"prompt_tokens_details": {"cached_tokens": 0}}, True, "provider", id="count_in_details"),
        pytest.param({"server_tool_use": {"web_search_requests": 3}}, True, "provider", id="server_tool_count_only"),
        pytest.param(
            {"cost_in_usd_ticks": 37756000, "server_tool_use": {"web_search_requests": 0}},
            True,
            "provider",
            id="server_tool_count_beside_a_price_in_ticks",
        ),
        pytest.param({"server_tool_use": {"web_search_requests": None}}, False, "none", id="server_tool_nulls_only"),
        pytest.param(
            {"promptTokensDetails": [{"modality": "TEXT", "token_count": 0}]},
            True,
            "provider",
            id="snake_case_gemini_detail_count_only",
        ),
        pytest.param(
            {"server_tool_use": {"web_fetch_requests": 3}}, True, "provider", id="anthropic_web_fetch_count_only"
        ),
        pytest.param({"num_sources_used": 2}, True, "provider", id="xai_sources_count_only"),
        pytest.param({"num_server_side_tools_used": 2}, True, "provider", id="xai_server_side_tools_count_only"),
        pytest.param({"citation_tokens": 5}, True, "provider", id="perplexity_citation_count_only"),
        pytest.param({"num_search_queries": 1}, True, "provider", id="perplexity_search_query_count_only"),
        pytest.param({"search_queries": 1}, True, "provider", id="perplexity_search_queries_count_only"),
    ),
)
def test_a_usage_reports_a_count_where_a_count_field_holds_a_whole_number(
    fields: Mapping[str, object], reports: bool, source: str
) -> None:
    """
    A count is a whole number in a count field at any depth, a server tool count as much as a token count. A price is
    none, as a fraction or as a whole number of ticks
    """
    assert reports_a_usage_count(MappingProxyType(fields)) is reports
    assert Usage(**fields).usage_source == source


_USAGE_SHAPES: Final = (
    Usage,
    ResponseAPIUsage,
    AnthropicUsage,
    UsageDelta,
    AnthropicResponseUsageBlock,
    AnthropicOutputTokensDetails,
    UsageMetadata,
    XAIUsage,
)
"""The shapes of the usage objects LiteLLM reads a count from, each with every model and TypedDict it nests"""

_SENT_FIELDS: Final = TypeAdapter(Mapping[str, object])
_SENT_ITEMS: Final = TypeAdapter(tuple[object, ...])

_PARSER_READ_USAGES: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "gemini-usage-metadata-with-a-snake-case-detail": {
            "promptTokenCount": 5,
            "promptTokensDetails": [{"modality": "TEXT", "token_count": 5}],
        },
        "vertex-agent-engine-usage-metadata": {
            "prompt_token_count": 100,
            "candidates_token_count": 50,
            "total_token_count": 150,
        },
        "deepseek-usage-with-cache-hits": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "prompt_cache_hit_tokens": 4,
        },
    }
)
"""
Usages carrying the count keys LiteLLM's parsers read beyond the typed usage shapes: the Gemini parsers read a detail's
`token_count` beside `tokenCount`, the Vertex Agent Engine parser reads snake_case usage metadata, and Usage reads
DeepSeek's cache hits
"""


def _field_annotations(shape: type) -> Mapping[str, object]:
    if issubclass(shape, BaseModel):
        return MappingProxyType({field: info.annotation for field, info in shape.model_fields.items()})
    return MappingProxyType(get_type_hints(shape))


def _named_types(annotation: object) -> tuple[object, ...]:
    """The types an annotation names, through its unions, containers and qualifiers"""
    arguments: Final = get_args(annotation)
    return tuple(chain.from_iterable(map(_named_types, arguments))) if arguments else (annotation,)


def _is_shape(kind: object) -> TypeGuard[type]:
    return is_typeddict(kind) or (isinstance(kind, type) and issubclass(kind, BaseModel))


def _numeric_fields(shape: type) -> frozenset[str]:
    """Every field of `shape`, and of each shape it nests, whose annotation admits an int or a float"""
    named: Final = MappingProxyType(
        {field: _named_types(annotation) for field, annotation in _field_annotations(shape).items()}
    )
    numeric: Final = frozenset(field for field, kinds in named.items() if int in kinds or float in kinds)
    nested: Final = frozenset(filter(_is_shape, chain.from_iterable(named.values())))
    return numeric.union(*map(_numeric_fields, nested))


def _numeric_keys(usage: object) -> frozenset[str]:
    """Every key of a usage as a provider sent it, at any depth of its mappings and lists, that holds a number"""
    if isinstance(usage, Mapping):
        fields: Final = _SENT_FIELDS.validate_python(usage)
        numeric: Final = frozenset(
            key for key, value in fields.items() if isinstance(value, int | float) and not isinstance(value, bool)
        )
        return numeric.union(*map(_numeric_keys, fields.values()))
    if isinstance(usage, list | tuple):
        return frozenset[str]().union(*map(_numeric_keys, _SENT_ITEMS.validate_python(usage)))
    return frozenset()


def _sdk_usage_types() -> frozenset[type]:
    """
    Every pydantic usage type the installed Anthropic and OpenAI SDKs declare: each class in their types packages whose
    name says Usage, found by importing every module there
    """
    import anthropic.types
    import openai.types

    packages: Final = (anthropic.types, openai.types)
    module_infos: Final = chain.from_iterable(
        walk_packages(package.__path__, f"{package.__name__}.") for package in packages
    )
    modules: Final = (*packages, *(import_module(info.name) for info in module_infos))
    members: Final = chain.from_iterable(getmembers(module, _is_sdk_usage_type) for module in modules)
    return frozenset(member for _, member in members)


def _is_sdk_usage_type(member: object) -> TypeGuard[type]:
    return isinstance(member, type) and issubclass(member, BaseModel) and "Usage" in member.__name__


def _usage_owner(node: ast.AST) -> bool:
    """Whether an expression names a usage object: its name, its attribute or the key it reads says usage"""
    match node:
        case ast.Name(id=name):
            return "usage" in name.lower()
        case ast.Attribute(attr=attr):
            return "usage" in attr.lower()
        case ast.Subscript(slice=ast.Constant(value=str() as key)):
            return "usage" in key.lower()
        case ast.Call(func=ast.Attribute(attr="get"), args=[ast.Constant(value=str() as key), *_]):
            return "usage" in key.lower()
        case _:
            return False


def _constant_key(node: ast.AST) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _callee_name(func: ast.AST) -> str:
    match func:
        case ast.Name(id=name):
            return name
        case ast.Attribute(attr=attr):
            return attr
        case _:
            return ""


def _usage_keys_at(node: ast.AST, called: frozenset[int]) -> tuple[str, ...]:
    """
    The usage keys one node reads, writes or builds: a get, item, membership, getattr or setattr on a usage object,
    an attribute read on one, a keyword of a call to a usage type, or a key of a mapping sent as a usage
    """
    match node:
        case ast.Call(func=ast.Attribute(attr="get" | "pop" | "setdefault", value=owner), args=[first, *_]) if (
            _usage_owner(owner)
        ):
            return tuple(filter(None, (_constant_key(first),)))
        case ast.Call(func=ast.Name(id="getattr" | "setattr" | "hasattr"), args=[owner, first, *_]) if _usage_owner(
            owner
        ):
            return tuple(filter(None, (_constant_key(first),)))
        case ast.Call(func=func, keywords=keywords) if "Usage" in _callee_name(func):
            return tuple(keyword.arg for keyword in keywords if keyword.arg is not None)
        case ast.Subscript(value=owner, slice=first) if _usage_owner(owner):
            return tuple(filter(None, (_constant_key(first),)))
        case ast.Compare(left=first, ops=[ast.In() | ast.NotIn()], comparators=[owner]) if _usage_owner(owner):
            return tuple(filter(None, (_constant_key(first),)))
        case ast.Attribute(value=owner, attr=attr) if id(node) not in called and _usage_owner(owner):
            return (attr,)
        case ast.Dict(keys=dict_keys, values=values):
            pairs: Final = zip(dict_keys, values, strict=True)
            return tuple(chain.from_iterable(_literal_keys(value) for key, value in pairs if _names_a_usage(key)))
        case _:
            return ()


def _names_a_usage(key: ast.AST | None) -> bool:
    return key is not None and "usage" in (_constant_key(key) or "").lower()


def _literal_keys(value: ast.AST) -> tuple[str, ...]:
    return tuple(filter(None, map(_constant_key, value.keys))) if isinstance(value, ast.Dict) else ()


def _usage_keys_in(tree: ast.AST) -> Iterator[str]:
    called: Final = frozenset(id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call))
    return chain.from_iterable(_usage_keys_at(node, called) for node in ast.walk(tree))


def _parser_usage_keys() -> frozenset[str]:
    """Every key the provider parsers under litellm/llms read from, write to or build a usage object with"""
    parsers: Final = sorted((pathlib.Path(litellm.__file__).parent / "llms").rglob("*.py"))
    trees: Final = (ast.parse(path.read_text(), filename=str(path)) for path in parsers)
    return frozenset(chain.from_iterable(map(_usage_keys_in, trees)))


_PASS_THROUGH_USAGE_SCHEMAS: Final[Mapping[str, tuple[str, str, frozenset[str]]]] = MappingProxyType(
    {
        "xai": (
            "https://api.x.ai/api-docs/openapi.json",
            "2026-12-20",
            frozenset(
                {
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "input_tokens",
                    "output_tokens",
                    "cost_in_usd_ticks",
                    "cost_in_nano_usd",
                    "num_sources_used",
                    "num_server_side_tools_used",
                    "prompt_tokens_details",
                    "completion_tokens_details",
                    "input_tokens_details",
                    "output_tokens_details",
                    "context_details",
                    "server_side_tool_usage_details",
                    "accepted_prediction_tokens",
                    "audio_tokens",
                    "reasoning_tokens",
                    "rejected_prediction_tokens",
                    "cached_tokens",
                    "image_tokens",
                    "text_tokens",
                    "code_interpreter_calls",
                    "document_search_calls",
                    "file_search_calls",
                    "image_generation_calls",
                    "mcp_calls",
                    "web_search_calls",
                    "x_posts_fetched",
                    "x_search_calls",
                    "x_users_fetched",
                }
            ),
        ),
        "deepseek": (
            "https://api-docs.deepseek.com/api/create-chat-completion/",
            "2026-12-20",
            frozenset(
                {
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "prompt_tokens_details",
                    "completion_tokens_details",
                    "cached_tokens",
                    "prompt_cache_hit_tokens",
                    "prompt_cache_miss_tokens",
                    "reasoning_tokens",
                    "safety_tokens",
                    "server_tool_use",
                    "tool_search",
                    "tool_fetch",
                    "tool_image_search",
                }
            ),
        ),
        "perplexity": (
            "https://docs.perplexity.ai/openapi.json",
            "2026-12-20",
            frozenset(
                {
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                    "citation_tokens",
                    "num_search_queries",
                    "reasoning_tokens",
                    "search_context_size",
                    "cost",
                }
            ),
        ),
    }
)
"""
The usage fields of the pass-through providers whose parsers hand the provider's usage to Usage without reading its
keys, so no scan of LiteLLM's own code can find them. Each holds the provider's published schema, its URL and the day
it was read: xAI's Usage and ModelUsage with their detail schemas, DeepSeek's chat completion usage, and Perplexity's
UsageInfo
"""


def _pass_through_schema_fields() -> frozenset[str]:
    return frozenset[str]().union(*(fields for _, _, fields in _PASS_THROUGH_USAGE_SCHEMAS.values()))


def _wire_name(attribute: str) -> str:
    """The key a provider sends for an SDK attribute: google-genai names it in snake_case and sends it in camelCase"""
    head, *rest = attribute.split("_")
    return head + "".join(word.capitalize() for word in rest)


def _google_usage_fields() -> frozenset[str]:
    """
    Every numeric field of the installed google-genai SDK's usage types, under the wire names LiteLLM's Gemini and
    Vertex parsers read
    """
    from google.genai import types as google_types

    usage_types: Final = frozenset(member for _, member in getmembers(google_types, _is_sdk_usage_type))
    declared: Final = frozenset[str]().union(*map(_numeric_fields, usage_types))
    return frozenset(_wire_name(field) for field in declared if not field.startswith("_"))


def _found_usage_fields() -> Mapping[str, frozenset[str]]:
    """Every usage field, by where it was found: outside LiteLLM first, then LiteLLM's own shapes and parsers"""
    return MappingProxyType(
        {
            "installed SDK usage types": frozenset[str]().union(*map(_numeric_fields, _sdk_usage_types())),
            "installed google-genai usage types": _google_usage_fields(),
            "published pass-through schemas": _pass_through_schema_fields(),
            "provider parsers": _parser_usage_keys(),
            "LiteLLM usage shapes": frozenset[str]().union(*map(_numeric_fields, _USAGE_SHAPES)),
            "usages the parsers read": frozenset[str]().union(
                *map(_numeric_keys, _PARSER_READ_USAGES.values()),
                *map(_numeric_keys, _SERVER_TOOL_ONLY_USAGES.values()),
            ),
        }
    )


def _classification_gaps(
    found: Mapping[str, frozenset[str]], counts: frozenset[str], non_counts: frozenset[str]
) -> Mapping[str, frozenset[str]]:
    everything: Final = frozenset[str]().union(*found.values())
    classified: Final = counts | non_counts
    return MappingProxyType(
        {
            "unclassified": everything - classified,
            "classified but found nowhere": classified - everything,
            "both a count and not": counts & non_counts,
        }
    )


def test_every_usage_field_found_outside_the_table_is_classified() -> None:
    """
    Every numeric field of the installed SDKs' usage types, every field of the pass-through providers' published
    schemas, every key a provider parser reads or keeps on a usage, and every numeric field of LiteLLM's usage shapes
    is a count or not, and the table lists nothing found nowhere. A source that finds nothing is a failure, not a pass
    """
    found: Final = _found_usage_fields()
    gaps: Final = _classification_gaps(found, USAGE_COUNT_FIELDS, USAGE_NON_COUNT_FIELDS)

    assert [source for source, fields in found.items() if not fields] == []
    assert {kind: sorted(fields) for kind, fields in gaps.items() if fields} == {}


def test_the_completeness_check_reports_a_count_left_out_of_the_table() -> None:
    """
    With web_fetch_requests, a count the installed Anthropic SDK declares, taken out of the table, the check reports
    exactly that field unclassified, so a count left out of the table cannot pass unseen
    """
    found: Final = _found_usage_fields()
    gaps: Final = _classification_gaps(found, USAGE_COUNT_FIELDS - {"web_fetch_requests"}, USAGE_NON_COUNT_FIELDS)

    assert "web_fetch_requests" in found["installed SDK usage types"]
    assert gaps["unclassified"] == {"web_fetch_requests"}


def test_the_completeness_check_reports_a_pass_through_count_no_other_source_knows() -> None:
    """
    A count only a pass-through provider's schema lists, with its own entry in the table and in LiteLLM's types taken
    away, is still reported: xAI's num_sources_used is the field whose omission round 3 shipped
    """
    found: Final = MappingProxyType(
        {
            source: fields - {"num_sources_used"} if source != "published pass-through schemas" else fields
            for source, fields in _found_usage_fields().items()
        }
    )
    gaps: Final = _classification_gaps(found, USAGE_COUNT_FIELDS - {"num_sources_used"}, USAGE_NON_COUNT_FIELDS)

    assert found["published pass-through schemas"] & {"num_sources_used"} == {"num_sources_used"}
    assert gaps["unclassified"] == {"num_sources_used"}


def test_the_completeness_check_fails_when_the_pass_through_source_finds_nothing() -> None:
    """A source that enumerates nothing is a failure, not a pass, so an emptied fixture source cannot read as clean"""
    found: Final = MappingProxyType(
        {
            source: frozenset[str]() if source == "published pass-through schemas" else fields
            for source, fields in _found_usage_fields().items()
        }
    )

    assert [source for source, fields in found.items() if not fields] == ["published pass-through schemas"]


@pytest.mark.parametrize("field", sorted(USAGE_NON_COUNT_FIELDS))
def test_a_count_nested_under_a_field_that_holds_no_count_is_still_a_count(field: str) -> None:
    """The predicate walks every mapping and list, so a field that holds no count of its own never hides one"""
    assert reports_a_usage_count(MappingProxyType({field: {"input_tokens": 0}}))
    assert reports_a_usage_count(MappingProxyType({field: [{"input_tokens": 0}]}))


_SERVER_TOOL_ONLY_USAGES: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "anthropic-stream-web-search-beside-a-null-cache-split": {
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 2},
        },
        "anthropic-stream-web-search-only": {"server_tool_use": {"web_search_requests": 3}},
        "anthropic-stream-web-search-and-zero-tool-search-beside-null-cache-counts": {
            "cache_creation_input_tokens": None,
            "cache_read_input_tokens": None,
            "server_tool_use": {"web_search_requests": 4, "tool_search_requests": 0},
        },
        "anthropic-stream-tool-search-beside-null-web-search-and-cache-counts": {
            "cache_creation_input_tokens": None,
            "cache_read_input_tokens": None,
            "server_tool_use": {"web_search_requests": None, "tool_search_requests": 4},
        },
        "chat-stream-web-search-beside-a-null-prompt": {
            "prompt_tokens": None,
            "server_tool_use": {"web_search_requests": 1, "tool_search_requests": None},
        },
        "anthropic-whole-zero-web-search-and-tool-search-beside-a-null-output": {
            "output_tokens": None,
            "cache_creation_input_tokens": None,
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 0, "tool_search_requests": 3},
        },
        "chat-whole-tool-search-beside-null-token-counts": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "total_tokens": None,
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": None, "tool_search_requests": 3},
        },
        "chat-whole-zero-web-search-beside-empty-prompt-details": {
            "prompt_tokens_details": {},
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": 0},
        },
        "chat-whole-tool-search-beside-a-null-reasoning-count": {
            "prompt_tokens_details": None,
            "completion_tokens_details": {"reasoning_tokens": None},
            "server_tool_use": {"web_search_requests": None, "tool_search_requests": 2},
        },
        "chat-whole-web-search-beside-null-prompt-total-and-cached": {
            "prompt_tokens": None,
            "total_tokens": None,
            "prompt_tokens_details": {"cached_tokens": None},
            "server_tool_use": {"web_search_requests": 3, "tool_search_requests": None},
        },
        "chat-whole-tool-search-beside-a-null-total": {
            "total_tokens": None,
            "prompt_tokens_details": {},
            "server_tool_use": {"web_search_requests": None, "tool_search_requests": 3},
        },
        "chat-whole-web-and-tool-search-beside-null-sides-and-cached": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "prompt_tokens_details": {"cached_tokens": None},
            "server_tool_use": {"web_search_requests": 1, "tool_search_requests": 1},
        },
        "chat-whole-web-and-tool-search-beside-null-completion-and-total": {
            "completion_tokens": None,
            "total_tokens": None,
            "prompt_tokens_details": {},
            "server_tool_use": {"web_search_requests": 3, "tool_search_requests": 4},
        },
        "chat-whole-web-and-tool-search-beside-null-sides": {
            "prompt_tokens": None,
            "completion_tokens": None,
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": 4, "tool_search_requests": 2},
        },
        "anthropic-cut-stream-web-and-tool-search-beside-a-null-cache-write": {
            "cache_creation_input_tokens": None,
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 1, "tool_search_requests": 1},
        },
        "messages-stream-web-search-only": {"server_tool_use": {"web_search_requests": 5}},
        "messages-whole-web-and-tool-search-beside-a-null-output": {
            "output_tokens": None,
            "cache_creation_input_tokens": None,
            "server_tool_use": {"web_search_requests": 3, "tool_search_requests": 1},
        },
        "responses-anthropic-stream-web-and-tool-search-beside-a-null-cache-split": {
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 1, "tool_search_requests": 2},
        },
        "responses-anthropic-stream-web-and-tool-search-beside-a-null-input": {
            "input_tokens": None,
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 4, "tool_search_requests": 3},
        },
        "responses-anthropic-stream-web-search-beside-null-input-and-cache-counts": {
            "input_tokens": None,
            "cache_creation_input_tokens": None,
            "cache_read_input_tokens": None,
            "server_tool_use": {"web_search_requests": 5},
        },
        "responses-anthropic-stream-tool-search-beside-a-null-5m-cache-write": {
            "cache_read_input_tokens": None,
            "cache_creation": {"ephemeral_5m_input_tokens": None},
            "server_tool_use": {"tool_search_requests": 1},
        },
        "responses-anthropic-stream-tool-search-beside-null-input-and-1h-cache-write": {
            "input_tokens": None,
            "cache_creation": {"ephemeral_1h_input_tokens": None},
            "server_tool_use": {"tool_search_requests": 1},
        },
        "responses-anthropic-stream-zero-web-search-beside-a-null-input": {
            "input_tokens": None,
            "cache_read_input_tokens": None,
            "cache_creation": None,
            "server_tool_use": {"web_search_requests": 0, "tool_search_requests": None},
        },
        "text-stream-web-and-tool-search-beside-a-null-completion": {
            "completion_tokens": None,
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": 3, "tool_search_requests": 3},
        },
        "text-whole-zero-web-search-and-tool-search-beside-null-details": {
            "prompt_tokens_details": None,
            "completion_tokens_details": None,
            "server_tool_use": {"web_search_requests": 0, "tool_search_requests": 2},
        },
    }
)
"""
Usages whose only count is a server tool count, every token count null or left out, on each route and mode that
carries one, as LiteLLM reads each for the report decision: the first delivered usage carrying a count, a
message_start without its output cursor
"""


@pytest.mark.parametrize("case_id", list(_SERVER_TOOL_ONLY_USAGES), ids=list(_SERVER_TOOL_ONLY_USAGES))
def test_a_usage_counting_only_its_server_tool_calls_is_the_providers_report(case_id: str) -> None:
    """
    A usage whose only count is a server tool count, every token count null or left out, is the provider's report,
    and without its server tool counts it reports none
    """
    reported: Final = _SERVER_TOOL_ONLY_USAGES[case_id]
    without_tool_counts: Final = {field: value for field, value in reported.items() if field != "server_tool_use"}

    assert reports_a_usage_count(reported) is True
    assert reports_a_usage_count(without_tool_counts) is False


def test_a_usage_count_nested_in_read_only_mappings_is_reported() -> None:
    nested: Final = MappingProxyType({"cache_creation": MappingProxyType({"ephemeral_5m_input_tokens": 5})})

    assert reports_a_usage_count(nested) is True
    assert reports_a_usage_count(MappingProxyType({"promptTokensDetails": ({"tokenCount": 0},)})) is True


def test_a_count_a_copy_sets_is_reported() -> None:
    """A count set through model_copy is the provider's report, as one assigned to the usage is"""
    copied: Final = Usage().model_copy(update={"prompt_tokens": 7})

    assert copied.prompt_tokens == 7
    assert not copied.is_unreported("prompt_tokens")
    assert copied.usage_source == "provider"


@pytest.mark.parametrize("response_type", (ModelResponse, ModelResponseStream), ids=("response", "stream-chunk"))
def test_a_response_holds_a_usage_as_v1_106_3_reads_it_and_keeps_where_its_counts_came_from(
    response_type: type[ModelResponse] | type[ModelResponseStream],
) -> None:
    """
    A response reads a Usage's fields as v1.106.3 does, so prompt details OpenAI's type gave it answer every detail
    field LiteLLM reads, and it keeps which counts the provider left out
    """
    usage: Final = Usage(completion_tokens=10, total_tokens=10)
    usage.prompt_tokens_details = PromptTokensDetails(cached_tokens=3)

    held: Final = response_type(usage=usage).usage

    assert isinstance(held, Usage)
    assert held.prompt_tokens_details is not None
    assert (held.prompt_tokens_details.cached_tokens, held.prompt_tokens_details.image_tokens) == (3, None)
    assert (held.is_unreported("prompt_tokens"), held.is_unreported("completion_tokens")) == (True, False)


def test_a_usage_equals_one_built_from_the_same_counts_whichever_the_provider_left_out() -> None:
    """Which counts the provider left out is no part of a usage's value: equal counts make equal usages"""
    without_prompt: Final = Usage(completion_tokens=10, total_tokens=10)

    assert without_prompt.is_unreported("prompt_tokens")
    assert without_prompt == Usage(prompt_tokens=0, completion_tokens=10, total_tokens=10)
    assert without_prompt != Usage(prompt_tokens=1, completion_tokens=10, total_tokens=11)
