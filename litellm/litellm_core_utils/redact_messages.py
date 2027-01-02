# +-----------------------------------------------+
# |                                               |
# |           Give Feedback / Get Help            |
# | https://github.com/BerriAI/litellm/issues/new |
# |                                               |
# +-----------------------------------------------+
#
#  Thank you users! We ❤️ you! - Krrish & Ishaan

import asyncio
import copy
import inspect
import pickle
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import accumulate, chain, islice, repeat, takewhile
from types import MappingProxyType, MemberDescriptorType
from typing import TYPE_CHECKING, Any, Final, TypeVar, get_args

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

import litellm
from litellm.constants import REDACTED_BY_LITELLM
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.classifier_logging import without_classifier_audit
from litellm.litellm_core_utils.core_helpers import (
    get_metadata_variable_name_from_kwargs,
)
from litellm.litellm_core_utils.served_output_texts import SERVED_OUTPUT_TEXTS_KEY
from litellm.llms.base_llm.guardrail_translation.utils import stream_item_field, stream_item_items
from litellm.llms.vertex_ai.common_utils import (
    redact_vertex_ai_metadata_from_litellm_params,
    redact_vertex_ai_metadata_from_logged_object,
)
from litellm.secret_managers.main import str_to_bool
from litellm.types.router import BaselineRouteStamp
from litellm.types.utils import StandardCallbackDynamicParams, StandardLoggingRecoveredProviderError

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import (
        Logging as _LiteLLMLoggingObject,
    )

    LiteLLMLoggingObject = _LiteLLMLoggingObject
else:
    LiteLLMLoggingObject = Any


def redact_message_input_output_from_custom_logger(
    litellm_logging_obj: LiteLLMLoggingObject, result, custom_logger: CustomLogger
):
    if hasattr(custom_logger, "message_logging") and custom_logger.message_logging is not True:
        return perform_redaction(litellm_logging_obj.model_call_details, result, redact_streaming_responses=False)
    return result


def redact_streaming_responses_for_custom_logger(model_call_details: dict, custom_logger: CustomLogger) -> dict:
    """
    Returns a copy of model_call_details whose streaming response entries are redacted deepcopies
    when the custom logger has opted out of message logging. The shared model_call_details is left
    untouched so other callbacks still receive the unredacted response.
    """
    if not (hasattr(custom_logger, "message_logging") and custom_logger.message_logging is not True):
        return model_call_details
    redacted_entries: Final = {
        streaming_key: redacted_response_copy(model_call_details[streaming_key])
        for streaming_key in _STREAMED_RESPONSE_KEYS
        if model_call_details.get(streaming_key) is not None
    }
    if not redacted_entries:
        return model_call_details
    return {**model_call_details, **redacted_entries}


DEEPCOPY_REFUSALS: Final = (
    TypeError,
    copy.Error,
    pickle.PickleError,
    AttributeError,
    RecursionError,
    NotImplementedError,
)
_COPIED_LEVELS: Final = 64
_REDACTED_FIELDS: Final = ("choices", "output", "instructions")
_OBJECT_DICT: Final = TypeAdapter(dict[object, object])
_RESPONSE_ITEMS: Final = TypeAdapter(tuple[object, ...])
_Copied: Final = TypeVar("_Copied")


def _logged_copy(value: _Copied) -> _Copied:
    try:
        return copy.deepcopy(value)
    except DEEPCOPY_REFUSALS:
        return copy.deepcopy(value, dict(_fallback_copy_memo(value)))


def _children(node: object) -> tuple[object, ...]:
    if isinstance(node, BaseModel):
        return (
            *vars(node).values(),
            *(node.__pydantic_extra__ or {}).values(),
            *(node.__pydantic_private__ or {}).values(),
        )
    if isinstance(node, dict):
        return tuple(chain.from_iterable(_OBJECT_DICT.validate_python(node).items()))
    if isinstance(node, (list, tuple)):
        return _RESPONSE_ITEMS.validate_python(node)
    return tuple(vars(node).values()) if hasattr(node, "__dict__") else _slot_values(node)


def _slot_names(node: object) -> tuple[str, ...]:
    attributes: Final = chain.from_iterable(vars(owner).items() for owner in type(node).__mro__)
    return tuple(name for name, attribute in attributes if isinstance(attribute, MemberDescriptorType))


def _slot_values(node: object) -> tuple[object, ...]:
    return tuple(getattr(node, name) for name in _slot_names(node) if hasattr(node, name))


def _takes_writes(node: object) -> bool:
    return isinstance(node, dict) or bool(_children(node)) or hasattr(node, "__dict__") or bool(_slot_names(node))


def _is_copyable(leaf: object) -> bool:
    try:
        copy.deepcopy(leaf)
    except DEEPCOPY_REFUSALS:
        return False
    return True


@dataclass(frozen=True, slots=True)
class _CopyWalk:
    frontier: tuple[object, ...]
    seen: frozenset[int]


def _next_copy_walk(walk: _CopyWalk, _: object) -> _CopyWalk:
    children: Final = chain.from_iterable(_children(node) for node in walk.frontier)
    fresh: Final = tuple({id(child): child for child in children if id(child) not in walk.seen}.values())
    return _CopyWalk(frontier=fresh, seen=walk.seen | frozenset(id(child) for child in fresh))


def _copy_levels(value: object) -> tuple[_CopyWalk, ...]:
    walks: Final = accumulate(
        repeat(None), _next_copy_walk, initial=_CopyWalk(frontier=(value,), seen=frozenset({id(value)}))
    )
    return tuple(islice(takewhile(lambda walk: bool(walk.frontier), walks), _COPIED_LEVELS + 1))


def _subtree(root: object) -> Iterator[object]:
    return chain.from_iterable(walk.frontier for walk in _copy_levels(root))


def _present_fields(node: object, names: tuple[str, ...]) -> tuple[object, ...]:
    return tuple(value for name in names if (value := stream_item_field(node, name)) is not None)


def _redacted_nodes(value: object) -> frozenset[int]:
    responses: Final = (value, *_present_fields(value, ("response",)))
    hidden_params: Final = chain.from_iterable(_present_fields(response, ("_hidden_params",)) for response in responses)
    redacted_fields: Final = chain.from_iterable(_present_fields(response, _REDACTED_FIELDS) for response in responses)
    subtrees: Final = chain.from_iterable(_subtree(root) for root in redacted_fields)
    return frozenset(id(node) for node in chain(responses, hidden_params, subtrees))


def _fallback_copy_memo(value: object) -> Iterator[tuple[int, object]]:
    levels: Final = _copy_levels(value)
    redacted: Final = _redacted_nodes(value)
    copied: Final = chain.from_iterable(walk.frontier for walk in levels[:_COPIED_LEVELS])
    shared: Final = (
        node for node in copied if (id(node) not in redacted or not _takes_writes(node)) and not _is_copyable(node)
    )
    too_deep: Final = chain.from_iterable(walk.frontier for walk in levels[_COPIED_LEVELS:])
    return ((id(node), node) for node in chain(shared, too_deep))


def redacted_response_copy(response: object) -> object:
    """A deep copy of a logged response with its chat choices and Responses output redacted, or the marker when the
    response refuses every copy."""
    try:
        redacted_response: Final = _logged_copy(response)
    except DEEPCOPY_REFUSALS:
        return {"text": REDACTED_BY_LITELLM}
    _redact_response_in_place(redacted_response)
    return redacted_response


def _redact_response_in_place(response: object) -> None:
    """Redact chat choices and Responses output on one response, dict or object, each independently of the other."""
    _redact_model_response_dict_choices(stream_item_items(response, "choices"), REDACTED_BY_LITELLM)
    for field in ("output", "instructions"):
        _redact_response_field(response, field)
    if isinstance(response, litellm.ResponsesAPIResponse) and response.reasoning is not None:
        response.reasoning = None  # rebind-ok: redaction rewrites the logged response in place
    if isinstance(response, dict) or stream_item_field(response, "choices") is not None:
        redact_vertex_ai_metadata_from_logged_object(response)


def _redact_tool_calls(tool_calls: Iterable[object] | None) -> None:
    """Redact tool call arguments (assistant tool calls carry prompt-derived data)."""
    for tool_call in tool_calls or ():
        _redact_tool_call(tool_call)


def _redact_tool_call(tool_call: object) -> None:
    function: Final = stream_item_field(tool_call, "function")
    if _as_mapping(function) is not None or hasattr(function, "arguments"):
        _set_output_field(function, "arguments", REDACTED_BY_LITELLM)
    if (custom := stream_item_field(tool_call, "custom")) is not None:
        _set_output_field(tool_call, "custom", _redacted_custom_tool(custom))


def _redacted_custom_tool(custom: object) -> object:
    if stream_item_field(custom, "input") is None:
        return custom
    if isinstance(custom, BaseModel):
        return custom.model_copy(update={"input": REDACTED_BY_LITELLM})
    return {**(_as_mapping(custom) or _named_fields(custom, ("name",))), "input": REDACTED_BY_LITELLM}


def _redact_function_call(function_call: object) -> None:
    """Redact legacy assistant function_call arguments."""
    mapping: Final = _as_mapping(function_call)
    if (mapping is not None and "arguments" in mapping) or hasattr(function_call, "arguments"):
        _set_output_field(function_call, "arguments", REDACTED_BY_LITELLM)


def _redact_choice_content(choice):
    """Helper to redact content in a choice (message or delta)."""
    if isinstance(choice, litellm.Choices):
        if choice.message.content is not None:
            choice.message.content = REDACTED_BY_LITELLM
        if getattr(choice.message, "reasoning_content", None) is not None:
            choice.message.reasoning_content = REDACTED_BY_LITELLM
        if hasattr(choice.message, "thinking_blocks"):
            choice.message.thinking_blocks = None
        _redact_tool_calls(getattr(choice.message, "tool_calls", None))
        _redact_function_call(getattr(choice.message, "function_call", None))
    elif isinstance(choice, litellm.utils.StreamingChoices):
        if choice.delta.content is not None:
            choice.delta.content = REDACTED_BY_LITELLM
        if getattr(choice.delta, "reasoning_content", None) is not None:
            choice.delta.reasoning_content = REDACTED_BY_LITELLM
        if hasattr(choice.delta, "thinking_blocks"):
            choice.delta.thinking_blocks = None
        _redact_tool_calls(getattr(choice.delta, "tool_calls", None))
        _redact_function_call(getattr(choice.delta, "function_call", None))


def _redact_response_field(response: object, field: str) -> None:
    value: Final = stream_item_field(response, field)
    if value is not None:
        _set_output_field(response, field, _redacted_output(value) if field == "output" else REDACTED_BY_LITELLM)


_SHARED_STREAMED_RESPONSE_KEYS: Final = ("complete_streaming_response", "async_complete_streaming_response")
_STREAMED_RESPONSE_KEYS: Final = (*_SHARED_STREAMED_RESPONSE_KEYS, "complete_response")
_OUTPUT_ITEM_TEXT_FIELDS: Final[Mapping[str, tuple[str, ...]]] = MappingProxyType(
    {
        "message": ("text",),
        "reasoning": ("text",),
        "web_search_call": ("text",),
        "compaction": ("text", "encrypted_content"),
        "function_call": ("text", "arguments"),
        "custom_tool_call": ("text", "input"),
        "image_generation_call": ("text", "result", "revised_prompt"),
    }
)
_OUTPUT_ITEM_NAME_FIELDS: Final = ("type", "id", "call_id", "name", "server_label", "status")
_OUTPUT_ITEM_KEPT_FIELDS: Final = (*_OUTPUT_ITEM_NAME_FIELDS, "role")
_OUTPUT_PART_TYPES: Final = frozenset({"output_text", "refusal", "summary_text", "reasoning_text"})
_WEB_ACTION_TEXT_FIELDS: Final = ("query", "url", "pattern")


def _redacted_output(output: object) -> object:
    if not isinstance(output, (list, tuple)):
        return REDACTED_BY_LITELLM
    return [_redacted_output_item(item) for item in _RESPONSE_ITEMS.validate_python(output)]


def _redacted_output_item(item: object) -> object:
    """An item of a type with no rule here keeps only the fields that name it, so the input and output of a tool
    added later never reach a redacted log."""
    if not _is_logged_object(item):
        return REDACTED_BY_LITELLM
    item_type: Final = stream_item_field(item, "type")
    if _is_unknown_type(item_type, _OUTPUT_ITEM_TEXT_FIELDS):
        return _unknown_output_item(item)
    text_fields: Final = _OUTPUT_ITEM_TEXT_FIELDS[item_type] if isinstance(item_type, str) else ("text",)
    action: Final = stream_item_field(item, "action")
    return _allowlisted(
        item,
        _OUTPUT_ITEM_KEPT_FIELDS,
        {
            **{field: REDACTED_BY_LITELLM for field in text_fields if stream_item_field(item, field) is not None},
            **{
                field: _redacted_output_parts(stream_item_field(item, field))
                for field in ("content", "summary")
                if stream_item_field(item, field) is not None
            },
            **({"action": _redacted_web_search_action(action)} if action is not None else {}),
        },
    )


def _redacted_output_parts(parts: object) -> object:
    if not isinstance(parts, (list, tuple)):
        return REDACTED_BY_LITELLM
    return [_redacted_output_part(part) for part in _RESPONSE_ITEMS.validate_python(parts)]


def _redacted_output_part(part: object) -> object:
    if not _is_logged_object(part):
        return REDACTED_BY_LITELLM
    if _is_unknown_type(stream_item_field(part, "type"), _OUTPUT_PART_TYPES):
        return _named_fields(part, ("type",))
    return _allowlisted(
        part,
        ("type",),
        {
            **{
                field: REDACTED_BY_LITELLM
                for field in ("text", "refusal")
                if stream_item_field(part, field) is not None
            },
            **({"annotations": list[object]()} if stream_item_field(part, "annotations") is not None else {}),
        },
    )


def _web_action_redactions(action: Mapping[str, object]) -> Mapping[str, object]:
    return {key: REDACTED_BY_LITELLM for key in _WEB_ACTION_TEXT_FIELDS if action.get(key) is not None}


def _redacted_web_search_action(action: object) -> object:
    if isinstance(action, BaseModel):
        return _allowlisted(action, ("type",), _web_action_redactions(action.model_dump()))
    mapping: Final = _as_mapping(action)
    return REDACTED_BY_LITELLM if mapping is None else _allowlisted(mapping, ("type",), _web_action_redactions(mapping))


def _as_mapping(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None


def _is_logged_object(value: object) -> bool:
    return isinstance(value, BaseModel) or _as_mapping(value) is not None


def _is_unknown_type(value: object, known: Iterable[str]) -> bool:
    return value is not None and not (isinstance(value, str) and value in known)


def _named_fields(holder: object, names: tuple[str, ...]) -> Mapping[str, object]:
    return {name: value for name in names if isinstance(value := stream_item_field(holder, name), str)}


def _unknown_output_item(item: object) -> object:
    """A model whose every other field may be empty keeps its class, so a reply whose output union has no dict member,
    such as a bridged chat reply, still serializes cleanly. Any other item becomes its naming fields."""
    named: Final = _named_fields(item, _OUTPUT_ITEM_NAME_FIELDS)
    if isinstance(item, BaseModel) and all(
        _accepts_none(type(item), name) for name, value in vars(item).items() if value is not None and name not in named
    ):
        return _allowlisted(item, _OUTPUT_ITEM_NAME_FIELDS, {})
    return named


def _accepts_none(model: type[BaseModel], name: str) -> bool:
    field: Final = model.model_fields.get(name)
    return field is None or type(None) in get_args(field.annotation)


def _allowlisted(holder: object, kept: tuple[str, ...], updates: Mapping[str, object]) -> object:
    """The holder with only its string kept fields, its empty fields, and the updates. A model clears every other field
    it holds and a mapping drops them, so a field added to a provider's item later never reaches a redacted log."""
    named: Final = _named_fields(holder, kept)
    if not isinstance(holder, BaseModel):
        empty: Final = {key: None for key, value in (_as_mapping(holder) or {}).items() if value is None}
        return {**empty, **named, **updates}
    held: Final[Mapping[str, object]] = {**vars(holder), **(holder.__pydantic_extra__ or {})}
    cleared: Final = {name: None for name, value in held.items() if value is not None and name not in named}
    return holder.model_copy(update={**cleared, **updates})


def _set_output_field(node: object, field: object, value: object) -> None:
    if isinstance(node, dict):
        node[field] = value  # rebind-ok: redaction rewrites the caller's deep copy in place
    else:
        setattr(node, str(field), value)


def redacted_standard_logging_payload(payload: Mapping[str, object]) -> Mapping[str, object]:
    """
    Return a copy of a ``StandardLoggingPayload`` with its messages and response redacted.

    The success path redacts through ``perform_redaction`` before a callback ever sees the
    payload, but the failure path does not, so a callback that batches both has to redact
    the ones it is handed.
    """
    return _redact_standard_logging_object(payload)


_RECOVERED_PROVIDER_ERRORS: Final = TypeAdapter(tuple[StandardLoggingRecoveredProviderError, ...])


class _RetriedRequestFields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")
    recovered_provider_errors: object = None
    retried_request_body: object = None


def recovered_provider_errors_for_logging(
    errors: Sequence[StandardLoggingRecoveredProviderError], *, redact: bool
) -> Sequence[StandardLoggingRecoveredProviderError]:
    if not redact:
        return errors
    return [{**error, "error_message": REDACTED_BY_LITELLM} for error in errors]


def _redacted_recovered_provider_errors(entries: object) -> Sequence[StandardLoggingRecoveredProviderError] | None:
    if entries is None:
        return None
    try:
        errors: Final = _RECOVERED_PROVIDER_ERRORS.validate_python(entries)
    except ValidationError:
        return None
    return recovered_provider_errors_for_logging(errors, redact=True)


def _standard_logging_copy(payload: Mapping[str, object]) -> Mapping[str, object]:
    """A copy to redact. When part of the payload refuses to be copied, the response is replaced whole and every other
    field the redaction touches is rebuilt at the top level, so the caller's payload is never edited."""
    try:
        return _logged_copy(dict(payload))
    except DEEPCOPY_REFUSALS:
        return {**payload, "response": None if payload.get("response") is None else {"text": REDACTED_BY_LITELLM}}


def _redact_standard_logging_object(payload: Mapping[str, object]) -> dict[str, object]:
    standard_logging_object: Final = dict(_standard_logging_copy(without_classifier_audit(payload)))
    redacted_str: Final = REDACTED_BY_LITELLM

    if standard_logging_object.get("messages") is not None:
        standard_logging_object["messages"] = [{"role": "user", "content": redacted_str}]

    recovered_errors: Final = _redacted_recovered_provider_errors(
        standard_logging_object.get("recovered_provider_errors")
    )
    if recovered_errors is not None:
        standard_logging_object["recovered_provider_errors"] = recovered_errors

    response: Final = standard_logging_object.get("response")
    if response is not None:
        if isinstance(response, dict) and ("output" in response or "choices" in response):
            _redact_response_in_place(response)
        elif isinstance(response, str):
            standard_logging_object["response"] = redacted_str
        else:
            # For other formats (empty dict, None, etc.), use simple text format
            standard_logging_object["response"] = {"text": redacted_str}
    return standard_logging_object


def _redact_tool_calls_dict(message: Mapping[str, object]) -> None:
    """Redact tool call / function_call arguments in a dict-form message or delta."""
    _redact_tool_calls(stream_item_items(message, "tool_calls"))
    _redact_function_call(message.get("function_call"))


def _redact_model_response_dict_choices(choices, redacted_str: str):
    for choice in choices:
        if isinstance(choice, dict):
            if "message" in choice and isinstance(choice["message"], dict):
                if choice["message"].get("content") is not None:
                    choice["message"]["content"] = redacted_str
                if choice["message"].get("reasoning_content") is not None:
                    choice["message"]["reasoning_content"] = redacted_str
                if "thinking_blocks" in choice["message"]:
                    choice["message"]["thinking_blocks"] = None
                if "audio" in choice["message"]:
                    choice["message"]["audio"] = None
                _redact_tool_calls_dict(choice["message"])
            elif "delta" in choice and isinstance(choice["delta"], dict):
                if choice["delta"].get("content") is not None:
                    choice["delta"]["content"] = redacted_str
                if choice["delta"].get("reasoning_content") is not None:
                    choice["delta"]["reasoning_content"] = redacted_str
                if "thinking_blocks" in choice["delta"]:
                    choice["delta"]["thinking_blocks"] = None
                if "audio" in choice["delta"]:
                    choice["delta"]["audio"] = None
                _redact_tool_calls_dict(choice["delta"])
            elif choice.get("text") is not None:
                choice["text"] = redacted_str
        else:
            _redact_choice_content(choice)


def _redacted_baseline_metadata(metadata: Mapping[str, object]) -> Mapping[str, object]:
    route: Final = metadata.get("_autorouter_baseline_route")
    if not isinstance(route, BaselineRouteStamp):
        return metadata
    return {**metadata, "_autorouter_baseline_route": replace(route, request_parameters=None)}


def redacted_litellm_params(params: Mapping[str, object]) -> dict[str, object]:
    request: Final = params.get("proxy_server_request")
    return {
        **params,
        **{
            key: _redacted_baseline_metadata(value)
            for key, value in params.items()
            if key in ("metadata", "litellm_metadata") and isinstance(value, Mapping)
        },
        **({"proxy_server_request": without_classifier_audit(request)} if isinstance(request, Mapping) else {}),
    }


def perform_redaction(model_call_details: dict, result, redact_streaming_responses: bool = True):
    """
    Performs the actual redaction on the logging object and result.

    redact_streaming_responses=False skips the in-place redaction of the shared streaming
    response entries; per-callback redaction hands each opted-out callback its own redacted
    copy via redact_streaming_responses_for_custom_logger instead.
    """
    # Redact model_call_details
    params: Final = model_call_details.get("litellm_params")
    if isinstance(params, Mapping):
        model_call_details["litellm_params"] = redacted_litellm_params(params)
    model_call_details["messages"] = [{"role": "user", "content": REDACTED_BY_LITELLM}]
    model_call_details["prompt"] = ""
    model_call_details["input"] = ""
    details: Final = _RetriedRequestFields.model_validate(model_call_details)
    recovered_errors: Final = _redacted_recovered_provider_errors(details.recovered_provider_errors)
    if recovered_errors is not None:
        model_call_details["recovered_provider_errors"] = recovered_errors  # rebind-ok: redacts in place, as above
    if details.retried_request_body is not None:
        model_call_details["retried_request_body"] = REDACTED_BY_LITELLM  # rebind-ok: redacts in place, as above
    model_call_details.pop(SERVED_OUTPUT_TEXTS_KEY, None)
    standard_logging_object: Final = model_call_details.get("standard_logging_object")
    if isinstance(standard_logging_object, Mapping):
        model_call_details["standard_logging_object"] = _redact_standard_logging_object(standard_logging_object)
    redact_vertex_ai_metadata_from_litellm_params(model_call_details)

    # Redact streaming response
    if redact_streaming_responses and model_call_details.get("stream", False) is True:
        for _streaming_key in _SHARED_STREAMED_RESPONSE_KEYS:
            _redact_response_in_place(model_call_details.get(_streaming_key))
        complete: Final = stream_item_field(model_call_details, "complete_response")
        if complete is not None:
            model_call_details["complete_response"] = redacted_response_copy(complete)  # rebind-ok: in-place redaction

    # Redact result
    if result is not None:
        # Check if result is a coroutine, async generator, or other async object - these cannot be deepcopied
        if (
            asyncio.iscoroutine(result)
            or inspect.iscoroutinefunction(result)
            or hasattr(result, "__aiter__")
            or hasattr(result, "__anext__")  # async generator
        ):  # async iterator
            # For async objects, return a simple redacted response without deepcopy
            return {"text": REDACTED_BY_LITELLM}

        if not (
            isinstance(result, (litellm.ModelResponse, litellm.ResponsesAPIResponse, litellm.EmbeddingResponse))
            or (isinstance(result, dict) and ("choices" in result or "output" in result))
        ):
            return {"text": REDACTED_BY_LITELLM}

        try:
            _result: Final = _logged_copy(result)
        except DEEPCOPY_REFUSALS:
            return {"text": REDACTED_BY_LITELLM}
        if isinstance(_result, litellm.EmbeddingResponse):
            if _result.data is not None:
                _result.data = []
        else:
            _redact_response_in_place(_result)
        return _result


def should_redact_message_logging(model_call_details: dict) -> bool:
    """
    Determine if message logging should be redacted.

    Priority order:
    1. Dynamic parameter (turn_off_message_logging in request)
    2. Headers (litellm-disable-message-redaction / litellm-enable-message-redaction)
    3. Global setting (litellm.turn_off_message_logging)
    """
    litellm_params: Final = model_call_details.get("litellm_params", {})

    metadata_field: Final = get_metadata_variable_name_from_kwargs(litellm_params)
    metadata = litellm_params.get(metadata_field, {})
    if not isinstance(metadata, dict):
        # Fall back: litellm_metadata was None, try metadata
        metadata = litellm_params.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}

    # Get headers from the metadata
    request_headers: Final = metadata.get("headers", {})

    # Check for headers that explicitly control redaction
    if request_headers and bool(request_headers.get("litellm-disable-message-redaction", False)):
        # User explicitly disabled redaction via header
        return False

    possible_enable_headers: Final = [
        "litellm-enable-message-redaction",  # old header. maintain backwards compatibility
        "x-litellm-enable-message-redaction",  # new header
    ]

    is_redaction_enabled_via_header = False
    for header in possible_enable_headers:
        if bool(request_headers.get(header, False)):
            is_redaction_enabled_via_header = True
            break

    # Priority 1: Check dynamic parameter first (if explicitly set)
    dynamic_turn_off: Final = _get_turn_off_message_logging_from_dynamic_params(model_call_details)
    if dynamic_turn_off is not None:
        # Dynamic parameter is explicitly set, use it
        return dynamic_turn_off

    # Priority 2: Check if header explicitly enables redaction
    if is_redaction_enabled_via_header:
        return True

    # Priority 3: Fall back to global setting
    return litellm.turn_off_message_logging is True


def redact_message_input_output_from_logging(model_call_details: dict, result, input: object | None = None) -> Any:
    """
    Removes messages, prompts, input, response from logging. This modifies the data in-place
    only redacts when litellm.turn_off_message_logging == True
    """
    if should_redact_message_logging(model_call_details):
        return perform_redaction(model_call_details, result)
    return result


def _get_turn_off_message_logging_from_dynamic_params(
    model_call_details: dict,
) -> bool | None:
    """
    gets the value of `turn_off_message_logging` from the dynamic params, if it exists.

    handles boolean and string values of `turn_off_message_logging`
    """
    standard_callback_dynamic_params: Final[StandardCallbackDynamicParams | None] = model_call_details.get(
        "standard_callback_dynamic_params", None
    )
    if standard_callback_dynamic_params:
        _turn_off_message_logging: Final = standard_callback_dynamic_params.get("turn_off_message_logging")
        if isinstance(_turn_off_message_logging, bool):
            return _turn_off_message_logging
        elif isinstance(_turn_off_message_logging, str):
            return str_to_bool(_turn_off_message_logging)
    return None


def redact_user_api_key_info(metadata: dict) -> dict:
    """
    removes any user_api_key_info before passing to logging object, if flag set

    Usage:

    SDK
    ```python
    litellm.redact_user_api_key_info = True
    ```

    PROXY:
    ```yaml
    litellm_settings:
        redact_user_api_key_info: true
    ```
    """
    if litellm.redact_user_api_key_info is not True:
        return metadata

    new_metadata: Final = {}
    for k, v in metadata.items():
        if isinstance(k, str) and k.startswith("user_api_key"):
            pass
        else:
            new_metadata[k] = v

    return new_metadata
