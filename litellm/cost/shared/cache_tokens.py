from collections.abc import Mapping
from itertools import chain
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping

_TOKEN_DETAIL_FIELDS: Final = ("prompt_tokens_details", "input_tokens_details")
_CACHE_WRITE_DETAIL_FIELDS: Final = ("cache_write_tokens", "cache_creation_tokens", "cache_creation_input_tokens")


def usage_object_from_metadata(metadata: Mapping[str, object] | None) -> object:
    return None if metadata is None else metadata.get("usage_object")


def reported_cache_read_tokens(usage: object) -> int | None:
    """Cache-read tokens a chat or Responses usage reported, typed or dumped, or None when it reported none.

    Unlike extract_cache_read_tokens, a reported 0 stays 0 so a trace can tell it from a missing count.
    """
    return reported_token_count(
        _field(usage, "cache_read_input_tokens"),
        *_detail_counts(usage, ("cached_tokens",)),
        _field(usage, "prompt_cache_hit_tokens"),
    )


def reported_cache_write_tokens(usage: object) -> int | None:
    return reported_token_count(
        _field(usage, "cache_creation_input_tokens"), *_detail_counts(usage, _CACHE_WRITE_DETAIL_FIELDS)
    )


def reported_token_count(*counts: object) -> int | None:
    """The first positive count, else 0 when a valid count of 0 was reported, else None."""
    valid: Final = tuple(count for count in map(_whole_count, counts) if count is not None)
    return next((count for count in valid if count), 0 if valid else None)


def _detail_counts(usage: object, names: tuple[str, ...]) -> tuple[object, ...]:
    details: Final = tuple(_field(usage, detail_field) for detail_field in _TOKEN_DETAIL_FIELDS)
    return tuple(chain.from_iterable(tuple(_field(detail, name) for name in names) for detail in details))


def _field(holder: object, name: str) -> object:
    fields: Final = as_str_mapping(holder)
    return fields.get(name) if fields is not None else getattr(holder, name, None)


def _whole_count(value: object) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        count: Final = int(value)
    except (OverflowError, ValueError):
        return None
    return count if count >= 0 else None
