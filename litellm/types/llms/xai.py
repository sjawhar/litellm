from typing import Literal

from pydantic import ConfigDict, OnErrorOmit, with_config
from typing_extensions import NotRequired, ReadOnly, TypedDict


class XAIWebSearchFilters(TypedDict, total=False):
    """Filters for XAI web search tool"""

    allowed_domains: list[str] | None  # Max 5 domains
    excluded_domains: list[str] | None  # Max 5 domains


class XAIWebSearchTool(TypedDict, total=False):
    """XAI web search tool configuration"""

    type: Literal["web_search"]
    filters: XAIWebSearchFilters | None
    enable_image_understanding: bool | None


class XAIXSearchTool(TypedDict, total=False):
    """XAI X (Twitter) search tool configuration"""

    type: Literal["x_search"]
    allowed_x_handles: list[str] | None  # Max 10 handles
    excluded_x_handles: list[str] | None  # Max 10 handles
    from_date: str | None  # ISO8601 format: YYYY-MM-DD
    to_date: str | None  # ISO8601 format: YYYY-MM-DD
    enable_image_understanding: bool | None
    enable_video_understanding: bool | None


@with_config(ConfigDict(extra="allow", strict=True))
class XAICompletionTokensDetails(TypedDict):
    reasoning_tokens: NotRequired[ReadOnly[OnErrorOmit[int | None]]]


@with_config(ConfigDict(extra="allow", strict=True))
class XAIServerSideToolUsageDetails(TypedDict):
    web_search_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    x_search_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    code_interpreter_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    file_search_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    mcp_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    document_search_calls: NotRequired[ReadOnly[OnErrorOmit[int | None]]]


@with_config(ConfigDict(extra="allow", strict=True))
class XAIUsage(TypedDict):
    """
    The usage an xAI Chat answer or stream chunk carries: https://docs.x.ai/developers/cost-tracking. A field that does
    not hold its type is left out, as if xAI had not sent it, so a malformed field never fails the answer
    """

    prompt_tokens: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    completion_tokens: NotRequired[OnErrorOmit[int | None]]  # writable-ok: a stream folds reasoning into its count
    total_tokens: NotRequired[OnErrorOmit[int | None]]  # writable-ok: a stream raises its total to its sides' sum
    completion_tokens_details: NotRequired[ReadOnly[OnErrorOmit[XAICompletionTokensDetails | None]]]
    cost_in_usd_ticks: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    server_side_tool_usage_details: NotRequired[ReadOnly[OnErrorOmit[XAIServerSideToolUsageDetails | None]]]
    num_sources_used: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
    num_server_side_tools_used: NotRequired[ReadOnly[OnErrorOmit[int | None]]]
