"""
Tests for model-cost-map loading: the model-count integrity check (which must
count actual model entries, not reserved meta keys) and the extraction of the
``fallback_generalizations`` block out of the raw map.
"""

import asyncio
import importlib
import importlib.resources as importlib_get_model
import inspect
import json
import os
import subprocess
import sys
import threading
from collections.abc import Callable, Iterator
from types import FrameType
from typing import Final, TypeVar

import pytest

import litellm
from litellm.litellm_core_utils.fallback_generalizations import (
    get_fallback_generalization_rules,
    match_capability_generalizations,
    match_routing_generalization,
    set_fallback_generalizations,
)
from litellm.litellm_core_utils.get_model_cost_map import (
    FALLBACK_GENERALIZATIONS_KEY,
    GetModelCostMap,
    _count_model_entries,
    _prepare_loaded_model_cost_map,
    adopt_boot_model_cost_map,
    adopt_model_cost_map,
    get_model_cost_map_provenance,
    git_blob_id,
    load_model_cost_map,
)
from litellm.types.utils import CatalogProvenance
from tests._paused_thread import BackgroundCall, StopAt, called_from, stopped_at, thread_stopped_at


def _load_root_cost_map() -> dict:
    path = os.path.join(os.path.dirname(__file__), "../../../model_prices_and_context_window.json")
    with open(path) as f:
        return json.load(f)


def _bundled_blob_id() -> str:
    path = os.path.join(os.path.dirname(__file__), "../../../litellm/model_prices_and_context_window_backup.json")
    with open(path, "rb") as f:
        return git_blob_id(f.read())


def _finalized_at_boot(raw: dict) -> dict:
    return adopt_boot_model_cost_map(
        _prepare_loaded_model_cost_map(
            ModelCostMapReloaded(model_cost_map=raw, provenance=CatalogProvenance(source="bundled"))
        )
    )


def _prepared_for_adoption(raw: dict) -> dict:
    return _prepare_loaded_model_cost_map(ModelCostMapReloaded(model_cost_map=raw)).model_cost_map


def _adopt(catalog: dict) -> int:
    return adopt_model_cost_map(ModelCostMapReloaded(model_cost_map=catalog))


def test_git_blob_id_is_what_git_hash_object_prints():
    assert git_blob_id(b'{"gpt-5.4-mini": {"mode": "chat"}}\n') == "18b9a8381e13a3b38a2128f184f631f95829e987"


def _make_models(n: int) -> dict:
    return {f"model-{i}": {"litellm_provider": "openai", "mode": "chat"} for i in range(n)}


def test_count_model_entries_excludes_reserved_keys():
    m = _make_models(3)
    m["sample_spec"] = {"foo": "bar"}
    m[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}
    assert _count_model_entries(m) == 3


def test_validation_rejects_truly_shrunk_file_even_with_meta_keys():
    """A file with only a handful of real models must be rejected as corrupt,
    and the extra meta keys must not inflate the count past the minimum."""
    shrunk = _make_models(5)
    shrunk["sample_spec"] = {"foo": "bar"}
    shrunk[FALLBACK_GENERALIZATIONS_KEY] = {"rules": [{"name": "x"}]}

    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=shrunk,
            backup_model_count=2000,
            min_model_count=50,
        )
        is False
    )


def test_validation_accepts_healthy_file_with_meta_keys():
    healthy = _make_models(2000)
    healthy["sample_spec"] = {"foo": "bar"}
    healthy[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}

    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=healthy,
            backup_model_count=2000,
            min_model_count=50,
        )
        is True
    )


def test_validation_rejects_significant_shrink_vs_backup():
    # 600 real models vs a 2000-model backup is below the 50% shrink threshold.
    shrunk = _make_models(600)
    shrunk[FALLBACK_GENERALIZATIONS_KEY] = {"rules": []}
    assert (
        GetModelCostMap.validate_model_cost_map(
            fetched_map=shrunk,
            backup_model_count=2000,
            min_model_count=50,
            max_shrink_ratio=0.5,
        )
        is False
    )


def test_finalize_pops_key_and_installs_rules():
    previous = list(get_fallback_generalization_rules())
    try:
        raw = _make_models(2)
        raw[FALLBACK_GENERALIZATIONS_KEY] = {
            "rules": [
                {
                    "name": "rule",
                    "pattern": r"^widget-",
                    "model_info": {"litellm_provider": "openai"},
                }
            ]
        }
        finalized = _finalized_at_boot(raw)

        # The reserved key is removed from the returned model map ...
        assert FALLBACK_GENERALIZATIONS_KEY not in finalized
        # ... and its rules are installed into the generalizations module.
        assert match_routing_generalization("widget-9") == "openai"
    finally:
        set_fallback_generalizations(previous)


def test_a_catalog_with_no_rule_block_leaves_the_installed_rules_in_use():
    """A catalog that states no rules of its own carries none, so the rule list a caller installed keeps matching,
    as it does in the release"""
    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations([{"name": "installed", "pattern": r"^x", "model_info": {"a": 1}}])
        _finalized_at_boot(_make_models(2))
        assert match_capability_generalizations("x-1") == {"a": 1}
    finally:
        set_fallback_generalizations(previous)


def test_shipped_backup_carries_the_claude_routing_rules():
    """The bundled backup must ship the Claude routing rules so a fresh install
    (or an offline fallback) routes unknown Claude models without code changes.
    Bedrock-syntax ids must hit the bedrock rule before the bare-id Anthropic rule."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup.get(FALLBACK_GENERALIZATIONS_KEY, {}).get("rules", [])
    names = [r.get("name") for r in rules]
    assert names.index("bedrock-claude-ids") < names.index("anthropic-claude-ids")

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        assert match_routing_generalization("claude-opus-4-9") == "anthropic"
        assert match_routing_generalization("global.anthropic.claude-opus-4-9") == "bedrock"
    finally:
        set_fallback_generalizations(previous)


def test_shipped_routing_rules_never_match_through_an_unrecognized_namespace():
    """Routing rules decide ``litellm_provider`` for otherwise-unknown ids, and the
    proxy's wildcard access check (``can_key_call_model`` with a ``bedrock/*`` key)
    trusts that inference: it rebuilds ``{provider}/{model}`` and matches it against
    the key's patterns. A routing pattern that matches as a substring lets
    ``bedrockz/anthropic.claude-...`` resolve to bedrock and slip through a
    ``bedrock/*`` key, so every shipped routing rule must anchor to the start of
    the name and never match an id carrying an unrecognized namespace prefix."""
    backup = GetModelCostMap.load_local_model_cost_map()
    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]

    routing_rules = [r for r in rules if "litellm_provider" in r["model_info"]]
    assert routing_rules
    assert all(r["pattern"].startswith("^") for r in routing_rules)

    previous = list(get_fallback_generalization_rules())
    try:
        set_fallback_generalizations(rules)
        for bedrock_id in [
            "anthropic.claude-3-5-sonnet-20240620-v1:0",
            "anthropic.claude-v2:1",
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0",
            "us-gov.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "global.anthropic.claude-fable-5-20260120-v1:0",
        ]:
            assert match_routing_generalization(bedrock_id) == "bedrock", bedrock_id
        for namespaced in [
            "bedrockz/anthropic.claude-3-5-sonnet-20240620",
            "bedrockz/us.anthropic.claude-3-5-sonnet-20240620-v1:0",
            "bedrockz/claude-3-5-sonnet-20240620",
        ]:
            assert match_routing_generalization(namespaced) is None, namespaced
    finally:
        set_fallback_generalizations(previous)


def test_shipped_backup_marks_claude_4_6_plus_adaptive_not_4_0():
    """Adaptive thinking is data, not code. The bundled backup must carry
    supports_adaptive_thinking on genuine Claude >= 4.6 entries (every provider
    route) and on the version-gated anthropic-claude-adaptive-thinking rule for
    unmapped future Claudes, while leaving the dated Claude 4.0 names
    ("...-4-20250514") unflagged so a date can never be mistaken for a 4.6+ minor
    version. The version-neutral claude-family-baseline capability rule must not flag
    it, so an unmapped sub-4.6 name resolves but stays non-adaptive. The adaptive rule
    carries only its delta; capability unioning stacks it onto the baseline, so the
    baseline block is never duplicated across rules and no rule needs ``extends``."""
    backup = GetModelCostMap.load_local_model_cost_map()

    rules = backup[FALLBACK_GENERALIZATIONS_KEY]["rules"]
    baseline_rule = next(r for r in rules if r.get("name") == "claude-family-baseline")
    adaptive_rule = next(r for r in rules if r.get("name") == "claude-adaptive-thinking")
    assert "supports_adaptive_thinking" not in baseline_rule["model_info"]
    assert "litellm_provider" not in baseline_rule["model_info"]
    assert adaptive_rule["model_info"] == {"supports_adaptive_thinking": True}
    assert all("extends" not in r for r in rules)

    for adaptive in [
        "anthropic.claude-opus-4-8",
        "vertex_ai/claude-opus-4-6@default",
        "us.anthropic.claude-sonnet-4-6",
        "openrouter/anthropic/claude-opus-4.7",
        "azure_ai/claude-opus-4-7",
    ]:
        assert backup[adaptive]["supports_adaptive_thinking"] is True, adaptive

    for non_adaptive in [
        "us.anthropic.claude-opus-4-20250514-v1:0",
        "claude-opus-4-5",
    ]:
        assert "supports_adaptive_thinking" not in backup[non_adaptive], non_adaptive


# OpenRouter headline rates from GET https://openrouter.ai/api/v1/models.
# These were the catalog values that disagreed with that API (and, for the
# two spotlight models, the public model pages that their source fields cite).
_OPENROUTER_LIVE_COSTS = {
    "openrouter/qwen/qwen3.5-plus-02-15": (2.6e-07, 1.56e-06, None),
    "openrouter/openai/gpt-oss-120b": (3.7e-08, 1.7e-07, None),
    "openrouter/qwen/qwen3-coder-plus": (6.5e-07, 3.25e-06, None),
    "openrouter/qwen/qwen3.5-flash-02-23": (6.5e-08, 2.6e-07, None),
    "openrouter/qwen/qwen3.5-27b": (1.95e-07, 1.56e-06, None),
    "openrouter/gryphe/mythomax-l2-13b": (6e-08, 6e-08, None),
    "openrouter/mancer/weaver": (4e-07, 7.5e-07, None),
    "openrouter/xiaomi/mimo-v2.5-pro": (4.35e-07, 8.7e-07, 3.6e-09),
    "openrouter/moonshotai/kimi-k2.5": (4.5e-07, 2.25e-06, 7e-08),
    "openrouter/z-ai/glm-5": (6e-07, 1.92e-06, None),
}

_OPENROUTER_STALE_COSTS = {
    "openrouter/qwen/qwen3.5-plus-02-15": (4e-07, 2.4e-06),
    "openrouter/openai/gpt-oss-120b": (1.8e-07, 8e-07),
    "openrouter/gryphe/mythomax-l2-13b": (1.875e-06, 1.875e-06),
}


def test_get_model_cost_map_stamps_loaded_at(monkeypatch):
    """The load time feeds each pod's reload-due decision; a load that does not stamp it
    would make manual reload requests race the proxy's startup"""
    from datetime import datetime, timezone

    from litellm.litellm_core_utils import get_model_cost_map as module

    _isolate_model_cost_state(monkeypatch)
    client, _calls = _mock_client([httpx.Response(200, content=_real_map_bytes())], client_cls=httpx.Client)

    before = datetime.now(timezone.utc)
    read = load_model_cost_map(url="https://example.invalid/cost_map.json", client=client)
    monkeypatch.setattr(litellm, "model_cost", adopt_boot_model_cost_map(read))
    loaded_at = module.get_model_cost_map_loaded_at()

    assert loaded_at is not None
    assert before <= loaded_at <= datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# refetch_model_cost_map: retry/backoff behavior for runtime reloads
# ---------------------------------------------------------------------------

import functools
import random
from datetime import datetime, timezone

import httpx

from litellm.litellm_core_utils.get_model_cost_map import (
    ModelCostMapReloaded,
    ModelCostMapReloadUnavailable,
    refetch_model_cost_map,
)

_URL = "https://example.invalid/model_prices.json"


@functools.lru_cache(maxsize=1)
def _real_map_bytes() -> bytes:
    return json.dumps(_load_root_cost_map()).encode()


class _SleepRecorder:
    """Injected in place of asyncio.sleep so tests assert waits without real delay."""

    def __init__(self):
        self.waits = []

    async def __call__(self, seconds: float) -> None:
        self.waits.append(seconds)


@pytest.fixture(autouse=True)
def _unset_local_cost_map_env(monkeypatch):
    """CI exports LITELLM_LOCAL_MODEL_COST_MAP=True; clear it so fetch behavior is deterministic."""
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)


def _mock_client(outcomes, client_cls=httpx.AsyncClient):
    """httpx client over a MockTransport serving one outcome per request; an exception instance is raised."""
    calls = {"count": 0}

    def handler(request):
        idx = min(calls["count"], len(outcomes) - 1)
        calls["count"] += 1
        outcome = outcomes[idx]
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return client_cls(transport=httpx.MockTransport(handler)), calls


@pytest.mark.asyncio
async def test_refetch_retries_429_honoring_retry_after():
    """Two 429s with Retry-After then success: waits follow the header, not backoff."""
    client, calls = _mock_client(
        [
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(429, headers={"Retry-After": "7"}),
            httpx.Response(200, content=_real_map_bytes()),
        ]
    )
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloaded)
    assert len(result.model_cost_map) > 100
    assert calls["count"] == 3
    assert sleeper.waits == [7.0, 7.0]


@pytest.mark.asyncio
async def test_refetch_gives_up_after_max_attempts_with_exponential_backoff():
    """All 429 without Retry-After: exponential backoff waits, then a failure value."""
    client, calls = _mock_client([httpx.Response(429)])
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert "429" in result.reason
    assert "after 3 attempts" in result.reason
    assert calls["count"] == 3
    assert len(sleeper.waits) == 2
    assert 2.0 <= sleeper.waits[0] < 3.0
    assert 4.0 <= sleeper.waits[1] < 5.0


@pytest.mark.asyncio
async def test_refetch_caps_retry_after_wait():
    """A hostile/huge Retry-After is capped so reloads never sleep unbounded."""
    client, _calls = _mock_client(
        [
            httpx.Response(429, headers={"Retry-After": "9999"}),
            httpx.Response(200, content=_real_map_bytes()),
        ]
    )
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloaded)
    assert sleeper.waits == [30.0]


@pytest.mark.asyncio
async def test_refetch_retries_transport_errors():
    """Connection failures are transient: retried like 5xx, succeeding when the network heals."""
    client, calls = _mock_client(
        [
            httpx.ConnectError("connection refused"),
            httpx.Response(200, content=_real_map_bytes()),
        ]
    )
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloaded)
    assert calls["count"] == 2
    assert len(sleeper.waits) == 1


@pytest.mark.asyncio
async def test_refetch_non_retryable_status_fails_immediately():
    """A 404 is permanent: one attempt, no sleeps, failure value."""
    client, calls = _mock_client([httpx.Response(404)])
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert "404" in result.reason
    assert calls["count"] == 1
    assert sleeper.waits == []


@pytest.mark.asyncio
async def test_refetch_invalid_json_fails_immediately():
    client, calls = _mock_client([httpx.Response(200, content=b"not json")])
    sleeper = _SleepRecorder()
    result = await refetch_model_cost_map(url=_URL, sleep=sleeper, rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert "invalid JSON" in result.reason
    assert calls["count"] == 1
    assert sleeper.waits == []


@pytest.mark.asyncio
async def test_refetch_shrunk_map_fails_integrity_not_swapped_in():
    """A drastically shrunk upstream file is rejected instead of being adopted."""
    tiny = json.dumps(_make_models(60)).encode()
    client, _calls = _mock_client([httpx.Response(200, content=tiny)])
    result = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(result, ModelCostMapReloadUnavailable)
    assert "integrity validation" in result.reason


@pytest.mark.asyncio
async def test_refetch_respects_local_env_override(monkeypatch):
    """LITELLM_LOCAL_MODEL_COST_MAP=True short-circuits to the bundled backup, zero HTTP."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    def _fail(request):
        raise AssertionError("no HTTP request should be made when local map is forced")

    result = await refetch_model_cost_map(
        url=_URL,
        sleep=_SleepRecorder(),
        rng=random.Random(0),
        client=httpx.AsyncClient(transport=httpx.MockTransport(_fail)),
    )
    assert isinstance(result, ModelCostMapReloaded)
    assert len(result.model_cost_map) > 100


@pytest.mark.asyncio
async def test_refetch_records_the_blob_id_of_the_bytes_served_and_the_fetch_etag(monkeypatch):
    _isolate_model_cost_state(monkeypatch)
    body = _real_map_bytes()
    client, _ = _mock_client([httpx.Response(200, headers={"ETag": 'W/"abc123"'}, content=body)])

    result = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)

    assert isinstance(result, ModelCostMapReloaded)
    assert (result.provenance.revision, result.provenance.etag) == (git_blob_id(body), 'W/"abc123"')
    adopt_model_cost_map(result)
    assert get_model_cost_map_provenance() == {"source_revision": git_blob_id(body), "etag": 'W/"abc123"'}


@pytest.mark.asyncio
async def test_a_fetched_catalog_reports_its_own_metadata_only_once_it_is_adopted(monkeypatch):
    """Fetching one catalog while another serves must leave the serving one's revision and prices reported, and
    adopting a catalog reports that catalog's"""
    _isolate_model_cost_state(monkeypatch)
    serving = json.loads(_real_map_bytes())
    serving["gpt-5.4-mini"]["max_input_tokens"] = 111
    fetched = json.loads(_real_map_bytes())
    fetched["gpt-5.4-mini"]["max_input_tokens"] = 222
    client, _ = _mock_client(
        [
            httpx.Response(200, content=json.dumps(serving).encode()),
            httpx.Response(200, content=json.dumps(fetched).encode()),
        ]
    )

    first = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(first, ModelCostMapReloaded)
    adopt_model_cost_map(first)
    second = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(second, ModelCostMapReloaded)

    serving_reported = (
        get_model_cost_map_provenance()["source_revision"],
        GetModelCostMap.loaded_model_cost_map()["gpt-5.4-mini"]["max_input_tokens"],
    )
    adopt_model_cost_map(second)

    assert serving_reported == (first.provenance.revision, 111)
    assert get_model_cost_map_provenance()["source_revision"] == second.provenance.revision
    assert GetModelCostMap.loaded_model_cost_map()["gpt-5.4-mini"]["max_input_tokens"] == 222


@pytest.mark.asyncio
async def test_the_loaded_catalog_is_the_fetched_one_whatever_was_registered_before_a_reload(monkeypatch):
    """``loaded_model_cost_map`` is the serving catalog as fetched. A durable registration made before a reload is
    written into the catalog it publishes, never into that view"""
    _isolate_model_cost_state(monkeypatch)
    key: Final = "gpt-5.4-mini"
    edited = json.loads(_real_map_bytes())
    edited[key] = {**edited[key], "max_input_tokens": 777, "input_cost_per_token": 7e-07}
    body: Final = json.dumps(edited).encode()
    client, _ = _mock_client([httpx.Response(200, content=body), httpx.Response(200, content=body)])

    first = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(first, ModelCostMapReloaded)
    adopt_model_cost_map(first)
    litellm.register_model({key: {"max_input_tokens": 2048}})
    second = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(second, ModelCostMapReloaded)
    adopt_model_cost_map(second)
    reloaded: Final = dict(GetModelCostMap.loaded_model_cost_map()[key])

    assert litellm.model_cost[key]["max_input_tokens"] == 2048
    assert (reloaded["max_input_tokens"], reloaded["input_cost_per_token"]) == (777, 7e-07)


def test_a_reload_reports_the_catalog_it_publishes_at_every_step(monkeypatch):
    """What ``/model/cost_map/source`` reports and what a request is billed change in one swap: at no step of a reload
    does a reader see one catalog's prices beside the other's revision"""
    _isolate_model_cost_state(monkeypatch)
    key: Final = "gpt-5.4-mini"

    def catalog(rate: float, revision: str) -> ModelCostMapReloaded:
        raw: Final = _load_root_cost_map()
        return ModelCostMapReloaded(
            model_cost_map=_prepared_for_adoption({**raw, key: {**raw[key], "input_cost_per_token": rate}}),
            provenance=CatalogProvenance(revision=revision),
        )

    def reported() -> tuple[object, str | None]:
        return litellm.model_cost[key]["input_cost_per_token"], get_model_cost_map_provenance()["source_revision"]

    adopt_model_cost_map(catalog(1e-06, "serving"))
    fetched: Final = catalog(3e-06, "fetched")
    steps: Final = _PausedAtEveryStep()

    def adopt() -> None:
        sys.settrace(steps.trace)
        try:
            adopt_model_cost_map(fetched)
        finally:
            sys.settrace(None)
            steps.finished.set()

    writer: Final = threading.Thread(target=adopt)
    writer.start()
    during: Final = steps.readings(reported)
    writer.join(timeout=30)
    assert not writer.is_alive()
    assert during
    assert set(during) <= {(1e-06, "serving"), (3e-06, "fetched")}
    assert reported() == (3e-06, "fetched")


def test_a_catalog_read_that_publishes_nothing_leaves_the_serving_catalog_reported(monkeypatch):
    """``register_model(<url>)`` reads a catalog through ``get_model_cost_map`` and publishes none of it, so where the
    serving catalog came from, and its rows as fetched, stay what is reported"""
    _isolate_model_cost_state(monkeypatch)
    served: Final = ModelCostMapReloaded(
        model_cost_map=_prepared_for_adoption(_load_root_cost_map()),
        provenance=CatalogProvenance(url=_URL, revision="served", etag='W/"served"'),
    )
    adopt_model_cost_map(served)
    before: Final = (get_model_cost_map_source_info(), GetModelCostMap.loaded_model_cost_map())
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    litellm.get_model_cost_map("https://example.invalid/direct-read")

    assert before[0]["source_revision"] == "served"
    assert (get_model_cost_map_source_info(), GetModelCostMap.loaded_model_cost_map()) == before


@pytest.mark.asyncio
async def test_refetch_revision_follows_the_bytes_not_the_url(monkeypatch):
    _isolate_model_cost_state(monkeypatch)
    edited = json.loads(_real_map_bytes())
    edited["gpt-5.4-mini"]["input_cost_per_token"] = 0.5
    client, _ = _mock_client(
        [httpx.Response(200, content=_real_map_bytes()), httpx.Response(200, content=json.dumps(edited).encode())]
    )

    first = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    second = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)

    assert isinstance(first, ModelCostMapReloaded) and isinstance(second, ModelCostMapReloaded)
    assert first.provenance.revision != second.provenance.revision
    adopt_model_cost_map(second)
    assert get_model_cost_map_provenance()["source_revision"] == second.provenance.revision


@pytest.mark.asyncio
async def test_refetch_local_override_reports_the_bundled_blob_id_without_an_etag(monkeypatch):
    _isolate_model_cost_state(monkeypatch)
    remote, _ = _mock_client([httpx.Response(200, headers={"ETag": 'W/"remote"'}, content=_real_map_bytes())])
    fetched_remote = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=remote)
    assert isinstance(fetched_remote, ModelCostMapReloaded)
    adopt_model_cost_map(fetched_remote)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    result = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0))

    assert isinstance(result, ModelCostMapReloaded)
    assert result.provenance.revision == _bundled_blob_id()
    adopt_model_cost_map(result)
    assert get_model_cost_map_provenance() == {"source_revision": _bundled_blob_id(), "etag": None}


@pytest.mark.asyncio
async def test_refetch_stamps_loaded_at_on_remote_and_local_reloads(monkeypatch):
    from litellm.litellm_core_utils import get_model_cost_map as module

    _isolate_model_cost_state(monkeypatch)
    client, _ = _mock_client([httpx.Response(200, content=_real_map_bytes())])
    before_remote = datetime.now(timezone.utc)
    remote = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0), client=client)
    assert isinstance(remote, ModelCostMapReloaded)
    adopt_model_cost_map(remote)
    remote_loaded_at = module.get_model_cost_map_loaded_at()
    assert remote_loaded_at is not None
    assert before_remote <= remote_loaded_at <= datetime.now(timezone.utc)

    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    before_local = datetime.now(timezone.utc)
    local = await refetch_model_cost_map(url=_URL, sleep=_SleepRecorder(), rng=random.Random(0))
    assert isinstance(local, ModelCostMapReloaded)
    adopt_model_cost_map(local)
    local_loaded_at = module.get_model_cost_map_loaded_at()
    assert local_loaded_at is not None
    assert before_local <= local_loaded_at <= datetime.now(timezone.utc)


# ---------------------------------------------------------------------------
# get_model_cost_map: the boot-time load retries transient failures like a reload does
# ---------------------------------------------------------------------------

from unittest.mock import MagicMock, patch

from litellm.litellm_core_utils.get_model_cost_map import (
    get_model_cost_map,
    get_model_cost_map_source_info,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.utils import _invalidate_model_cost_lowercase_map
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


class _SyncSleepRecorder:
    """Injected in place of time.sleep so the boot path's waits are asserted without delay."""

    def __init__(self, block=False):
        self.waits = []
        self.block = block
        self.started = threading.Event()
        self.release = threading.Event()

    def __call__(self, seconds: float) -> None:
        if self.block:
            self.started.set()
            self.release.wait(timeout=10)
        self.waits.append(seconds)


def _retry_threads():
    return [thread for thread in threading.enumerate() if thread.name == "litellm-model-cost-map-retry"]


def test_boot_load_success_does_not_start_background_retry():
    client, calls = _mock_client([httpx.Response(200, content=_real_map_bytes())], client_cls=httpx.Client)
    sleeper = _SyncSleepRecorder()

    read = load_model_cost_map(
        url=_URL,
        sleep=sleeper,
        rng=random.Random(0),
        client=client,
    )
    assert calls["count"] == 1
    assert sleeper.waits == []
    assert _retry_threads() == []
    assert read.model_cost_map.keys() >= _load_root_cost_map().keys() - {"sample_spec", FALLBACK_GENERALIZATIONS_KEY}
    assert read.provenance.source == "remote"


def test_boot_load_transient_failure_returns_local_then_background_retry_adopts_remote(monkeypatch):
    """A failed boot fetch serves the bundled catalog and reports why; the retry thread then adopts the remote catalog
    with everything it was fetched with, so what is reported names the bytes served and their entity tag"""
    import litellm

    _isolate_model_cost_state(monkeypatch)
    remote_map = _load_root_cost_map()
    remote_map["claude-remote-only-test"] = {"litellm_provider": "anthropic", "mode": "chat"}
    served: Final = json.dumps(remote_map).encode()
    client, calls = _mock_client(
        [
            httpx.ConnectError("connection refused"),
            httpx.Response(200, headers={"ETag": 'W/"retried"'}, content=served),
        ],
        client_cls=httpx.Client,
    )
    sleeper = _SyncSleepRecorder(block=True)
    litellm.register_model({"my-runtime-model": {"litellm_provider": "custom", "max_input_tokens": 4321}})

    cost_map = adopt_boot_model_cost_map(
        load_model_cost_map(
            url=_URL,
            max_attempts=3,
            sleep=sleeper,
            rng=random.Random(0),
            client=client,
        )
    )
    monkeypatch.setattr(litellm, "model_cost", cost_map)

    assert calls["count"] == 1
    assert sleeper.waits == []
    assert sleeper.started.wait(timeout=10)
    threads = _retry_threads()
    try:
        assert len(threads) == 1
        assert "claude-remote-only-test" not in cost_map
        assert cost_map.keys() == _prepared_for_adoption(GetModelCostMap.load_local_model_cost_map()).keys()
        source = get_model_cost_map_source_info()
        assert source["source"] == "local"
        assert source["fallback_reason"].startswith("Remote fetch failed:")
        sleeper.release.set()
        for thread in threads:
            thread.join(timeout=10)
        assert all(not thread.is_alive() for thread in threads)
        assert sleeper.waits and 2.0 <= sleeper.waits[0] < 3.0
        assert calls["count"] == 2
        assert "claude-remote-only-test" in litellm.model_cost
        assert "claude-remote-only-test" in litellm.anthropic_models
        assert "my-runtime-model" in litellm.model_cost
        source = get_model_cost_map_source_info()
        assert source["source"] == "remote"
        assert source["fallback_reason"] is None
        assert get_model_cost_map_provenance() == {"source_revision": git_blob_id(served), "etag": 'W/"retried"'}
    finally:
        sleeper.release.set()
        for thread in _retry_threads():
            thread.join(timeout=10)


R = TypeVar("R")
_PRICED_DEPLOYMENT: Final = "priced-deployment"
_SEARCHED_MODEL: Final = "claude-haiku-4-5"


def _isolate_model_cost_state(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import utils as litellm_utils
    from litellm.litellm_core_utils import get_model_cost_map as module

    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    for name, provider_models in tuple(vars(litellm).items()):
        if name.endswith("_models") and isinstance(provider_models, set):
            monkeypatch.setattr(litellm, name, set(provider_models))
    monkeypatch.setattr(litellm, "models_by_provider", dict(litellm.models_by_provider))
    monkeypatch.setattr(
        litellm_utils, "_runtime_registered_model_cost", dict(litellm_utils._runtime_registered_model_cost)
    )
    monkeypatch.setattr(module._boot_catalog, "provenance", module._boot_catalog.provenance)


def _register_a_priced_deployment_and_a_search_price() -> "litellm.Router":
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "priced",
                "litellm_params": {
                    "model": f"anthropic/{_SEARCHED_MODEL}",
                    "api_key": "unused",
                    "input_cost_per_token": 8e-06,
                    "output_cost_per_token": 2e-05,
                },
                "model_info": {"id": _PRICED_DEPLOYMENT},
            }
        ]
    )
    litellm.register_model(
        {_SEARCHED_MODEL: {"search_context_cost_per_query": {"search_context_size_medium": 0.01}}},
        custom_llm_provider="anthropic",
    )
    return router


def _billed() -> tuple[float, float]:
    """What the registrations bill: the priced deployment's 1000 input and 50 output tokens, and one web search."""
    from litellm.llms.anthropic.cost_calculation import get_cost_for_anthropic_web_search
    from litellm.types.utils import Choices, Message, ModelResponse, ServerToolUse, Usage

    answer: Final = ModelResponse(
        model=_SEARCHED_MODEL,
        choices=[Choices(index=0, message=Message(role="assistant", content="ok"), finish_reason="stop")],
        usage=Usage(prompt_tokens=1000, completion_tokens=50, total_tokens=1050),
    )
    tokens: Final = litellm.completion_cost(
        completion_response=answer,
        model=f"anthropic/{_SEARCHED_MODEL}",
        custom_llm_provider="anthropic",
        custom_pricing=True,
        router_model_id=_PRICED_DEPLOYMENT,
    )
    search: Final = get_cost_for_anthropic_web_search(
        litellm.get_model_info(_SEARCHED_MODEL, custom_llm_provider="anthropic"),
        Usage(prompt_tokens=0, completion_tokens=0, server_tool_use=ServerToolUse(web_search_requests=1)),
    )
    return round(tokens, 12), round(search, 12)


_REGISTERED_BILL: Final = (round(1000 * 8e-06 + 50 * 2e-05, 12), 0.01)


TraceFunction = Callable[[FrameType, str, object], "TraceFunction | None"]


class _PausedAtEveryStep:
    """A trace for the thread that adopts a cost map: it stops at every line of get_model_cost_map.py and of
    publish_model_cost_map, which replays the registrations and swaps the map in, and at every register_model call,
    and lets the test read the live map at each stop before the thread goes on."""

    def __init__(self) -> None:
        from litellm.litellm_core_utils import get_model_cost_map as module

        self._file: Final = module.__file__
        self._register_model: Final = inspect.unwrap(litellm.utils.register_model).__code__
        self._publish: Final = litellm.utils.publish_model_cost_map.__code__
        self.stopped: Final = threading.Event()
        self.go_on: Final = threading.Event()
        self.finished: Final = threading.Event()

    def _stop(self) -> None:
        self.stopped.set()
        assert self.go_on.wait(timeout=30)
        self.go_on.clear()

    def _line(self, frame: FrameType, event: str, arg: object) -> TraceFunction:
        if event == "line":
            self._stop()
        return self._line

    def trace(self, frame: FrameType, event: str, arg: object) -> TraceFunction | None:
        if event != "call":
            return None
        if frame.f_code is self._register_model:
            self._stop()
            return None
        traced: Final = frame.f_code.co_filename == self._file or frame.f_code is self._publish
        return self._line if traced else None

    def readings(self, read: Callable[[], R]) -> tuple[R, ...]:
        def taken() -> Iterator[R]:
            while not self.finished.is_set():
                if self.stopped.wait(timeout=0.01):
                    self.stopped.clear()
                    yield read()
                    self.go_on.set()

        return tuple(taken())


def test_a_scheduled_reload_never_shows_a_reader_the_map_without_its_registrations(monkeypatch):
    """The proxy's scheduled and manual reloads hand the fetched map to ``_swap_in_model_cost_map``. A request
    priced on another thread while it runs must bill the registered rates at every step, as it does before and
    after it"""
    from litellm.proxy.proxy_server import _swap_in_model_cost_map

    _isolate_model_cost_state(monkeypatch)
    router: Final = _register_a_priced_deployment_and_a_search_price()
    fetched: Final = _prepared_for_adoption({**_load_root_cost_map(), "reloaded-marker": {"mode": "chat"}})
    steps: Final = _PausedAtEveryStep()

    def adopt() -> None:
        sys.settrace(steps.trace)
        try:
            _swap_in_model_cost_map(ModelCostMapReloaded(model_cost_map=fetched))
        finally:
            sys.settrace(None)
            steps.finished.set()

    try:
        assert _billed() == _REGISTERED_BILL
        writer: Final = threading.Thread(target=adopt)
        writer.start()
        during: Final = steps.readings(_billed)
        writer.join(timeout=30)
        assert not writer.is_alive()
        assert during
        assert set(during) == {_REGISTERED_BILL}
        assert "reloaded-marker" in litellm.model_cost
        assert _billed() == _REGISTERED_BILL
    finally:
        router.discard()


def test_the_startup_retry_never_shows_a_reader_the_map_without_its_registrations(monkeypatch):
    """A failed startup fetch serves the bundled map and retries on a background thread, which adopts the remote
    map while requests are priced. A request priced during that adoption must bill the registered rates"""
    from litellm.litellm_core_utils.get_model_cost_map import get_model_cost_map

    _isolate_model_cost_state(monkeypatch)
    router: Final = _register_a_priced_deployment_and_a_search_price()
    client, calls = _mock_client(
        [httpx.ConnectError("connection refused"), httpx.Response(200, content=_real_map_bytes())],
        client_cls=httpx.Client,
    )
    steps: Final = _PausedAtEveryStep()

    def trace_the_retry(frame, event, arg):
        if threading.current_thread().name != "litellm-model-cost-map-retry":
            return None
        return steps.trace(frame, event, arg)

    threading.settrace(trace_the_retry)
    try:
        assert _billed() == _REGISTERED_BILL
        load_model_cost_map(
            url=_URL,
            max_attempts=3,
            sleep=lambda _: None,
            rng=random.Random(0),
            client=client,
        )
        threading.settrace(None)
        threads: Final = _retry_threads()
        assert len(threads) == 1
        watcher: Final = threading.Thread(target=lambda: (threads[0].join(timeout=30), steps.finished.set()))
        watcher.start()
        during: Final = steps.readings(_billed)
        watcher.join(timeout=30)
        assert calls["count"] == 2
        assert during
        assert set(during) == {_REGISTERED_BILL}
        assert get_model_cost_map_source_info()["source"] == "remote"
        assert _billed() == _REGISTERED_BILL
    finally:
        threading.settrace(None)
        steps.finished.set()
        steps.go_on.set()
        for thread in _retry_threads():
            thread.join(timeout=30)
        router.discard()


_REVIVED_DEPLOYMENT: Final = "revived-deployment"
_REVIVED_BACKEND: Final = "reload-revived-backend"


def test_a_reload_makes_a_revived_deployment_routable_only_once_its_price_is_live(monkeypatch):
    """A config deployment whose bare model the boot catalog cannot resolve is dropped, then retried by the reload
    whose catalog knows it. That catalog gives it its backend's cache price, so no request may be routed to it while
    the live map still prices it without that rate"""

    _isolate_model_cost_state(monkeypatch)
    backend_cache_rate: Final = 5e-07
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "revived",
                "litellm_params": {
                    "model": _REVIVED_BACKEND,
                    "api_key": "unused",
                    "input_cost_per_token": 1e-06,
                    "output_cost_per_token": 2e-06,
                },
                "model_info": {"id": _REVIVED_DEPLOYMENT},
            }
        ],
        ignore_invalid_deployments=True,
    )
    fetched: Final = _prepared_for_adoption(
        {
            **_load_root_cost_map(),
            _REVIVED_BACKEND: {
                "litellm_provider": "openai",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 4e-06,
                "cache_read_input_token_cost": backend_cache_rate,
            },
        }
    )
    steps: Final = _PausedAtEveryStep()

    def routed_cache_rate() -> object:
        if router.get_deployment(model_id=_REVIVED_DEPLOYMENT) is None:
            return "unroutable"
        return litellm.model_cost.get(_REVIVED_DEPLOYMENT, {}).get("cache_read_input_token_cost")

    def adopt() -> None:
        sys.settrace(steps.trace)
        try:
            _adopt(fetched)
        finally:
            sys.settrace(None)
            steps.finished.set()

    try:
        assert routed_cache_rate() == "unroutable"
        writer: Final = threading.Thread(target=adopt)
        writer.start()
        during: Final = steps.readings(routed_cache_rate)
        writer.join(timeout=30)
        assert not writer.is_alive()
        assert "unroutable" in during
        assert set(during) <= {"unroutable", backend_cache_rate}
        assert routed_cache_rate() == backend_cache_rate
    finally:
        router.discard()


def _openai_entry(rate: float, **extra: object) -> dict[str, object]:
    return {
        "litellm_provider": "openai",
        "mode": "chat",
        "input_cost_per_token": rate,
        "output_cost_per_token": rate,
        **extra,
    }


def _vendor_entry(provider: str, rate: float) -> dict[str, object]:
    return {
        "litellm_provider": provider,
        "mode": "chat",
        "input_cost_per_token": rate,
        "output_cost_per_token": rate,
    }


def _gpt_4o_deployment(model_id: str, rate: float) -> dict[str, object]:
    return {
        "model_name": model_id,
        "litellm_params": {
            "model": "openai/gpt-4o",
            "api_key": "unused",
            "input_cost_per_token": rate,
            "output_cost_per_token": rate,
        },
        "model_info": {"id": model_id},
    }


def _billed_for_1000_input_tokens(model_id: str) -> float:
    from litellm.types.utils import Choices, Message, ModelResponse, Usage

    answer: Final = ModelResponse(
        model="gpt-4o",
        choices=[Choices(index=0, message=Message(role="assistant", content="ok"), finish_reason="stop")],
        usage=Usage(prompt_tokens=1000, completion_tokens=0, total_tokens=1000),
    )
    return round(
        litellm.completion_cost(
            completion_response=answer,
            model="openai/gpt-4o",
            custom_llm_provider="openai",
            custom_pricing=True,
            router_model_id=model_id,
        ),
        12,
    )


def _revived_router() -> "litellm.Router":
    return litellm.Router(
        model_list=[
            {
                "model_name": "revived",
                "litellm_params": {"model": _REVIVED_BACKEND, "api_key": "unused", "input_cost_per_token": 1e-06},
                "model_info": {"id": _REVIVED_DEPLOYMENT},
            }
        ],
        ignore_invalid_deployments=True,
    )


def _publishing(cost_map: dict[str, dict[str, object]]) -> StopAt:
    """The first line of ``publish_model_cost_map`` that runs once ``cost_map`` is ``litellm.model_cost``."""
    return StopAt(litellm.utils.publish_model_cost_map.__code__, "line", lambda _frame: litellm.model_cost is cost_map)


def test_a_deployment_added_while_a_map_is_adopted_bills_its_own_price(monkeypatch):
    """The startup retry adopts on its own thread while the event loop adds database deployments. A deployment added
    after the replay has walked the routers must still bill its own price once the map is swapped in"""
    from litellm import router as router_module
    from litellm.types.router import Deployment

    _isolate_model_cost_state(monkeypatch)
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("priced-before", 9e-06)])
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    after_router_replay: Final = StopAt(router_module._replay_live_router_model_cost.__code__, "return")
    try:
        with stopped_at(lambda: _adopt(fetched), after_router_replay):
            adding: Final = BackgroundCall(
                lambda: router.add_deployment(Deployment(**_gpt_4o_deployment("added-during-replay", 7e-06)))
            )
            adding.finished_within(2)
        adding.result()
        assert litellm.model_cost is fetched
        assert router.get_deployment(model_id="added-during-replay") is not None
        assert _billed_for_1000_input_tokens("added-during-replay") == round(1000 * 7e-06, 12)
        assert _billed_for_1000_input_tokens("priced-before") == round(1000 * 9e-06, 12)
    finally:
        router.discard()


def test_no_catalog_published_after_a_deployment_is_deleted_prices_it(monkeypatch):
    """A reload replays the routers before it publishes. Once ``delete_deployment`` has returned, no catalog published
    after it may still price the deployment it deleted"""
    from litellm import router as router_module

    _isolate_model_cost_state(monkeypatch)
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("deleted-during-reload", 9e-06)])
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    after_router_replay: Final = StopAt(router_module._replay_live_router_model_cost.__code__, "return")

    def delete() -> bool:
        router.delete_deployment(id="deleted-during-reload")
        return litellm.model_cost is fetched

    try:
        with stopped_at(lambda: _adopt(fetched), after_router_replay):
            deleting: Final = BackgroundCall(delete)
            deleting.finished_within(2)
        published_before_the_deletion_returned: Final = deleting.result()
        assert router.get_deployment(model_id="deleted-during-reload") is None
        assert published_before_the_deletion_returned or "deleted-during-reload" not in litellm.model_cost
    finally:
        router.discard()


def test_a_deployment_upserted_while_a_map_is_adopted_stays_routable_and_bills_its_new_price(monkeypatch):
    """``upsert_deployment`` removes a deployment and adds it back with its new parameters. A reload in progress must
    not leave it out of its router in between, and once both are done it bills its new price"""
    from litellm import router as router_module
    from litellm.types.router import Deployment

    _isolate_model_cost_state(monkeypatch)
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("upserted-during-reload", 9e-06)])
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    after_router_replay: Final = StopAt(router_module._replay_live_router_model_cost.__code__, "return")
    try:
        with stopped_at(lambda: _adopt(fetched), after_router_replay):
            upserting: Final = BackgroundCall(
                lambda: router.upsert_deployment(Deployment(**_gpt_4o_deployment("upserted-during-reload", 7e-06)))
            )
            upserting.finished_within(2)
            routable_during_the_reload: Final = router.get_deployment(model_id="upserted-during-reload") is not None
        upserting.result()
        assert routable_during_the_reload
        assert _billed_for_1000_input_tokens("upserted-during-reload") == round(1000 * 7e-06, 12)
    finally:
        router.discard()


def test_overlapping_adoptions_publish_the_revived_deployments_price(monkeypatch):
    """A second reload that starts while the first one finishes must not publish a map that lacks the deployment the
    first one revives: the adoptions run one after the other, so the later map prices it with the later catalog"""

    _isolate_model_cost_state(monkeypatch)
    router: Final = _revived_router()
    first: Final = {_REVIVED_BACKEND: _openai_entry(3e-06, cache_read_input_token_cost=4e-07)}
    second: Final = {_REVIVED_BACKEND: _openai_entry(3e-06, cache_read_input_token_cost=6e-07)}
    try:
        with stopped_at(lambda: _adopt(first), _publishing(first)):
            overlapping: Final = BackgroundCall(lambda: _adopt(second))
            overlapping.finished_within(2)
        overlapping.result()
        assert litellm.model_cost is second
        assert router.get_deployment(model_id=_REVIVED_DEPLOYMENT) is not None
        assert litellm.model_cost.get(_REVIVED_DEPLOYMENT, {}).get("cache_read_input_token_cost") == 6e-07
    finally:
        router.discard()


def test_a_durable_price_registered_during_an_adoption_outlives_the_next_reload(monkeypatch):
    """A durable register_model call made while a reload replays the recorded registrations is the newest intent: the
    replay must neither drop it from the published map nor write its older snapshot back over it"""

    _isolate_model_cost_state(monkeypatch)
    key: Final = "openai/reload-durable-model"
    _adopt({key: _openai_entry(0.03)})
    litellm.register_model({key: {"input_cost_per_token": 0.01}})
    replaying_the_ledger: Final = StopAt(
        inspect.unwrap(litellm.utils.register_model).__code__,
        "call",
        called_from(litellm.utils.publish_model_cost_map.__code__),
    )
    with stopped_at(lambda: _adopt({key: _openai_entry(0.03)}), replaying_the_ledger):
        registering: Final = BackgroundCall(lambda: litellm.register_model({key: {"input_cost_per_token": 0.02}}))
        registering.finished_within(2)
    registering.result()
    assert litellm.model_cost[key]["input_cost_per_token"] == 0.02
    _adopt({key: _openai_entry(0.03)})
    assert litellm.model_cost[key]["input_cost_per_token"] == 0.02


async def test_work_a_failed_replay_schedules_reads_the_live_map(monkeypatch):
    """Work a replay schedules on the event loop runs after the replay returns. A failed replay publishes nothing, so
    that work must read the live map, as its caller does"""
    from litellm import utils as litellm_utils

    _isolate_model_cost_state(monkeypatch)
    key: Final = "openai/reload-scheduled-read-model"
    _adopt({key: _openai_entry(0.01)})
    scheduled_reads: Final[list[float]] = []
    scheduled: Final[list[asyncio.Task[None]]] = []

    async def read_later() -> None:
        scheduled_reads.append(litellm.get_model_info(key)["input_cost_per_token"])

    def schedule_then_fail() -> Callable[[], None]:
        scheduled.append(asyncio.get_running_loop().create_task(read_later()))
        raise RuntimeError("router replay failed")

    replay_routers: Final = litellm_utils._LiveDeploymentReplay.callback
    litellm_utils.set_live_deployment_replay(schedule_then_fail)
    try:
        with pytest.raises(RuntimeError, match="router replay failed"):
            _adopt({key: _openai_entry(0.02)})
    finally:
        litellm_utils.set_live_deployment_replay(replay_routers)
    await asyncio.gather(*scheduled)
    assert litellm.get_model_info(key)["input_cost_per_token"] == 0.01
    assert scheduled_reads == [0.01]


def test_a_failed_reload_keeps_the_deployment_it_could_not_revive_for_the_next_one(monkeypatch):
    """A reload that fails after the router replay publishes nothing, so the config deployment only its catalog could
    resolve must still be waiting for the next reload, which revives and prices it"""
    from litellm import utils as litellm_utils

    _isolate_model_cost_state(monkeypatch)
    router: Final = _revived_router()
    replay_routers: Final = litellm_utils._LiveDeploymentReplay.callback
    assert replay_routers is not None

    def replay_then_fail() -> Callable[[], None]:
        replay_routers()
        raise RuntimeError("replay failed after the routers")

    litellm_utils.set_live_deployment_replay(replay_then_fail)
    try:
        with pytest.raises(RuntimeError, match="replay failed after the routers"):
            _adopt({_REVIVED_BACKEND: _openai_entry(3e-06, cache_read_input_token_cost=5e-07)})
    finally:
        litellm_utils.set_live_deployment_replay(replay_routers)
    try:
        assert router.get_deployment(model_id=_REVIVED_DEPLOYMENT) is None
        _adopt({_REVIVED_BACKEND: _openai_entry(3e-06, cache_read_input_token_cost=5e-07)})
        assert router.get_deployment(model_id=_REVIVED_DEPLOYMENT) is not None
        assert litellm.model_cost[_REVIVED_DEPLOYMENT]["cache_read_input_token_cost"] == 5e-07
    finally:
        router.discard()


def test_a_lookup_that_straddles_a_reload_never_leaves_the_old_price_cached(monkeypatch):
    """A lookup that read the old map can finish after a reload swapped it in. What it computed must not answer the
    lookups made after the reload"""

    _isolate_model_cost_state(monkeypatch)
    key: Final = "reload-straddled-model"
    _adopt({key: _openai_entry(0.01)})
    reading_the_old_entry: Final = StopAt(
        litellm.utils._get_model_info_from_model_cost.__code__, "return", lambda frame: frame.f_locals.get("key") == key
    )
    with stopped_at(lambda: litellm.get_model_info(key, custom_llm_provider="openai"), reading_the_old_entry):
        _adopt({key: _openai_entry(0.05)})
    assert litellm.get_model_info(key, custom_llm_provider="openai")["input_cost_per_token"] == 0.05


def test_lookups_answer_from_the_new_map_from_the_moment_it_is_swapped_in(monkeypatch):
    """Once the new map is ``litellm.model_cost``, a lookup must not answer from the old map's cached price or miss a
    key only the new map holds because the case-insensitive index still describes the old one"""

    _isolate_model_cost_state(monkeypatch)
    key: Final = "Reload-Swapped-Model"
    added_key: Final = "Reload-Added-Model"
    _adopt({key: _openai_entry(0.01)})
    assert litellm.get_model_info(key, custom_llm_provider="openai")["input_cost_per_token"] == 0.01
    assert litellm.utils.get_model_cost_key(key.lower()) == key
    fetched: Final = {key: _openai_entry(0.03), added_key: _openai_entry(0.03)}
    with stopped_at(lambda: _adopt(fetched), _publishing(fetched)):
        swapped_in: Final = (
            litellm.get_model_info(key, custom_llm_provider="openai")["input_cost_per_token"],
            litellm.utils.get_model_cost_key(added_key.lower()),
        )
    assert swapped_in == (0.03, added_key)


def test_a_router_built_while_a_map_is_adopted_bills_its_own_price(monkeypatch):
    """A router built on one thread while another adopts a map must have its deployments in the map that adoption
    publishes: once its deployments are priced, no reload may publish before the router is enrolled for the replay"""

    _isolate_model_cost_state(monkeypatch)
    _adopt({"gpt-4o": _openai_entry(2.5e-06)})
    set_model_list: Final = litellm.Router.set_model_list
    priced_not_enrolled: Final = StopAt(
        set_model_list.__code__, "return", lambda frame: frame.f_locals.get("writer") is inspect.unwrap(set_model_list)
    )
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    with stopped_at(
        lambda: litellm.Router(model_list=[_gpt_4o_deployment("built-during-reload", 9e-06)]), priced_not_enrolled
    ) as building:
        adopting: Final = BackgroundCall(lambda: _adopt(fetched))
        adopting.finished_within(2)
    adopting.result()
    router: Final = building.result()
    assert isinstance(router, litellm.Router)
    try:
        assert litellm.model_cost is fetched
        assert _billed_for_1000_input_tokens("built-during-reload") == round(1000 * 9e-06, 12)
    finally:
        router.discard()


def test_a_request_scoped_price_written_across_a_reload_never_carries_the_old_catalogs_rate(monkeypatch):
    """A client-side-credential deployment is priced per request, inheriting its backend's cache rate from the catalog.
    If a reload lands while that price is written, the published catalog must not hold a rate taken from the old one"""
    from litellm.types.router import Deployment

    _isolate_model_cost_state(monkeypatch)
    old_cache_rate: Final = 2e-07
    new_cache_rate: Final = 6e-07
    _adopt({"gpt-4o": _openai_entry(2.5e-06, cache_read_input_token_cost=old_cache_rate)})
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("configured-deployment", 9e-06)])
    register_model: Final = litellm.utils.register_model
    called_by_the_deployment_writer: Final = called_from(litellm.Router._register_deployment_in_model_cost.__code__)
    writing_the_price: Final = StopAt(
        register_model.__code__,
        "call",
        lambda frame: (
            frame.f_locals.get("writer") is inspect.unwrap(register_model) and called_by_the_deployment_writer(frame)
        ),
    )
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06, cache_read_input_token_cost=new_cache_rate)}
    try:
        with stopped_at(
            lambda: router._handle_clientside_credential(
                deployment=router.model_list[0], kwargs={"api_key": "caller-key", "metadata": {"model_group": "grp"}}
            ),
            writing_the_price,
        ) as pricing:
            adopting: Final = BackgroundCall(lambda: _adopt(fetched))
            adopting.finished_within(2)
        adopting.result()
        per_request: Final = pricing.result()
        assert isinstance(per_request, Deployment)
        assert litellm.model_cost is fetched
        assert litellm.model_cost.get(per_request.model_info.id, {}).get("cache_read_input_token_cost") in {
            None,
            new_cache_rate,
        }
    finally:
        router.discard()


def test_a_deployment_priced_but_not_yet_listed_when_a_reload_starts_bills_its_own_price(monkeypatch):
    """``add_deployment`` prices a deployment before it lists it. A reload that starts in between must not publish a
    map without that price while the deployment then becomes routable"""
    from litellm.types.router import Deployment

    _isolate_model_cost_state(monkeypatch)
    _adopt({"gpt-4o": _openai_entry(2.5e-06)})
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("priced-before", 9e-06)])
    priced_not_listed: Final = StopAt(litellm.Router._add_model_to_list_and_index_map.__code__, "call")
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    try:
        with stopped_at(
            lambda: router.add_deployment(Deployment(**_gpt_4o_deployment("added-straddling", 7e-06))),
            priced_not_listed,
        ):
            adopting: Final = BackgroundCall(lambda: _adopt(fetched))
            adopting.finished_within(2)
        adopting.result()
        assert litellm.model_cost is fetched
        assert router.get_deployment(model_id="added-straddling") is not None
        assert _billed_for_1000_input_tokens("added-straddling") == round(1000 * 7e-06, 12)
        assert _billed_for_1000_input_tokens("priced-before") == round(1000 * 9e-06, 12)
    finally:
        router.discard()


def test_a_model_list_set_while_a_map_is_adopted_bills_its_own_price(monkeypatch):
    """``set_model_list`` on a live router prices each deployment before it lists it. A reload that starts in between
    must not publish a map without that price while the deployment then becomes routable"""

    _isolate_model_cost_state(monkeypatch)
    _adopt({"gpt-4o": _openai_entry(2.5e-06)})
    router: Final = litellm.Router(model_list=[_gpt_4o_deployment("listed-before", 9e-06)])
    priced_not_listed: Final = StopAt(litellm.Router._add_priced_deployment.__code__, "call")
    fetched: Final = {"gpt-4o": _openai_entry(2.5e-06)}
    try:
        with stopped_at(
            lambda: router.set_model_list([_gpt_4o_deployment("listed-straddling", 7e-06)]), priced_not_listed
        ):
            adopting: Final = BackgroundCall(lambda: _adopt(fetched))
            adopting.finished_within(2)
        adopting.result()
        assert litellm.model_cost is fetched
        assert router.get_deployment(model_id="listed-straddling") is not None
        assert _billed_for_1000_input_tokens("listed-straddling") == round(1000 * 7e-06, 12)
    finally:
        router.discard()


def test_a_reload_leaves_a_revived_deployments_shared_backend_row_as_registering_its_list_afresh_would(monkeypatch):
    """A revived deployment joins the end of its router's list. When it shares a backend row with a deployment the router
    already serves, the reload must leave that row as registering the router's list from scratch leaves it"""

    _isolate_model_cost_state(monkeypatch)
    shared: Final = "zz-reload-shared-backend"

    def deployment(model_id: str, model: str, max_input_tokens: int) -> dict[str, object]:
        return {
            "model_name": model_id,
            "litellm_params": {"model": model, "api_key": "unused"},
            "model_info": {"id": model_id, "max_input_tokens": max_input_tokens},
        }

    router: Final = litellm.Router(
        model_list=[
            deployment("served-deployment", f"openai/{shared}", 222),
            deployment("revived-shared", shared, 111),
        ],
        ignore_invalid_deployments=True,
    )
    afresh: list[litellm.Router] = []
    try:
        assert router.get_deployment(model_id="revived-shared") is None
        _adopt({shared: _openai_entry(1e-06)})
        assert router.get_deployment(model_id="revived-shared") is not None
        reloaded: Final = litellm.model_cost[shared]["max_input_tokens"]
        afresh.append(litellm.Router(model_list=[dict(entry) for entry in router.model_list]))
        assert litellm.model_cost[shared]["max_input_tokens"] == reloaded
    finally:
        for built in (router, *afresh):
            built.discard()


def test_a_revived_deployment_the_router_still_cannot_serve_writes_no_price_after_the_served_list(monkeypatch):
    """A deployment the catalog still cannot resolve is priced, as the release prices it, but the router will not
    take it, so the reload must not let it write over the row of a deployment the router does serve"""
    _isolate_model_cost_state(monkeypatch)
    shared: Final = "zz-reload-rejected-revival"

    def deployment(model: str, rate: float) -> dict[str, object]:
        return {
            "model_name": model,
            "litellm_params": {"model": model, "api_key": "unused", "input_cost_per_token": rate},
            "model_info": {"id": shared},
        }

    router: Final = litellm.Router(
        model_list=[deployment(f"openai/{shared}", 2e-06), deployment("zz-reload-no-such-provider-model", 9e-06)],
        ignore_invalid_deployments=True,
    )
    try:
        assert len(router.model_list) == 1
        _adopt({shared: _openai_entry(1e-06)})

        assert len(router.model_list) == 1
        assert _billed_for_1000_input_tokens(shared) == 0.002
    finally:
        router.discard()


def test_durable_registrations_of_two_providers_on_one_key_keep_their_own_rates_after_a_reload(monkeypatch):
    """Two providers can price the same bare model id, each on its own catalog row. The ledger replays each call
    under the provider it named, so a reload leaves each row the rates registered for it"""
    _isolate_model_cost_state(monkeypatch)
    bare: Final = "zz-two-provider-model"

    def catalog() -> dict:
        return {
            f"vertex_ai/{bare}": _vendor_entry("vertex_ai", 1e-06),
            f"openai/{bare}": _vendor_entry("openai", 3e-06),
        }

    def billed(provider: str) -> tuple[float, float]:
        prompt, completion = litellm.cost_per_token(
            model=bare, prompt_tokens=1000, completion_tokens=1000, custom_llm_provider=provider
        )
        return round(prompt, 12), round(completion, 12)

    _adopt(catalog())
    litellm.register_model({bare: {"input_cost_per_token": 9e-06}}, custom_llm_provider="vertex_ai")
    litellm.register_model({bare: {"output_cost_per_token": 7e-06}}, custom_llm_provider="openai")
    before: Final = (billed("vertex_ai"), billed("openai"))
    _adopt(catalog())

    assert before == ((0.009, 0.001), (0.003, 0.007))
    assert (billed("vertex_ai"), billed("openai")) == before


def _provider_of(model: str) -> str | None:
    try:
        return litellm.get_llm_provider(model)[1]
    except litellm.BadRequestError:
        return None


def _read_at_every_step(change: Callable[[], object], read: Callable[[], R]) -> tuple[R, ...]:
    """``read`` at every step of ``change`` run on another thread."""
    steps: Final = _PausedAtEveryStep()

    def run() -> None:
        sys.settrace(steps.trace)
        try:
            change()
        finally:
            sys.settrace(None)
            steps.finished.set()

    writer: Final = threading.Thread(target=run)
    writer.start()
    during: Final = steps.readings(read)
    writer.join(timeout=30)
    assert not writer.is_alive()
    assert during
    return during


def test_durable_registrations_in_one_provider_scope_bill_the_same_after_a_reload_as_before(monkeypatch):
    """Durable ``register_model`` calls under one provider scope merge into that scope's entry, so a reload of the
    same catalog bills what the calls left: each field keeps the value of the last call that set it"""
    _isolate_model_cost_state(monkeypatch)

    def catalog() -> dict:
        return {"gpt-4": _openai_entry(3e-06)}

    def billed() -> tuple[float, float]:
        prompt, completion = litellm.cost_per_token(
            model="gpt-4", prompt_tokens=1000, completion_tokens=100, custom_llm_provider="openai"
        )
        return round(prompt, 12), round(completion, 12)

    _adopt(catalog())
    litellm.register_model({"gpt-4": {"output_cost_per_token": 1e-05}}, custom_llm_provider="openai")
    litellm.register_model(
        {"gpt-4": {"input_cost_per_token": 6e-06, "output_cost_per_token": 2e-05}}, custom_llm_provider="openai"
    )
    litellm.register_model({"gpt-4": {"input_cost_per_token": 9e-06}}, custom_llm_provider="openai")
    before: Final = billed()
    _adopt(catalog())

    assert before == (round(1000 * 9e-06, 12), round(100 * 2e-05, 12))
    assert billed() == before


def test_a_registration_made_for_a_provider_bills_the_same_after_a_reload_of_its_catalog(monkeypatch):
    """``register_model(..., custom_llm_provider=...)`` finds the catalog row of a bare id through that provider. A
    reload of the same catalog replays the registration with that provider, so it lands on the same row and the bill
    does not change"""
    _isolate_model_cost_state(monkeypatch)
    bare: Final = "zz-llama-reload-maas"
    key: Final = f"vertex_ai/meta/{bare}"

    def catalog() -> dict:
        return {
            key: {
                "litellm_provider": "vertex_ai-llama_models",
                "mode": "chat",
                "input_cost_per_token": 3e-06,
                "output_cost_per_token": 4e-06,
            }
        }

    def billed() -> tuple[object, object, bool]:
        info: Final = litellm.get_model_info(bare, custom_llm_provider="vertex_ai")
        return info["key"], info["input_cost_per_token"], bare in litellm.model_cost

    _adopt(catalog())
    litellm.register_model({bare: {"input_cost_per_token": 9e-06}}, custom_llm_provider="vertex_ai")
    registered: Final = billed()
    _adopt(catalog())

    assert registered == (key, 9e-06, False)
    assert billed() == registered


def test_a_source_read_that_crosses_two_publishes_reports_one_of_them_never_the_boot_catalog(monkeypatch):
    """A ``/model/cost_map/source`` read that stops right after it reads which catalog is published, while two more are
    published, reports the catalog published when it goes on, and never falls back to the boot catalog's record"""
    _isolate_model_cost_state(monkeypatch)

    def catalog(revision: str) -> ModelCostMapReloaded:
        return ModelCostMapReloaded(
            model_cost_map=_prepared_for_adoption({"gpt-4o": _openai_entry(2.5e-06)}),
            provenance=CatalogProvenance(revision=revision),
        )

    read_the_published_catalog: Final = StopAt(
        litellm.utils._published_pricing_state.__code__,
        "line",
        lambda frame: (
            "published" in frame.f_locals and called_from(litellm.utils.published_catalog_provenance.__code__)(frame)
        ),
    )
    adopt_model_cost_map(catalog("first"))
    with stopped_at(get_model_cost_map_provenance, read_the_published_catalog) as reading:
        adopt_model_cost_map(catalog("second"))
        adopt_model_cost_map(catalog("third"))

    assert reading.result()["source_revision"] == "third"


def test_a_catalog_read_whose_fetch_fails_transiently_publishes_the_retry_with_the_registrations(monkeypatch):
    """``get_model_cost_map`` returns the bundled catalog at once on a transient failure and retries in the
    background, as the release does. What that retry fetches is published through the staged path, so the durable
    registrations are in it"""
    _isolate_model_cost_state(monkeypatch)
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    adopt_model_cost_map(
        ModelCostMapReloaded(
            model_cost_map=_prepared_for_adoption({"gpt-4o": _openai_entry(2.5e-06)}),
            provenance=CatalogProvenance(revision="serving"),
        )
    )
    litellm.register_model({"gpt-4o": {"input_cost_per_token": 9e-06}})
    client, calls = _mock_client(
        [httpx.ConnectError("transient"), httpx.Response(200, headers={"ETag": 'W/"read"'}, content=_real_map_bytes())],
        client_cls=httpx.Client,
    )

    sleeper: Final = _SyncSleepRecorder(block=True)
    read: Final = get_model_cost_map(url=_URL, max_attempts=2, sleep=sleeper, rng=random.Random(0), client=client)
    assert sleeper.started.wait(timeout=30)
    threads: Final = _retry_threads()
    sleeper.release.set()
    for thread in threads:
        thread.join(timeout=30)

    assert calls["count"] == 2
    assert len(threads) == 1
    assert read.keys() == _prepared_for_adoption(GetModelCostMap.load_local_model_cost_map()).keys()
    assert get_model_cost_map_provenance()["etag"] == 'W/"read"'
    assert litellm.model_cost["gpt-4o"]["input_cost_per_token"] == 9e-06


def test_repeated_durable_registrations_of_one_model_bill_the_last_rate_after_a_reload(monkeypatch):
    """Repeated durable registrations of one model merge into that model's entry, so a reload bills the rate the
    last call left, as a fresh registration of those calls would"""
    _isolate_model_cost_state(monkeypatch)
    _adopt({"gpt-4o": _openai_entry(2.5e-06)})

    for rate in range(1, 1001):
        litellm.register_model({"gpt-4o": {"input_cost_per_token": rate * 1e-09}})
    _adopt({"gpt-4o": _openai_entry(2.5e-06)})

    assert litellm.model_cost["gpt-4o"]["input_cost_per_token"] == 1000 * 1e-09


def test_durable_registrations_on_a_model_and_its_alias_replay_in_the_order_their_keys_were_first_registered(
    monkeypatch,
):
    """A model and its alias share one catalog row, so the last write to that row decides its price. Repeated calls
    merge into their key's entry and the keys replay in the order they were first registered, so a reload bills what
    the calls left: the alias's rate, which its key was registered with after the model's"""
    _isolate_model_cost_state(monkeypatch)
    key: Final = "zz-ledger-canonical-model"
    alias: Final = "zz-ledger-alias-model"

    def catalog() -> dict:
        return _prepared_for_adoption({key: _openai_entry(1e-06, aliases=[alias])})

    def billed() -> tuple[float, float]:
        return (
            round(litellm.cost_per_token(model=key, prompt_tokens=1000, completion_tokens=0)[0], 12),
            round(litellm.cost_per_token(model=alias, prompt_tokens=1000, completion_tokens=0)[0], 12),
        )

    _adopt(catalog())
    litellm.register_model({key: {"input_cost_per_token": 2e-06}})
    litellm.register_model({alias: {"input_cost_per_token": 3e-06}})
    litellm.register_model({key: {"input_cost_per_token": 4e-06}})
    before: Final = billed()
    _adopt(catalog())

    assert before == (0.004, 0.004)
    assert billed() == (0.003, 0.003)


def _catalog_with_generalization(tool_choice: bool) -> dict:
    raw: Final = _load_root_cost_map()
    block: Final = raw.get(FALLBACK_GENERALIZATIONS_KEY) or {}
    rule: Final = {
        "name": "zz-reload-generalization",
        "pattern": "^zz-reload-gen-",
        "model_info": {"supports_tool_choice": tool_choice},
    }
    return {**raw, FALLBACK_GENERALIZATIONS_KEY: {**block, "rules": [*block.get("rules", []), rule]}}


def test_a_catalog_replays_with_its_own_generalization_rules_while_another_is_finalized(monkeypatch):
    """The startup retry replays the registrations into the catalog it fetched. If another fetched catalog is finalized
    meanwhile, the replay must still apply the rules that came with its own catalog, as a sequential adoption does"""
    _isolate_model_cost_state(monkeypatch)
    installed_rules: Final = get_fallback_generalization_rules()
    key: Final = "zz-reload-gen-model"
    litellm.register_model({key: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 1e-06}})
    client, calls = _mock_client(
        [
            httpx.ConnectError("connection refused"),
            httpx.Response(200, content=json.dumps(_catalog_with_generalization(True)).encode()),
        ],
        client_cls=httpx.Client,
    )
    replaying: Final = StopAt(
        inspect.unwrap(litellm.utils.register_model).__code__,
        "call",
        called_from(litellm.utils.publish_model_cost_map.__code__),
    )
    main_load_returned: Final = threading.Event()

    def load_then_release_the_retry() -> None:
        load_model_cost_map(
            url=_URL,
            max_attempts=3,
            sleep=lambda _: main_load_returned.wait(30),
            rng=random.Random(0),
            client=client,
        )
        main_load_returned.set()

    try:
        with thread_stopped_at("litellm-model-cost-map-retry", load_then_release_the_retry, replaying):
            _finalized_at_boot(_catalog_with_generalization(False))
        for thread in _retry_threads():
            thread.join(timeout=30)
        assert calls["count"] == 2
        assert get_model_cost_map_source_info()["source"] == "remote"
        assert litellm.model_cost[key].get("supports_tool_choice") is True
    finally:
        set_fallback_generalizations(installed_rules)


def test_a_catalog_read_that_publishes_nothing_leaves_the_rules_a_lookup_reads_alone(monkeypatch):
    """``register_model(<url>)`` reads a catalog through ``get_model_cost_map`` and publishes none of it. The
    fallback generalization rules stay those of the catalog that is published"""
    _isolate_model_cost_state(monkeypatch)
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    installed_rules: Final = get_fallback_generalization_rules()
    set_fallback_generalizations(
        [{"name": "zz-read-rule", "pattern": "^zz-read-", "model_info": {"supports_tool_choice": True}}]
    )
    try:
        get_model_cost_map(url="https://example.invalid/model_prices.json", max_attempts=1)

        assert match_capability_generalizations("zz-read-model") == {"supports_tool_choice": True}
    finally:
        set_fallback_generalizations(installed_rules)


async def test_an_eager_task_started_during_a_failed_replay_reads_the_published_catalog(monkeypatch):
    """A task that an eager task factory starts during a replay runs its first step at once, inside the replay. A replay
    that then fails publishes nothing, so that task must read the published catalog"""
    from litellm import utils as litellm_utils

    _isolate_model_cost_state(monkeypatch)
    key: Final = "openai/reload-eager-read-model"
    litellm_utils.publish_model_cost_map({key: _openai_entry(0.01)})
    reads: Final[list[object]] = []
    started: Final[list[asyncio.Task[None]]] = []

    async def read() -> None:
        reads.append(litellm.get_model_info(key)["input_cost_per_token"])

    def start_then_fail() -> Callable[[], None]:
        started.append(asyncio.get_running_loop().create_task(read()))
        raise RuntimeError("replay failed")

    loop: Final = asyncio.get_running_loop()
    replay_routers: Final = litellm_utils._LiveDeploymentReplay.callback
    litellm_utils.set_live_deployment_replay(start_then_fail)
    loop.set_task_factory(asyncio.eager_task_factory)
    try:
        with pytest.raises(RuntimeError, match="replay failed"):
            litellm_utils.publish_model_cost_map({key: _openai_entry(0.02)})
    finally:
        loop.set_task_factory(None)
        litellm_utils.set_live_deployment_replay(replay_routers)
    await asyncio.gather(*started)
    assert reads == [0.01]


def test_boot_load_does_not_retry_non_retryable_failure():
    client, calls = _mock_client([httpx.Response(404)], client_cls=httpx.Client)
    sleeper = _SyncSleepRecorder()

    read = load_model_cost_map(
        url=_URL,
        sleep=sleeper,
        rng=random.Random(0),
        client=client,
    )
    assert calls["count"] == 1
    assert sleeper.waits == []
    assert _retry_threads() == []
    assert read.provenance.source == "bundled"
    assert read.provenance.fallback_reason is not None


def test_boot_load_respects_local_env_override(monkeypatch):
    """LITELLM_LOCAL_MODEL_COST_MAP=True still short-circuits to the backup with zero HTTP."""
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")

    def _fail(request):
        raise AssertionError("no HTTP request should be made when local map is forced")

    read = load_model_cost_map(
        url=_URL,
        sleep=_SyncSleepRecorder(),
        client=httpx.Client(transport=httpx.MockTransport(_fail)),
    )
    assert len(read.model_cost_map) > 100
    assert read.provenance.is_env_forced is True


def test_boot_load_records_the_blob_id_of_the_bytes_served_and_the_fetch_etag():
    body = _real_map_bytes()
    client, _ = _mock_client([httpx.Response(200, headers={"ETag": 'W/"boot"'}, content=body)], client_cls=httpx.Client)

    read = load_model_cost_map(url=_URL, sleep=_SyncSleepRecorder(), rng=random.Random(0), client=client)

    assert (read.provenance.source, read.provenance.etag, read.provenance.revision) == (
        "remote",
        'W/"boot"',
        git_blob_id(body),
    )
    assert read.provenance.loaded_at is not None


def test_boot_load_fallback_to_the_backup_reports_its_blob_id_and_drops_the_remote_etag():
    remote, _ = _mock_client(
        [httpx.Response(200, headers={"ETag": 'W/"boot"'}, content=_real_map_bytes())], client_cls=httpx.Client
    )
    load_model_cost_map(url=_URL, sleep=_SyncSleepRecorder(), rng=random.Random(0), client=remote)
    failing, _ = _mock_client([httpx.Response(404)], client_cls=httpx.Client)

    read = load_model_cost_map(url=_URL, sleep=_SyncSleepRecorder(), rng=random.Random(0), client=failing)

    assert (read.provenance.source, read.provenance.etag, read.provenance.revision) == (
        "bundled",
        None,
        _bundled_blob_id(),
    )


def test_boot_load_that_fails_the_integrity_check_reports_the_backup_not_the_rejected_fetch():
    remote, _ = _mock_client(
        [httpx.Response(200, headers={"ETag": 'W/"boot"'}, content=_real_map_bytes())], client_cls=httpx.Client
    )
    load_model_cost_map(url=_URL, sleep=_SyncSleepRecorder(), rng=random.Random(0), client=remote)
    shrunk_body = b'{"gpt-5.4-mini": {"mode": "chat", "input_cost_per_token": 1e-06, "output_cost_per_token": 2e-06}}'
    shrunk, _ = _mock_client(
        [httpx.Response(200, headers={"ETag": 'W/"shrunk"'}, content=shrunk_body)], client_cls=httpx.Client
    )

    read = load_model_cost_map(url=_URL, sleep=_SyncSleepRecorder(), rng=random.Random(0), client=shrunk)

    assert read.provenance.source == "bundled"
    assert read.provenance.fallback_reason == "Remote data failed integrity validation"
    assert read.provenance.etag is None
    assert read.provenance.revision == _bundled_blob_id()
    assert read.provenance.revision != git_blob_id(shrunk_body)


@pytest.mark.parametrize(
    ("argv0", "request_count"),
    [
        ("/some/venv/bin/lite", 0),
        ("/some/venv/bin/lite.exe", 0),
        ("/some/venv/bin/python", 1),
    ],
)
def test_boot_load_skips_remote_fetch_for_cli_processes(
    monkeypatch: pytest.MonkeyPatch, argv0: str, request_count: int
) -> None:
    monkeypatch.setattr(sys, "argv", [argv0, "--version"])
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    client, calls = _mock_client([httpx.Response(200, content=_real_map_bytes())], client_cls=httpx.Client)

    read = load_model_cost_map(url=_URL, client=client)

    assert calls["count"] == request_count
    assert read.model_cost_map
    assert read.provenance.source == ("bundled" if request_count == 0 else "remote")


@pytest.fixture()
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="session")
def event_loop():
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture(scope="function")
def setup_and_teardown(event_loop):
    import litellm

    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    asyncio.set_event_loop(event_loop)
    yield
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    pending = asyncio.all_tasks(event_loop)
    for task in pending:
        task.cancel()
    if pending:
        event_loop.run_until_complete(asyncio.gather(*pending, return_exceptions=True))


_SCALAR_DEFAULTS = {
    "num_retries": getattr(litellm, "num_retries", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
    "cohere_key": getattr(litellm, "cohere_key", None),
}


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestCheckIsValidDict:
    """Unit tests for _check_is_valid_dict."""

    def test_should_reject_non_dict(self):
        """Non-dict should fail."""
        assert GetModelCostMap._check_is_valid_dict("not a dict") is False

    def test_should_reject_empty_dict(self):
        """Empty dict should fail."""
        assert GetModelCostMap._check_is_valid_dict({}) is False

    def test_should_reject_list(self):
        """List should fail."""
        assert GetModelCostMap._check_is_valid_dict([1, 2, 3]) is False

    def test_should_reject_none(self):
        """None should fail."""
        assert GetModelCostMap._check_is_valid_dict(None) is False

    def test_should_accept_non_empty_dict(self):
        """Non-empty dict should pass."""
        assert GetModelCostMap._check_is_valid_dict({"model": {}}) is True


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestCheckModelCountNotReduced:
    """Unit tests for _check_model_count_not_reduced."""

    def test_should_reject_too_few_models(self):
        """Fetched map with fewer models than min_model_count should fail."""
        small_map = {f"model-{i}": {} for i in range(5)}
        assert (
            GetModelCostMap._check_model_count_not_reduced(
                fetched_map=small_map, backup_model_count=0, min_model_count=10
            )
            is False
        )

    def test_should_reject_significant_shrinkage(self):
        """Fetched map that shrunk >50% vs backup should fail."""
        fetched = {f"model-{i}": {} for i in range(40)}  # 40% of 100
        assert (
            GetModelCostMap._check_model_count_not_reduced(
                fetched_map=fetched, backup_model_count=100, min_model_count=10
            )
            is False
        )

    def test_should_accept_when_above_threshold(self):
        """Fetched map at 60% of backup (above 50% threshold) should pass."""
        fetched = {f"model-{i}": {} for i in range(60)}
        assert (
            GetModelCostMap._check_model_count_not_reduced(
                fetched_map=fetched, backup_model_count=100, min_model_count=10
            )
            is True
        )

    def test_should_accept_growth(self):
        """Fetched map larger than backup should pass."""
        fetched = {f"model-{i}": {} for i in range(120)}
        assert (
            GetModelCostMap._check_model_count_not_reduced(
                fetched_map=fetched, backup_model_count=100, min_model_count=10
            )
            is True
        )

    def test_should_accept_with_empty_backup(self):
        """When backup is empty, only min_model_count matters."""
        fetched = {f"model-{i}": {} for i in range(15)}
        assert (
            GetModelCostMap._check_model_count_not_reduced(
                fetched_map=fetched, backup_model_count=0, min_model_count=10
            )
            is True
        )


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestValidateModelCostMap:
    """Unit tests for validate_model_cost_map (combines both checks)."""

    def test_should_reject_non_dict(self):
        """Non-dict should fail at check 1."""
        assert GetModelCostMap.validate_model_cost_map(fetched_map="not a dict", backup_model_count=0) is False

    def test_should_reject_empty_map(self):
        """Empty dict should fail at check 1."""
        assert GetModelCostMap.validate_model_cost_map(fetched_map={}, backup_model_count=0) is False

    def test_should_reject_significant_shrinkage(self):
        """Should fail at check 2 (shrinkage)."""
        fetched = {f"model-{i}": {} for i in range(40)}
        assert (
            GetModelCostMap.validate_model_cost_map(fetched_map=fetched, backup_model_count=100, min_model_count=10)
            is False
        )

    def test_should_accept_valid_map(self):
        """Should pass both checks."""
        fetched = {f"model-{i}": {} for i in range(120)}
        assert (
            GetModelCostMap.validate_model_cost_map(fetched_map=fetched, backup_model_count=100, min_model_count=10)
            is True
        )

    def test_should_accept_equal_size_map(self):
        """Equal size should pass both checks."""
        fetched = {f"model-{i}": {} for i in range(100)}
        assert (
            GetModelCostMap.validate_model_cost_map(fetched_map=fetched, backup_model_count=100, min_model_count=10)
            is True
        )


def _fetch_with_single_outcome(monkeypatch, outcome):
    monkeypatch.delenv("LITELLM_LOCAL_MODEL_COST_MAP", raising=False)
    _isolate_model_cost_state(monkeypatch)
    client, calls = _mock_client([outcome], client_cls=httpx.Client)
    read = load_model_cost_map(url=_URL, max_attempts=1, client=client)
    monkeypatch.setattr(litellm, "model_cost", adopt_boot_model_cost_map(read))
    return read.model_cost_map, calls["count"], get_model_cost_map_source_info()


def _backup_keys():
    return _prepared_for_adoption(GetModelCostMap.load_local_model_cost_map()).keys()


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestGetModelCostMapFallback:
    """Tests for get_model_cost_map fallback behavior with bad upstream."""

    def test_should_fallback_to_backup_on_invalid_json(self, monkeypatch):
        """When upstream returns invalid JSON, should fall back to local backup."""
        result, fetches, source = _fetch_with_single_outcome(monkeypatch, httpx.Response(200, content=b"not json"))

        assert fetches == 1
        assert result.keys() == _backup_keys()
        assert source["source"] == "local"
        assert source["fallback_reason"].startswith("Remote fetch failed")

    def test_should_fallback_to_backup_on_network_error(self, monkeypatch):
        """When upstream is unreachable, should fall back to local backup."""
        result, fetches, source = _fetch_with_single_outcome(monkeypatch, httpx.ConnectError("Connection refused"))

        assert fetches == 1
        assert result.keys() == _backup_keys()
        assert source["source"] == "local"
        assert source["fallback_reason"].startswith("Remote fetch failed")

    def test_should_fallback_when_fetched_map_is_empty(self, monkeypatch):
        """When upstream returns valid JSON but empty dict, should fall back."""
        result, fetches, source = _fetch_with_single_outcome(monkeypatch, httpx.Response(200, content=b"{}"))

        assert fetches == 1
        assert result.keys() == _backup_keys()
        assert source["source"] == "local"

    def test_should_fallback_when_fetched_map_shrinks_dramatically(self, monkeypatch):
        """When upstream returns far fewer models than backup, should fall back."""
        tiny_map = {f"model-{i}": {"litellm_provider": "test"} for i in range(11)}
        result, fetches, source = _fetch_with_single_outcome(
            monkeypatch, httpx.Response(200, content=json.dumps(tiny_map).encode())
        )

        assert fetches == 1
        assert result.keys() == _backup_keys()
        assert source == {**source, "source": "local", "fallback_reason": "Remote data failed integrity validation"}

    def test_should_use_local_map_when_env_var_set(self):
        """LITELLM_LOCAL_MODEL_COST_MAP=True should skip remote fetch entirely."""
        with patch.dict(os.environ, {"LITELLM_LOCAL_MODEL_COST_MAP": "True"}):
            with patch("httpx.get") as mock_get:
                result = get_model_cost_map("https://fake-url.com/model_prices.json")
                mock_get.assert_not_called()

        assert isinstance(result, dict)
        assert len(result) > 0


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBackupModelCostMapExists:
    """Validates the local backup file is always present and valid."""

    def test_should_have_backup_file(self):
        """The backup model cost map must exist and be loadable."""
        backup = GetModelCostMap.load_local_model_cost_map()
        assert isinstance(backup, dict)
        assert len(backup) > 0, "Backup model cost map is empty"

    def test_should_have_minimum_models_in_backup(self):
        """The backup must contain a reasonable number of models."""
        backup = GetModelCostMap.load_local_model_cost_map()
        assert len(backup) > 100, f"Backup has only {len(backup)} models, expected > 100"


@pytest.mark.usefixtures("_vcr_outcome_gate", "setup_and_teardown")
class TestBadHostedModelCostMap:
    """
    Simulates the hosted model cost map being bad (invalid JSON / corrupted).

    When the hosted map is bad, get_model_cost_map() falls back to the local
    backup. These tests verify that after fallback:
    - get_model_info() still works for models in the backup
    - litellm.completion() still works
    """

    def test_should_model_info_pass_after_bad_hosted_map(self):
        """
        If the hosted map is bad, get_model_cost_map falls back to the local
        backup. get_model_info should still work for models in the backup.
        """
        mock_response = MagicMock()
        mock_response.raise_for_status = MagicMock()
        mock_response.json.side_effect = json.JSONDecodeError("bad json", "", 0)

        with patch("httpx.get", return_value=mock_response):
            fallback_map = get_model_cost_map("https://fake-url.com/bad.json")

        original = litellm.model_cost
        litellm.model_cost = fallback_map
        try:
            # gpt-4o is in every backup — should work fine
            info = litellm.get_model_info("gpt-4o")
            assert info is not None
            assert info["input_cost_per_token"] > 0
        finally:
            litellm.model_cost = original

    def test_should_completion_pass_after_bad_hosted_map(self):
        """
        If the hosted map is bad, litellm.completion() should still work.

        Uses litellm's built-in mock_response param so the real completion
        path is exercised (routing, cost calculator, logging) without
        needing API credentials.
        """
        # Simulate bad hosted map → fallback to backup
        mock_http = MagicMock()
        mock_http.raise_for_status = MagicMock()
        mock_http.json.side_effect = json.JSONDecodeError("bad json", "", 0)

        with patch("httpx.get", return_value=mock_http):
            fallback_map = get_model_cost_map("https://fake-url.com/bad.json")

        original = litellm.model_cost
        litellm.model_cost = fallback_map
        try:
            # mock_response goes through the real completion path —
            # routing, cost calculator, logging — but skips the HTTP call
            response = litellm.completion(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": "say hi"}],
                mock_response="hello from mock",
            )
            assert response is not None
            assert response.choices[0].message.content == "hello from mock"
        finally:
            litellm.model_cost = original


@pytest.fixture()
def _vcr_outcome_gate_local_testing(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function")
def isolate_litellm_state():
    """
    Per-function isolation fixture.

    Resets litellm globals to their true defaults before each test and
    restores them afterward, so tests don't leak side effects.
    Works safely under pytest-xdist parallel execution.
    """
    original_state = {}
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
    ):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in ("pre_call_rules", "post_call_rules"):
        if hasattr(litellm, attr):
            val = getattr(litellm, attr)
            original_state[attr] = val.copy() if val else []
    for attr in _SCALAR_DEFAULTS_local_testing:
        if hasattr(litellm, attr):
            original_state[attr] = getattr(litellm, attr)
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr in (
        "callbacks",
        "success_callback",
        "failure_callback",
        "_async_success_callback",
        "_async_failure_callback",
        "pre_call_rules",
        "post_call_rules",
    ):
        if hasattr(litellm, attr):
            setattr(litellm, attr, [])
    for attr, default_val in _SCALAR_DEFAULTS_local_testing.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, default_val)
    yield
    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    if hasattr(litellm, "in_memory_llm_clients_cache"):
        litellm.in_memory_llm_clients_cache.flush_cache()
    for attr, original_value in original_state.items():
        if hasattr(litellm, attr):
            setattr(litellm, attr, original_value)
    _invalidate_model_cost_lowercase_map()


_SCALAR_DEFAULTS_local_testing = {
    "num_retries": getattr(litellm, "num_retries", None),
    "num_retries_per_request": getattr(litellm, "num_retries_per_request", None),
    "request_timeout": getattr(litellm, "request_timeout", None),
    "set_verbose": getattr(litellm, "set_verbose", False),
    "cache": getattr(litellm, "cache", None),
    "allowed_fails": getattr(litellm, "allowed_fails", 3),
    "default_fallbacks": getattr(litellm, "default_fallbacks", None),
    "enable_azure_ad_token_refresh": getattr(litellm, "enable_azure_ad_token_refresh", None),
    "tag_budget_config": getattr(litellm, "tag_budget_config", None),
    "model_cost": getattr(litellm, "model_cost", None),
    "token_counter": getattr(litellm, "token_counter", None),
    "disable_aiohttp_transport": getattr(litellm, "disable_aiohttp_transport", False),
    "force_ipv4": getattr(litellm, "force_ipv4", False),
    "drop_params": getattr(litellm, "drop_params", None),
    "modify_params": getattr(litellm, "modify_params", False),
    "api_base": getattr(litellm, "api_base", None),
    "api_key": getattr(litellm, "api_key", None),
}


@pytest.fixture(scope="module")
def setup_and_teardown_local_testing():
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


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_get_model_cost_map():
    try:
        print(litellm.get_model_cost_map(url="fake-url"))
    except Exception as e:
        pytest.fail(f"An exception occurred: {e}")


@pytest.mark.usefixtures(
    "_vcr_outcome_gate_local_testing",
    "isolate_litellm_state",
    "setup_and_teardown_local_testing",
)
def test_get_backup_model_cost_map():
    with importlib_get_model.open_text("litellm", "model_prices_and_context_window_backup.json") as f:
        print("inside backup")
        content = json.load(f)
        print("content", content)
