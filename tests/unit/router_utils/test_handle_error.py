import asyncio
import importlib
from unittest.mock import AsyncMock, MagicMock

import pytest
import litellm
from tests._vcr_conftest_common import install_live_call_probe, record_vcr_outcome


@pytest.mark.asyncio
async def test_send_llm_exception_alert_success():
    """
    Test that the function sends an alert when the router.slack_alerting_logger is set.
    """
    # Create a mock LitellmRouter instance
    mock_router = MagicMock()
    mock_router.slack_alerting_logger = AsyncMock()

    # Create a mock exception
    mock_exception = Exception("Test exception")

    # Create mock request kwargs
    request_kwargs = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Create a mock error traceback
    error_traceback = 'Traceback (most recent call last):\n  File "test.py", line 10, in <module>\n    raise Exception("Test exception")\nException: Test exception'

    # Call the function
    from litellm.router_utils.handle_error import send_llm_exception_alert

    await send_llm_exception_alert(mock_router, request_kwargs, error_traceback, mock_exception)

    # Assert that the slack_alerting_logger's send_alert method was called
    mock_router.slack_alerting_logger.send_alert.assert_called_once()


@pytest.mark.asyncio
async def test_send_llm_exception_alert_no_logger():
    """
    Test that the function does error out when no slack_alerting_logger is set
    """
    # Create a mock LitellmRouter instance without a slack_alerting_logger
    mock_router = MagicMock()
    mock_router.slack_alerting_logger = None

    # Create a mock exception
    mock_exception = Exception("Test exception")

    # Create mock request kwargs
    request_kwargs = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "Hello"}],
    }

    # Create a mock error traceback
    error_traceback = 'Traceback (most recent call last):\n  File "test.py", line 10, in <module>\n    raise Exception("Test exception")\nException: Test exception'

    # Call the function
    from litellm.router_utils.handle_error import send_llm_exception_alert

    await send_llm_exception_alert(mock_router, request_kwargs, error_traceback, mock_exception)


@pytest.mark.asyncio
async def test_send_llm_exception_alert_when_proxy_server_request_in_kwargs():
    """
    Test that the function does not send an alert when the request kwargs contains a proxy_server_request key.
    """
    # Create a mock LitellmRouter instance with a slack_alerting_logger
    mock_router = MagicMock()
    mock_router.slack_alerting_logger = AsyncMock()

    # Create a mock exception
    mock_exception = Exception("Test exception")

    # Create mock request kwargs
    request_kwargs = {
        "model": "gpt-5-mini",
        "messages": [{"role": "user", "content": "Hello"}],
        "proxy_server_request": {},
    }

    # Create a mock error traceback
    error_traceback = 'Traceback (most recent call last):\n  File "test.py", line 10, in <module>\n    raise Exception("Test exception")\nException: Test exception'

    # Call the function
    from litellm.router_utils.handle_error import send_llm_exception_alert

    await send_llm_exception_alert(mock_router, request_kwargs, error_traceback, mock_exception)

    # Assert that no exception was raised and the function completed successfully

    mock_router.slack_alerting_logger.send_alert.assert_not_called()


def _router_for_no_deployment_refusals(enable_pre_call_checks: bool) -> litellm.Router:
    """A router whose cooldown clock is stopped, so a refusal's retry delay does not depend on how long the test ran."""
    from litellm.router_utils.cooldown_cache import CooldownCache

    router = litellm.Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "fake"},
                "model_info": {"id": deployment_id},
            }
            for model_name, deployment_id in (
                ("gpt-5-mini", "deployment-1"),
                ("gpt-5-mini", "deployment-2"),
                ("other", "deployment-3"),
            )
        ],
        cooldown_time=15,
        enable_pre_call_checks=enable_pre_call_checks,
    )
    router.cooldown_cache = CooldownCache(
        cache=router.cache, default_cooldown_time=router.cooldown_time, clock=MagicMock(return_value=1_000.0)
    )
    return router


@pytest.mark.asyncio
async def test_async_raise_no_deployment_exception():
    """The refusal names the candidates that are cooling, by id, and waits for the soonest of them."""
    from litellm.router_utils.handle_error import async_raise_no_deployment_exception
    from litellm.types.router import RouterRateLimitError

    router = _router_for_no_deployment_refusals(enable_pre_call_checks=True)
    for deployment_id, seconds in (("deployment-1", 30.0), ("deployment-2", 45.0), ("deployment-3", 10.0)):
        router.cooldown_cache.add_deployment_to_cooldown(deployment_id, Exception("limit"), 429, seconds)

    result = await async_raise_no_deployment_exception(
        litellm_router_instance=router,
        model="gpt-5-mini",
        parent_otel_span=None,
        deployments=router.get_model_list(model_name="gpt-5-mini") or [],
    )

    assert isinstance(result, RouterRateLimitError)
    assert (result.model, result.cooldown_time, result.enable_pre_call_checks) == ("gpt-5-mini", 30.0, True)
    assert result.cooldown_list == ["deployment-1", "deployment-2"]
    assert result.all_deployments_in_cooldown is True


@pytest.mark.asyncio
async def test_async_raise_no_deployment_exception_empty_cooldown_list():
    """With no candidate cooling, the refusal lists none and gives the router's cooldown time."""
    from litellm.router_utils.handle_error import async_raise_no_deployment_exception
    from litellm.types.router import RouterRateLimitError

    router = _router_for_no_deployment_refusals(enable_pre_call_checks=False)
    router.cooldown_cache.add_deployment_to_cooldown("deployment-3", Exception("limit"), 429, 10.0)

    result = await async_raise_no_deployment_exception(
        litellm_router_instance=router,
        model="gpt-5-mini",
        parent_otel_span=None,
        deployments=router.get_model_list(model_name="gpt-5-mini") or [],
    )

    assert isinstance(result, RouterRateLimitError)
    assert (result.model, result.cooldown_time, result.enable_pre_call_checks) == ("gpt-5-mini", 15.0, False)
    assert result.cooldown_list == []
    assert result.all_deployments_in_cooldown is False


@pytest.fixture(autouse=True)
def _vcr_outcome_gate(request, vcr):
    install_live_call_probe(request, vcr)
    yield
    record_vcr_outcome(request, vcr)


@pytest.fixture(scope="function", autouse=True)
def setup_and_teardown():
    """
    This fixture reloads litellm before every function. To speed up testing by removing callbacks being chained.
    """
    from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER

    asyncio.run(GLOBAL_LOGGING_WORKER.clear_queue())
    importlib.reload(litellm)
    try:
        if hasattr(litellm, "proxy") and hasattr(litellm.proxy, "proxy_server"):
            importlib.reload(litellm.proxy.proxy_server)
    except Exception:
        pass
    loop = asyncio.get_event_loop_policy().new_event_loop()
    asyncio.set_event_loop(loop)
    yield
    loop.close()
    asyncio.set_event_loop(None)
