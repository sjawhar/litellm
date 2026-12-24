import json
from typing import Final

import pytest
from integration._support.client import object_value
from integration._support.responses_stream import healthy_stream, response_object
from integration._support.wire import Reply, wire_server

from litellm import Router


@pytest.mark.parametrize("stream", [False, True])
async def test_responses_sends_only_deployment_configured_access_programs(stream: bool) -> None:
    configured: Final = {"example_program": "enabled"}
    reply: Final = (
        Reply(content_type="text/event-stream", chunks=healthy_stream("resp_probe", "ok"))
        if stream
        else Reply(body=json.dumps(response_object("resp_probe", "completed")).encode())
    )
    with wire_server(lambda _request: reply) as wire:
        params: Final = {"model": "openai/gpt-4o", "api_base": wire.url, "api_key": "fixture"}
        router: Final = Router(
            model_list=[
                {"model_name": "enrolled", "litellm_params": {**params, "extra_body": {"access_programs": configured}}},
                {"model_name": "plain", "litellm_params": params},
            ],
            num_retries=0,
        )
        try:
            for name in ("enrolled", "plain"):
                outcome: Final = await router.aresponses(
                    model=name, input="hi", stream=stream, access_programs={"example_program": "caller"}
                )
                if stream:
                    assert [event async for event in outcome]
            enrolled, plain = wire.drain()
            assert enrolled.target == plain.target == "/responses"
            assert object_value(json.loads(enrolled.body))["access_programs"] == configured
            assert "access_programs" not in object_value(json.loads(plain.body))
        finally:
            router.discard()
