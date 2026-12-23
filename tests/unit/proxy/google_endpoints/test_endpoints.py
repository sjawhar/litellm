"""
Test for google_endpoints/endpoints.py
"""

import pytest
from typing import Final
import sys, os
from dotenv import load_dotenv


from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.google_endpoints.endpoints import google_count_tokens
from litellm.types.llms.vertex_ai import TokenCountDetailsResponse
from starlette.requests import Request

from tests.unit.proxy.auth.signed_in import signed_in

load_dotenv()



@pytest.mark.asyncio
async def test_proxy_gemini_to_openai_like_model_token_counting():
    """
    Test the token counting endpoint for proxing gemini to openai-like models.
    """
    request: Final = Request(
        scope={
            "type": "http",
            "path": "/v1beta/models/volcengine/foo:countTokens",
            "headers": [],
            "parsed_body": (
                ["contents"],
                {"contents": [{"parts": [{"text": "Hello, how are you?"}]}]},
            ),
        }
    )
    response: TokenCountDetailsResponse = await google_count_tokens(
        request=request,
        model_name="volcengine/foo",
        user_api_key_dict=await signed_in(
            UserAPIKeyAuth(), request, {"contents": [{"parts": [{"text": "Hello, how are you?"}]}]}
        ),
    )

    assert response.get("totalTokens") > 0
