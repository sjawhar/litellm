"""
Handler file for calls to Azure OpenAI's o1/o3 family of models

Written separately to handle faking streaming for o1 and o3 models.
"""

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Optional

import httpx
from openai import AsyncOpenAI, OpenAI

from litellm._internal_context import in_single_attempt
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.types.utils import ModelResponse

from ...openai.openai import OpenAIChatCompletion
from ..common_utils import BaseAzureLLM

if TYPE_CHECKING:
    from aiohttp import ClientSession


class AzureOpenAIO1ChatCompletion(BaseAzureLLM, OpenAIChatCompletion):
    def completion(
        self,
        model_response: ModelResponse,
        timeout: float | httpx.Timeout,
        optional_params: dict,
        litellm_params: dict,
        logging_obj: LiteLLMLoggingObj,
        model: str | None = None,
        messages: list | None = None,
        print_verbose: Callable | None = None,
        api_key: str | None = None,
        api_base: str | None = None,
        api_version: str | None = None,
        dynamic_params: bool | None = None,
        azure_ad_token: str | None = None,
        acompletion: bool = False,
        logger_fn=None,
        headers: dict | None = None,
        custom_prompt_dict: dict = {},
        client=None,
        organization: str | None = None,
        custom_llm_provider: str | None = None,
        drop_params: bool | None = None,
        shared_session: Optional["ClientSession"] = None,
    ):
        # Under the opt-in the client is picked where the request is sent, as litellm's own single-attempt Azure client
        client = (
            client
            if in_single_attempt()
            else self.get_azure_openai_client(
                litellm_params=litellm_params,
                api_key=api_key,
                api_base=api_base,
                api_version=api_version,
                client=client,
                _is_async=acompletion,
            )
        )
        return super().completion(
            model_response=model_response,
            timeout=timeout,
            optional_params=optional_params,
            litellm_params=litellm_params,
            logging_obj=logging_obj,
            model=model,
            messages=messages,
            print_verbose=print_verbose,
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            dynamic_params=dynamic_params,
            azure_ad_token=azure_ad_token,
            acompletion=acompletion,
            logger_fn=logger_fn,
            headers=headers,
            custom_prompt_dict=custom_prompt_dict,
            client=client,
            organization=organization,
            custom_llm_provider=custom_llm_provider,
            drop_params=drop_params,
            shared_session=shared_session,
        )

    def _single_attempt_sdk_client(
        self,
        is_async: bool,
        api_key: str | None,
        api_base: str | None,
        api_version: str | None,
        timeout: float | httpx.Timeout,
        organization: str | None,
        shared_session: Optional["ClientSession"],
        litellm_params: Mapping[str, object] | None,
    ) -> OpenAI | AsyncOpenAI:
        """An o-series request sends through litellm's own single-attempt Azure client"""
        return self._single_attempt_azure_client(
            api_key=api_key,
            api_base=api_base,
            api_version=api_version,
            litellm_params=dict(litellm_params or {}),
            _is_async=is_async,
        )
