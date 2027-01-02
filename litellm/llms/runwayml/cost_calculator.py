from typing import Final

import litellm
from litellm.litellm_core_utils.llm_cost_calc.utils import flat_image_cost, readable, resolve_image_model_info
from litellm.types.utils import ImageResponse, ModelInfo


def cost_calculator(
    model: str,
    image_response: object,
    model_info: ModelInfo | None = None,
) -> float:
    """
    RunwayML image generation cost calculator.

    RunwayML charges per image generated, not per pixel.
    Pricing is stored in model_prices_and_context_window.json with output_cost_per_image.
    """
    _model_info: Final = resolve_image_model_info(
        model=model,
        custom_llm_provider=litellm.LlmProviders.RUNWAYML.value,
        model_info=model_info,
    )
    if not isinstance(image_response, ImageResponse):
        raise ValueError(f"image_response must be of type ImageResponse, got type={type(image_response)}")
    return readable(flat_image_cost(_model_info, image_response))
