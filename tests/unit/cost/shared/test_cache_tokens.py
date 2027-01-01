import pytest


@pytest.mark.parametrize(
    ("counts", "expected"),
    [
        pytest.param((True, 0), 0, id="bool_then_valid_zero"),
        pytest.param((-3, 0), 0, id="negative_then_valid_zero"),
        pytest.param((-0.5,), None, id="negative_fraction"),
        pytest.param((3.5,), None, id="positive_fraction"),
        pytest.param((0, 7.0), 7, id="positive_whole_float_after_zero"),
        pytest.param(("bad", None), None, id="nothing_valid"),
    ],
)
def test_reported_token_count_ignores_invalid_counts(counts: tuple[object, ...], expected: int | None) -> None:
    from litellm.cost.shared.cache_tokens import reported_token_count

    assert reported_token_count(*counts) == expected
