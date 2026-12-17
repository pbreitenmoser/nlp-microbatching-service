"""JSON round-trip tests for the API models (Requirement 14.6)."""

from hypothesis import given, settings
from hypothesis import strategies as st

from app.models import ClassifyResponse


def test_classify_response_roundtrip_example():
    original = ClassifyResponse(comment="Das ist great!", label="praise", score=0.75)
    parsed = ClassifyResponse.model_validate_json(original.model_dump_json())
    assert parsed == original


# **Validates: Requirements 14.6**
@settings(max_examples=100)
@given(
    comment=st.text(),
    label=st.text(),
    score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
)
def test_classify_response_json_roundtrip(comment, label, score):
    original = ClassifyResponse(comment=comment, label=label, score=score)
    parsed = ClassifyResponse.model_validate_json(original.model_dump_json())
    assert parsed == original
