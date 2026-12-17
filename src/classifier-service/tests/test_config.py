"""Property tests for app.config.Settings."""

import pytest
from hypothesis import given, settings as hsettings, strategies as st
from pydantic import ValidationError

from app.config import MAX_LABELS, MIN_LABELS, Settings

_label = st.text(
    alphabet=st.characters(blacklist_categories=("Cs", "Cc", "Zs"), blacklist_characters=","),
    min_size=1,
    max_size=20,
)


# Feature: nlp-microbatching-service, Property 3: Label set size validation
# **Validates: Requirements 1.8, 1.9**
@hsettings(max_examples=200)
@given(labels=st.lists(_label, min_size=0, max_size=12))
def test_label_set_size_validation(labels):
    valid = MIN_LABELS <= len(labels) <= MAX_LABELS
    if valid:
        assert Settings(LABEL_SET=labels).LABEL_SET == labels
    else:
        with pytest.raises(ValidationError) as exc:
            Settings(LABEL_SET=labels)
        message = str(exc.value)
        assert "LABEL_SET" in message
        assert f"got {len(labels)}" in message


_finite = dict(allow_nan=False, allow_infinity=False)


# Feature: nlp-microbatching-service, Property 10: Scheduler configuration validation
# **Validates: Requirements 3.8, 3.9**
@hsettings(max_examples=200)
@given(
    size=st.integers(min_value=-10_000, max_value=10_000),
    window=st.floats(min_value=-10_000, max_value=10_000, **_finite),
)
def test_scheduler_configuration_validation(size, window):
    size_ok = size >= 1
    window_ok = window > 0
    if size_ok and window_ok:
        s = Settings(MAX_BATCH_SIZE=size, BATCH_WINDOW_MS=window)
        assert s.MAX_BATCH_SIZE == size
        assert s.BATCH_WINDOW_MS == window
        return
    with pytest.raises(ValidationError) as exc:
        Settings(MAX_BATCH_SIZE=size, BATCH_WINDOW_MS=window)
    invalid_fields = {e["loc"][0] for e in exc.value.errors()}
    expected = set()
    if not size_ok:
        expected.add("MAX_BATCH_SIZE")
    if not window_ok:
        expected.add("BATCH_WINDOW_MS")
    assert invalid_fields == expected
    message = str(exc.value)
    for name in expected:
        assert name in message
