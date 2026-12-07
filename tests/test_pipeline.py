"""Spec for pipeline robustness. Fill in once pipeline.py exists."""
import pytest


@pytest.mark.skip(reason="TODO: implement after pipeline.py")
def test_malformed_record_goes_to_dead_letter_and_stream_continues():
    # Feed: good, bad (truncated payload), good -> expect 2 scored lines, 1 dead-letter line.
    ...


@pytest.mark.skip(reason="TODO: implement after pipeline.py")
def test_missing_model_fails_fast():
    ...
