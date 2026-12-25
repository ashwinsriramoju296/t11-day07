import pytest

from scorer import score_one, score_batch


def test_identical_strings_score_one():
    assert score_one("the cat sat on the mat", "the cat sat on the mat") == pytest.approx(1.0)


def test_empty_pred_scores_zero():
    assert score_one("", "some reference text") == 0.0


def test_empty_ref_scores_zero():
    assert score_one("some prediction", "") == 0.0


def test_batch_length_mismatch_raises():
    with pytest.raises(ValueError):
        score_batch(["a"], ["b", "c"])


def test_batch_average():
    s1 = score_one("hello world", "hello world")
    s2 = score_one("foo bar", "baz qux")
    assert score_batch(["hello world", "foo bar"], ["hello world", "baz qux"]) == pytest.approx((s1 + s2) / 2)


def test_score_in_range():
    v = score_one("a short summary of the text", "the text is about a cat")
    assert 0.0 <= v <= 1.0
