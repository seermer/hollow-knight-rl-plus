"""Acceptance checks over final run metrics (00 §6)."""

import pytest

from hollow_knight_rl_plus.runtime.acceptance import evaluate, table


def test_checks_pass_fail_and_missing():
    res = evaluate(
        {"a": 1.0, "b": 0.0},
        {
            "a_ok": {"metric": "a", "op": ">=", "value": 1},
            "b_bad": {"metric": "b", "op": ">", "value": 0},
            "c": {"metric": "c", "value": 0},
            "off": None,
        },
    )
    assert [(r["name"], r["passed"]) for r in res] == [("a_ok", True), ("b_bad", False), ("c", False)]
    assert "missing" in table(res)
    with pytest.raises(ValueError, match="op"):
        evaluate({"a": 1}, {"x": {"metric": "a", "op": "~", "value": 1}})
