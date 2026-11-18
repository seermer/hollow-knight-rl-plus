"""Acceptance checks: thresholds on a run's final metrics, set in config (``conf/acceptance/``, 00 §6).

    acceptance:
      checks:
        reset_reliability: {metric: env/reset_success_rate, op: ">=", value: 0.99}

A metric missing from the run fails its check (it was not measured).
"""

from __future__ import annotations

import operator
from collections.abc import Mapping
from typing import Any

OPS = {">=": operator.ge, "<=": operator.le, ">": operator.gt, "<": operator.lt, "==": operator.eq}


def evaluate(metrics: Mapping[str, float], checks: Mapping[str, Mapping[str, Any] | None]) -> list[dict[str, Any]]:
    out = []
    for name, c in checks.items():
        if c is None:
            continue
        op = c.get("op", ">=")
        if op not in OPS:
            raise ValueError(f"acceptance.checks.{name}: unknown op {op!r}; use one of {list(OPS)}")
        value = metrics.get(c["metric"])
        passed = value is not None and bool(OPS[op](float(value), float(c["value"])))
        out.append(
            {
                "name": name,
                "metric": c["metric"],
                "op": op,
                "threshold": c["value"],
                "value": value,
                "passed": passed,
                "why": c.get("why", ""),
            }
        )
    return out


def table(results: list[dict[str, Any]]) -> str:
    rows = []
    for r in results:
        value = "missing" if r["value"] is None else f"{r['value']:.4g}"
        mark = "PASS" if r["passed"] else "FAIL"
        rows.append(f"  {mark}  {r['name']:<24} {r['metric']} = {value} (needs {r['op']} {r['threshold']})")
    return "\n".join(rows)
