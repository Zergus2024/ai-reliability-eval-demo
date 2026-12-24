"""Minimal synthetic demo: Brier calibration for adversarial proposal reviews.

No production data, thresholds, or proprietary gating engine are included.
"""
from __future__ import annotations

import json

SYNTHETIC_OUTCOMES = [
    {"id": "demo_001", "prior_probability": 0.80, "actual_success": True},
    {"id": "demo_002", "prior_probability": 0.65, "actual_success": False},
    {"id": "demo_003", "prior_probability": 0.55, "actual_success": True},
    {"id": "demo_004", "prior_probability": 0.90, "actual_success": False},
    {"id": "demo_005", "prior_probability": 0.30, "actual_success": False},
]


def brier_summary(rows: list[dict]) -> dict:
    scores = []
    for r in rows:
        p = float(r["prior_probability"])
        y = 1.0 if r["actual_success"] else 0.0
        scores.append(round((p - y) ** 2, 4))
    return {
        "n": len(scores),
        "brier_components": scores,
        "mean_brier": round(sum(scores) / len(scores), 4) if scores else None,
        "note": "Lower is better (0.0 = perfect calibration; 0.25 = constant 0.5 guess).",
    }


if __name__ == "__main__":
    print(json.dumps(brier_summary(SYNTHETIC_OUTCOMES), indent=2))
