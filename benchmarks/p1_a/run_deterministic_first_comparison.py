"""Compare saved P1-A full text review against deterministic-first summary discovery."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from benchmarks.p1_a.fixtures import generate_benchmark_dataset
from benchmarks.p1_a.run_benchmarks import FictionalBenchmarkGateway
from datasynth.discovery.semantic import SemanticDiscoveryService

ROOT = Path(__file__).resolve().parent
OLD_RESULTS = ROOT / "after" / "mock_results.json"


def _previous_result(fixture: str) -> dict[str, Any]:
    report = json.loads(OLD_RESULTS.read_text(encoding="utf-8"))
    return next(
        item for item in report["results"]
        if item["fixture"] == fixture and item["concurrency"] == 1 and item["batch_size"] == 10
    )


def _after_result(kind: str, fixture: str) -> dict[str, Any]:
    frame = generate_benchmark_dataset(kind, 1000, 20261217)
    service = SemanticDiscoveryService(FictionalBenchmarkGateway(), concurrency=1, batch_size=10)
    started = time.perf_counter()
    profile = service.discover(frame, source_name=fixture)
    wall_ms = (time.perf_counter() - started) * 1000
    performance = profile.metadata.get("performance", {})
    coverage = profile.coverage
    events = performance.get("inference_events", [])
    return {
        "fixture": fixture,
        "mock_only": True,
        "total_wall_ms": wall_ms,
        "deterministic_profile_ms": float(performance.get("deterministic_profile_total_ms", 0.0)),
        "semantic_request_stage_ms": float(performance.get("structured_semantic_inference_ms", 0.0)),
        "free_text_request_stage_ms": float(performance.get("text_inference_wall_ms", 0.0)),
        "llm_calls": len(events),
        "semantic_calls": sum(event.get("batch_id") == "structured_semantics" for event in events),
        "free_text_calls": sum(event.get("batch_id") != "structured_semantics" for event in events),
        "retry_count": coverage.llm_retries if coverage else 0,
        "split_request_count": coverage.batch_splits if coverage else 0,
        "deterministic_text_cells": coverage.deterministic_text_cells_processed if coverage else 0,
        "llm_text_cells": coverage.llm_text_cells_processed if coverage else 0,
        "llm_content_scan_status": coverage.llm_content_scan_status if coverage else "unknown",
        "summary_status": coverage.summary_status if coverage else "unknown",
        "total_coverage_status": coverage.status if coverage else "unknown",
    }


def run() -> dict[str, Any]:
    comparisons = []
    for fixture, kind in (("insurance_repetitive_1k", "repetitive"), ("insurance_diverse_1k", "diverse")):
        previous = _previous_result(fixture)
        current = _after_result(kind, fixture)
        comparisons.append({
            "fixture": fixture,
            "before_full_review": {
                "source": "saved P1-A fixed fictional mock run",
                "total_wall_ms": float(previous["total_wall_seconds"]) * 1000,
                "deterministic_profile_ms": float(previous["local_profile_seconds"]) * 1000,
                "free_text_stage_ms": float(previous["text_inference_wall_seconds"]) * 1000,
                "llm_calls": int(previous["llm_calls"]),
                "llm_text_cells": int(previous["text_cells_processed"]),
                "coverage": "complete",
            },
            "after_summary_first": current,
            "interpretation": (
                "Call/time reduction includes deferred F5 free-text analysis; it is not an equal-scope throughput gain. "
                "Detailed content coverage is not complete until the anonymization review action runs."
            ),
        })
    return {
        "benchmark": "P1-A deterministic-first discovery scope comparison",
        "fixtures": "same fixed fictional fixtures and seed as saved P1-A mock runs",
        "gateway": "in-process fictional mock only; no live Gateway calls",
        "live_model_performance": "NOT MEASURED",
        "server_side_local_only_restrictions": "UNVERIFIED",
        "comparisons": comparisons,
    }


if __name__ == "__main__":
    output = ROOT / "after" / "discovery_scope_comparison.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = run()
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote fixed-fixture mock comparison to {output}")
