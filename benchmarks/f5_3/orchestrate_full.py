"""Standard-library F5.3 runner; isolates every SDV model fit in a child process."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
CONFIG = json.loads((ROOT / "benchmarks/f5_3/benchmark_config.json").read_text(encoding="utf-8"))
RECORDS = ROOT / "benchmarks/f5_3/full/run_records"
TIMEOUT_SECONDS = 900


def _write_failure(path: Path, fields: dict[str, Any], failure: str, exit_code: int | None = None) -> None:
    record = {
        **fields,
        "completion_status": "failed",
        "failure_code": failure,
        "process_exit_code": exit_code,
        "failure_detail_persisted": False,
        "export_authorized": False,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _existing_record(path: Path, expected: dict[str, Any]) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if any(record.get(key) != value for key, value in expected.items()):
        return None
    if record.get("completion_status", record.get("status")) not in {"complete", "failed"}:
        return None
    return record


def _run(command: list[str], output_path: Path, failure_fields: dict[str, Any]) -> bool:
    try:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        output = ""
        deadline = time.monotonic() + TIMEOUT_SECONDS
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                process.kill()
                process.communicate()
                _write_failure(output_path, failure_fields, f"timeout_{TIMEOUT_SECONDS}_seconds")
                return False
            try:
                output, _ = process.communicate(timeout=min(30, remaining))
                break
            except subprocess.TimeoutExpired:
                print(
                    f"still running: {failure_fields.get('backend')} {failure_fields.get('case')}",
                    flush=True,
                )
    except OSError:
        _write_failure(output_path, failure_fields, "candidate_process_start_failed")
        return False
    if process.returncode != 0:
        _write_failure(output_path, failure_fields, "candidate_process_failed", process.returncode)
        return False
    if not output_path.exists():
        _write_failure(output_path, failure_fields, "candidate_artifact_missing", process.returncode)
        return False
    try:
        record = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        _write_failure(output_path, failure_fields, "candidate_artifact_invalid", process.returncode)
        return False
    status = record.get("completion_status", record.get("status"))
    if status != "complete":
        _write_failure(
            output_path,
            failure_fields,
            str(record.get("failure_code") or "candidate_reported_failure"),
            process.returncode,
        )
        return False
    return True


def main() -> None:
    started = time.perf_counter()
    RECORDS.mkdir(parents=True, exist_ok=True)
    candidates = CONFIG["candidates"]
    fixtures = CONFIG["full_benchmark"]["fixtures"]
    seeds = CONFIG["full_benchmark"]["seeds"]
    expected: list[tuple[str, str, int, int]] = []
    for fixture in fixtures:
        for rows in fixture["generated_rows"]:
            for seed in seeds:
                for backend in candidates:
                    expected.append((fixture["name"], backend, rows, seed))

    completed_count = 0
    for case, backend, rows, seed in expected:
        output_path = RECORDS / f"{backend}__{case}__{rows}__{seed}.json"
        fields = {"case": case, "backend": backend, "requested_rows": rows, "seed": seed}
        existing = _existing_record(output_path, fields)
        if existing is not None:
            success = existing.get("completion_status", existing.get("status")) == "complete"
            completed_count += int(success)
            print(
                f"[{completed_count}/{len(expected)} candidates passed] {backend} {case} n={rows} seed={seed} {'already complete' if success else 'previously failed'}",
                flush=True,
            )
            continue
        command = [
            sys.executable, "-u", "-m", "benchmarks.f5_3.run_benchmark",
            "--phase", "one", "--output", str(output_path),
            "--case", case, "--backend", backend,
            "--rows", str(rows), "--seed", str(seed),
        ]
        print(f"starting {backend} {case} n={rows} seed={seed}", flush=True)
        success = _run(command, output_path, fields)
        completed_count += int(success)
        print(
            f"[{completed_count}/{len(expected)} candidates passed] {backend} {case} n={rows} seed={seed} {'complete' if success else 'failed'}",
            flush=True,
        )

    privacy_expected = [(fixture["name"], backend) for fixture in fixtures for backend in candidates]
    privacy_complete = 0
    for case, backend in privacy_expected:
        output_path = RECORDS / f"privacy__{backend}__{case}.json"
        fields = {"case": case, "backend": backend, "privacy_run": True}
        # Successful privacy artifacts identify their case by the canonical filename.
        existing = _existing_record(output_path, {"backend": backend})
        if existing is not None:
            success = existing.get("completion_status", existing.get("status")) == "complete"
            privacy_complete += int(success)
            print(
                f"[{privacy_complete}/{len(privacy_expected)} privacy screens complete] {backend} {case} {'already complete' if success else 'previously failed'}",
                flush=True,
            )
            continue
        command = [
            sys.executable, "-u", "-m", "benchmarks.f5_3.run_benchmark",
            "--phase", "privacy", "--output", str(output_path),
            "--case", case, "--backend", backend,
        ]
        print(f"starting privacy {backend} {case}", flush=True)
        success = _run(command, output_path, fields)
        privacy_complete += int(success)
        print(
            f"[{privacy_complete}/{len(privacy_expected)} privacy screens complete] {backend} {case} {'complete' if success else 'failed'}",
            flush=True,
        )

    aggregate_path = ROOT / "benchmarks/f5_3/full/results.json"
    aggregate_command = [
        sys.executable, "-u", "-m", "benchmarks.f5_3.run_benchmark",
        "--phase", "full", "--output", str(aggregate_path),
    ]
    aggregate = subprocess.run(aggregate_command, cwd=ROOT, check=False)
    print(json.dumps({
        "candidate_runs_expected": len(expected),
        "candidate_runs_completed": completed_count,
        "privacy_screens_expected": len(privacy_expected),
        "privacy_screens_completed": privacy_complete,
        "aggregate_exit_code": aggregate.returncode,
        "elapsed_seconds": time.perf_counter() - started,
        "results": str(aggregate_path),
        "export_authorized": False,
    }, indent=2), flush=True)
    if aggregate.returncode:
        raise SystemExit(aggregate.returncode)


if __name__ == "__main__":
    main()
