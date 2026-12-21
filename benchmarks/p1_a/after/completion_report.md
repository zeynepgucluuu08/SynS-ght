# DataSynth P1-A completion report

## Scope

P1-A only. No representative sampling or NER model was added. The configured model remains Qwen/Qwen3.8-27B. F4/F5 algorithms, Gaussian Copula, holdout separation, F6 release binding, fallback-off, and the local-only attestation gate remain in place.

## Status

| Requirement | Status | Notes |
|---|---|---|
| P1-A implementation | PARTIAL | Instrumentation, masking, bounded scheduler, batch planner, Gateway injection, fixtures, and mock harness are implemented; live capability and comparable latency evidence remain unavailable. |
| Deterministic masking | PASS (bounded fixtures) | NFC/Turkish-aware direct-identity matcher, regex/checksum masking, same/cross-row values, overlap merge, original-offset preservation; not a guarantee of full detection. |
| Concurrent scheduler | PASS (mock validation) | Bounded executor, per-job concurrency 1–4, process-wide max 4, stable aggregation, fail-closed routing, default one. Gateway capacity is unknown. |
| Dynamic batching | PARTIAL | Bounded 1–30 planner with 12,000-character prompt budget and schema cap. Exact tokenizer/context/output limits are unknown, so production UI stays at ten. |
| Progress and failure handling | PASS (mock validation) | Completed counts update on responses, queued skipped work stays uncompleted, bounded corrective retry and split, cooperative deadline/cancellation. In-flight HTTP cancellation is not claimed. |
| Generation Gateway integration | PARTIAL | Verified client injected into contextual anonymization and synthetic narratives; app blocks when session security prerequisite is false. Gateway absence, authorization, route and output failures are sanitized. Server rule itself remains unverified. |
| Full privacy coverage preserved | PASS for tested fixtures; overall NOT PROVEN | Source occurrences remain fully accounted for; incomplete requests block approval/release. Unknown/unresolved high-risk text remains a limitation. |
| Regression tests | PASS | Post-change: 129 passed, 3 warnings, 38.13 seconds. Frozen baseline: 122 passed, 3 warnings, 40.25 seconds. |
| Live performance | NOT MEASURED | No live dataset inference was attempted. Mock timings are not real model throughput. |
| Server-side local-only restrictions | UNVERIFIED | No administrator evidence supplied. Existing attestation was not changed and cloud fallback remains off. |

## Frozen baseline

The exact pre-change sources and tests are under `baseline/source_snapshot/`; source hashes are in `baseline/source_sha256.txt`. Dependency versions are in `baseline/dependencies.txt`; credential-free configuration is in `baseline/configuration.json`; existing F5.3 fixture definitions are copied as `baseline/benchmark_config_f5_3.json`; the unchanged suite recorded 122 passed, 3 warnings in 40.25 seconds. The source snapshot excludes `.env`, credentials, generated pycache, and bulky benchmark results. No Git metadata was available in the workspace.

## Instrumentation

`DatasetProfile.metadata.performance` contains monotonic local timing and per-request operational records without prompts, response bodies, raw source values, identity maps, or credentials. Timed stages include parsing when using app ingestion, profiling, deterministic scan, pairwise relationship discovery, text scanning, chunk construction, prompt planning, structured inference, text inference, response validation, coverage aggregation, profile fingerprinting, and total discovery. Gateway request records include safe request ID/model, batch ID, item/input-char counts, token usage where present, wall/parse time, attempts, active count, and sanitized state/category. Queue and first-token timings are unavailable and not fabricated.

## Masking and payloads

A shared local masker detects existing regex/checksum findings and matches only values in columns explicitly classified as direct identifiers with boundary-aware NFC and Turkish-aware case handling. It applies before semantic narrative batches and contextual rewrite requests, preserves Python source offsets using length-preserving block masks, and merges overlaps. Dataset-derived categorical examples were removed from the outbound semantic prompt. Direct identifier dictionaries and mappings are not sent or persisted. Synthetic generation now excludes all direct-identifier columns from narrative attributes.

The fictional ground-truth masking benchmark produced precision 1.0, recall 1.0, and zero annotated false negatives across the fixed variants. This is only an explicitly seeded test corpus; unknown sensitive entities can evade deterministic detection. No completeness guarantee is made.

## Gateway capability findings

See `after/gateway_capabilities.json`. Current client provides synchronous OpenAI-compatible requests, `json_object`, temperature, `max_tokens`, local Pydantic validation, route/provider/model/fallback checks, and `fallback_models: []`. The HTTPX client can be shared across threads and reuses pooled connections; the documented library defaults (100 total / 20 keep-alive) do not establish Gateway server capacity. Production JSON Schema output mode, reasoning controls, streaming/first-token measurement, queue timing, and transport cancellation are not exposed by this client. Context window, output ceiling, RPM/TPM, concurrency allowance, provider-specific features, and server local-only enforcement are unknown.

## Scheduler, batching, and prompts

Text work is held in a bounded executor; at most four requests per process and configured concurrency per job. Results are associated by item ID and applied in original batch order. Default production settings are one concurrent inference and batch size ten. Batch planner tries to fit 30-item maximum and conservative 12,000-character prompt budget; 20/30 are benchmark-only until model context and output budgets are verified. Batches that fail schema validation can split in a bounded depth of three. Prompt instructions were shortened by 32.19% in characters (292 to 198), retaining required entity fields, schema validation, exact coverage, untrusted-input rules and offset validation. No exact tokenizer measurement or non-thinking mode test was performed.

## Benchmarks

`after/mock_results.json` contains 14 mock-only runs: 1k repetitive (concurrency 1/2/4, batch 10/20/30), 1k diverse (concurrency 1/2/4, batch 10/20/30 and 2/20), and 10k scaling (concurrency 1/2/4, batch 10). All had complete processing coverage and annotated masking precision/recall 1.0. Representative mock wall times:

| Fixture | Concurrency | Batch | Wall seconds | Text inference seconds | Calls |
|---|---:|---:|---:|---:|---:|
| 1k repetitive | 1 | 10 | 0.280 | 0.0116 | 5 |
| 1k repetitive | 4 | 10 | 0.240 | 0.0043 | 5 |
| 1k diverse | 1 | 10 | 0.853 | 0.2869 | 101 |
| 1k diverse | 4 | 10 | 0.623 | 0.0740 | 101 |
| 1k diverse | 1 | 30 | 0.659 | 0.0990 | 35 |
| 10k scaling | 1 | 10 | 1.860 | 0.0147 | 6 |
| 10k scaling | 4 | 10 | 1.915 | 0.0054 | 6 |

All mock requests had synthetic 2 ms latency, so throughput figures are scheduler measurements only. The frozen implementation had no matching instrumentation and was not replayed post-change; comparable before/after real performance cannot be calculated. See `after/baseline_comparison.json`.

## Generation integration and limitations

The app now passes the existing configured, verified Gateway client to both engines outside fictional demo mode. Generation refuses to begin if the per-session verification prerequisite is false. Gateway clients close after use. F4 local deterministic operations do not require Gateway; contextual rewriting uses the injected client when required. F5 statistical work remains Gateway-free, but narrative generation requires the injected client and already marks missing/failed text as incomplete. This does not independently verify the server's restrictions.

Other limits: no live request, no Gateway rate/capacity validation, conservative character rather than tokenizer budget, profile-result reuse/checkpoint cache not implemented, no persistent sensitive checkpoints, no connection pool override, no calibrated unknown-entity detector. A request already in flight cannot be cancelled by the current transport; deadline expiry makes coverage partial and release blocked while the request is allowed to finish.

## Recommended production-safe defaults

- `DATASYNTH_DISCOVERY_CONCURRENCY=1`.
- `DATASYNTH_DISCOVERY_BATCH_SIZE=10`.
- Keep exact schema, item-ID, offset, route and fallback validation.
- Keep cloud fallback off and do not alter the local-only verification flag.
- Do not use live dataset inference until an administrator independently verifies server-side local-only routing/fallback controls and Gateway limits/context budget are documented.
