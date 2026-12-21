# DataSynth

DataSynth is a local-first project for tabular data anonymization and statistically similar synthetic data generation. F0 establishes shared contracts and fictional test data; F1 adds deterministic dataset discovery; F2 adds a fail-closed KS AI Gateway client for an explicitly approved local model; F3 adds bounded LLM-assisted semantic discovery and profile approval; F4 adds an independent, approval-gated anonymization engine; F5 adds an independent, approval-gated SDV Gaussian Copula synthetic-data engine; F6 adds shared technical quality/privacy evaluation and a fail-closed release decision; F7 adds a four-step Turkish Streamlit MVP.

## Requirements

- Python 3.11
- Streamlit (installed by the project dependency set)

## Setup

Install the project and its test dependencies into an isolated environment:

```text
python -m pip install -e ".[test]"
```

Run the test suite:

```text
pytest
```

## F0 contents

- `datasynth/core/contracts.py`: extensible Pydantic contracts shared across future components.
- `tests/fixtures/employee_dataset.py`: deterministic generator for 1,000 fictional employee records.
- `tests/fixtures/employee_ground_truth.json`: separate machine-readable fixture annotations.
- `app.py`: intentionally inert entry-point placeholder; Streamlit is deferred until the final phase.

No network service, LLM, secrets, or manually entered data are needed for F0.

## MVP application (F7)

Run the local UI from the repository root with `streamlit run app.py`. The application has four steps: **Veri yükleme**, **Otomatik keşif**, **Üretim**, and **Sonuçlar**. It supports CSV and single-sheet XLSX with 10 MiB upload, 64 MiB expanded XLSX, 10,000-row, and 100-column application limits. It does not show uploaded raw rows or persist uploaded data/model artifacts. Reset clears the in-memory session state.

The demo selector uses only the bundled fictional employee and general-quality fixtures and fixed mocked semantics; it never accepts an uploaded file as a demo or sends a Gateway request. For uploaded data, deterministic profiling is available without a Gateway, but semantic approval and generation remain unavailable until process environment variables configure an approved Gateway and `KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED=true`. The app intentionally does not load `.env` files. Real Gateway inference only occurs after the user explicitly starts automatic discovery. No live model or real-data evaluation was performed for this release.

Synthesis reserves a seeded 20% holdout before profiling and fitting. The engine is fitted only on the remaining training partition. A bounded mixed-type nearest-neighbor distance-ratio screen is computed against the final generated artifact and records hashes for the training data, approved profile, holdout, and exact output. Its fixed thresholds are a heuristic, not a formal privacy guarantee; elevated results require review and high privacy or missing evidence blocks release. Anonymization uses the full selected input and does not require the synthesis holdout.

The app shows an output preview and offers CSV/XLSX downloads only while the current F6 decision is `PASS`; it revalidates the binding immediately before download and neutralizes spreadsheet formula-leading text in a serialized copy. This does not provide authentication, authorization, durable audit logging, legal approval, or production-readiness assurance. The application is an MVP for controlled fictional/offline evaluation; **real-data pilot readiness is not established**.

## KS AI Gateway (F2)

Copy `.env.example` to `.env`, set `KSGW_BASE_URL`, `KSGW_API_KEY`, and `KSGW_LOCAL_MODEL` from the approved application configuration, then load those variables into the process environment before running the client. The client does not parse `.env` files itself. Never commit `.env` or put credentials in source control. The model must be explicitly approved as local; the model catalog alone is not evidence of locality.

Before enabling gateway requests, a Gateway administrator must verify and enforce server-side local-only routing and cloud-fallback restrictions for this application. Only after that verification, set `KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED=true`. The client fails closed otherwise and additionally requires local provider/model evidence in every inference response. These client checks do not replace the server-side restriction. The Gateway Privacy Vault is not an anonymization mechanism; DataSynth does not send dataset contents through this client.

The F2 client uses the OpenAI-compatible `/v1` API, disables SDK retries, sends `fallback_models: []`, and validates structured JSON with a caller-provided Pydantic model. The optional live diagnostics load `.env` with process-variable precedence and send only fixed fictional prompts. They can run with the restrictions gate unverified solely for diagnostics; the client then permits only those fixed prompt strings and rejects every other prompt. If provider, model, route, or fallback metadata cannot be verified, diagnostics stop immediately. This mode does not enable dataset processing:

```text
python -m datasynth.gateway.smoke_test
```

For offline tests, use `pytest`; Gateway HTTP tests are mocked and never contact the service.

## Semantic discovery (F3)

`SemanticDiscoveryService` enriches the F1 deterministic profile with dataset context, column meaning and roles, text characteristics, span-only sensitive-entity findings, and business-rule hypotheses. Deterministic pattern scanning covers every nonempty string cell. Only text columns identified for semantic analysis are sent in deduplicated, bounded batches; known deterministic sensitive spans are masked first. Prompts treat payload contents as untrusted data, output schemas are strict, references are checked against the source dataframe, and each proposed rule is evaluated against source rows with allowlisted operators. Statistical association and high observed support are evidence for review, not automatic hard constraints.

Discovery is available through the Python service and requires an explicitly configured production `GatewayClient`. Requests use temperature zero, a restrictive system prompt, and per-request output-token ceilings. The client must fail closed unless the Gateway administrator has verified and enforced server-side local-only routing and cloud-fallback restrictions; setting `KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED=true` is an administrative attestation, not a local self-check. No live dataset inference should be run until that verification is complete. F3 does not execute anonymization or synthesis. `ProfileApprovalManager` is an in-memory approval backend bound to both a dataset-content fingerprint and profile version; it is not durable storage.

Semantic integration tests use mocked Gateway responses and fictional employee/order fixtures. They validate contract handling and safety behavior, not real-model semantic accuracy. Live dataset processing and live semantic accuracy have not been evaluated.

## Anonymization engine (F4)

`AnonymizationEngine` requires a current `ProfileApprovalManager` approval for the exact dataframe contents and profile version. It transforms a copy, derives operations from approved column semantics, uses operation-local surrogate mappings for consistent linked replacements, and uses validated F3 spans plus deterministic matching for narrative text. Explicit suppression and generalization are supported; unsupported aggregation and sensitive review-required plans fail closed. Contextual rewrite requests are bounded and use strict response contracts, but have only been exercised with mocked Gateway responses in tests.

The engine reports unresolved text, known-value leaks, preservation and constraint checks, and basic quasi-identifier equivalence-class risks. It always sets `export_authorized=False`; a successful run is not an export approval and does not establish legal anonymity or eliminate re-identification risk. Surrogates are deliberately obvious non-real values rather than fabricated valid identifiers. Do not process real datasets or enable live Gateway inference until server-side local-only routing and cloud-fallback restrictions have been independently verified and the administrative gate is set.

F4 tests use fictional employee, order, and insurance fixtures. Contextual rewriting is mocked; no live Gateway or dataset inference is performed. The risk checks are intentionally limited and are not a formal privacy guarantee.

## Synthetic-data engine (F5)

`SyntheticDataEngine` is separate from F4 and requires a current `ProfileApprovalManager` approval bound to the exact dataframe contents and profile version. It derives its preparation plan from the approved F3 profile, excludes direct identifiers and free text from statistical fitting, and uses only SDV `GaussianCopulaSynthesizer` for statistical synthesis. SDV and SDMetrics are pinned to the tested versions `2.2.0` and `0.33.1`; SDV 2.2.0 declares Python `>=3.10,<3.15`, while this project currently targets Python 3.11 only. The engine is in-memory and does not persist fitted models or source-derived identifier mappings.

Approved declarative F3 constraints are checked and repaired using bounded deterministic logic. Identifiers are newly generated in fictional formats, and repeated-entity relationships are sampled from aggregate group-size patterns. Per-column and per-pair SDMetrics quality, missingness, constraint outcomes, exact/near matches, sensitive-pattern findings, and text-generation coverage are reported individually. Quality scores and absence of detected leaks are not privacy guarantees. The engine always returns `export_authorized=False`.

F5.1 adds support-gated missingness indicators, low-cardinality integer encoding, nanosecond datetime normalization, signed pair diagnostics, and separate co-missingness and conditional-missingness association measurements. Strong profile-recorded categorical-to-numeric associations can receive a generic aggregate conditional refinement; it samples from per-group aggregate distributions, never source rows, and does not convert statistical associations into hard constraints. Small or weakly supported groups fall back to the Gaussian Copula output. The matched fictional-fixture benchmark uses fixed seeds and same-size bootstrap only as a diagnostic; it still misses several column and pair targets, so results must be reported with their limitations rather than treated as a quality or privacy guarantee.

F5 depends on SDV under the **Business Source License 1.1 (BUSL-1.1)**, which is not an open-source license. Its additional use grant has restrictions, including commercial synthetic-data-service use; review the exact installed release's license and obtain any required commercial permission before product or service use. Do not infer commercial rights from the open-source dependencies or this project's license. F5 tests perform real offline SDV fitting/sampling on fictional fixtures. Narrative generation is tested only with mocked structured Gateway responses. Real Gateway text generation is not permitted until server-side local-only routing and cloud-fallback restrictions are independently verified. F5 is not a formal privacy mechanism.

## Unified evaluator (F6)

`datasynth.evaluation.QualityAndPrivacyEvaluator` combines the engine's validated checks and SDMetrics results with profile-approved hard-constraint evaluation, aggregate-only distribution/missingness reports, local sensitive-pattern screening, source-match counters, and an explicit privacy-evidence inventory. It binds each decision to hashes of the exact source dataframe, approved profile, and generated artifact; mutations invalidate the decision. Conditional missingness reports keep each source and generated group denominator explicit. Metrics that do not apply are reported as unsupported; meaningful metrics without adequate evidence are unscorable and require review. The evaluator does not select or change a backend: Gaussian Copula remains the production MVP, while CTGAN and TVAE remain benchmark-only.

The release state is `PASS`, `REVIEW_REQUIRED`, or `BLOCKED`. Only `PASS` authorizes normal export. Confirmed source-sensitive leakage, incomplete generation/text processing, failed schema/row-count/approved-constraint checks, missing required privacy evidence, critical approved-utility failures, stale approval, or unverified processing-security prerequisites block export. Non-critical statistical misses and unresolved non-confirmed privacy flags require review. High utility never offsets a privacy failure. `EvaluationPolicy` defaults security verification and synthesis nearest-neighbor holdout evidence to required; anonymization uses its quasi-identifier and residual-linkability assessments instead. Security prerequisites must be verified outside this evaluator, and a valid holdout assessment must explicitly attest that its fitted model excluded holdout records and include documented risk-threshold criteria.

Reports contain aggregate counts, histograms, categorical frequencies, relationship and missingness comparisons; low-support categories are grouped and source values, narratives, and source-to-replacement mappings are not emitted. A clean screen is not proof of anonymity. F6 does not claim differential privacy or legal compliance, and its technical `PASS` is not production readiness or legal release approval. The local-only assertion `KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED` and Gateway behavior are unchanged. No live model or real-data evaluation is authorized by F6.
