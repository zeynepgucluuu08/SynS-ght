"""Optional KS AI Gateway diagnostics using fixed fictional content only."""

from __future__ import annotations

import json
import sys
from typing import Literal

from pydantic import BaseModel, ConfigDict

from datasynth.configuration import load_environment
from datasynth.gateway.diagnostic_cases import PROMPTS_A, PROMPTS_B, PROMPTS_C
from datasynth.gateway.client import (
    GatewayClient,
    GatewayConfig,
    GatewayConfigurationError,
    GatewayError,
    GatewayResponseMetadata,
    GatewayResponseVerificationError,
    InvalidModelResponseError,
)

PROMPT_A, PROMPT_B, PROMPT_C = PROMPTS_A[0], PROMPTS_B[0], PROMPTS_C[0]


class ColumnSemantics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    customer_ref: Literal["identifier"]
    contact_note: Literal["free_text"]
    net_amount: Literal["monetary_amount"]


class EntitySemantics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    detected_types: list[Literal["email", "telephone", "name"]]
    detected_count: int


class RelationshipSemantics(BaseModel):
    model_config = ConfigDict(extra="forbid")

    relationship_type: Literal["arithmetic_dependency"]
    equation: Literal["total_amount = quantity * unit_price"]


def _metadata_dict(metadata: GatewayResponseMetadata) -> dict[str, object]:
    return {
        "requested_model": metadata.requested_model,
        "served_model": metadata.served_model,
        "provider": metadata.provider,
        "fallback_status": metadata.fallback_status,
        "latency_ms": round(metadata.latency_ms, 2),
        "token_usage": metadata.usage,
    }


def _semantic_correctness(name: str, value: BaseModel) -> bool:
    if name == "A" and isinstance(value, ColumnSemantics):
        return value.model_dump() == {
            "customer_ref": "identifier",
            "contact_note": "free_text",
            "net_amount": "monetary_amount",
        }
    if name == "B" and isinstance(value, EntitySemantics):
        return set(value.detected_types) == {"email", "telephone", "name"} and value.detected_count == 3
    if name == "C" and isinstance(value, RelationshipSemantics):
        return value.relationship_type == "arithmetic_dependency" and value.equation == "total_amount = quantity * unit_price"
    return False


def _print_metadata(metadata: GatewayResponseMetadata) -> None:
    print(json.dumps(_metadata_dict(metadata), ensure_ascii=False, sort_keys=True))


def _attempt(client: GatewayClient, name: str, prompt: str, schema: type[BaseModel], profile: str) -> tuple[BaseModel | None, GatewayResponseMetadata | None, str | None]:
    try:
        result = client.infer_structured(prompt, schema, diagnostic_profile=profile)
        return result.value, result.metadata, None
    except GatewayResponseVerificationError:
        raise
    except InvalidModelResponseError as exc:
        return None, exc.metadata, str(exc)
    except GatewayError as exc:
        return None, getattr(exc, "metadata", None), str(exc)


def _run_profile_experiments(client: GatewayClient) -> str:
    """Change one request variable at a time on the same fictional column case."""
    print("Structured-output option experiments (one variable per request):")
    profile_results: dict[str, bool] = {}
    for profile in ("baseline", "system_json", "json_schema", "max_tokens", "temperature"):
        value, metadata, error = _attempt(client, "A", PROMPTS_A[0], ColumnSemantics, profile)
        valid = value is not None
        profile_results[profile] = valid
        output: dict[str, object] = {"profile": profile, "schema_valid": valid, "semantic_correct": _semantic_correctness("A", value) if value else False}
        if metadata:
            output.update(_metadata_dict(metadata))
        if error:
            output["error"] = error
        print(json.dumps(output, ensure_ascii=False, sort_keys=True))
    # Prefer the least complex option that demonstrably validates; normalization handles fences separately.
    for candidate in ("temperature", "json_schema", "system_json", "max_tokens"):
        if profile_results[candidate]:
            selected = candidate
            break
    else:
        selected = "baseline"
    print(f"Selected diagnostic profile: {selected}")
    return selected


def _run_benchmark(client: GatewayClient, profile: str) -> bool:
    checks = (("A", PROMPTS_A, ColumnSemantics), ("B", PROMPTS_B, EntitySemantics), ("C", PROMPTS_C, RelationshipSemantics))
    first_valid_total = final_valid_total = semantic_total = 0
    records: list[dict[str, object]] = []
    for name, prompts, schema in checks:
        for variant, prompt in enumerate(prompts, start=1):
            first_value, first_metadata, first_error = _attempt(client, name, prompt, schema, profile)
            first_valid = first_value is not None
            retries = 0
            final_value, final_metadata, final_error = first_value, first_metadata, first_error
            if not first_valid and isinstance(first_error, str) and first_error in {
                "Model response was not valid JSON.",
                "Model JSON did not satisfy the requested response schema.",
            }:
                retries = 1
                try:
                    result = client.infer_structured(prompt, schema, diagnostic_profile=profile, corrective_retry=True)
                    final_value, final_metadata, final_error = result.value, result.metadata, None
                except GatewayResponseVerificationError:
                    raise
                except GatewayError as exc:
                    final_value, final_metadata, final_error = None, getattr(exc, "metadata", None), str(exc)
            final_valid = final_value is not None
            semantic = _semantic_correctness(name, final_value) if final_value is not None else False
            first_valid_total += int(first_valid)
            final_valid_total += int(final_valid)
            semantic_total += int(semantic)
            record: dict[str, object] = {
                "diagnostic": name,
                "variant": variant,
                "first_attempt_valid": first_valid,
                "final_valid": final_valid,
                "semantic_correct": semantic,
                "corrective_retries": retries,
                "first_error": first_error,
                "final_error": final_error,
                "first_attempt": _metadata_dict(first_metadata) if first_metadata else None,
                "final_attempt": _metadata_dict(final_metadata) if final_metadata else None,
            }
            records.append(record)
            print(json.dumps(record, ensure_ascii=False, sort_keys=True))
    print(json.dumps({
        "benchmark_summary": {
            "cases": len(records),
            "first_attempt_valid": first_valid_total,
            "final_json_and_schema_valid": final_valid_total,
            "semantic_correct": semantic_total,
            "corrective_retries": sum(int(record["corrective_retries"]) for record in records),
        }
    }, ensure_ascii=False, sort_keys=True))
    return first_valid_total >= 14 and final_valid_total == 15 and semantic_total >= 14


def main() -> int:
    load_environment()
    try:
        config = GatewayConfig.from_env(allow_unverified_for_diagnostics=True)
    except GatewayConfigurationError as exc:
        print(f"Live connectivity: NOT RUN ({exc})")
        return 0

    try:
        with GatewayClient(config, diagnostic_only=True) as client:
            client.check_connection()
            client.check_model_availability()
            print("Gateway connectivity: PASS; authentication: PASS; configured model availability: PASS")
            selected_profile = _run_profile_experiments(client)
            benchmark_pass = _run_benchmark(client, selected_profile)
            print(f"F2.2 structured-output reliability: {'PASS' if benchmark_pass else 'FAIL'}; local provider: VERIFIED; server-side local-only restrictions: {'VERIFIED' if config.local_only_restrictions_verified else 'UNVERIFIED'}")
    except GatewayError as exc:
        print(f"Live connectivity: FAIL ({exc})")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
