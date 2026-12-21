"""Fail-closed KS AI Gateway client for approved local models only."""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Mapping, TypeVar
from urllib.parse import urlsplit

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI
from pydantic import BaseModel

from datasynth.gateway.diagnostic_cases import ALL_DIAGNOSTIC_PROMPTS, CORRECTIVE_SUFFIX

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class GatewayError(RuntimeError):
    """Base class for sanitized gateway integration errors."""


class GatewayConfigurationError(GatewayError):
    """Required gateway configuration is missing or unsafe."""


class GatewayAuthenticationError(GatewayError):
    """The gateway rejected the configured application credential."""


class GatewayModelUnavailableError(GatewayError):
    """The configured local model is not registered or available."""


class GatewayRateLimitError(GatewayError):
    """A daily token or per-minute request quota was reached."""

    def __init__(self, quota: str, retry_after: float | None = None) -> None:
        self.quota = quota
        self.retry_after = retry_after
        message = "Gateway daily token quota exceeded." if quota == "daily_tokens" else "Gateway request-per-minute quota exceeded."
        if quota == "unknown":
            message = "Gateway rate limit exceeded; quota type was not identified."
        if retry_after is not None:
            message = f"{message} Retry after {retry_after:g} seconds."
        super().__init__(message)


class GatewayTransientError(GatewayError):
    """A bounded-retry transient gateway failure remains unresolved."""


class GatewayRequestRejectedError(GatewayError):
    """A permanent request rejection, guardrail, or configuration error."""


class GatewayResponseVerificationError(GatewayError):
    """The gateway response did not prove that the configured local model served it."""

    def __init__(self, message: str, metadata: "GatewayResponseMetadata | None" = None) -> None:
        self.metadata = metadata
        super().__init__(message)


class InvalidModelResponseError(GatewayError):
    """The model response is empty, invalid, refused, truncated, or schema-invalid."""

    def __init__(self, message: str, metadata: "GatewayResponseMetadata | None" = None) -> None:
        self.metadata = metadata
        super().__init__(message)


@dataclass(frozen=True)
class GatewayConfig:
    """Required connection and explicit local-only deployment assertion."""

    base_url: str
    api_key: str
    local_model: str
    local_only_restrictions_verified: bool

    def __post_init__(self) -> None:
        parsed = urlsplit(self.base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise GatewayConfigurationError("KSGW_BASE_URL must be an absolute HTTP(S) URL.")
        if not self.api_key.strip().startswith("ksgw_"):
            raise GatewayConfigurationError("KSGW_API_KEY must be an application API key.")
        if not self.local_model.strip():
            raise GatewayConfigurationError("KSGW_LOCAL_MODEL must identify the explicitly approved local model.")
    @classmethod
    def from_env(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        allow_unverified_for_diagnostics: bool = False,
    ) -> "GatewayConfig":
        values = os.environ if environ is None else environ
        required = ("KSGW_BASE_URL", "KSGW_API_KEY", "KSGW_LOCAL_MODEL")
        missing = [key for key in required if not values.get(key, "").strip()]
        if missing:
            raise GatewayConfigurationError(f"Missing required gateway settings: {', '.join(missing)}.")

        verified_value = values.get("KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED", "").strip().casefold()
        verified = verified_value == "true"
        if not verified and not allow_unverified_for_diagnostics:
            raise GatewayConfigurationError(
                "Local-only gateway restrictions are not confirmed. Verify the application's server-side routing/fallback restrictions, then set KSGW_LOCAL_ONLY_RESTRICTIONS_VERIFIED=true."
            )

        base_url = values["KSGW_BASE_URL"].strip().rstrip("/")
        parsed = urlsplit(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise GatewayConfigurationError("KSGW_BASE_URL must be an absolute HTTP(S) URL.")
        if not values["KSGW_API_KEY"].strip().startswith("ksgw_"):
            raise GatewayConfigurationError("KSGW_API_KEY must be an application API key.")
        local_model = values["KSGW_LOCAL_MODEL"].strip()
        if not local_model:
            raise GatewayConfigurationError("KSGW_LOCAL_MODEL must identify the explicitly approved local model.")
        return cls(
            base_url=base_url,
            api_key=values["KSGW_API_KEY"].strip(),
            local_model=local_model,
            local_only_restrictions_verified=verified,
        )

    @property
    def openai_base_url(self) -> str:
        """Return the SDK base URL with exactly one `/v1` suffix."""
        normalized = self.base_url.rstrip("/")
        return normalized if normalized.endswith("/v1") else f"{normalized}/v1"


@dataclass(frozen=True)
class GatewayResponseMetadata:
    request_id: str | None
    requested_model: str
    served_model: str
    provider: str
    fallback_status: str
    latency_ms: float
    usage: dict[str, int]
    attempt_count: int = 1
    response_parse_ms: float = 0.0


@dataclass(frozen=True)
class StructuredInferenceResult:
    value: BaseModel
    metadata: GatewayResponseMetadata


def _safe_header(value: object, limit: int = 128) -> str | None:
    if value is None:
        return None
    sanitized = re.sub(r"[^A-Za-z0-9._:/-]", "?", str(value))[:limit]
    return sanitized or None


def _retry_after_seconds(value: str | None) -> float | None:
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            parsed = parsedate_to_datetime(value)
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())
        except (TypeError, ValueError, OverflowError):
            return None


def _error_fields(error: APIStatusError) -> tuple[str, str]:
    """Extract only classification text; never expose or log the provider body."""
    body = getattr(error, "body", None)
    code = ""
    message = ""
    if isinstance(body, dict):
        nested = body.get("error", body)
        if isinstance(nested, dict):
            code = str(nested.get("code", ""))
            message = str(nested.get("message", nested.get("detail", "")))
    return code.casefold(), message.casefold()


def _is_guardrail_rejection(code: str, message: str) -> bool:
    terms = ("guardrail", "prohibited", "prompt injection", "personal data", "pii", "content filter", "blocked")
    return any(term in code or term in message for term in terms)


class GatewayClient:
    """OpenAI-SDK client that accepts only verified local-model responses.

    The operator-provided verification flag is a gate, not independent proof of
    the server configuration. The gateway's provider/model response metadata is
    also required for every inference, and neither replaces the server-side rule.
    """

    _DIAGNOSTIC_PROMPTS = ALL_DIAGNOSTIC_PROMPTS
    _DIAGNOSTIC_PROFILES = frozenset({"baseline", "system_json", "json_schema", "max_tokens", "temperature"})

    def __init__(
        self,
        config: GatewayConfig | None = None,
        *,
        timeout_seconds: float = 30.0,
        max_attempts: int = 2,
        max_retry_wait_seconds: float = 5.0,
        sleep: Callable[[float], None] = time.sleep,
        http_client: httpx.Client | None = None,
        diagnostic_only: bool = False,
    ) -> None:
        if timeout_seconds <= 0:
            raise GatewayConfigurationError("Request timeout must be greater than zero.")
        if max_attempts < 1 or max_attempts > 3:
            raise GatewayConfigurationError("Retry attempts must be between 1 and 3.")
        self.config = config or GatewayConfig.from_env()
        if not self.config.local_only_restrictions_verified and not diagnostic_only:
            raise GatewayConfigurationError("Server-side local-only restrictions must be verified before use.")
        self._diagnostic_only = diagnostic_only
        self._max_attempts = max_attempts
        self._max_retry_wait_seconds = max_retry_wait_seconds
        self._sleep = sleep
        self._ready_lock = threading.Lock()
        self._request_state = threading.local()
        self._model_checked = False
        self._client = OpenAI(
            base_url=self.config.openai_base_url,
            api_key=self.config.api_key,
            timeout=timeout_seconds,
            max_retries=0,
            http_client=http_client,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GatewayClient":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _log_operation(
        self,
        event: str,
        *,
        status: int | None = None,
        request_id: str | None = None,
        served_model: str | None = None,
        provider: str | None = None,
        latency_ms: float | None = None,
        usage: Mapping[str, int] | None = None,
    ) -> None:
        # Allow-listed operational values only; never include exception text or payloads.
        logger.info(
            "gateway_event=%s status=%s request_id=%s requested_model=%s served_model=%s provider=%s latency_ms=%s usage=%s",
            _safe_header(event),
            status,
            _safe_header(request_id),
            _safe_header(self.config.local_model),
            _safe_header(served_model),
            _safe_header(provider),
            round(latency_ms, 2) if latency_ms is not None else None,
            dict(usage or {}),
        )

    def _map_status_error(self, error: APIStatusError) -> GatewayError:
        status = error.status_code
        request_id = _safe_header(getattr(error, "request_id", None))
        self._log_operation("http_error", status=status, request_id=request_id)
        if status == 401:
            return GatewayAuthenticationError("Gateway authentication failed; check the application API key.")
        if status == 403:
            return GatewayRequestRejectedError("Gateway denied access to this application or model.")
        if status == 404:
            return GatewayModelUnavailableError("The configured model or gateway endpoint is unavailable.")
        if status == 429:
            code, message = _error_fields(error)
            detail = f"{code} {message}"
            quota = "daily_tokens" if "daily" in detail and "token" in detail else "rpm" if "rpm" in detail or "request" in detail else "unknown"
            retry_after = _retry_after_seconds(error.response.headers.get("Retry-After"))
            return GatewayRateLimitError(quota, retry_after)
        if status == 400:
            code, message = _error_fields(error)
            if _is_guardrail_rejection(code, message):
                return GatewayRequestRejectedError("Gateway guardrail rejected the request.")
            return GatewayRequestRejectedError("Gateway rejected the request; verify model and request configuration.")
        if status in {400, 404, 422}:
            return GatewayRequestRejectedError("Gateway rejected the request configuration.")
        if status >= 500:
            return GatewayTransientError(f"Gateway returned a transient HTTP {status} response.")
        return GatewayRequestRejectedError(f"Gateway rejected the request with HTTP {status}.")

    def _execute(self, operation: str, call: Callable[[], T]) -> T:
        for attempt in range(1, self._max_attempts + 1):
            started = time.monotonic()
            self._request_state.attempt_count = attempt
            try:
                result = call()
                return result
            except APIStatusError as error:
                mapped = self._map_status_error(error)
                if isinstance(mapped, GatewayRateLimitError):
                    if mapped.quota == "rpm" and mapped.retry_after is not None and attempt < self._max_attempts and mapped.retry_after <= self._max_retry_wait_seconds:
                        self._sleep(mapped.retry_after)
                        continue
                    raise mapped from None
                if isinstance(mapped, GatewayTransientError) and attempt < self._max_attempts:
                    self._sleep(min(0.25 * (2 ** (attempt - 1)), self._max_retry_wait_seconds))
                    continue
                raise mapped from None
            except (APITimeoutError, APIConnectionError):
                elapsed = (time.monotonic() - started) * 1000
                self._log_operation(f"{operation}_connection_error", latency_ms=elapsed)
                if attempt < self._max_attempts:
                    self._sleep(min(0.25 * (2 ** (attempt - 1)), self._max_retry_wait_seconds))
                    continue
                raise GatewayTransientError("Gateway connection or timeout failed after bounded retries.") from None
        raise GatewayTransientError("Gateway operation failed after bounded retries.")

    def check_connection(self) -> None:
        """Verify gateway connectivity and application authentication without data prompts."""
        self._execute("models_check", self._client.models.list)
        self._log_operation("connection_check", status=200)

    def check_model_availability(self) -> None:
        """Verify the configured model is listed; this does not establish provider locality."""
        response = self._execute("models_check", self._client.models.list)
        available = {model.id for model in response.data}
        if self.config.local_model not in available:
            self._log_operation("model_unavailable", status=404)
            raise GatewayModelUnavailableError("Configured local model is not present in the authenticated gateway model catalog.")
        self._model_checked = True
        self._log_operation("model_available", status=200, served_model=self.config.local_model)

    @staticmethod
    def _verify_response_headers(
        response: Any,
        headers: Mapping[str, str],
        requested_model: str,
        *,
        latency_ms: float,
        usage: Mapping[str, int],
    ) -> GatewayResponseMetadata:
        request_id = _safe_header(headers.get("x-gateway-request-id"))
        header_provider = (headers.get("x-gateway-provider") or "").strip().casefold()
        header_model = (headers.get("x-gateway-model") or "").strip()
        route = getattr(response, "route", None)
        if not isinstance(route, dict):
            route = {}
        route_requested = route.get("requested_model")
        route_served = route.get("served_model")
        route_provider = route.get("served_provider")
        fallback = route.get("fallback")
        fallback_used = isinstance(fallback, dict) and bool(fallback.get("used"))
        fallback_header = (headers.get("x-gateway-fallback") or "").strip()
        if fallback_used or fallback_header.startswith("used"):
            fallback_status = "used"
        elif fallback_header:
            fallback_status = fallback_header
        elif isinstance(fallback, dict) and not fallback.get("enabled", True):
            fallback_status = "off"
        elif isinstance(fallback, dict):
            fallback_status = "ready"
        else:
            fallback_status = "unknown"
        provider = header_provider or str(route_provider or "unknown").casefold()
        metadata = GatewayResponseMetadata(
            request_id=request_id,
            requested_model=requested_model,
            served_model=header_model or str(route_served or "unknown"),
            provider=provider,
            fallback_status=fallback_status,
            latency_ms=latency_ms,
            usage=dict(usage),
        )
        if not route:
            raise GatewayResponseVerificationError("Gateway response omitted required route metadata; refusing the response.", metadata)
        if header_provider != "local" or str(route_provider or "").casefold() != "local":
            raise GatewayResponseVerificationError("Gateway did not verify a local provider; refusing the response.", metadata)
        if header_model != requested_model or route_served != requested_model or route_requested != requested_model:
            raise GatewayResponseVerificationError("Gateway served model metadata did not match the explicitly requested model.", metadata)
        if fallback_used:
            raise GatewayResponseVerificationError("Gateway reported fallback routing; refusing the response.", metadata)
        return metadata

    def infer_structured(
        self,
        prompt: str,
        response_schema: type[T],
        *,
        diagnostic_inspector: Callable[[str, str], None] | None = None,
        diagnostic_profile: str = "baseline",
        corrective_retry: bool = False,
        temperature: float | None = None,
        system_prompt: str | None = None,
        max_output_tokens: int | None = None,
    ) -> StructuredInferenceResult:
        """Request a JSON object and validate it against the caller's Pydantic schema."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise GatewayConfigurationError("Structured inference prompt must be a non-empty string.")
        if not isinstance(response_schema, type) or not issubclass(response_schema, BaseModel):
            raise GatewayConfigurationError("response_schema must be a Pydantic BaseModel class.")
        if self._diagnostic_only and prompt not in self._DIAGNOSTIC_PROMPTS:
            raise GatewayConfigurationError("Diagnostic-only client accepts only its fixed fictional diagnostic prompts.")
        if diagnostic_profile not in self._DIAGNOSTIC_PROFILES:
            raise GatewayConfigurationError("Unknown structured-output diagnostic profile.")
        if temperature is not None and (not isinstance(temperature, (int, float)) or not 0 <= temperature <= 2):
            raise GatewayConfigurationError("temperature must be between 0 and 2.")
        if system_prompt is not None and (not isinstance(system_prompt, str) or not system_prompt.strip()):
            raise GatewayConfigurationError("system_prompt must be a non-empty string when supplied.")
        if max_output_tokens is not None and (not isinstance(max_output_tokens, int) or not 1 <= max_output_tokens <= 16384):
            raise GatewayConfigurationError("max_output_tokens must be an integer between 1 and 16384.")
        if self._diagnostic_only and (temperature is not None or system_prompt is not None or max_output_tokens is not None):
            raise GatewayConfigurationError("Production system prompts and temperature settings are unavailable in diagnostic-only mode.")
        if (diagnostic_profile != "baseline" or corrective_retry) and (not self._diagnostic_only or prompt not in self._DIAGNOSTIC_PROMPTS):
            raise GatewayConfigurationError("Structured-output experiments and corrective retries are restricted to fixed fictional diagnostics.")
        if corrective_retry and diagnostic_inspector is not None:
            raise GatewayConfigurationError("Raw response inspection is not available during corrective retries.")
        if diagnostic_inspector is not None and (not self._diagnostic_only or prompt not in self._DIAGNOSTIC_PROMPTS):
            raise GatewayConfigurationError("Raw response inspection is restricted to fixed fictional diagnostics.")
        if not self._model_checked:
            with self._ready_lock:
                if not self._model_checked:
                    self.check_model_availability()

        started = time.monotonic()
        request_prompt = prompt
        if corrective_retry:
            schema_json = json.dumps(response_schema.model_json_schema(), ensure_ascii=False, separators=(",", ":"))
            request_prompt += f"\nRequired JSON schema: {schema_json}" + CORRECTIVE_SUFFIX
        messages: list[dict[str, str]] = []
        if system_prompt is not None:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": request_prompt})
        if diagnostic_profile == "system_json":
            messages.insert(0, {"role": "system", "content": "Return exactly one complete JSON object matching the requested fields. Do not use markdown, commentary, or extra fields."})
        request_options: dict[str, Any] = {}
        if diagnostic_profile == "json_schema":
            request_options["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "datasynth_diagnostic",
                    "strict": True,
                    "schema": response_schema.model_json_schema(),
                },
            }
        else:
            request_options["response_format"] = {"type": "json_object"}
        if diagnostic_profile == "max_tokens":
            request_options["max_tokens"] = 256
        if diagnostic_profile == "temperature":
            request_options["temperature"] = 0
        elif temperature is not None:
            request_options["temperature"] = float(temperature)
        if max_output_tokens is not None:
            request_options["max_tokens"] = max_output_tokens

        def request_chat() -> tuple[Any, Mapping[str, str]]:
            raw_response = self._client.chat.completions.with_raw_response.create(
                model=self.config.local_model,
                messages=messages,
                stream=False,
                extra_body={"fallback_models": []},
                **request_options,
            )
            return raw_response.parse(), raw_response.headers

        response, response_headers = self._execute(
            "chat_completion",
            request_chat,
        )
        latency_ms = (time.monotonic() - started) * 1000
        usage: dict[str, int] = {}
        if response.usage is not None:
            usage = {
                "prompt_tokens": int(response.usage.prompt_tokens),
                "completion_tokens": int(response.usage.completion_tokens),
                "total_tokens": int(response.usage.total_tokens),
            }
        metadata = self._verify_response_headers(
            response,
            response_headers,
            self.config.local_model,
            latency_ms=latency_ms,
            usage=usage,
        )
        metadata = replace(metadata, attempt_count=getattr(self._request_state, "attempt_count", 1))
        parse_started = time.monotonic()
        choice = response.choices[0] if response.choices else None
        if choice is None:
            self._log_operation("empty_response", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("Gateway returned no completion choices.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000))
        message = choice.message
        if getattr(message, "refusal", None) or choice.finish_reason == "content_filter":
            self._log_operation("model_refusal", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("The model refused the request or a response guardrail filtered it.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000))
        if choice.finish_reason == "length":
            self._log_operation("truncated_response", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("Gateway response was truncated before completion.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000))
        content = message.content
        if diagnostic_inspector is not None and isinstance(content, str):
            diagnostic_inspector(content, str(choice.finish_reason or "unknown"))
        if not isinstance(content, str) or not content.strip():
            self._log_operation("empty_response", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("Gateway returned an empty structured response.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000))
        parse_content = content.strip()
        if parse_content.startswith("```json") and parse_content.endswith("```"):
            fenced_body = parse_content[len("```json"):-len("```")].strip()
            if fenced_body and "```" not in fenced_body:
                parse_content = fenced_body
        try:
            decoded = json.loads(parse_content)
        except (json.JSONDecodeError, TypeError):
            self._log_operation("invalid_json", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("Model response was not valid JSON.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000)) from None
        try:
            validated = response_schema.model_validate(decoded)
        except Exception:
            # Pydantic errors can include the original input; do not surface or log them.
            self._log_operation("schema_validation_failed", status=200, request_id=metadata.request_id, latency_ms=latency_ms)
            raise InvalidModelResponseError("Model JSON did not satisfy the requested response schema.", replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000)) from None

        metadata = replace(metadata, response_parse_ms=(time.monotonic() - parse_started) * 1000)

        self._log_operation(
            "structured_inference_succeeded",
            status=200,
            request_id=metadata.request_id,
            served_model=metadata.served_model,
            provider=metadata.provider,
            latency_ms=latency_ms,
            usage=usage,
        )
        return StructuredInferenceResult(value=validated, metadata=metadata)
