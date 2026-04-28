"""

Self-contained AWS Lambda handler for CSV column mapping.
Designed for AWS Step Functions integration.

Changes from original:
  - Loads prompt from S3 via PromptLoader (PROMPT_BUCKET / PROMPT_VERSION env vars)
  - Pre-processing validation via PreProcessor
  - Post-processing validation via PostProcessor
  - Full audit logging via AuditLogger
  - Confidence scoring surfaced in response
  - Structured GuardrailViolationError raised on policy breach

Expected Step Functions input (JSON):
{
  "inputS3URI":  "s3://my-bucket/data/input.csv",
  "outputS3URI": "s3://my-bucket/data/output.csv",   # optional
  "region":      "eu-west-1"                          # optional
}
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

import boto3
from botocore.exceptions import ClientError

# ── Guardrail modules ──────────────────────────────────────────────────────────
from prompt_loader  import PromptLoader, PromptNotFoundError
from guardrails     import ViolationCode
from validators     import (
    PreProcessor,
    PostProcessor,
    GuardrailViolationError,
    ValidationResult,
)
from audit_logger   import AuditLogger, create_logger
from hallucination_guard import (
    build_guardrails_envelope,
    validate_column_mapping_transactions,
)

# ── New Relic (graceful no-op) ─────────────────────────────────────────────────
try:
    import newrelic.agent
    newrelic.agent.initialize()
    NEW_RELIC_AVAILABLE = True
except ImportError:
    NEW_RELIC_AVAILABLE = False

    class newrelic:
        class agent:
            @staticmethod
            def record_custom_metric(*a, **k): pass
            @staticmethod
            def record_custom_event(*a, **k):  pass
            @staticmethod
            def add_custom_attribute(*a, **k): pass
            @staticmethod
            def record_exception(*a, **k):     pass
            @staticmethod
            def lambda_handler(*a, **k):
                def w(fn): return fn
                return w


# ── Configuration ──────────────────────────────────────────────────────────────

MODEL_ID            = "qwen.qwen3-32b-v1:0"
DEFAULT_REGION      = "eu-west-1"
INPUT_PRICE_PER_1K  = 0.00015
OUTPUT_PRICE_PER_1K = 0.0006
RETRY_DELAYS        = [3.0, 6.0, 12.0]
MAX_RETRIES         = len(RETRY_DELAYS)
METRIC_PREFIX       = "Custom/ColumnMapping"

SEMANTIC_FIELDS = [
    "datePosted", "amount", "credit", "debit", "description",
    "checkNumber", "narrative1", "narrative2", "referenceNumber",
    "topLevelCategory", "subCategory", "categoryId", "standardIndustrialCode",
    "payeeDescription", "address1", "address2", "address3",
    "city", "state", "postalCode", "country", "phoneNumber",
    "payeeBankId", "payeeAccountId",
]

# ── Observability helpers ──────────────────────────────────────────────────────

@contextmanager
def _trackLatency(metricName: str):
    t0 = time.time()
    try:
        yield
    finally:
        if NEW_RELIC_AVAILABLE:
            newrelic.agent.record_custom_metric(metricName, (time.time() - t0) * 1000)


def _estimatePriceUsd(inputTokens: int, outputTokens: int) -> float:
    return round(
        (inputTokens  / 1000.0) * INPUT_PRICE_PER_1K +
        (outputTokens / 1000.0) * OUTPUT_PRICE_PER_1K, 6
    )


# ── S3 helpers ─────────────────────────────────────────────────────────────────

def _readCsvFromS3(
    s3Uri: str, encoding: str = "utf-8"
) -> Tuple[List[str], List[Dict[str, Any]]]:
    bucket, key = _parseS3Uri(s3Uri)
    resp        = boto3.client("s3").get_object(Bucket=bucket, Key=key)
    content     = resp["Body"].read().decode(encoding)
    reader      = csv.DictReader(io.StringIO(content))
    headers     = [h.strip() if h else f"Column_{i+1}"
                   for i, h in enumerate(reader.fieldnames or [])]
    rows        = [
        {(k.strip() if k else ""): (v.strip() if isinstance(v, str) else (v or ""))
         for k, v in row.items() if k is not None}
        for row in reader
    ]
    return headers, rows


def _parseS3Uri(s3Uri: str) -> Tuple[str, str]:
    if not s3Uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {s3Uri}")
    path   = s3Uri[5:]
    parts  = path.split("/", 1)
    if len(parts) < 2:
        raise ValueError(f"Invalid S3 URI format: {s3Uri}")
    return parts[0], parts[1]


def _generateOutputS3URI(inputS3URI: str) -> str:
    bucket, key = _parseS3Uri(inputS3URI)
    dir_part, _, filename = key.rpartition("/")
    base, _, ext = filename.rpartition(".")
    ts          = datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    out_key     = f"{dir_part}/{base}_mapped_{ts}.{ext or 'csv'}".lstrip("/")
    return f"s3://{bucket}/{out_key}"


def _writeCsvToS3(data: List[Dict], headers: List[str], s3Uri: str) -> None:
    bucket, key = _parseS3Uri(s3Uri)
    buf         = io.StringIO()
    writer      = csv.DictWriter(buf, fieldnames=headers, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(data)
    boto3.client("s3").put_object(
        Bucket=bucket, Key=key,
        Body=buf.getvalue().encode("utf-8"),
        ContentType="text/csv",
    )


# ── Prompt builder ─────────────────────────────────────────────────────────────

def _buildUserPrompt(headers: List[str], rowsPreview: List[Dict]) -> str:
    """Build the user-turn prompt (data only — system prompt comes from S3)."""
    samples: Dict[str, List[str]] = {}
    for h in headers:
        vals: List[str] = []
        for r in rowsPreview:
            v = str(r.get(h, "") or "")
            if v not in vals:
                vals.append(v)
            if len(vals) >= 20:
                break
        samples[h] = vals

    overview = {
        "headers":       headers,
        "sampleRows":    [{h: r.get(h, "") for h in headers} for r in rowsPreview],
        "columnSamples": samples,
    }

    return (
        f"Map the following CSV headers to canonical field names.\n\n"
        f"Table preview:\n{json.dumps(overview, ensure_ascii=False, indent=2)}\n\n"
        f"Return the JSON mapping object only."
    )


# ── Bedrock call ───────────────────────────────────────────────────────────────

def _callBedrock(
    systemPrompt: str,
    userPrompt: str,
    region: str,
    audit: AuditLogger,
) -> Tuple[str, Dict[str, int], Dict[str, Any]]:
    client = boto3.client("bedrock-runtime", region_name=region)

    messages = [
        {"role": "user", "content": [{"text": systemPrompt}]},
        {"role": "user", "content": [{"text": userPrompt}]},
    ]
    inferenceConfig = {"temperature": 0.1, "maxTokens": 4096}

    retryableErrors = {
        "ThrottlingException", "ServiceUnavailableException",
        "InternalServerException", "ModelTimeoutException",
    }

    lastError: Optional[Exception] = None
    endpointLatencyMs = 0.0
    success           = False
    retryCount        = 0
    attempt           = 0
    resp              = None

    audit.log_bedrock_request(MODEL_ID, len(systemPrompt) + len(userPrompt))

    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        try:
            resp              = client.converse(modelId=MODEL_ID, messages=messages,
                                                inferenceConfig=inferenceConfig)
            endpointLatencyMs = (time.time() - t0) * 1000
            success           = True
            if attempt > 0:
                retryCount = attempt
            break

        except ClientError as e:
            lastError = e
            code      = e.response.get("Error", {}).get("Code", "Unknown")
            if code in retryableErrors and attempt < MAX_RETRIES:
                delay = RETRY_DELAYS[attempt]
                audit.log_bedrock_retry(attempt + 1, code, delay)
                time.sleep(delay)
            elif code in {"ValidationException", "AccessDeniedException"}:
                raise
            elif attempt >= MAX_RETRIES:
                raise

        except Exception as e:
            lastError = e
            if attempt < MAX_RETRIES:
                time.sleep(RETRY_DELAYS[attempt])
            else:
                raise

    if lastError and not success:
        raise lastError

    text  = resp["output"]["message"]["content"][0]["text"]
    usage = resp.get("usage", {}) or {}
    inTok = int(usage.get("inputTokens",  0))
    outTok = int(usage.get("outputTokens", 0))

    audit.log_bedrock_response(
        model_id=MODEL_ID,
        input_tokens=inTok,
        output_tokens=outTok,
        latency_ms=endpointLatencyMs,
        estimated_cost_usd=_estimatePriceUsd(inTok, outTok),
        attempt=attempt + 1,
        retry_count=retryCount,
    )

    return text, {"inputTokens": inTok, "outputTokens": outTok,
                  "totalTokens": inTok + outTok}, {
        "endpointLatencyMs": endpointLatencyMs,
        "success": success,
        "retryCount": retryCount,
        "attempt": attempt + 1,
    }


# ── JSON extraction ────────────────────────────────────────────────────────────

def _extractJsonMapping(rawText: str) -> Dict[str, Any]:
    if not rawText:
        raise ValueError("Empty response from model")
    cleaned = re.sub(r"```json\s*", "", rawText)
    cleaned = re.sub(r"```\s*",     "", cleaned).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        pass
    start = cleaned.find("{")
    end   = cleaned.rfind("}")
    if start != -1 and end > start:
        return json.loads(cleaned[start:end + 1])
    raise ValueError("Could not parse JSON mapping from model response")


# ── Apply mapping ──────────────────────────────────────────────────────────────

def _applyMapping(
    data: List[Dict], mapping: Dict[str, Any], originalHeaders: List[str]
) -> Tuple[List[Dict], List[str], int, int]:
    """
    Apply the flat {header: target} mapping extracted from the AI response.
    The AI may return {"mappings": {header: {target: ..., confidence: ...}}} or
    a flat {header: target} dict — we normalise both here.
    """
    # Normalise: support {"mappings": {...}} wrapper
    raw = mapping.get("mappings", mapping)

    def _getTarget(entry: Any) -> str:
        if isinstance(entry, dict):
            return entry.get("target", "KEEP")
        if isinstance(entry, str):
            return entry
        return "KEEP"

    newHeaders:     List[str] = []
    mappedColumns   = 0
    keptColumns     = 0

    for orig in originalHeaders:
        target = _getTarget(raw.get(orig))
        if target == "KEEP" or target is None:
            newHeaders.append(orig)
            keptColumns += 1
        else:
            newHeaders.append(target)
            mappedColumns += 1

    mappedData: List[Dict] = []
    for row in data:
        newRow: Dict[str, Any] = {}
        for orig in originalHeaders:
            value  = row.get(orig, "")
            target = _getTarget(raw.get(orig))
            dest   = orig if (target == "KEEP" or target is None) else target
            if dest in newRow:
                newRow[dest] = f"{newRow[dest]}; {value}"
            else:
                newRow[dest] = value
        mappedData.append(newRow)

    return mappedData, newHeaders, mappedColumns, keptColumns


# ── Lambda handler ─────────────────────────────────────────────────────────────

def lambda_handler(event, context):
    handlerStart = time.time()
    audit        = create_logger("column_mapping", event, context)
    pre          = PreProcessor()
    post         = PostProcessor()

    inputS3URI  = event.get("inputS3URI")
    outputS3URI = event.get("outputS3URI")
    region      = event.get("region") or DEFAULT_REGION

    if not inputS3URI or not isinstance(inputS3URI, str):
        raise ValueError("inputS3URI is required and must be a string")
    if outputS3URI and not str(outputS3URI).startswith("s3://"):
        raise ValueError("outputS3URI must be a valid S3 URI")
    if not outputS3URI:
        outputS3URI = _generateOutputS3URI(inputS3URI)

    audit.log_start(inputS3URI, outputS3URI=outputS3URI, region=region)

    try:
        # ── 1. Read CSV ────────────────────────────────────────────────────────
        with _trackLatency(f"{METRIC_PREFIX}/S3/ReadCSV"):
            headers, allRows = _readCsvFromS3(inputS3URI)

        # ── 2. Pre-processing validation ───────────────────────────────────────
        try:
            input_ctx = pre.validate(allRows, headers)
            audit.log_pre_validation(
                passed=True,
                row_count=input_ctx.row_count,
                injection_flags=input_ctx.injection_flags,
            )
        except GuardrailViolationError as e:
            audit.log_pre_validation(passed=False, row_count=len(allRows),
                                     injection_flags=[])
            audit.log_violations(e.result.violations)
            raise

        # ── 3. Load prompt from S3 ─────────────────────────────────────────────
        loader = PromptLoader(region=region)
        system_prompt = loader.compose("column_mapping")
        fingerprint   = loader.fingerprint("column_mapping")
        audit.log_prompt_loaded(
            template_name="column_mapping",
            version=loader.version,
            fingerprint=fingerprint,
            char_count=len(system_prompt),
        )

        # ── 4. Build user prompt & call Bedrock ────────────────────────────────
        rowsPreview  = allRows[:50]
        userPrompt   = _buildUserPrompt(headers, rowsPreview)
        rawResponse, usage, bedrockMetrics = _callBedrock(
            system_prompt, userPrompt, region, audit
        )

        # ── 5. Extract & validate JSON mapping ─────────────────────────────────
        aiResponse = _extractJsonMapping(rawResponse)
        if not isinstance(aiResponse, dict) or not aiResponse:
            raise ValueError("Failed to extract valid mapping from Bedrock response")

        overallConfidence = aiResponse.get("overallConfidence", 1.0)

        # ── 6. Post-processing validation ──────────────────────────────────────
        post_result = post.validate_column_mapping(
            input_ctx=input_ctx,
            mapping=aiResponse,
            overall_confidence=overallConfidence,
        )
        audit.log_post_validation(
            passed=post_result.passed,
            violation_count=len(post_result.violations),
            warning_count=len(post_result.warnings),
            metrics=post_result.metrics,
        )
        audit.log_violations(post_result.violations)
        for w in post_result.warnings:
            audit.log_warning(w)

        if not post_result.passed:
            raise GuardrailViolationError(post_result)

        # Log per-column AI decisions
        raw_mappings = aiResponse.get("mappings", aiResponse)
        if isinstance(raw_mappings, dict):
            for src, entry in raw_mappings.items():
                if isinstance(entry, dict):
                    audit.log_column_mapping(
                        source_header=src,
                        target=entry.get("target", "KEEP"),
                        confidence=entry.get("confidence", 1.0),
                        reasoning=entry.get("reasoning"),
                    )

        # ── 7. Apply mapping & write output ────────────────────────────────────
        mappedData, newHeaders, mappedColumns, keptColumns = _applyMapping(
            allRows, aiResponse, headers
        )

        # ── 7b. Hallucination check (transaction integrity after mapping) ─────
        hall_result = validate_column_mapping_transactions(
            raw_rows=allRows,
            mapped_rows=mappedData,
            mapping=aiResponse,
            original_headers=headers,
        )
        if not hall_result.passed:
            audit.log_violations(hall_result.violations)
            raise GuardrailViolationError(
                ValidationResult(
                    passed=False,
                    violations=hall_result.violations,
                    warnings=hall_result.warnings,
                    metrics=hall_result.metrics,
                )
            )

        guardrails_payload = build_guardrails_envelope(
            post_violations=post_result.violations,
            post_warnings=post_result.warnings,
            hallucination_result=hall_result,
            overall_confidence=float(overallConfidence),
        )

        with _trackLatency(f"{METRIC_PREFIX}/S3/WriteCSV"):
            _writeCsvToS3(mappedData, newHeaders, outputS3URI)

        # ── 8. Build result ────────────────────────────────────────────────────
        inTok  = usage.get("inputTokens",  0)
        outTok = usage.get("outputTokens", 0)
        latMs  = (time.time() - handlerStart) * 1000

        result = {
            "inputS3URI":        inputS3URI,
            "outputS3URI":       outputS3URI,
            "mapping":           raw_mappings,
            "inputTokens":       inTok,
            "outputTokens":      outTok,
            "totalTokens":       usage.get("totalTokens", inTok + outTok),
            "estimatedPriceUsd": _estimatePriceUsd(inTok, outTok),
            "promptVersion":     loader.version,
            "promptFingerprint": fingerprint,
            "overallConfidence": overallConfidence,
            "guardrails": guardrails_payload,
            "metrics": {
                "endpointLatencyMs": bedrockMetrics["endpointLatencyMs"],
                "totalColumns":      len(headers),
                "totalRows":         len(allRows),
                "mappedColumns":     mappedColumns,
                "keptColumns":       keptColumns,
                "latencyMs":         latMs,
                "success":           bedrockMetrics["success"],
                "retryCount":        bedrockMetrics["retryCount"],
                "attempt":           bedrockMetrics["attempt"],
            },
        }

        audit.log_end(outputS3URI, success=True, metrics=result["metrics"])
        return result

    except Exception as e:
        audit.log_error(e, stage="lambda_handler")
        raise


if NEW_RELIC_AVAILABLE and hasattr(newrelic.agent, "lambda_handler"):
    lambda_handler = newrelic.agent.lambda_handler()(lambda_handler)