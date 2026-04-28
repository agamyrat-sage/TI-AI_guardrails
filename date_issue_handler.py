"""
AWS Lambda — Date Format Detection & Conversion
Analyzes transaction dates to detect and validate date formats.


Changes from original:
  - Loads prompt from S3 via PromptLoader (PROMPT_BUCKET / PROMPT_VERSION env vars)
  - Pre-processing validation via PreProcessor (baseline metrics, injection scan)
  - Post-processing validation via PostProcessor (row count, amount hash, ambiguity guard)
  - Full audit logging via AuditLogger
  - Confidence scoring surfaced in response
  - GuardrailViolationError raised on policy breach

Required event fields : inputS3URI
Optional event fields : outputS3URI, region (default: eu-west-1)

Date Format Detection Logic:
1. Read all dates from the transaction file
2. Get possible date formats for each date via Bedrock (prompt loaded from S3)
3. Find intersection of all possible formats:
   - Deterministic (1 format): convert to ISO8601 and write output CSV
   - Ambiguous (2+ formats):   return all possible formats — do NOT convert
   - No intersection:          return error status
4. Future dates are invalid (validated against current date)
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

# ── Guardrail modules ──────────────────────────────────────────────────────────
from prompt_loader import PromptLoader
from validators    import PreProcessor, PostProcessor, GuardrailViolationError, ValidationResult
from audit_logger  import AuditLogger, create_logger
from hallucination_guard import (
    build_guardrails_envelope,
    validate_date_issue_transaction_integrity,
)

# ── New Relic (graceful no-op) ─────────────────────────────────────────────────
try:
    import newrelic.agent
    newrelic.agent.initialize()
    NEW_RELIC_AVAILABLE = True
except ImportError:
    NEW_RELIC_AVAILABLE = False

    class newrelic:  # noqa: N801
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


# ── Observability helpers ──────────────────────────────────────────────────────

@contextmanager
def _trackLatency(metricName: str):
    t0 = time.time()
    try:
        yield
    finally:
        ms = (time.time() - t0) * 1000
        if NEW_RELIC_AVAILABLE:
            newrelic.agent.record_custom_metric(metricName, ms)


def _recordMetric(name: str, value: float):
    if NEW_RELIC_AVAILABLE:
        newrelic.agent.record_custom_metric(name, value)


def _recordEvent(eventType: str, attributes: Dict[str, Any]):
    if NEW_RELIC_AVAILABLE:
        newrelic.agent.record_custom_event(eventType, attributes)


# ── Configuration ──────────────────────────────────────────────────────────────

MODEL_ID                 = "qwen.qwen3-32b-v1:0"
DEFAULT_REGION           = os.getenv("BEDROCK_REGION", "eu-west-1")

INPUT_PRICE_PER_1K       = 0.00015
OUTPUT_PRICE_PER_1K      = 0.0006

MAX_RETRIES              = 3
INITIAL_RETRY_DELAY      = 5.0
RETRY_BACKOFF_MULTIPLIER = 2.0

METRIC_PREFIX            = "Custom/DateConversion/Lambda"

RETRYABLE_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
}


# ── Price helper ───────────────────────────────────────────────────────────────

def _estimatePriceUsd(inputTokens: int, outputTokens: int) -> float:
    return round(
        (inputTokens  / 1000.0) * INPUT_PRICE_PER_1K
        + (outputTokens / 1000.0) * OUTPUT_PRICE_PER_1K,
        6,
    )


# ── S3 helpers ─────────────────────────────────────────────────────────────────

def _parseS3Url(s3Url: str) -> Tuple[str, str]:
    parsed = urlparse(s3Url)
    if parsed.scheme != "s3":
        raise ValueError(f"Expected an s3:// URL, got: {s3Url!r}")
    return parsed.netloc, parsed.path.lstrip("/")


def _autoOutputKey(inputKey: str) -> str:
    ts             = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base, _, ext   = inputKey.rpartition(".")
    if not base:
        base, ext  = inputKey, "csv"
    return f"{base}_corrected_{ts}.{ext}"


def _readCsvFromS3(bucket: str, key: str) -> Tuple[List[Dict], List[str]]:
    s3     = boto3.client("s3")
    body   = s3.get_object(Bucket=bucket, Key=key)["Body"].read().decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(body))
    rows   = list(reader)
    return rows, list(reader.fieldnames or [])


def _writeCsvToS3(
    bucket: str,
    key: str,
    rows: List[Dict],
    fieldnames: List[str],
) -> str:
    buf    = io.StringIO()
    writer = csv.DictWriter(
        buf, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    boto3.client("s3").put_object(
        Bucket=bucket, Key=key,
        Body=buf.getvalue().encode("utf-8"),
        ContentType="text/csv",
    )
    return f"s3://{bucket}/{key}"


# ── Bedrock call with retry ────────────────────────────────────────────────────

def _callBedrock(
    systemPrompt: str,
    userPrompt: str,
    region: str,
    audit: AuditLogger,
    maxTokens: int = 8192,
) -> Tuple[str, Dict[str, int], Dict[str, Any]]:
    client = boto3.client("bedrock-runtime", region_name=region)

    messages = [
        {"role": "user", "content": [{"text": systemPrompt}]},
        {"role": "user", "content": [{"text": userPrompt}]},
    ]
    inferenceConfig = {"temperature": 0.1, "maxTokens": maxTokens}

    lastError: Optional[Exception] = None
    endpointLatency = 0.0
    success          = False
    retryCount       = 0
    attempt          = 0
    resp             = None

    audit.log_bedrock_request(MODEL_ID, len(systemPrompt) + len(userPrompt))

    for attempt in range(MAX_RETRIES + 1):
        t0 = time.time()
        try:
            resp            = client.converse(
                modelId=MODEL_ID, messages=messages, inferenceConfig=inferenceConfig
            )
            endpointLatency = (time.time() - t0) * 1000
            success         = True
            if attempt > 0:
                retryCount  = attempt
            break

        except ClientError as e:
            lastError = e
            code      = e.response.get("Error", {}).get("Code", "Unknown")
            if code in RETRYABLE_CODES and attempt < MAX_RETRIES:
                delay = INITIAL_RETRY_DELAY * (RETRY_BACKOFF_MULTIPLIER ** attempt)
                audit.log_bedrock_retry(attempt + 1, code, delay)
                time.sleep(delay)
            elif code in {"ValidationException", "AccessDeniedException"}:
                raise
            elif attempt >= MAX_RETRIES:
                raise

        except Exception as e:
            lastError = e
            if attempt < MAX_RETRIES:
                time.sleep(INITIAL_RETRY_DELAY * (RETRY_BACKOFF_MULTIPLIER ** attempt))
            else:
                raise

    if lastError and not success:
        raise lastError

    raw    = resp["output"]["message"]["content"][0]["text"]
    usage  = resp.get("usage", {}) or {}
    inTok  = int(usage.get("inputTokens")  or usage.get("input_tokens")  or 0)
    outTok = int(usage.get("outputTokens") or usage.get("output_tokens") or 0)
    totTok = int(usage.get("totalTokens")  or usage.get("total_tokens")
                 or (inTok + outTok))

    _recordMetric(f"{METRIC_PREFIX}/Bedrock/InputTokens",  inTok)
    _recordMetric(f"{METRIC_PREFIX}/Bedrock/OutputTokens", outTok)
    _recordMetric(f"{METRIC_PREFIX}/Bedrock/TotalTokens",  totTok)
    _recordMetric(f"{METRIC_PREFIX}/Bedrock/CostUSD",      _estimatePriceUsd(inTok, outTok))

    audit.log_bedrock_response(
        model_id=MODEL_ID,
        input_tokens=inTok,
        output_tokens=outTok,
        latency_ms=endpointLatency,
        estimated_cost_usd=_estimatePriceUsd(inTok, outTok),
        attempt=attempt + 1,
        retry_count=retryCount,
    )

    return (
        raw,
        {"inputTokens": inTok, "outputTokens": outTok, "totalTokens": totTok},
        {
            "latencyMs":  endpointLatency,
            "attempt":    attempt + 1,
            "success":    success,
            "retryCount": retryCount,
        },
    )


def _extractJson(rawText: str) -> Dict:
    if not rawText:
        raise ValueError("Empty response from Bedrock")
    cleaned = re.sub(r"```json\s*", "", rawText)
    cleaned = re.sub(r"```\s*",     "", cleaned).strip()
    try:
        result = json.loads(cleaned)
        if isinstance(result, dict):
            return result
    except Exception:
        pass
    start = cleaned.find("{")
    end   = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except Exception:
            pass
    raise ValueError(f"Could not parse JSON. First 200 chars: {rawText[:200]!r}")


# ── Date detection ─────────────────────────────────────────────────────────────

def _buildUserPrompt(dates: List[str]) -> str:
    currentDate = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return (
        f"Current date: {currentDate}\n\n"
        f"Analyze the following date strings and determine all possible valid formats.\n"
        f"Remember: dates in the future (after {currentDate}) are INVALID.\n\n"
        f"Date strings:\n{json.dumps(dates, indent=2)}\n\n"
        f"Return the analysis as JSON."
    )


def _detectDateFormats(
    dates: List[str],
    systemPrompt: str,
    region: str,
    audit: AuditLogger,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    userPrompt = _buildUserPrompt(dates)

    with _trackLatency(f"{METRIC_PREFIX}/Bedrock/DetectFormats"):
        raw, usage, bedrockMetrics = _callBedrock(
            systemPrompt, userPrompt, region, audit, maxTokens=8192
        )

    detectionResult = _extractJson(raw)

    metrics = {
        "inputTokens":      usage["inputTokens"],
        "outputTokens":     usage["outputTokens"],
        "totalTokens":      usage["totalTokens"],
        "estimatedCostUsd": _estimatePriceUsd(usage["inputTokens"], usage["outputTokens"]),
        "latencyMs":        bedrockMetrics["latencyMs"],
    }

    _recordEvent("DateFormatDetection", {
        "totalDates":   len(dates),
        "inputTokens":  usage["inputTokens"],
        "outputTokens": usage["outputTokens"],
        "latencyMs":    bedrockMetrics["latencyMs"],
    })

    return detectionResult, metrics


# ── Format intersection ────────────────────────────────────────────────────────

def _analyzeFormatIntersection(detectionResult: Dict[str, Any]) -> Dict[str, Any]:
    """
    Intersect possible formats across all dates.
    Separator characters (/ vs -) are normalised to / before comparison.

    Returns one of:
      {"status": "deterministic", "dateFormat": "DD/MM/YYYY"}
      {"status": "ambiguous",     "dateFormats": ["DD/MM/YYYY", "MM/DD/YYYY"]}
      {"status": "error",         "message": "..."}
    """
    dates = detectionResult.get("dates", [])

    if not dates:
        return {"status": "error", "message": "No dates found in the file"}

    def _normalize(fmt: str) -> str:
        return fmt.replace("-", "/")

    formatSets: List[Set[str]] = []
    noFormatDates: List[str]   = []

    for dateInfo in dates:
        possible = dateInfo.get("possibleFormats", [])
        if not possible:
            noFormatDates.append(dateInfo.get("original"))
        else:
            formatSets.append({_normalize(f) for f in possible})

    if noFormatDates:
        return {
            "status":       "error",
            "message":      f"No valid date format for: {noFormatDates}",
            "invalidDates": noFormatDates,
        }

    if not formatSets:
        return {"status": "error", "message": "No valid formats detected for any date"}

    intersection = formatSets[0]
    for s in formatSets[1:]:
        intersection = intersection & s

    intersectionList = sorted(intersection)

    if not intersectionList:
        return {
            "status":  "error",
            "message": "No common date format found across all dates",
            "dateFormatAnalysis": {
                d["original"]: [_normalize(f) for f in d.get("possibleFormats", [])]
                for d in dates
            },
        }
    if len(intersectionList) == 1:
        return {"status": "deterministic", "dateFormat": intersectionList[0]}

    return {"status": "ambiguous", "dateFormats": intersectionList}


# ── ISO8601 conversion ─────────────────────────────────────────────────────────

def _convertToIso8601(
    rows: List[Dict],
    detectionResult: Dict[str, Any],
    determinedFormat: str,
) -> Tuple[List[Dict], int]:
    """
    Replace datePosted with ISO8601 and preserve original in originalDatePosted.
    Returns (convertedRows, convertedCount).
    """
    # Build lookup: original date string → iso8601
    dateMapping: Dict[str, str] = {}
    normDet = determinedFormat.replace("-", "/")

    for dateInfo in detectionResult.get("dates", []):
        original = dateInfo.get("original")
        for interp in dateInfo.get("interpretations", []):
            if interp.get("format", "").replace("-", "/") == normDet:
                dateMapping[original] = interp.get("iso8601", original)
                break

    convertedRows:  List[Dict] = []
    convertedCount: int        = 0

    for row in rows:
        newRow       = dict(row)
        originalDate = row.get("datePosted", "")
        if originalDate in dateMapping:
            newRow["originalDatePosted"] = originalDate
            newRow["datePosted"]         = dateMapping[originalDate]
            convertedCount              += 1
        convertedRows.append(newRow)

    return convertedRows, convertedCount


# ── Main pipeline ──────────────────────────────────────────────────────────────

def _handleDateFormatDetection(
    inputS3Uri: str,
    outputS3Uri: Optional[str],
    region: str,
    systemPrompt: str,
    audit: AuditLogger,
) -> Dict[str, Any]:

    # Step 1 — Read CSV
    inBucket, inKey = _parseS3Url(inputS3Uri)
    with _trackLatency(f"{METRIC_PREFIX}/S3/ReadCSV"):
        rows, originalFieldnames = _readCsvFromS3(inBucket, inKey)

    if not rows:
        return {"status": "error", "message": "CSV is empty — nothing to process"}

    if "datePosted" not in (originalFieldnames or []):
        raise ValueError(
            f"CSV at {inputS3Uri!r} has no 'datePosted' column. "
            f"Found: {originalFieldnames}"
        )

    # Step 1b — Malicious file scan on raw CSV text (before AI call)
    pre      = PreProcessor()
    raw_text = "\n".join(",".join(str(v) for v in row.values()) for row in rows)
    mal_result = pre.scan_malicious_file(raw_text)
    if not mal_result.passed:
        audit.log_pre_validation(passed=False, row_count=0, injection_flags=[])
        audit.log_violations(mal_result.violations)
        raise GuardrailViolationError(mal_result)

    # Step 2 — Pre-processing validation (injection scan on parsed rows)
    try:
        input_ctx = pre.validate(rows, originalFieldnames)
        audit.log_pre_validation(
            passed=True,
            row_count=input_ctx.row_count,
            injection_flags=input_ctx.injection_flags,
        )
    except GuardrailViolationError as e:
        audit.log_pre_validation(passed=False, row_count=len(rows), injection_flags=[])
        audit.log_violations(e.result.violations)
        raise

    # Step 2b — Pre-AI date validation: future dates / invalid calendar / mixed formats
    date_pre = pre.validate_dates_pre_ai(rows, date_column="datePosted")
    if not date_pre.passed:
        audit.log_pre_validation(passed=False, row_count=len(rows), injection_flags=[])
        audit.log_violations(date_pre.violations)
        raise GuardrailViolationError(date_pre)
    # DA_004 ambiguity is a warning — surface immediately but continue to Bedrock
    for w in date_pre.warnings:
        audit.log_warning(w)

    # Step 3 — Extract unique dates
    dates = list({row.get("datePosted", "") for row in rows if row.get("datePosted")})
    if not dates:
        return {"status": "error", "message": "No dates found in datePosted column"}

    # Step 4 — Detect formats via Bedrock
    detectionResult, detectionMetrics = _detectDateFormats(
        dates, systemPrompt, region, audit
    )

    # Step 5 — Analyze intersection
    analysis = _analyzeFormatIntersection(detectionResult)

    audit.log_date_format_detected(
        status=analysis["status"],
        date_format=analysis.get("dateFormat"),
        ambiguous_formats=analysis.get("dateFormats"),
        total_dates=len(dates),
    )

    # Step 6 — Post-processing validation (ambiguity guard, pre-conversion)
    post        = PostProcessor()
    post_result = post.validate_date_correction(
        input_ctx=input_ctx,
        detection_result={"formatAnalysis": analysis},
        converted_rows=None,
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

    result: Dict[str, Any] = {
        "formatAnalysis":     analysis,
        "detectionMetrics":   detectionMetrics,
        "totalDatesAnalyzed": len(dates),
    }

    # Step 7 — Convert & write (deterministic only)
    if analysis["status"] == "deterministic":
        determinedFormat              = analysis["dateFormat"]
        convertedRows, convertedCount = _convertToIso8601(
            rows, detectionResult, determinedFormat
        )

        # Step 7a — Post-conversion guardrail check
        post_conv = post.validate_date_correction(
            input_ctx=input_ctx,
            detection_result={"formatAnalysis": analysis},
            converted_rows=convertedRows,
        )
        audit.log_post_validation(
            passed=post_conv.passed,
            violation_count=len(post_conv.violations),
            warning_count=len(post_conv.warnings),
            metrics=post_conv.metrics,
        )
        audit.log_violations(post_conv.violations)
        for w in post_conv.warnings:
            audit.log_warning(w)

        if not post_conv.passed:
            raise GuardrailViolationError(post_conv)

        # Hallucination: all fields except datePosted must be unchanged row-by-row
        hall_result = validate_date_issue_transaction_integrity(
            rows, convertedRows, originalFieldnames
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
            post_violations=post_conv.violations,
            post_warnings=post_conv.warnings,
            hallucination_result=hall_result,
            overall_confidence=1.0,
        )

        # Build output fieldnames — insert originalDatePosted after datePosted
        outputFieldnames = list(originalFieldnames)
        if (
            "originalDatePosted" not in outputFieldnames
            and "datePosted" in outputFieldnames
        ):
            idx = outputFieldnames.index("datePosted")
            outputFieldnames.insert(idx + 1, "originalDatePosted")

        if outputS3Uri and outputS3Uri.strip():
            outBucket, outKey = _parseS3Url(outputS3Uri.strip())
        else:
            outBucket = inBucket
            outKey    = _autoOutputKey(inKey)

        with _trackLatency(f"{METRIC_PREFIX}/S3/WriteCSV"):
            finalUri = _writeCsvToS3(outBucket, outKey, convertedRows, outputFieldnames)

        _recordEvent("DateConversionCompleted", {
            "inputS3URI":     inputS3Uri,
            "outputS3URI":    finalUri,
            "dateFormat":     determinedFormat,
            "totalRows":      len(convertedRows),
            "convertedCount": convertedCount,
        })

        result.update({
            "outputS3Uri":        finalUri,
            "outputFieldnames":   outputFieldnames,
            "totalRowsConverted": len(convertedRows),
            "convertedCount":     convertedCount,
            "guardrails":         guardrails_payload,
        })

    else:
        # Ambiguous or error — no output written (no row-level hallucination check)
        result["guardrails"] = build_guardrails_envelope(
            post_violations=post_result.violations,
            post_warnings=post_result.warnings,
            hallucination_result=ValidationResult(
                passed=True,
                violations=[],
                warnings=[],
                metrics={"skipped": True, "reason": "no_deterministic_conversion"},
            ),
            overall_confidence=1.0,
        )

    return result


# ── Lambda entrypoint ──────────────────────────────────────────────────────────

def lambda_handler(event, context):
    """
    Step Function input schema
    ──────────────────────────
    Required : "inputS3URI"
    Optional : "outputS3URI", "region"

    Output — deterministic:
    {
      "formatAnalysis":      {"status": "deterministic", "dateFormat": "DD/MM/YYYY"},
      "outputS3Uri":         "s3://...",
      "outputFieldnames":    ["datePosted", "originalDatePosted", ...],
      "totalRowsConverted":  100,
      "convertedCount":      100,
      "totalDatesAnalyzed":  50,
      "detectionMetrics":    {"inputTokens": ..., "outputTokens": ..., "latencyMs": ...},
      "promptVersion":       "v1.0",
      "promptFingerprint":   "md5hex",
      "guardrails":          {"violations": [], "warnings": []},
      "overallMetrics":      {"endpointLatencyMs": ..., "requestId": "..."}
    }

    Output — ambiguous:
    {
      "formatAnalysis": {"status": "ambiguous", "dateFormats": ["DD/MM/YYYY", "MM/DD/YYYY"]},
      ...no outputS3Uri...
    }

    Output — error:
    {
      "formatAnalysis": {"status": "error", "message": "...", "invalidDates": [...]},
      ...
    }
    """
    handlerStart = time.time()
    audit        = create_logger("date_correction", event, context)

    inputS3Uri  = event.get("inputS3URI",  "").strip()
    outputS3Uri = event.get("outputS3URI", "").strip() or None
    region      = event.get("region",      "").strip() or DEFAULT_REGION

    if not inputS3Uri:
        raise ValueError("Missing required event field: inputS3URI")

    audit.log_start(inputS3Uri, outputS3Uri=outputS3Uri, region=region)

    loader: Optional[PromptLoader] = None
    try:
        # Load versioned prompt from S3
        loader       = PromptLoader(region=region)
        systemPrompt = loader.compose("date_correction")
        fingerprint  = loader.fingerprint("date_correction")
        audit.log_prompt_loaded(
            template_name="date_correction",
            version=loader.version,
            fingerprint=fingerprint,
            char_count=len(systemPrompt),
        )

        result = _handleDateFormatDetection(
            inputS3Uri, outputS3Uri, region, systemPrompt, audit
        )

    except Exception as e:
        audit.log_error(e, stage="lambda_handler")
        raise

    latencyMs = (time.time() - handlerStart) * 1000

    result["promptVersion"]     = loader.version if loader else "unknown"
    result["promptFingerprint"] = fingerprint if loader else "unknown"
    result["overallMetrics"]    = {
        "endpointLatencyMs": round(latencyMs, 2),
        "requestId":         getattr(context, "aws_request_id", "unknown"),
    }

    audit.log_end(
        output_uri=result.get("outputS3Uri"),
        success=True,
        metrics={
            "status":    result.get("formatAnalysis", {}).get("status"),
            "latencyMs": latencyMs,
        },
    )

    _recordEvent("LambdaCompleted", {
        "requestId": getattr(context, "aws_request_id", "unknown"),
        "latencyMs": latencyMs,
        "status":    result.get("formatAnalysis", {}).get("status"),
    })

    return result


if NEW_RELIC_AVAILABLE and hasattr(newrelic.agent, "lambda_handler"):
    lambda_handler = newrelic.agent.lambda_handler()(lambda_handler)