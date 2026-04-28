"""
AWS Lambda — PDF to CSV Conversion
Extracts transaction data from PDF files and converts to CSV format.

Changes from original:
  - Loads prompt from S3 via PromptLoader (PROMPT_BUCKET / PROMPT_VERSION env vars)
  - Pre-processing validation via PreProcessor (injection scan on extracted text)
  - Post-processing validation via PostProcessor (CSV format, computed column guard,
    hallucination detection for invented rows/columns)
  - Full audit logging via AuditLogger
  - Confidence scoring surfaced in response (parsed from metadata comment)
  - GuardrailViolationError raised on policy breach

Required event fields : inputS3URI
Optional event fields : outputS3URI, region (default: eu-west-1)

Extraction Logic:
1. Download PDF from S3
2. Path 1 — pdfplumber direct text extraction (if text is transaction-rich)
3. Path 2 — Amazon Textract OCR (fallback for scanned / image-only PDFs)
4. Send extracted text to Bedrock with guardrail-enforced system prompt
5. Validate CSV output against guardrail rules
6. Upload resulting CSV to S3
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
from decimal import Decimal
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import boto3
from botocore.exceptions import ClientError

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False

# ── Guardrail modules ──────────────────────────────────────────────────────────
from prompt_loader import PromptLoader
from guardrails    import ViolationCode, make_violation
from validators    import (PreProcessor, PostProcessor, GuardrailViolationError,
                           ValidationResult)
from audit_logger  import AuditLogger, create_logger
from hallucination_guard import (
    build_guardrails_envelope,
    validate_pdf_transactions_grounded,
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

METRIC_PREFIX            = "Custom/PDFtoCSV/Lambda"

# OCR timeout — override via env var for large/slow documents
OCR_TIMEOUT_SECONDS      = int(os.getenv("OCR_TIMEOUT_SECONDS", "300"))

RETRYABLE_CODES = {
    "ThrottlingException",
    "ServiceUnavailableException",
    "InternalServerException",
    "ModelTimeoutException",
}

# Thresholds for deciding whether direct text extraction is sufficient
_MIN_DATE_COUNT        = 3
_MIN_AMOUNT_COUNT      = 5
_MIN_KEYWORD_COUNT     = 3
_MIN_DATA_ROWS         = 10
_MIN_INDICATOR_SCORE   = 4   # sum of weighted indicator hits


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
    base, _, _ext  = inputKey.rpartition(".")
    if not base:
        base       = inputKey
    return f"{base}_converted_{ts}.csv"


def _downloadFromS3(bucket: str, key: str) -> bytes:
    return boto3.client("s3").get_object(Bucket=bucket, Key=key)["Body"].read()


def _uploadToS3(bucket: str, key: str, content: str) -> str:
    boto3.client("s3").put_object(
        Bucket=bucket, Key=key,
        Body=content.encode("utf-8"),
        ContentType="text/csv",
    )
    return f"s3://{bucket}/{key}"


# ── PDF text extraction — direct ───────────────────────────────────────────────

def _extractTextDirect(pdfBytes: bytes) -> Tuple[str, Dict[str, Any]]:
    if not PDFPLUMBER_AVAILABLE:
        raise ImportError("pdfplumber not installed")

    extractedText = ""
    pageCount     = 0

    with _trackLatency(f"{METRIC_PREFIX}/TextExtraction/Direct"):
        with pdfplumber.open(io.BytesIO(pdfBytes)) as pdf:
            pageCount = len(pdf.pages)
            for page in pdf.pages:
                extractedText += (page.extract_text() or "") + "\n\n"

    extractedText = extractedText.strip()
    metadata      = {
        "pageCount": pageCount,
        "textLength": len(extractedText),
        "wordCount":  len(extractedText.split()),
    }
    _recordEvent("DirectTextExtraction", metadata)
    return extractedText, metadata


def _isTextSufficient(text: str) -> bool:
    """
    Heuristic: is the extracted text rich enough with transaction data
    that we can skip OCR?
    """
    if len(text.strip()) < 50 or len(text.split()) < 10:
        return False

    score = 0

    date_count = sum(
        len(re.findall(p, text))
        for p in [
            r'\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b',
            r'\b\d{4}[/-]\d{1,2}[/-]\d{1,2}\b',
            r'\b\d{1,2}\.\d{1,2}\.\d{2,4}\b',
        ]
    )
    if date_count >= _MIN_DATE_COUNT:
        score += 2

    amount_count = sum(
        len(re.findall(p, text))
        for p in [r'[£$€]\s*\d+[,.]?\d*\.?\d{2}', r'\d+[,.]\d{2}\b']
    )
    if amount_count >= _MIN_AMOUNT_COUNT:
        score += 2

    keywords      = ['balance', 'debit', 'credit', 'payment', 'deposit',
                     'withdrawal', 'transaction', 'reference', 'total']
    keyword_count = sum(1 for kw in keywords if kw in text.lower())
    if keyword_count >= _MIN_KEYWORD_COUNT:
        score += 1

    data_rows = sum(1 for line in text.split('\n') if re.search(r'\d', line.strip()))
    if data_rows >= _MIN_DATA_ROWS:
        score += 1

    _recordMetric(f"{METRIC_PREFIX}/TextExtraction/IndicatorScore", score)
    return score >= _MIN_INDICATOR_SCORE


# ── PDF text extraction — OCR (Textract) ───────────────────────────────────────

def _extractTextOCR(pdfBytes: bytes, region: str) -> Tuple[str, Dict[str, Any]]:
    """
    Upload PDF to a temp S3 location, run Textract async text detection,
    collect all LINE blocks, clean up temp file.
    """
    textract    = boto3.client("textract", region_name=region)
    s3_client   = boto3.client("s3",       region_name=region)
    tempBucket  = os.getenv("TEMP_BUCKET", "temp-transactionimport-ai-data")
    tempKey     = f"temp/textract-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}.pdf"

    extractedText = ""
    pageCount     = 0

    with _trackLatency(f"{METRIC_PREFIX}/OCRExtraction/Total"):
        try:
            # Upload to temp location
            with _trackLatency(f"{METRIC_PREFIX}/OCRExtraction/S3Upload"):
                s3_client.put_object(
                    Bucket=tempBucket, Key=tempKey,
                    Body=pdfBytes, ContentType="application/pdf",
                )

            # Start async Textract job
            with _trackLatency(f"{METRIC_PREFIX}/OCRExtraction/TextractJob"):
                response = textract.start_document_text_detection(
                    DocumentLocation={"S3Object": {"Bucket": tempBucket, "Name": tempKey}}
                )
                job_id = response["JobId"]

                # Poll until done (max configurable timeout)
                maxWait  = OCR_TIMEOUT_SECONDS
                interval = 2
                elapsed  = 0

                while elapsed < maxWait:
                    time.sleep(interval)
                    elapsed += interval
                    result   = textract.get_document_text_detection(JobId=job_id)
                    status   = result["JobStatus"]

                    if status == "SUCCEEDED":
                        pageCount = result.get("DocumentMetadata", {}).get("Pages", 0)

                        for block in result.get("Blocks", []):
                            if block["BlockType"] == "LINE":
                                extractedText += block.get("Text", "") + "\n"

                        nextToken = result.get("NextToken")
                        while nextToken:
                            result = textract.get_document_text_detection(
                                JobId=job_id, NextToken=nextToken
                            )
                            for block in result.get("Blocks", []):
                                if block["BlockType"] == "LINE":
                                    extractedText += block.get("Text", "") + "\n"
                            nextToken = result.get("NextToken")
                        break

                    elif status in {"FAILED", "PARTIAL_SUCCESS"}:
                        raise RuntimeError(f"Textract job failed: {status}")

                if elapsed >= maxWait:
                    raise TimeoutError("Textract job timed out after 5 minutes")

        finally:
            try:
                s3_client.delete_object(Bucket=tempBucket, Key=tempKey)
            except Exception:
                pass

    textractCostUsd = round((pageCount / 1000.0) * 1.50, 4)
    metadata = {
        "pageCount":       pageCount,
        "textLength":      len(extractedText),
        "wordCount":       len(extractedText.split()),
        "textractCostUsd": textractCostUsd,
    }
    _recordEvent("OCRTextExtraction", metadata)
    _recordMetric(f"{METRIC_PREFIX}/OCRExtraction/TextractCost", textractCostUsd)
    return extractedText.strip(), metadata


# ── Bedrock call ───────────────────────────────────────────────────────────────

def _callBedrock(
    systemPrompt: str,
    userPrompt: str,
    region: str,
    audit: AuditLogger,
    maxTokens: int = 16384,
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


# ── CSV cleaning and metadata extraction ───────────────────────────────────────

def _cleanCsvOutput(raw: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    """
    Strip markdown fences and extract the optional trailing metadata comment.

    The prompt instructs the model to append:
      // EXTRACTION_METADATA: {"rowsExtracted": N, ...}

    Returns (cleanCsvContent, extractionMetadata | None).
    """
    # Remove markdown fences
    cleaned = re.sub(r"```csv\s*", "", raw)
    cleaned = re.sub(r"```\s*",    "", cleaned).strip()

    # Extract and remove trailing metadata comment
    extractionMetadata: Optional[Dict[str, Any]] = None
    metaMatch = re.search(
        r"//\s*EXTRACTION_METADATA:\s*(\{.*?\})\s*$", cleaned, re.DOTALL
    )
    if metaMatch:
        try:
            extractionMetadata = json.loads(metaMatch.group(1))
        except Exception:
            pass
        cleaned = cleaned[: metaMatch.start()].rstrip()

    return cleaned, extractionMetadata


# ── Balance validation ─────────────────────────────────────────────────────────

def _parseAmount(amount_str: str) -> Optional[Decimal]:
    if not amount_str or amount_str.strip() in ("", "-"):
        return None
    cleaned = re.sub(r"[£$€,\s]", "", amount_str.strip())
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    try:
        return Decimal(cleaned)
    except Exception:
        return None


def _validateCsvBalances(csvContent: str) -> Dict[str, Any]:
    """
    Internal consistency check: verify that credits − debits ≈ closing − opening balance.
    Returns a validation summary dict.
    """
    reader  = csv.DictReader(io.StringIO(csvContent))
    rows    = list(reader)
    headers = list(reader.fieldnames or [])

    if not rows:
        return {"valid": False, "checks": {}, "summary": {}}

    # Detect columns
    debit_col = credit_col = amount_col = balance_col = description_col = None
    for h in headers:
        hl = h.lower()
        if any(x in hl for x in ["description", "transaction", "narrative"]):
            description_col = description_col or h
        elif "amount" in hl and "balance" not in hl:
            amount_col      = amount_col or h
        elif any(x in hl for x in ["debit", "out", "withdrawal"]):
            debit_col       = debit_col or h
        elif any(x in hl for x in ["credit", "in", "deposit"]):
            credit_col      = credit_col or h
        elif "balance" in hl:
            balance_col     = balance_col or h

    totalCredits    = Decimal("0")
    totalDebits     = Decimal("0")
    openingBalance  = None
    closingBalance  = None
    transactionCount = 0

    for row in rows:
        desc = (row.get(description_col, "") or "") if description_col else ""
        if "opening balance" in desc.lower():
            if balance_col:
                openingBalance = _parseAmount(row.get(balance_col, ""))
            continue
        if any(x in desc.lower() for x in ["closing", "final", "end balance"]):
            if balance_col:
                closingBalance = _parseAmount(row.get(balance_col, ""))
            continue

        transactionCount += 1
        if debit_col and credit_col:
            d = _parseAmount(row.get(debit_col,  ""))
            c = _parseAmount(row.get(credit_col, ""))
            if d:
                totalDebits  += d
            if c:
                totalCredits += c
        elif amount_col:
            amt = _parseAmount(row.get(amount_col, ""))
            if amt:
                if amt > 0:
                    totalCredits += amt
                else:
                    totalDebits  += abs(amt)

    # Last non-summary row balance as closing if not found explicitly
    if balance_col and not closingBalance:
        for row in reversed(rows):
            desc = (row.get(description_col, "") or "") if description_col else ""
            if "opening" not in desc.lower():
                closingBalance = _parseAmount(row.get(balance_col, ""))
                if closingBalance:
                    break

    tolerance       = Decimal("0.02")
    calculatedClose = (openingBalance or Decimal("0")) + totalCredits - totalDebits
    balanceOk       = True
    if openingBalance and closingBalance:
        balanceOk = abs(closingBalance - calculatedClose) <= tolerance

    checks = {
        "balance_check": {
            "passed":  balanceOk,
            "message": "Balance verified" if balanceOk else "Balance mismatch",
        },
        "completeness": {
            "passed":  transactionCount > 0,
            "message": f"{transactionCount} transactions extracted",
        },
    }

    return {
        "valid":   all(c["passed"] for c in checks.values()),
        "checks":  checks,
        "summary": {
            "totalCredits":     float(totalCredits),
            "totalDebits":      float(totalDebits),
            "transactionCount": transactionCount,
            "openingBalance":   float(openingBalance) if openingBalance else None,
            "closingBalance":   float(closingBalance) if closingBalance else None,
        },
    }


# ── Bedrock CSV conversion ─────────────────────────────────────────────────────

def _convertToCSV(
    extractedText: str,
    systemPrompt: str,
    region: str,
    audit: AuditLogger,
) -> Tuple[str, Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Ask Bedrock to structure extracted PDF text as CSV.
    Returns (csvContent, conversionMetrics, extractionMetadata).
    """
    userPrompt = (
        f"Extract transaction data from the following text and convert to CSV format.\n\n"
        f"Text:\n{extractedText}"
    )

    raw, usage, bedrockMetrics = _callBedrock(
        systemPrompt, userPrompt, region, audit, maxTokens=16384
    )

    csvContent, extractionMetadata = _cleanCsvOutput(raw)

    if not csvContent or "\n" not in csvContent:
        raise ValueError("LLM did not return valid CSV content")

    conversionMetrics = {
        "inputTokens":      usage["inputTokens"],
        "outputTokens":     usage["outputTokens"],
        "totalTokens":      usage["totalTokens"],
        "estimatedCostUsd": _estimatePriceUsd(usage["inputTokens"], usage["outputTokens"]),
        "latencyMs":        bedrockMetrics["latencyMs"],
    }

    _recordEvent("CSVConversion", {
        "inputTokens":  usage["inputTokens"],
        "outputTokens": usage["outputTokens"],
        "latencyMs":    bedrockMetrics["latencyMs"],
        "csvLines":     len(csvContent.split("\n")),
    })

    return csvContent, conversionMetrics, extractionMetadata


# ── Main pipeline ──────────────────────────────────────────────────────────────

def _handlePDFtoCSV(
    inputS3Uri: str,
    outputS3Uri: Optional[str],
    region: str,
    systemPrompt: str,
    audit: AuditLogger,
) -> Dict[str, Any]:
    pre  = PreProcessor()
    post = PostProcessor()

    # Step 1 — Download PDF
    inBucket, inKey = _parseS3Url(inputS3Uri)
    with _trackLatency(f"{METRIC_PREFIX}/S3/Download"):
        pdfBytes = _downloadFromS3(inBucket, inKey)
    _recordMetric(f"{METRIC_PREFIX}/PDF/SizeBytes", len(pdfBytes))

    # Step 2 — Text extraction (direct → OCR fallback)
    extractionMethod    = "direct"
    extractedText       = ""
    extractionMetadata: Dict[str, Any] = {}

    try:
        with _trackLatency(f"{METRIC_PREFIX}/Extraction/DirectAttempt"):
            extractedText, extractionMetadata = _extractTextDirect(pdfBytes)

        if not _isTextSufficient(extractedText):
            _recordEvent("DirectExtractionInsufficient", extractionMetadata)
            extractionMethod = "ocr"
            extractedText    = ""
    except Exception as e:
        audit.log_error(e, stage="direct_extraction")
        extractionMethod = "ocr"
        extractedText    = ""

    if extractionMethod == "ocr":
        with _trackLatency(f"{METRIC_PREFIX}/Extraction/OCRAttempt"):
            extractedText, extractionMetadata = _extractTextOCR(pdfBytes, region)

    if not extractedText:
        raise ValueError("No text could be extracted from the PDF")

    # Step 3 — Malicious scan on extracted text (both text-layer and OCR text)
    mal_result = pre.scan_malicious_file(extractedText)
    if not mal_result.passed:
        # Upgrade to MA_002 (text layer) or MA_003 (OCR layer)
        code = ViolationCode.MA_003 if extractionMethod == "ocr" else ViolationCode.MA_002
        from guardrails import make_violation as _mv, RULES
        upgraded = [
            _mv(code,
                v.detail.replace("MA_001", code),
                v.context)
            for v in mal_result.violations
        ]
        upgraded_result = ValidationResult(passed=False, violations=upgraded)
        audit.log_pre_validation(passed=False, row_count=0, injection_flags=[])
        audit.log_violations(upgraded)
        raise GuardrailViolationError(upgraded_result)

    audit.log_pre_validation(passed=True, row_count=0, injection_flags=[])

    # Step 4 — No-transaction early check: if text is too short/bare, fail fast
    # (avoids wasting Bedrock tokens on clearly empty documents)
    text_lines = [l.strip() for l in extractedText.split("\n") if l.strip()]
    if len(text_lines) < 3:
        from validators import ValidationResult as _VR
        empty_result = _VR(passed=False, violations=[
            make_violation(
                ViolationCode.BA_002,
                "PDF contains insufficient text — no transactions expected.",
                {"lineCount": len(text_lines)},
            )
        ])
        raise GuardrailViolationError(empty_result)

    # Step 5 — Convert to CSV via Bedrock
    with _trackLatency(f"{METRIC_PREFIX}/Conversion/BedrockCSV"):
        csvContent, conversionMetrics, aiExtractionMetadata = _convertToCSV(
            extractedText, systemPrompt, region, audit
        )

    # Step 6 — Post-processing validation (BA_002, CS_004, OF_001, MA_002, BA_001)
    post_result = post.validate_pdf_extraction(
        csv_content=csvContent,
        extracted_text=extractedText,
        expected_min_rows=1,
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

    overallConfidence = float(
        (aiExtractionMetadata or {}).get("overallConfidence", 1.0)
    )

    # Hallucination: transaction amounts must appear in extracted PDF text
    dict_reader = csv.DictReader(io.StringIO(csvContent))
    data_rows: List[Dict] = list(dict_reader)
    columnHeaders: List[str] = list(dict_reader.fieldnames or [])

    hall_result = validate_pdf_transactions_grounded(
        extractedText, data_rows, columnHeaders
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
        overall_confidence=overallConfidence,
    )

    rowCount = len(data_rows)
    columnCount = len(columnHeaders)

    audit.log_pdf_extraction(
        extraction_method=extractionMethod,
        row_count=rowCount,
        column_count=columnCount,
        confidence=overallConfidence,
        page_count=extractionMetadata.get("pageCount"),
    )

    # Step 7 — Upload output CSV
    if outputS3Uri and outputS3Uri.strip():
        outBucket, outKey = _parseS3Url(outputS3Uri.strip())
    else:
        outBucket = inBucket
        outKey    = _autoOutputKey(inKey)

    with _trackLatency(f"{METRIC_PREFIX}/S3/Upload"):
        finalUri = _uploadToS3(outBucket, outKey, csvContent)

    _recordEvent("PDFtoCSVCompleted", {
        "inputS3URI":       inputS3Uri,
        "outputS3URI":      finalUri,
        "extractionMethod": extractionMethod,
        "rowCount":         rowCount,
        "columnCount":      columnCount,
    })

    return {
        "outputS3Uri":        finalUri,
        "extractionMethod":   extractionMethod,
        "extractionMetadata": extractionMetadata,
        "conversionMetrics":  conversionMetrics,
        "csvMetadata": {
            "rowCount":    rowCount,
            "columnCount": columnCount,
            "columns":     columnHeaders,
        },
        "overallConfidence": overallConfidence,
        "guardrails":        guardrails_payload,
    }


# ── Lambda entrypoint ──────────────────────────────────────────────────────────

def lambda_handler(event, context):
    """
    Step Function input schema
    ──────────────────────────
    Required : "inputS3URI"   (must end with .pdf)
    Optional : "outputS3URI", "region"

    Output schema:
    {
      "outputS3Uri":       "s3://bucket/path/file_converted_20260304T143055Z.csv",
      "extractionMethod":  "direct" | "ocr",
      "extractionMetadata": {
        "pageCount": 5,
        "textLength": 12345,
        "wordCount": 2000,
        "textractCostUsd": 0.0075    // only for ocr
      },
      "conversionMetrics": {
        "inputTokens": 3000,
        "outputTokens": 1500,
        "totalTokens": 4500,
        "estimatedCostUsd": 0.0015,
        "latencyMs": 2345.67
      },
      "csvMetadata": {
        "rowCount": 42,
        "columnCount": 8,
        "columns": ["date", "description", "amount", ...]
      },
      "validation": {
        "valid": true,
        "checks": {"balance_check": {...}, "completeness": {...}},
        "summary": {"totalCredits": ..., "totalDebits": ..., ...}
      },
      "overallConfidence": 0.95,
      "promptVersion":     "v1.0",
      "promptFingerprint": "md5hex",
      "guardrails":        {"violations": [], "warnings": []},
      "overallMetrics":    {"endpointLatencyMs": ..., "requestId": "..."}
    }
    """
    handlerStart = time.time()
    audit        = create_logger("pdf_to_csv", event, context)

    inputS3Uri  = event.get("inputS3URI",  "").strip()
    outputS3Uri = event.get("outputS3URI", "").strip() or None
    region      = event.get("region",      "").strip() or DEFAULT_REGION

    if not inputS3Uri:
        raise ValueError("Missing required event field: inputS3URI")
    if not inputS3Uri.lower().endswith(".pdf"):
        raise ValueError(f"Input file must be a PDF, got: {inputS3Uri}")

    audit.log_start(inputS3Uri, outputS3Uri=outputS3Uri, region=region)

    loader: Optional[PromptLoader] = None
    try:
        # Load versioned prompt from S3
        loader       = PromptLoader(region=region)
        systemPrompt = loader.compose("pdf_to_csv")
        fingerprint  = loader.fingerprint("pdf_to_csv")
        audit.log_prompt_loaded(
            template_name="pdf_to_csv",
            version=loader.version,
            fingerprint=fingerprint,
            char_count=len(systemPrompt),
        )

        result = _handlePDFtoCSV(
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
            "extractionMethod": result.get("extractionMethod"),
            "rowCount":         result.get("csvMetadata", {}).get("rowCount"),
            "latencyMs":        latencyMs,
        },
    )

    _recordEvent("LambdaCompleted", {
        "requestId":        getattr(context, "aws_request_id", "unknown"),
        "latencyMs":        latencyMs,
        "extractionMethod": result.get("extractionMethod"),
        "rowCount":         result.get("csvMetadata", {}).get("rowCount"),
    })

    return result


if NEW_RELIC_AVAILABLE and hasattr(newrelic.agent, "lambda_handler"):
    lambda_handler = newrelic.agent.lambda_handler()(lambda_handler)