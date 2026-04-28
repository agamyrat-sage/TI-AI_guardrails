"""
Structured audit logging for Transaction Import AI pipeline.

Emits JSON-structured log records to stdout (CloudWatch) and optionally
to New Relic custom events.

Every AI decision, correction, guardrail check, and violation is recorded
with a consistent schema for querying and retention.

Usage:
  from audit_logger import AuditLogger

  logger = AuditLogger(module="column_mapping", request_id="abc-123")
  logger.log_ai_decision(
      action="map_column",
      input={"header": "Date"},
      output={"target": "datePosted", "confidence": 0.97},
  )
  logger.log_validation_result(result)
  logger.log_violation(violation)
"""

from __future__ import annotations

import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from guardrails import Severity, Violation, ViolationCode

# ── CloudWatch / stdout structured logger ─────────────────────────────────────

_cloudwatch_logger = logging.getLogger("audit")
_cloudwatch_logger.setLevel(logging.INFO)

# ── New Relic integration (graceful no-op) ────────────────────────────────────

try:
    import newrelic.agent
    _NR_AVAILABLE = True
except ImportError:
    _NR_AVAILABLE = False

    class newrelic:  # noqa
        class agent:
            @staticmethod
            def record_custom_event(*a, **k): pass
            @staticmethod
            def record_custom_metric(*a, **k): pass
            @staticmethod
            def add_custom_attribute(*a, **k): pass


# ── Audit Event Types ──────────────────────────────────────────────────────────

class AuditEventType:
    # Lifecycle
    LAMBDA_START           = "LambdaStart"
    LAMBDA_END             = "LambdaEnd"
    LAMBDA_ERROR           = "LambdaError"

    # Pre-processing
    PRE_VALIDATION_START   = "PreValidationStart"
    PRE_VALIDATION_PASS    = "PreValidationPass"
    PRE_VALIDATION_FAIL    = "PreValidationFail"

    # AI interaction
    PROMPT_LOADED          = "PromptLoaded"
    BEDROCK_REQUEST        = "BedrockRequest"
    BEDROCK_RESPONSE       = "BedrockResponse"
    BEDROCK_RETRY          = "BedrockRetry"
    AI_DECISION            = "AIDecision"

    # Post-processing
    POST_VALIDATION_START  = "PostValidationStart"
    POST_VALIDATION_PASS   = "PostValidationPass"
    POST_VALIDATION_FAIL   = "PostValidationFail"

    # Guardrail events
    GUARDRAIL_VIOLATION    = "GuardrailViolation"
    GUARDRAIL_WARNING      = "GuardrailWarning"
    INJECTION_DETECTED     = "InjectionDetected"
    AMBIGUITY_DETECTED     = "AmbiguityDetected"

    # Module-specific
    COLUMN_MAPPED          = "ColumnMapped"
    DATE_FORMAT_DETECTED   = "DateFormatDetected"
    DATE_CONVERTED         = "DateConverted"
    PDF_EXTRACTED          = "PDFExtracted"
    CSV_WRITTEN            = "CSVWritten"


# ── Audit Logger ──────────────────────────────────────────────────────────────

class AuditLogger:
    """
    Emits structured audit log records to CloudWatch (stdout) and New Relic.

    Parameters
    ----------
    module : str
        Name of the Lambda module (e.g. "column_mapping", "date_correction").
    request_id : str
        Lambda request / Step Functions execution ID.
    function_name : str, optional
        Lambda function name.
    execution_id : str, optional
        Step Functions execution ID if available.
    """

    def __init__(
        self,
        module: str,
        request_id: str,
        function_name: Optional[str] = None,
        execution_id: Optional[str]  = None,
    ) -> None:
        self.module         = module
        self.request_id     = request_id
        self.function_name  = function_name or os.environ.get("AWS_LAMBDA_FUNCTION_NAME", "unknown")
        self.execution_id   = execution_id
        self._start_time    = time.time()
        self._event_seq     = 0

    # ── Core emit ─────────────────────────────────────────────────────────────

    def emit(
        self,
        event_type: str,
        payload: Dict[str, Any],
        level: str = "INFO",
    ) -> None:
        """
        Emit a structured audit record.

        Records are emitted to:
          1. CloudWatch via stdout (as JSON lines)
          2. New Relic custom events (if available)
        """
        self._event_seq += 1
        record = {
            "auditVersion":    "1.0",
            "eventType":       event_type,
            "module":          self.module,
            "requestId":       self.request_id,
            "functionName":    self.function_name,
            "executionId":     self.execution_id,
            "timestamp":       datetime.now(timezone.utc).isoformat(),
            "elapsedMs":       round((time.time() - self._start_time) * 1000, 2),
            "seq":             self._event_seq,
            **payload,
        }

        # CloudWatch (stdout)
        log_fn = getattr(_cloudwatch_logger, level.lower(), _cloudwatch_logger.info)
        log_fn(json.dumps(record, default=str))

        # New Relic custom event (trim to scalar fields — NR limit is 255 chars per attr)
        if _NR_AVAILABLE:
            nr_attrs = {
                k: (str(v)[:255] if isinstance(v, (dict, list)) else v)
                for k, v in record.items()
                if v is not None
            }
            newrelic.agent.record_custom_event(f"TI_{event_type}", nr_attrs)

    # ── Lifecycle ─────────────────────────────────────────────────────────────

    def log_start(self, input_uri: str, **extra: Any) -> None:
        self.emit(AuditEventType.LAMBDA_START, {
            "inputS3URI": input_uri,
            **extra,
        })

    def log_end(
        self,
        output_uri: Optional[str],
        success: bool,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.emit(AuditEventType.LAMBDA_END, {
            "outputS3URI": output_uri,
            "success":     success,
            "metrics":     metrics or {},
        }, level="INFO" if success else "ERROR")

    def log_error(self, error: Exception, stage: str, **extra: Any) -> None:
        self.emit(AuditEventType.LAMBDA_ERROR, {
            "stage":      stage,
            "errorType":  type(error).__name__,
            "errorMsg":   str(error)[:500],
            **extra,
        }, level="ERROR")
        if _NR_AVAILABLE:
            newrelic.agent.record_exception(error)

    # ── Prompt ────────────────────────────────────────────────────────────────

    def log_prompt_loaded(
        self,
        template_name: str,
        version: str,
        fingerprint: str,
        char_count: int,
    ) -> None:
        self.emit(AuditEventType.PROMPT_LOADED, {
            "templateName": template_name,
            "version":      version,
            "fingerprint":  fingerprint,
            "charCount":    char_count,
        })

    # ── Bedrock ───────────────────────────────────────────────────────────────

    def log_bedrock_request(
        self,
        model_id: str,
        prompt_chars: int,
        attempt: int = 1,
    ) -> None:
        self.emit(AuditEventType.BEDROCK_REQUEST, {
            "modelId":     model_id,
            "promptChars": prompt_chars,
            "attempt":     attempt,
        })

    def log_bedrock_response(
        self,
        model_id: str,
        input_tokens: int,
        output_tokens: int,
        latency_ms: float,
        estimated_cost_usd: float,
        attempt: int = 1,
        retry_count: int = 0,
    ) -> None:
        self.emit(AuditEventType.BEDROCK_RESPONSE, {
            "modelId":          model_id,
            "inputTokens":      input_tokens,
            "outputTokens":     output_tokens,
            "latencyMs":        latency_ms,
            "estimatedCostUsd": estimated_cost_usd,
            "attempt":          attempt,
            "retryCount":       retry_count,
        })
        if _NR_AVAILABLE:
            newrelic.agent.record_custom_metric("Custom/TI/Bedrock/InputTokens",  input_tokens)
            newrelic.agent.record_custom_metric("Custom/TI/Bedrock/OutputTokens", output_tokens)
            newrelic.agent.record_custom_metric("Custom/TI/Bedrock/CostUSD",      estimated_cost_usd)

    def log_bedrock_retry(
        self, attempt: int, error_code: str, delay_seconds: float
    ) -> None:
        self.emit(AuditEventType.BEDROCK_RETRY, {
            "attempt":      attempt,
            "errorCode":    error_code,
            "delaySeconds": delay_seconds,
        }, level="WARNING")

    # ── Validation ────────────────────────────────────────────────────────────

    def log_pre_validation(self, passed: bool, row_count: int, injection_flags: List[str]) -> None:
        event_type = (
            AuditEventType.PRE_VALIDATION_PASS if passed
            else AuditEventType.PRE_VALIDATION_FAIL
        )
        self.emit(event_type, {
            "passed":         passed,
            "rowCount":       row_count,
            "injectionFlags": injection_flags,
        }, level="INFO" if passed else "ERROR")

    def log_post_validation(
        self,
        passed: bool,
        violation_count: int,
        warning_count: int,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> None:
        event_type = (
            AuditEventType.POST_VALIDATION_PASS if passed
            else AuditEventType.POST_VALIDATION_FAIL
        )
        self.emit(event_type, {
            "passed":         passed,
            "violationCount": violation_count,
            "warningCount":   warning_count,
            "metrics":        metrics or {},
        }, level="INFO" if passed else "ERROR")
        if _NR_AVAILABLE:
            newrelic.agent.record_custom_metric(
                "Custom/TI/Guardrail/ViolationCount", violation_count
            )

    # ── Guardrail events ──────────────────────────────────────────────────────

    def log_violation(self, violation: Violation) -> None:
        level = "ERROR" if violation.severity in (Severity.CRITICAL, Severity.HIGH) else "WARNING"
        self.emit(AuditEventType.GUARDRAIL_VIOLATION, {
            "violationCode":    violation.code.value,
            "severity":         violation.severity.value,
            "category":         violation.rule.category.value,
            "description":      violation.rule.description,
            "detail":           violation.detail,
            "halts":            violation.halts,
            "context":          violation.context,
        }, level=level)

    def log_violations(self, violations: List[Violation]) -> None:
        for v in violations:
            self.log_violation(v)

    def log_warning(self, violation: Violation) -> None:
        self.emit(AuditEventType.GUARDRAIL_WARNING, {
            "violationCode": violation.code.value,
            "severity":      violation.severity.value,
            "detail":        violation.detail,
        }, level="WARNING")

    # ── AI Decision Events ────────────────────────────────────────────────────

    def log_column_mapping(
        self,
        source_header: str,
        target: str,
        confidence: float,
        reasoning: Optional[str] = None,
    ) -> None:
        self.emit(AuditEventType.COLUMN_MAPPED, {
            "sourceHeader": source_header,
            "target":       target,
            "confidence":   confidence,
            "reasoning":    reasoning,
        })

    def log_date_format_detected(
        self,
        status: str,
        date_format: Optional[str],
        ambiguous_formats: Optional[List[str]],
        total_dates: int,
    ) -> None:
        self.emit(AuditEventType.DATE_FORMAT_DETECTED, {
            "status":           status,
            "dateFormat":       date_format,
            "ambiguousFormats": ambiguous_formats,
            "totalDates":       total_dates,
        })

    def log_pdf_extraction(
        self,
        extraction_method: str,
        row_count: int,
        column_count: int,
        confidence: float,
        page_count: Optional[int] = None,
    ) -> None:
        self.emit(AuditEventType.PDF_EXTRACTED, {
            "extractionMethod": extraction_method,
            "rowCount":         row_count,
            "columnCount":      column_count,
            "confidence":       confidence,
            "pageCount":        page_count,
        })

    def log_ai_decision(
        self,
        action: str,
        input_data: Any,
        output_data: Any,
        confidence: Optional[float] = None,
        **extra: Any,
    ) -> None:
        self.emit(AuditEventType.AI_DECISION, {
            "action":     action,
            "input":      input_data,
            "output":     output_data,
            "confidence": confidence,
            **extra,
        })


# ── Module-level convenience factory ──────────────────────────────────────────

def create_logger(module: str, event: Dict[str, Any], context: Any) -> AuditLogger:
    """
    Create an AuditLogger from a Lambda event and context.

    Parameters
    ----------
    module : str
        Module name, e.g. "column_mapping".
    event : dict
        Lambda event dict.
    context : object
        Lambda context object.
    """
    request_id    = getattr(context, "aws_request_id", None) or "unknown"
    function_name = getattr(context, "function_name",  None) or "unknown"
    execution_id  = event.get("executionId") or event.get("sfn_execution_id")

    return AuditLogger(
        module=module,
        request_id=request_id,
        function_name=function_name,
        execution_id=execution_id,
    )