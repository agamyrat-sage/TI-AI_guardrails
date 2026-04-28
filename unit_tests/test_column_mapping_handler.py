from types import SimpleNamespace

import pytest
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
import column_mapping_handler as mod
from validators import ValidationResult


class DummyAudit:
    def __init__(self):
        self.errors = []

    def log_start(self, *args, **kwargs):
        pass

    def log_pre_validation(self, *args, **kwargs):
        pass

    def log_prompt_loaded(self, *args, **kwargs):
        pass

    def log_post_validation(self, *args, **kwargs):
        pass

    def log_violations(self, *args, **kwargs):
        pass

    def log_warning(self, *args, **kwargs):
        pass

    def log_column_mapping(self, *args, **kwargs):
        pass

    def log_end(self, *args, **kwargs):
        pass

    def log_error(self, *args, **kwargs):
        self.errors.append((args, kwargs))


class DummyPromptLoader:
    version = "test-v1"

    def __init__(self, region):
        self.region = region

    def compose(self, name):
        return f"prompt::{name}"

    def fingerprint(self, name):
        return f"fp::{name}"


class DummyPre:
    def validate(self, rows, headers):
        return SimpleNamespace(row_count=len(rows), injection_flags=[])


class DummyPost:
    def validate_column_mapping(self, input_ctx, mapping, overall_confidence):
        return ValidationResult(passed=True, violations=[], warnings=[], metrics={})


def test_lambda_handler_rejects_missing_input():
    with pytest.raises(ValueError, match="inputS3URI is required and must be a string"):
        mod.lambda_handler({}, SimpleNamespace(aws_request_id="c-1"))


def test_lambda_handler_rejects_invalid_output_uri():
    with pytest.raises(ValueError, match="outputS3URI must be a valid S3 URI"):
        mod.lambda_handler(
            {"inputS3URI": "s3://bucket/in.csv", "outputS3URI": "invalid-uri"},
            SimpleNamespace(aws_request_id="c-2"),
        )


def test_lambda_handler_happy_path(monkeypatch):
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: DummyAudit())
    monkeypatch.setattr(mod, "PreProcessor", lambda: DummyPre())
    monkeypatch.setattr(mod, "PostProcessor", lambda: DummyPost())
    monkeypatch.setattr(mod, "PromptLoader", DummyPromptLoader)
    monkeypatch.setattr(mod, "_readCsvFromS3", lambda _: (["A"], [{"A": "x"}]))
    monkeypatch.setattr(
        mod,
        "_callBedrock",
        lambda *args, **kwargs: (
            '{"mappings":{"A":{"target":"datePosted","confidence":0.99}},"overallConfidence":0.99}',
            {"inputTokens": 10, "outputTokens": 5, "totalTokens": 15},
            {"endpointLatencyMs": 11.0, "success": True, "retryCount": 0, "attempt": 1},
        ),
    )
    monkeypatch.setattr(
        mod,
        "_extractJsonMapping",
        lambda _raw: {"mappings": {"A": {"target": "datePosted", "confidence": 0.99}}, "overallConfidence": 0.99},
    )
    monkeypatch.setattr(
        mod,
        "_applyMapping",
        lambda data, mapping, headers: (
            [{"datePosted": "x"}],
            ["datePosted"],
            ["A->datePosted"],
            [],
        ),
    )
    monkeypatch.setattr(
        mod,
        "validate_column_mapping_transactions",
        lambda **kwargs: ValidationResult(passed=True, violations=[], warnings=[], metrics={}),
    )
    monkeypatch.setattr(
        mod,
        "build_guardrails_envelope",
        lambda **kwargs: {"violations": [], "warnings": [], "decision": "accept"},
    )
    monkeypatch.setattr(mod, "_writeCsvToS3", lambda *args, **kwargs: None)

    result = mod.lambda_handler({"inputS3URI": "s3://bucket/in.csv"}, SimpleNamespace(aws_request_id="c-3"))

    assert result["outputS3URI"].startswith("s3://bucket/in_mapped_")
    assert result["promptVersion"] == "test-v1"
    assert result["promptFingerprint"] == "fp::column_mapping"
    assert result["metrics"]["success"] is True


def test_lambda_handler_rejects_non_string_input_uri():
    with pytest.raises(ValueError, match="inputS3URI is required and must be a string"):
        mod.lambda_handler({"inputS3URI": 12345}, SimpleNamespace(aws_request_id="c-4"))


def test_lambda_handler_logs_and_raises_when_csv_read_fails(monkeypatch):
    audit = DummyAudit()
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: audit)
    monkeypatch.setattr(mod, "PreProcessor", lambda: DummyPre())
    monkeypatch.setattr(mod, "PostProcessor", lambda: DummyPost())

    def _boom(*args, **kwargs):
        raise RuntimeError("s3 read failed")

    monkeypatch.setattr(mod, "_readCsvFromS3", _boom)

    with pytest.raises(RuntimeError, match="s3 read failed"):
        mod.lambda_handler({"inputS3URI": "s3://bucket/in.csv"}, SimpleNamespace(aws_request_id="c-5"))

    assert len(audit.errors) == 1
