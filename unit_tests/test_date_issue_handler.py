from types import SimpleNamespace

import pytest

import date_issue_handler as mod


class DummyAudit:
    def __init__(self):
        self.errors = []

    def log_start(self, *args, **kwargs):
        pass

    def log_prompt_loaded(self, *args, **kwargs):
        pass

    def log_end(self, *args, **kwargs):
        pass

    def log_error(self, *args, **kwargs):
        self.errors.append((args, kwargs))


class DummyLoader:
    version = "test-v1"

    def __init__(self, region):
        self.region = region

    def compose(self, name):
        return f"prompt::{name}"

    def fingerprint(self, name):
        return f"fp::{name}"


def test_lambda_handler_rejects_missing_input():
    with pytest.raises(ValueError, match="Missing required event field: inputS3URI"):
        mod.lambda_handler({}, SimpleNamespace(aws_request_id="d-1"))


def test_lambda_handler_happy_path(monkeypatch):
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: DummyAudit())
    monkeypatch.setattr(mod, "PromptLoader", DummyLoader)
    monkeypatch.setattr(mod, "_recordEvent", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mod,
        "_handleDateFormatDetection",
        lambda *args, **kwargs: {
            "formatAnalysis": {"status": "deterministic", "dateFormat": "DD/MM/YYYY"},
            "outputS3Uri": "s3://bucket/out.csv",
            "outputFieldnames": ["datePosted", "originalDatePosted"],
            "totalRowsConverted": 3,
            "convertedCount": 3,
            "totalDatesAnalyzed": 3,
            "detectionMetrics": {"inputTokens": 10, "outputTokens": 5, "latencyMs": 12.0},
            "guardrails": {"violations": [], "warnings": []},
        },
    )

    event = {"inputS3URI": "s3://bucket/in.csv"}
    ctx = SimpleNamespace(aws_request_id="d-2")

    result = mod.lambda_handler(event, ctx)

    assert result["formatAnalysis"]["status"] == "deterministic"
    assert result["outputS3Uri"] == "s3://bucket/out.csv"
    assert result["promptVersion"] == "test-v1"
    assert result["promptFingerprint"] == "fp::date_correction"
    assert result["overallMetrics"]["requestId"] == "d-2"


def test_lambda_handler_logs_and_raises_on_handler_failure(monkeypatch):
    audit = DummyAudit()
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: audit)
    monkeypatch.setattr(mod, "PromptLoader", DummyLoader)
    monkeypatch.setattr(mod, "_recordEvent", lambda *args, **kwargs: None)

    def _boom(*args, **kwargs):
        raise RuntimeError("date handler failed")

    monkeypatch.setattr(mod, "_handleDateFormatDetection", _boom)

    with pytest.raises(RuntimeError, match="date handler failed"):
        mod.lambda_handler({"inputS3URI": "s3://bucket/in.csv"}, SimpleNamespace(aws_request_id="d-3"))

    assert len(audit.errors) == 1
