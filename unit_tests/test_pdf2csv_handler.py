from types import SimpleNamespace

import pytest

import pdf2csv_handler as mod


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
        mod.lambda_handler({}, SimpleNamespace(aws_request_id="r-1"))


def test_lambda_handler_rejects_non_pdf_input():
    event = {"inputS3URI": "s3://bucket/file.csv"}
    with pytest.raises(ValueError, match="Input file must be a PDF"):
        mod.lambda_handler(event, SimpleNamespace(aws_request_id="r-2"))


def test_lambda_handler_happy_path(monkeypatch):
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: DummyAudit())
    monkeypatch.setattr(mod, "PromptLoader", DummyLoader)
    monkeypatch.setattr(mod, "_recordEvent", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        mod,
        "_handlePDFtoCSV",
        lambda *args, **kwargs: {
            "outputS3Uri": "s3://bucket/out.csv",
            "extractionMethod": "direct",
            "csvMetadata": {"rowCount": 2, "columnCount": 3},
            "conversionMetrics": {"inputTokens": 10, "outputTokens": 5},
            "overallConfidence": 0.98,
            "guardrails": {"violations": [], "warnings": []},
        },
    )

    event = {"inputS3URI": "s3://bucket/in.pdf"}
    ctx = SimpleNamespace(aws_request_id="r-3")

    result = mod.lambda_handler(event, ctx)

    assert result["outputS3Uri"] == "s3://bucket/out.csv"
    assert result["promptVersion"] == "test-v1"
    assert result["promptFingerprint"] == "fp::pdf_to_csv"
    assert result["overallMetrics"]["requestId"] == "r-3"


def test_lambda_handler_logs_and_raises_on_prompt_loader_failure(monkeypatch):
    audit = DummyAudit()
    monkeypatch.setattr(mod, "create_logger", lambda *args, **kwargs: audit)

    class BrokenLoader:
        def __init__(self, region):
            raise RuntimeError("loader failed")

    monkeypatch.setattr(mod, "PromptLoader", BrokenLoader)

    with pytest.raises(RuntimeError, match="loader failed"):
        mod.lambda_handler({"inputS3URI": "s3://bucket/in.pdf"}, SimpleNamespace(aws_request_id="r-4"))

    assert len(audit.errors) == 1
