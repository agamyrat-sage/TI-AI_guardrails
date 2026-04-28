import json
from pathlib import Path

import pytest

import integration.invoke_lambda_integration as mod


def test_load_json_reads_valid_payload(tmp_path: Path):
    payload = {"a": 1, "b": "x"}
    p = tmp_path / "event.json"
    p.write_text(json.dumps(payload), encoding="utf-8")
    assert mod._load_json(p) == payload


def test_require_keys_raises_for_missing_keys():
    with pytest.raises(AssertionError, match="Missing required keys"):
        mod._require_keys({"a": 1}, ["a", "b"], "wf")


def test_assert_pdf2csv_accepts_body_wrapper():
    resp = {
        "body": {
            "outputS3Uri": "s3://bucket/out.csv",
            "extractionMethod": "direct",
            "csvMetadata": {},
            "guardrails": {},
            "overallMetrics": {},
        }
    }
    mod._assert_pdf2csv(resp)


def test_assert_pdf2csv_rejects_invalid_extraction_method():
    with pytest.raises(AssertionError, match="extractionMethod"):
        mod._assert_pdf2csv(
            {
                "outputS3Uri": "s3://bucket/out.csv",
                "extractionMethod": "invalid",
                "csvMetadata": {},
                "guardrails": {},
                "overallMetrics": {},
            }
        )


def test_assert_date_issue_rejects_invalid_status():
    with pytest.raises(AssertionError, match="formatAnalysis.status"):
        mod._assert_date_issue(
            {"formatAnalysis": {"status": "unknown"}, "guardrails": {}, "overallMetrics": {}}
        )


def test_assert_column_mapping_requires_core_keys():
    with pytest.raises(AssertionError, match="Missing required keys"):
        mod._assert_column_mapping({"inputS3URI": "s3://bucket/in.csv"})


class _Payload:
    def __init__(self, data: str):
        self._data = data

    def read(self):
        return self._data.encode("utf-8")


class _LambdaClient:
    def __init__(self, response):
        self.response = response

    def invoke(self, **kwargs):
        return self.response


class _Session:
    def __init__(self, response):
        self.response = response

    def client(self, service_name, region_name):
        assert service_name == "lambda"
        assert region_name == "eu-west-1"
        return _LambdaClient(self.response)


def test_invoke_lambda_parses_nested_string_body(monkeypatch):
    response = {"Payload": _Payload('{"statusCode":200,"body":"{\\"ok\\":true}"}')}
    monkeypatch.setattr(mod.boto3.session, "Session", lambda profile_name=None: _Session(response))

    out = mod._invoke_lambda("fn", "eu-west-1", {"x": 1}, aws_profile="dev")
    assert out["statusCode"] == 200
    assert out["body"]["ok"] is True


def test_invoke_lambda_raises_on_function_error(monkeypatch):
    response = {
        "FunctionError": "Unhandled",
        "Payload": _Payload('{"errorMessage":"boom"}'),
    }
    monkeypatch.setattr(mod.boto3.session, "Session", lambda profile_name=None: _Session(response))

    with pytest.raises(RuntimeError, match="FunctionError"):
        mod._invoke_lambda("fn", "eu-west-1", {"x": 1}, raise_on_function_error=True)
