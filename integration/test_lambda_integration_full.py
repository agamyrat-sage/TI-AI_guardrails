import os
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict

import boto3
import pytest

from integration.invoke_lambda_integration import _invoke_lambda, _load_json


ROOT = Path(__file__).resolve().parent
EVENTS_DIR = ROOT / "events"


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"Missing environment variable: {name}")
    return value


def _region() -> str:
    return os.getenv("AWS_REGION", "eu-west-1")


def _aws_profile() -> str | None:
    return os.getenv("AWS_PROFILE")


def _s3_client():
    profile = _aws_profile()
    session = boto3.session.Session(profile_name=profile) if profile else boto3.session.Session()
    return session.client("s3", region_name=_region())


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise AssertionError(f"Expected s3:// URI, got: {uri}")
    no_scheme = uri[len("s3://") :]
    bucket, _, key = no_scheme.partition("/")
    if not bucket or not key:
        raise AssertionError(f"Invalid S3 URI: {uri}")
    return bucket, key


def _assert_s3_object_exists(uri: str) -> None:
    bucket, key = _parse_s3_uri(uri)
    _s3_client().head_object(Bucket=bucket, Key=key)


def _unwrap_body(response: Dict[str, Any]) -> Dict[str, Any]:
    if isinstance(response, dict) and isinstance(response.get("body"), dict):
        return response["body"]
    return response


def _assert_error_like_response(response: Dict[str, Any]) -> None:
    if not isinstance(response, dict):
        raise AssertionError(f"Expected dict error response, got: {type(response)}")
    if "statusCode" in response:
        assert int(response["statusCode"]) >= 400, f"Expected error statusCode, got: {response}"
        return
    body = _unwrap_body(response)
    has_error_key = any(k in body for k in ("error", "errorCode", "message", "details"))
    assert has_error_key, f"Expected error-like payload keys in response: {response}"


@pytest.mark.integration
@pytest.mark.integration_full
def test_happy_path_column_mapping_with_output_check() -> None:
    function_name = _required_env("COLUMN_MAPPING_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "column_mapping.json")
    event["region"] = _region()

    response = _invoke_lambda(function_name, _region(), event, aws_profile=_aws_profile())
    body = _unwrap_body(response)

    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    for key in ["inputS3URI", "outputS3URI", "mapping", "guardrails", "metrics"]:
        assert key in body, f"Missing key '{key}' in response: {body}"
    _assert_s3_object_exists(body["outputS3URI"])


@pytest.mark.integration
@pytest.mark.integration_full
def test_s3_file_not_found_returns_controlled_error() -> None:
    function_name = _required_env("COLUMN_MAPPING_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "column_mapping.json")
    event["region"] = _region()
    event["inputS3URI"] = f"s3://definitely-missing-bucket-{uuid.uuid4()}/missing.csv"

    response = _invoke_lambda(
        function_name,
        _region(),
        event,
        aws_profile=_aws_profile(),
        raise_on_function_error=False,
    )
    _assert_error_like_response(response)


@pytest.mark.integration
@pytest.mark.integration_full
def test_correlation_id_round_trip_when_supported() -> None:
    function_name = _required_env("DATE_ISSUE_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "date_issue.json")
    event["region"] = _region()
    corr_id = f"it-{uuid.uuid4()}"
    event["correlationId"] = corr_id

    response = _invoke_lambda(function_name, _region(), event, aws_profile=_aws_profile())
    body = _unwrap_body(response)

    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    # Only enforce if workflow exposes correlation id in payload.
    if "correlationId" in body:
        assert body["correlationId"] == corr_id


@pytest.mark.integration
@pytest.mark.integration_full
def test_happy_path_date_correction() -> None:
    function_name = _required_env("DATE_ISSUE_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "date_issue.json")
    event["region"] = _region()

    response = _invoke_lambda(function_name, _region(), event, aws_profile=_aws_profile())
    body = _unwrap_body(response)

    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    for key in ["formatAnalysis", "guardrails", "overallMetrics"]:
        assert key in body, f"Missing key '{key}' in response: {body}"


@pytest.mark.integration
@pytest.mark.integration_full
def test_pdf_validation_rejects_non_pdf_input() -> None:
    function_name = _required_env("PDF2CSV_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "pdf2csv.json")
    event["region"] = _region()
    event["inputS3URI"] = "s3://your-test-bucket/input/not_a_pdf.txt"

    response = _invoke_lambda(
        function_name,
        _region(),
        event,
        aws_profile=_aws_profile(),
        raise_on_function_error=False,
    )
    _assert_error_like_response(response)


@pytest.mark.integration
@pytest.mark.integration_full
def test_error_response_consistency_across_three_workflows() -> None:
    region = _region()
    profile = _aws_profile()

    wf_cases = [
        ("PDF2CSV_LAMBDA_NAME", _load_json(EVENTS_DIR / "pdf2csv.json")),
        ("DATE_ISSUE_LAMBDA_NAME", _load_json(EVENTS_DIR / "date_issue.json")),
        ("COLUMN_MAPPING_LAMBDA_NAME", _load_json(EVENTS_DIR / "column_mapping.json")),
    ]

    error_shapes = []
    for env_name, event in wf_cases:
        function_name = _required_env(env_name)
        event["region"] = region
        event["inputS3URI"] = f"s3://definitely-missing-bucket-{uuid.uuid4()}/missing.csv"
        response = _invoke_lambda(
            function_name,
            region,
            event,
            aws_profile=profile,
            raise_on_function_error=False,
        )
        _assert_error_like_response(response)
        body = _unwrap_body(response)
        # Capture simple shape to compare consistency expectations.
        shape = {
            "has_statusCode": "statusCode" in response,
            "has_message": "message" in body,
            "has_error": "error" in body,
            "has_errorCode": "errorCode" in body,
        }
        error_shapes.append(shape)

    # Consistency check: all workflows should expose statusCode the same way.
    assert len({s["has_statusCode"] for s in error_shapes}) == 1, f"Inconsistent error envelope: {error_shapes}"


@pytest.mark.integration
@pytest.mark.integration_full
def test_concurrent_execution_column_mapping() -> None:
    function_name = _required_env("COLUMN_MAPPING_LAMBDA_NAME")
    event = _load_json(EVENTS_DIR / "column_mapping.json")
    event["region"] = _region()

    run_count = int(os.getenv("INTEGRATION_CONCURRENCY_RUNS", "5"))
    max_workers = min(run_count, int(os.getenv("INTEGRATION_CONCURRENCY_WORKERS", "5")))

    responses = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [
            pool.submit(_invoke_lambda, function_name, _region(), dict(event), _aws_profile())
            for _ in range(run_count)
        ]
        for future in as_completed(futures):
            responses.append(future.result())

    assert len(responses) == run_count
    for response in responses:
        body = _unwrap_body(response)
        if isinstance(response, dict) and "statusCode" in response:
            assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
        assert "mapping" in body, f"Missing mapping in response: {body}"
