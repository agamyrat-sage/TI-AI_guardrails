import os
from pathlib import Path

import pytest

from integration.invoke_lambda_integration import (
    _assert_column_mapping,
    _assert_date_issue,
    _assert_pdf2csv,
    _load_json,
    _invoke_lambda,
)


ROOT = Path(__file__).resolve().parent
EVENTS_DIR = ROOT / "events"


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        pytest.skip(f"Missing environment variable: {name}")
    return value


@pytest.mark.integration
@pytest.mark.integration_smoke
def test_pdf2csv_integration() -> None:
    function_name = _required_env("PDF2CSV_LAMBDA_NAME")
    region = os.getenv("AWS_REGION", "eu-west-1")
    aws_profile = os.getenv("AWS_PROFILE")
    event = _load_json(EVENTS_DIR / "pdf2csv.json")
    event["region"] = region

    response = _invoke_lambda(
        function_name=function_name,
        region=region,
        payload=event,
        aws_profile=aws_profile,
    )
    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    _assert_pdf2csv(response)


@pytest.mark.integration
@pytest.mark.integration_smoke
def test_date_issue_integration() -> None:
    function_name = _required_env("DATE_ISSUE_LAMBDA_NAME")
    region = os.getenv("AWS_REGION", "eu-west-1")
    aws_profile = os.getenv("AWS_PROFILE")
    event = _load_json(EVENTS_DIR / "date_issue.json")
    event["region"] = region

    response = _invoke_lambda(
        function_name=function_name,
        region=region,
        payload=event,
        aws_profile=aws_profile,
    )
    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    _assert_date_issue(response)


@pytest.mark.integration
@pytest.mark.integration_smoke
def test_column_mapping_integration() -> None:
    function_name = _required_env("COLUMN_MAPPING_LAMBDA_NAME")
    region = os.getenv("AWS_REGION", "eu-west-1")
    aws_profile = os.getenv("AWS_PROFILE")
    event = _load_json(EVENTS_DIR / "column_mapping.json")
    event["region"] = region

    response = _invoke_lambda(
        function_name=function_name,
        region=region,
        payload=event,
        aws_profile=aws_profile,
    )
    if isinstance(response, dict) and "statusCode" in response:
        assert int(response["statusCode"]) < 400, f"Lambda returned error status: {response}"
    _assert_column_mapping(response)
