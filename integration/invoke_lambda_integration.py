import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import boto3


def _load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _invoke_lambda(
    function_name: str,
    region: str,
    payload: Dict[str, Any],
    aws_profile: str | None = None,
    raise_on_function_error: bool = True,
) -> Dict[str, Any]:
    session = boto3.session.Session(profile_name=aws_profile) if aws_profile else boto3.session.Session()
    client = session.client("lambda", region_name=region)
    resp = client.invoke(
        FunctionName=function_name,
        InvocationType="RequestResponse",
        Payload=json.dumps(payload).encode("utf-8"),
    )
    body = resp["Payload"].read().decode("utf-8")
    parsed = json.loads(body) if body else {}
    # API Gateway style Lambdas may return {"statusCode": ..., "body": "..."}.
    if isinstance(parsed, dict) and "body" in parsed and isinstance(parsed["body"], str):
        try:
            parsed["body"] = json.loads(parsed["body"])
        except json.JSONDecodeError:
            pass
    if raise_on_function_error and "FunctionError" in resp:
        raise RuntimeError(f"Lambda returned FunctionError={resp['FunctionError']}: {json.dumps(parsed)}")
    return parsed


def _require_keys(obj: Dict[str, Any], keys: List[str], workflow: str) -> None:
    missing = [k for k in keys if k not in obj]
    if missing:
        raise AssertionError(f"[{workflow}] Missing required keys: {missing}")


def _assert_pdf2csv(response: Dict[str, Any]) -> None:
    if "body" in response and isinstance(response["body"], dict):
        response = response["body"]
    _require_keys(
        response,
        ["outputS3Uri", "extractionMethod", "csvMetadata", "guardrails", "overallMetrics"],
        "pdf2csv",
    )
    if response["extractionMethod"] not in ("direct", "ocr"):
        raise AssertionError("[pdf2csv] extractionMethod must be 'direct' or 'ocr'")


def _assert_date_issue(response: Dict[str, Any]) -> None:
    if "body" in response and isinstance(response["body"], dict):
        response = response["body"]
    _require_keys(response, ["formatAnalysis", "guardrails", "overallMetrics"], "date_issue")
    status = (response.get("formatAnalysis") or {}).get("status")
    if status not in ("deterministic", "ambiguous", "error"):
        raise AssertionError("[date_issue] formatAnalysis.status must be deterministic|ambiguous|error")


def _assert_column_mapping(response: Dict[str, Any]) -> None:
    if "body" in response and isinstance(response["body"], dict):
        response = response["body"]
    _require_keys(
        response,
        ["inputS3URI", "outputS3URI", "mapping", "guardrails", "metrics"],
        "column_mapping",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Invoke AWS Lambda workflows for integration testing.")
    parser.add_argument("--workflow", choices=["pdf2csv", "date_issue", "column_mapping"], required=True)
    parser.add_argument("--function-name", required=True, help="AWS Lambda function name or ARN")
    parser.add_argument("--region", default="eu-west-1")
    parser.add_argument(
        "--event-file",
        default=None,
        help="Path to event JSON. Defaults to integration/events/<workflow>.json",
    )
    parser.add_argument(
        "--aws-profile",
        default=None,
        help="Optional AWS profile name (recommended for company accounts / SSO).",
    )
    parser.add_argument("--input-s3-uri", default=None, help="Override inputS3URI in event payload")
    parser.add_argument("--output-s3-uri", default=None, help="Override outputS3URI in event payload")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    event_path = Path(args.event_file) if args.event_file else (root / "events" / f"{args.workflow}.json")
    event = _load_json(event_path)

    if args.input_s3_uri:
        event["inputS3URI"] = args.input_s3_uri
    if args.output_s3_uri:
        event["outputS3URI"] = args.output_s3_uri
    event["region"] = args.region

    response = _invoke_lambda(args.function_name, args.region, event, aws_profile=args.aws_profile)

    if args.workflow == "pdf2csv":
        _assert_pdf2csv(response)
    elif args.workflow == "date_issue":
        _assert_date_issue(response)
    else:
        _assert_column_mapping(response)

    print("Integration invocation passed.")
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    main()
