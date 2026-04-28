# Guardrails Test Guide

This repository contains Python modules plus unit and AWS-backed integration tests.

## What this README covers

- How to run unit tests locally
- How to configure AWS for integration tests
- How to run smoke and full integration suites

## Project layout

- `unit_tests/` - unit tests for local logic validation
- `integration/` - integration tests that invoke real AWS Lambda functions
- `integration/events/` - input payload templates used by integration tests
- `pytest.ini` - pytest markers and defaults

## Prerequisites

- Python 3.10+ (recommended)
- `pip` available
- AWS CLI installed for integration testing
- IAM permissions to invoke Lambda and access S3 test buckets

## 1) Setup local environment

PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -U pip pytest boto3
```

## 2) Run unit tests

Run all unit tests:

```powershell
pytest unit_tests -v
```

Run a single unit test file:

```powershell
pytest unit_tests\test_guardrails.py -v
```

## 3) Configure AWS for integration tests

Integration tests call real AWS Lambda functions. Configure credentials first.

### Option A: AWS profile

```powershell
aws configure --profile your-profile
$env:AWS_PROFILE="your-profile"
$env:AWS_REGION="eu-west-1"
```

### Option B: Environment credentials

```powershell
$env:AWS_ACCESS_KEY_ID="YOUR_ACCESS_KEY_ID"
$env:AWS_SECRET_ACCESS_KEY="YOUR_SECRET_ACCESS_KEY"
$env:AWS_SESSION_TOKEN="YOUR_SESSION_TOKEN" # optional
$env:AWS_REGION="eu-west-1"
```



### Integration payload setup

Update event templates with valid S3 paths:

- `integration/events/pdf2csv.json`
- `integration/events/date_issue.json`
- `integration/events/column_mapping.json`

## 4) Run integration tests

### Smoke suite (fast baseline)

```powershell
pytest integration\test_lambda_integration.py -m "integration and integration_smoke" -v
```

### Full suite (extended scenarios)

```powershell
pytest integration\test_lambda_integration_full.py -m "integration and integration_full" -v
```

### Run all integration tests

```powershell
pytest integration -m integration -v
```


## 5) Full test case index (unit + integration)

Use this section to quickly find any test by exact pytest node id.

### Unit tests (`unit_tests/`)

- `unit_tests/test_guardrails.py::test_rules_cover_all_violation_codes`
- `unit_tests/test_guardrails.py::test_make_violation_and_to_dict_shape`
- `unit_tests/test_guardrails.py::test_is_valid_calendar_date_handles_leap_and_invalid_dates`
- `unit_tests/test_guardrails.py::test_compute_pipeline_decision_paths`
- `unit_tests/test_guardrails.py::test_build_guardrails_envelope_includes_decision_and_sections`
- `unit_tests/test_pdf2csv_handler.py::test_lambda_handler_rejects_missing_input`
- `unit_tests/test_pdf2csv_handler.py::test_lambda_handler_rejects_non_pdf_input`
- `unit_tests/test_pdf2csv_handler.py::test_lambda_handler_happy_path`
- `unit_tests/test_pdf2csv_handler.py::test_lambda_handler_logs_and_raises_on_prompt_loader_failure`
- `unit_tests/test_date_issue_handler.py::test_lambda_handler_rejects_missing_input`
- `unit_tests/test_date_issue_handler.py::test_lambda_handler_happy_path`
- `unit_tests/test_date_issue_handler.py::test_lambda_handler_logs_and_raises_on_handler_failure`
- `unit_tests/test_column_mapping_handler.py::test_lambda_handler_rejects_missing_input`
- `unit_tests/test_column_mapping_handler.py::test_lambda_handler_rejects_invalid_output_uri`
- `unit_tests/test_column_mapping_handler.py::test_lambda_handler_happy_path`
- `unit_tests/test_column_mapping_handler.py::test_lambda_handler_rejects_non_string_input_uri`
- `unit_tests/test_column_mapping_handler.py::test_lambda_handler_logs_and_raises_when_csv_read_fails`
- `unit_tests/test_invoke_lambda_integration.py::test_load_json_reads_valid_payload`
- `unit_tests/test_invoke_lambda_integration.py::test_require_keys_raises_for_missing_keys`
- `unit_tests/test_invoke_lambda_integration.py::test_assert_pdf2csv_accepts_body_wrapper`
- `unit_tests/test_invoke_lambda_integration.py::test_assert_pdf2csv_rejects_invalid_extraction_method`
- `unit_tests/test_invoke_lambda_integration.py::test_assert_date_issue_rejects_invalid_status`
- `unit_tests/test_invoke_lambda_integration.py::test_assert_column_mapping_requires_core_keys`
- `unit_tests/test_invoke_lambda_integration.py::test_invoke_lambda_parses_nested_string_body`
- `unit_tests/test_invoke_lambda_integration.py::test_invoke_lambda_raises_on_function_error`

### Integration tests (`integration/`)

#### Smoke suite (`integration_smoke`)

- `integration/test_lambda_integration.py::test_pdf2csv_integration`
- `integration/test_lambda_integration.py::test_date_issue_integration`
- `integration/test_lambda_integration.py::test_column_mapping_integration`

#### Full suite (`integration_full`)

- `integration/test_lambda_integration_full.py::test_happy_path_column_mapping_with_output_check`
- `integration/test_lambda_integration_full.py::test_s3_file_not_found_returns_controlled_error`
- `integration/test_lambda_integration_full.py::test_correlation_id_round_trip_when_supported`
- `integration/test_lambda_integration_full.py::test_happy_path_date_correction`
- `integration/test_lambda_integration_full.py::test_pdf_validation_rejects_non_pdf_input`
- `integration/test_lambda_integration_full.py::test_error_response_consistency_across_three_workflows`
- `integration/test_lambda_integration_full.py::test_concurrent_execution_column_mapping`

### Run one specific test case

```powershell
pytest unit_tests\test_invoke_lambda_integration.py::test_invoke_lambda_raises_on_function_error -v
```

### Print all discovered tests anytime

```powershell
pytest --collect-only -q
```
