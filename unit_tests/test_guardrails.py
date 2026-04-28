import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

import guardrails as g
import hallucination_guard as hg
from validators import ValidationResult


def test_rules_cover_all_violation_codes():
    missing = [code for code in g.ViolationCode if code not in g.RULES]
    assert missing == []


def test_make_violation_and_to_dict_shape():
    violation = g.make_violation(
        g.ViolationCode.DI_001,
        "Row count changed in output.",
        {"inputRows": 2, "outputRows": 3},
    )

    as_dict = violation.to_dict()
    assert as_dict["code"] == "DI_001"
    assert as_dict["severity"] == "CRITICAL"
    assert as_dict["category"] == "DATA_INTEGRITY"
    assert as_dict["halts"] is True
    assert as_dict["context"]["inputRows"] == 2
    assert as_dict["context"]["outputRows"] == 3


def test_is_valid_calendar_date_handles_leap_and_invalid_dates():
    assert g.is_valid_calendar_date(29, 2, 2024) is True
    assert g.is_valid_calendar_date(29, 2, 2023) is False
    assert g.is_valid_calendar_date(31, 4, 2025) is False


def test_compute_pipeline_decision_paths():
    assert hg.compute_pipeline_decision(
        hallucination_passed=False,
        post_warnings=[],
        hallucination_warnings=[],
        overall_confidence=0.99,
    ) == "hitl"

    assert hg.compute_pipeline_decision(
        hallucination_passed=True,
        post_warnings=[],
        hallucination_warnings=[],
        overall_confidence=0.75,
    ) == "hitl"

    assert hg.compute_pipeline_decision(
        hallucination_passed=True,
        post_warnings=[],
        hallucination_warnings=[],
        overall_confidence=0.90,
    ) == "flag"

    assert hg.compute_pipeline_decision(
        hallucination_passed=True,
        post_warnings=[g.make_violation(g.ViolationCode.CO_002, "warn")],
        hallucination_warnings=[],
        overall_confidence=0.97,
    ) == "flag"

    assert hg.compute_pipeline_decision(
        hallucination_passed=True,
        post_warnings=[],
        hallucination_warnings=[],
        overall_confidence=0.99,
    ) == "accept"


def test_build_guardrails_envelope_includes_decision_and_sections():
    post_violation = g.make_violation(g.ViolationCode.DI_001, "row mismatch")
    post_warning = g.make_violation(g.ViolationCode.CO_002, "field confidence low")
    hall_warning = g.make_violation(g.ViolationCode.DA_004, "ambiguous date format")

    hallucination_result = ValidationResult(
        passed=True,
        violations=[],
        warnings=[hall_warning],
        metrics={"rowsCompared": 2},
    )

    envelope = hg.build_guardrails_envelope(
        post_violations=[post_violation],
        post_warnings=[post_warning],
        hallucination_result=hallucination_result,
        overall_confidence=0.90,
    )

    assert envelope["decision"] == "flag"
    assert len(envelope["violations"]) == 1
    assert len(envelope["warnings"]) == 1
    assert envelope["hallucination"]["passed"] is True
    assert len(envelope["hallucination"]["warnings"]) == 1
    assert envelope["hallucination"]["metrics"]["rowsCompared"] == 2
