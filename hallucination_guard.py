"""
Deterministic hallucination checks and pipeline guardrail envelope (decision).

Used after post-processing / normalization, before returning Lambda output.
"""

from __future__ import annotations

import re
from decimal import Decimal, InvalidOperation
from typing import Any, Dict, List, Optional, Tuple

from guardrails import (
    CONFIDENCE_AUTO_PROCEED,
    CONFIDENCE_FLAG_REVIEW,
    ViolationCode,
    make_violation,
)
from validators import ValidationResult


# ── Column mapping: preserve all transaction cells (headers may rename) ─────────

def _mapping_get_target(entry: Any) -> str:
    if isinstance(entry, dict):
        return entry.get("target", "KEEP")
    if isinstance(entry, str):
        return entry
    return "KEEP"


def expected_mapped_rows(
    data: List[Dict[str, Any]],
    mapping: Dict[str, Any],
    original_headers: List[str],
) -> List[Dict[str, Any]]:
    """Mirror column_mapping _applyMapping — single source of truth for expected output."""
    raw = mapping.get("mappings", mapping)
    mapped_data: List[Dict[str, Any]] = []
    for row in data:
        new_row: Dict[str, Any] = {}
        for orig in original_headers:
            value = row.get(orig, "")
            target = _mapping_get_target(raw.get(orig))
            dest = orig if (target == "KEEP" or target is None) else target
            if dest in new_row:
                new_row[dest] = f"{new_row[dest]}; {value}"
            else:
                new_row[dest] = value
        mapped_data.append(new_row)
    return mapped_data


def validate_column_mapping_transactions(
    raw_rows: List[Dict[str, Any]],
    mapped_rows: List[Dict[str, Any]],
    mapping: Dict[str, Any],
    original_headers: List[str],
) -> ValidationResult:
    """
    Ensure every transaction row/cell is preserved; only header renames allowed.
    """
    violations: List[Violation] = []

    expected = expected_mapped_rows(raw_rows, mapping, original_headers)
    if len(mapped_rows) != len(expected):
        violations.append(
            make_violation(
                ViolationCode.HA_001,
                f"Row count mismatch after mapping: expected {len(expected)}, got {len(mapped_rows)}",
                {"expectedRows": len(expected), "actualRows": len(mapped_rows)},
            )
        )
        return ValidationResult(passed=False, violations=violations)

    for i, (exp, act) in enumerate(zip(expected, mapped_rows)):
        if set(exp.keys()) != set(act.keys()):
            violations.append(
                make_violation(
                    ViolationCode.HA_002,
                    f"Row {i}: column keys differ after mapping.",
                    {"expectedKeys": sorted(exp.keys()), "actualKeys": sorted(act.keys())},
                )
            )
            break
        for k in exp:
            if str(exp.get(k, "") or "").strip() != str(act.get(k, "") or "").strip():
                violations.append(
                    make_violation(
                        ViolationCode.HA_004,
                        f"Row {i} column '{k}': value changed during mapping (content drift).",
                        {
                            "rowIndex": i,
                            "column": k,
                            "expected": str(exp.get(k, ""))[:200],
                            "actual": str(act.get(k, ""))[:200],
                        },
                    )
                )

    halting = [v for v in violations if v.halts]
    return ValidationResult(
        passed=len(halting) == 0,
        violations=violations,
        metrics={
            "rowCount": len(mapped_rows),
            "checksRun": len(mapped_rows),
        },
    )


# ── Date correction: all columns except datePosted must be unchanged row-by-row ─

def validate_date_issue_transaction_integrity(
    input_rows: List[Dict[str, Any]],
    output_rows: List[Dict[str, Any]],
    input_headers: List[str],
) -> ValidationResult:
    """
    Headers and every cell except datePosted must match input (same row index).
    Output may add originalDatePosted; datePosted may change format.
    """
    violations: List[Violation] = []

    if len(input_rows) != len(output_rows):
        violations.append(
            make_violation(
                ViolationCode.HA_001,
                f"Transaction row count changed: input={len(input_rows)} output={len(output_rows)}",
                {"inputRows": len(input_rows), "outputRows": len(output_rows)},
            )
        )
        return ValidationResult(passed=False, violations=violations)

    compare_cols = [h for h in input_headers if h and h != "datePosted"]

    for i, (inr, outr) in enumerate(zip(input_rows, output_rows)):
        for col in compare_cols:
            a = str(inr.get(col, "") or "").strip()
            b = str(outr.get(col, "") or "").strip()
            if a != b:
                violations.append(
                    make_violation(
                        ViolationCode.HA_004,
                        f"Row {i} column '{col}': value must not change (only datePosted may change).",
                        {"rowIndex": i, "column": col, "input": a[:200], "output": b[:200]},
                    )
                )

    halting = [v for v in violations if v.halts]
    return ValidationResult(
        passed=len(halting) == 0,
        violations=violations,
        metrics={
            "rowsCompared": len(input_rows),
            "columnsCompared": compare_cols,
        },
    )


# ── PDF → CSV: amounts in each row must be grounded in extracted text ─────────

_AMOUNT_COL_HINTS = ("amount", "debit", "credit", "value", "balance")
_SKIP_IN_TEXT = {"opening", "closing", "total", "summary", "balance brought"}


def _normalize_amount_for_match(s: str) -> Optional[Decimal]:
    if not s or not str(s).strip():
        return None
    cleaned = re.sub(r"[£$€,\s]", "", str(s).strip())
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    cleaned = cleaned.replace(",", ".") if cleaned.count(",") == 1 and "." not in cleaned else cleaned.replace(",", "")
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _extract_amounts_from_text(text: str) -> List[Decimal]:
    """Collect numeric amounts from PDF text for grounding."""
    amounts: List[Decimal] = []
    for m in re.finditer(
        r"(?:£|\$|€)?\s*-?\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})\b|"
        r"(?:£|\$|€)?\s*-?\d+[.,]\d{2}\b",
        text,
    ):
        d = _normalize_amount_for_match(m.group(0))
        if d is not None and d.copy_abs() > 0:
            amounts.append(d)
    return amounts


def _amount_close(a: Decimal, b: Decimal, tol: Decimal = Decimal("0.02")) -> bool:
    return abs(a - b) <= tol


def _row_looks_like_summary(row: Dict[str, Any], headers: List[str]) -> bool:
    blob = " ".join(str(row.get(h, "") or "") for h in headers).lower()
    return any(x in blob for x in _SKIP_IN_TEXT)


def validate_pdf_transactions_grounded(
    extracted_text: str,
    rows: List[Dict[str, Any]],
    headers: List[str],
) -> ValidationResult:
    """
    Each transaction row's monetary fields should match some amount present in source text.
    Skips obvious summary/header lines when description columns contain keywords.
    """
    violations: List[Violation] = []
    if not extracted_text.strip():
        violations.append(
            make_violation(
                ViolationCode.HA_001,
                "No source text to ground PDF extraction.",
                {},
            )
        )
        return ValidationResult(passed=False, violations=violations)

    text_amounts = _extract_amounts_from_text(extracted_text)
    text_pool = list(text_amounts)

    amount_cols = [
        h
        for h in headers
        if any(k in h.lower().replace(" ", "_") for k in _AMOUNT_COL_HINTS)
        and "date" not in h.lower()
    ]
    if not amount_cols:
        amount_cols = [
            h
            for h in headers
            if not any(
                x in h.lower()
                for x in (
                    "date",
                    "desc",
                    "narrative",
                    "reference",
                    "payee",
                    "address",
                    "phone",
                    "category",
                )
            )
        ]
    if not amount_cols:
        amount_cols = list(headers)

    for i, row in enumerate(rows):
        if _row_looks_like_summary(row, headers):
            continue
        for col in amount_cols:
            raw = row.get(col, "")
            if raw is None or str(raw).strip() == "":
                continue
            val = _normalize_amount_for_match(str(raw))
            if val is None or val.copy_abs() == 0:
                continue
            found = any(_amount_close(val, t) for t in text_pool)
            if not found:
                violations.append(
                    make_violation(
                        ViolationCode.HA_001,
                        f"Row {i}: amount in '{col}' not found in extracted PDF text (possible invented transaction).",
                        {
                            "rowIndex": i,
                            "column": col,
                            "value": str(raw)[:80],
                        },
                    )
                )
                break

    halting = [v for v in violations if v.halts]
    return ValidationResult(
        passed=len(halting) == 0,
        violations=violations,
        metrics={
            "sourceAmountCount": len(text_amounts),
            "dataRowsChecked": len(rows),
            "amountColumns": amount_cols,
        },
    )


# ── Guardrails envelope: hallucination block + decision ────────────────────────


def compute_pipeline_decision(
    *,
    hallucination_passed: bool,
    post_warnings: List[Violation],
    hallucination_warnings: List[Violation],
    overall_confidence: float,
) -> str:
    """
    accept — clean pass, high confidence, no warnings.
    flag   — passed but needs review (warnings or medium confidence).
    hitl   — failed hallucination check or very low confidence.
    """
    if not hallucination_passed:
        return "hitl"
    if overall_confidence < CONFIDENCE_FLAG_REVIEW:
        return "hitl"
    if post_warnings or hallucination_warnings or overall_confidence < CONFIDENCE_AUTO_PROCEED:
        return "flag"
    return "accept"


def build_guardrails_envelope(
    *,
    post_violations: List[Violation],
    post_warnings: List[Violation],
    hallucination_result: ValidationResult,
    overall_confidence: float,
) -> Dict[str, Any]:
    """Full guardrails object for Lambda JSON including hallucination and decision."""
    hall_v = [v for v in hallucination_result.violations if v.halts]
    hall_w = [v for v in hallucination_result.violations if not v.halts]
    hall_w.extend(hallucination_result.warnings)

    decision = compute_pipeline_decision(
        hallucination_passed=hallucination_result.passed,
        post_warnings=post_warnings,
        hallucination_warnings=hall_w,
        overall_confidence=overall_confidence,
    )

    return {
        "violations": [v.to_dict() for v in post_violations],
        "warnings": [w.to_dict() for w in post_warnings],
        "hallucination": {
            "passed": hallucination_result.passed,
            "violations": [v.to_dict() for v in hallucination_result.violations],
            "warnings": [w.to_dict() for w in hallucination_result.warnings],
            "metrics": hallucination_result.metrics,
        },
        "decision": decision,
    }


def merge_violations_for_error(
    post_violations: List[Violation],
    hallucination_result: ValidationResult,
) -> ValidationResult:
    """Combine post and hallucination violations for GuardrailViolationError."""
    all_v = list(post_violations) + list(hallucination_result.violations)
    all_w = list(hallucination_result.warnings)
    halting = [v for v in all_v if v.halts]
    return ValidationResult(
        passed=len(halting) == 0,
        violations=all_v,
        warnings=all_w,
        metrics=hallucination_result.metrics,
    )
