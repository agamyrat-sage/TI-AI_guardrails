"""
Pre-processing and post-processing validators for the Transaction Import AI pipeline.

v2.0 changes
─────────────
PreProcessor
  - scan_malicious_file()  : scans raw text/CSV for MALICIOUS_FILE_PATTERNS before AI call
  - validate()             : PI_001 is now HALTING (raises on injection in CSV data)
  - validate_dates_pre_ai(): pure-Python date checks — future dates, invalid calendar
                             dates, mixed formats — all before Bedrock is called
  - _content_hash()        : full-row content hash for completeness check

PostProcessor
  - validate_column_mapping(): adds DI_006/DI_007 (extra/missing columns),
                               CO_002 per-field confidence warnings
  - validate_date_correction(): DA_001/DA_002/DA_003/DA_004 — uses guardrail codes,
                                no raw status strings in response
  - validate_pdf_extraction() : BA_001 balance warning, BA_002 no-transaction error,
                                MA_002 malicious pattern check on extracted text
  - check_data_completeness() : verifies all input columns present, no extras added
"""

from __future__ import annotations

import calendar
import csv
import hashlib
import io
import logging
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any, Dict, List, Optional, Set, Tuple

from guardrails import (
    CONFIDENCE_REQUIRE_HUMAN,
    INJECTION_PATTERNS,
    MALICIOUS_FILE_PATTERNS,
    Severity,
    Violation,
    ViolationCode,
    is_valid_calendar_date,
    make_violation,
)

logger = logging.getLogger(__name__)

TODAY = date.today()

# ── Date pattern registry for pre-AI validation ───────────────────────────────
# Each entry: (regex, parser_fn) where parser_fn(m) → (day, month, year) as ints

_DATE_PATTERNS: List[Tuple[str, Any]] = [
    # YYYY-MM-DD or YYYY/MM/DD
    (r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$",
     lambda m: (int(m.group(3)), int(m.group(2)), int(m.group(1)))),
    # DD/MM/YYYY or DD-MM-YYYY  (day > 12 → unambiguous)
    (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$",
     lambda m: (int(m.group(1)), int(m.group(2)), int(m.group(3)))),
    # MM/DD/YYYY or MM-DD-YYYY  (month > 12 guard applied downstream)
    (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$",
     lambda m: (int(m.group(2)), int(m.group(1)), int(m.group(3)))),
    # DD/MM/YY  (2-digit year → 20YY)
    (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2})$",
     lambda m: (int(m.group(1)), int(m.group(2)), 2000 + int(m.group(3)))),
    # MM/DD/YY  (2-digit year → 20YY)
    (r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2})$",
     lambda m: (int(m.group(2)), int(m.group(1)), 2000 + int(m.group(3)))),
    # YY/MM/DD  (2-digit year → 20YY)
    (r"^(\d{2})[-/](\d{1,2})[-/](\d{1,2})$",
     lambda m: (int(m.group(3)), int(m.group(2)), 2000 + int(m.group(1)))),
]


def _get_all_valid_dates_for_string(date_str: str) -> List[Tuple[int, int, int]]:
    """
    Return all (day, month, year) tuples that are valid calendar dates,
    not in the future, for a given date string.
    """
    results: List[Tuple[int, int, int]] = []
    seen: Set[Tuple[int, int, int]] = set()

    for pattern, parser in _DATE_PATTERNS:
        m = re.match(pattern, date_str.strip())
        if not m:
            continue
        try:
            d, mo, y = parser(m)
        except (ValueError, IndexError):
            continue

        if not is_valid_calendar_date(d, mo, y):
            continue
        if date(y, mo, d) > TODAY:
            continue

        key = (d, mo, y)
        if key not in seen:
            seen.add(key)
            results.append(key)

    return results


# ── Exceptions ─────────────────────────────────────────────────────────────────

class GuardrailViolationError(Exception):
    """Raised when a halting guardrail violation is detected."""

    def __init__(self, result: "ValidationResult") -> None:
        self.result = result
        halting     = [v for v in result.violations if v.halts]
        msgs        = "; ".join(f"[{v.code.value}] {v.detail}" for v in halting)
        super().__init__(f"Guardrail violation: {msgs}")


# ── Validation Result ──────────────────────────────────────────────────────────

@dataclass
class ValidationResult:
    passed: bool
    violations: List[Violation] = field(default_factory=list)
    warnings:   List[Violation] = field(default_factory=list)
    metrics:    Dict[str, Any]  = field(default_factory=dict)

    @property
    def has_critical(self) -> bool:
        return any(v.severity == Severity.CRITICAL for v in self.violations)

    @property
    def has_high(self) -> bool:
        return any(v.severity == Severity.HIGH for v in self.violations)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed":     self.passed,
            "violations": [v.to_dict() for v in self.violations],
            "warnings":   [v.to_dict() for v in self.warnings],
            "metrics":    self.metrics,
        }


# ── Input Context ──────────────────────────────────────────────────────────────

@dataclass
class InputContext:
    row_count:       int
    headers:         List[str]
    amount_hash:     str          # MD5 of amount-column values
    content_hash:    str          # MD5 of ALL cell values (completeness check)
    id_set:          Set[str]
    injection_flags: List[str]
    raw_rows:        List[Dict[str, Any]]
    amount_columns:  List[str]
    id_columns:      List[str]


# ── PreProcessor ───────────────────────────────────────────────────────────────

class PreProcessor:
    """
    Validates input data BEFORE it is sent to the AI.

    Call order:
      1. scan_malicious_file(text)   — on raw file bytes/text, before parsing
      2. validate(rows, headers)     — on parsed rows; raises on injection
      3. validate_dates_pre_ai(rows) — pure-Python date checks (optional, date lambda only)
    """

    _AMOUNT_HINTS = {"amount", "credit", "debit", "balance", "total", "value"}
    _ID_HINTS     = {"id", "reference", "ref", "transaction_id", "txn", "check", "number"}
    _SCAN_LIMIT   = 2000

    # ── 1. Raw file scan (call BEFORE parsing) ─────────────────────────────────

    def scan_malicious_file(self, raw_text: str) -> ValidationResult:
        """
        Scan raw file text for malicious patterns before any parsing or AI call.
        Returns a ValidationResult — caller must raise if not passed.

        Triggered by: MA_001 (CRITICAL, halts immediately).
        """
        violations: List[Violation] = []
        text_lower = raw_text.lower()

        hits: List[str] = []
        for pattern in MALICIOUS_FILE_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                hits.append(pattern)

        if hits:
            violations.append(make_violation(
                ViolationCode.MA_001,
                f"Malicious patterns detected in file before AI processing: "
                f"{len(hits)} pattern(s) matched.",
                {"matchedPatterns": hits[:10]},
            ))

        passed = len(violations) == 0
        return ValidationResult(passed=passed, violations=violations)

    # ── 2. Parsed row validation ───────────────────────────────────────────────

    def validate(
        self,
        rows: List[Dict[str, Any]],
        headers: List[str],
    ) -> InputContext:
        """
        Run pre-processing validation on parsed rows.
        PI_001 is now HALTING — raises GuardrailViolationError if injection found.
        Returns InputContext for post-processing.
        """
        violations: List[Violation] = []

        amount_cols  = self._detect_columns(headers, self._AMOUNT_HINTS)
        id_cols      = self._detect_columns(headers, self._ID_HINTS)
        amount_hash  = self._hash_column_values(rows, amount_cols)
        content_hash = self._hash_all_values(rows, headers)
        id_set       = self._collect_id_values(rows, id_cols)
        injection_flags: List[str] = []

        scan_rows = rows[:self._SCAN_LIMIT]
        for i, row in enumerate(scan_rows):
            for col, val in row.items():
                if val and self._matches_injection(str(val)):
                    detail = f"Row {i+1} col '{col}': injection pattern detected"
                    violations.append(make_violation(
                        ViolationCode.PI_001, detail,
                        {"row": i + 1, "col": col, "value": str(val)[:120]},
                    ))
                    injection_flags.append(f"row={i+1},col={col}")

        # PI_001 is now HALTING — raise immediately
        if violations:
            result = ValidationResult(passed=False, violations=violations)
            raise GuardrailViolationError(result)

        ctx = InputContext(
            row_count=len(rows),
            headers=list(headers),
            amount_hash=amount_hash,
            content_hash=content_hash,
            id_set=id_set,
            injection_flags=injection_flags,
            raw_rows=rows,
            amount_columns=amount_cols,
            id_columns=id_cols,
        )
        logger.info(
            "PreProcessor OK | rows=%d headers=%d amount_cols=%s injection_flags=%d",
            ctx.row_count, len(ctx.headers), ctx.amount_columns, len(ctx.injection_flags),
        )
        return ctx

    # ── 3. Date pre-validation (Date Correction Lambda only) ───────────────────

    def validate_dates_pre_ai(
        self,
        rows: List[Dict[str, Any]],
        date_column: str = "datePosted",
    ) -> ValidationResult:
        """
        Pure-Python date validation BEFORE Bedrock is called.

        Checks (in order — first failure halts):
          DA_001  Any future dates
          DA_002  Any impossible calendar dates
          DA_003  Mixed formats (no common format across all rows)

        If all dates pass but multiple interpretations remain → DA_004 WARNING.

        Returns ValidationResult. Caller raises GuardrailViolationError if not passed.
        """
        violations: List[Violation] = []
        warnings:   List[Violation] = []

        date_strings = [
            str(row.get(date_column, "") or "").strip()
            for row in rows
            if row.get(date_column, "")
        ]
        unique_dates = list(dict.fromkeys(date_strings))  # preserve order, deduplicate

        if not unique_dates:
            return ValidationResult(passed=True, violations=[], warnings=[])

        # ── DA_001: future dates ──────────────────────────────────────────────
        future: List[str] = []
        for ds in unique_dates:
            future_found = self._is_definitely_future(ds)
            if future_found:
                future.append(ds)

        if future:
            violations.append(make_violation(
                ViolationCode.DA_001,
                f"Future date(s) found in '{date_column}': {future[:5]}",
                {"futureDates": future[:20], "column": date_column},
            ))
            return ValidationResult(passed=False, violations=violations)

        # ── DA_002: invalid calendar dates ────────────────────────────────────
        invalid: List[str] = []
        for ds in unique_dates:
            if not self._has_any_valid_interpretation(ds):
                invalid.append(ds)

        if invalid:
            violations.append(make_violation(
                ViolationCode.DA_002,
                f"Invalid calendar date(s) in '{date_column}': {invalid[:5]}",
                {"invalidDates": invalid[:20], "column": date_column},
            ))
            return ValidationResult(passed=False, violations=violations)

        # ── DA_003: mixed formats ─────────────────────────────────────────────
        # Build the set of "canonical format codes" each date is consistent with
        format_sets: List[Set[str]] = []
        for ds in unique_dates:
            fmts = self._get_format_codes(ds)
            if fmts:
                format_sets.append(fmts)

        if format_sets:
            intersection = format_sets[0]
            for s in format_sets[1:]:
                intersection = intersection & s

            if not intersection:
                violations.append(make_violation(
                    ViolationCode.DA_003,
                    f"Mixed date formats in '{date_column}' — no single common format.",
                    {"sampleDates": unique_dates[:10], "column": date_column},
                ))
                return ValidationResult(passed=False, violations=violations)

            # ── DA_004: ambiguous (warning only) ──────────────────────────────
            if len(intersection) > 1:
                warnings.append(make_violation(
                    ViolationCode.DA_004,
                    f"Date format in '{date_column}' is ambiguous: "
                    f"possible formats {sorted(intersection)}",
                    {"possibleFormats": sorted(intersection),
                     "sampleDates":     unique_dates[:5],
                     "column":          date_column},
                ))

        return ValidationResult(passed=True, violations=violations, warnings=warnings)

    # ── helpers ────────────────────────────────────────────────────────────────

    @staticmethod
    def _detect_columns(headers: List[str], hints: Set[str]) -> List[str]:
        result = []
        for h in headers:
            hl = h.lower().replace(" ", "_").replace("-", "_")
            if any(hint in hl for hint in hints):
                result.append(h)
        return result

    @staticmethod
    def _hash_column_values(rows: List[Dict[str, Any]], columns: List[str]) -> str:
        parts = [str(row.get(col, "") or "") for row in rows for col in columns]
        return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()

    @staticmethod
    def _hash_all_values(rows: List[Dict[str, Any]], headers: List[str]) -> str:
        """Hash every cell value — used for data completeness verification."""
        parts = [str(row.get(h, "") or "") for row in rows for h in headers]
        return hashlib.md5("|".join(parts).encode("utf-8")).hexdigest()

    @staticmethod
    def _collect_id_values(rows: List[Dict[str, Any]], columns: List[str]) -> Set[str]:
        ids: Set[str] = set()
        for row in rows:
            for col in columns:
                val = str(row.get(col, "") or "").strip()
                if val:
                    ids.add(val)
        return ids

    @staticmethod
    def _matches_injection(text: str) -> bool:
        text_lower = text.lower()
        for pattern in INJECTION_PATTERNS:
            if re.search(pattern, text_lower, re.IGNORECASE):
                return True
        return False

    @staticmethod
    def _is_definitely_future(date_str: str) -> bool:
        """
        Return True if the date string ONLY has future interpretations.
        A date is 'definitely future' if every valid parsing gives a future date.
        """
        # Try YYYY-MM-DD / YYYY/MM/DD (unambiguous year-first)
        m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$", date_str.strip())
        if m:
            try:
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if is_valid_calendar_date(d, mo, y):
                    return date(y, mo, d) > TODAY
            except ValueError:
                pass

        # For ambiguous formats, check if ALL interpretations are future
        valid_dates = _get_all_valid_dates_for_string(date_str)
        if not valid_dates:
            # No valid past/present interpretation found
            # Check if there's a future-only interpretation
            for pattern, parser in _DATE_PATTERNS:
                m2 = re.match(pattern, date_str.strip())
                if m2:
                    try:
                        d2, mo2, y2 = parser(m2)
                        if is_valid_calendar_date(d2, mo2, y2):
                            return date(y2, mo2, d2) > TODAY
                    except (ValueError, AttributeError):
                        continue
        return False

    @staticmethod
    def _has_any_valid_interpretation(date_str: str) -> bool:
        """Return True if the date string has at least one valid, non-future interpretation."""
        valid = _get_all_valid_dates_for_string(date_str)
        if valid:
            return True
        # Also accept if ALL parseable interpretations are future (DA_001 handles that separately)
        # Here we just check for impossible dates (month>12, day>31, Feb 30, etc.)
        for pattern, parser in _DATE_PATTERNS:
            m = re.match(pattern, date_str.strip())
            if m:
                try:
                    d, mo, y = parser(m)
                    if is_valid_calendar_date(d, mo, y):
                        return True  # valid calendar date (even if future)
                except (ValueError, AttributeError):
                    continue
        return False

    @staticmethod
    def _get_format_codes(date_str: str) -> Set[str]:
        """
        Return a set of abstract format codes consistent with this date string.
        Codes: 'YYYY-MM-DD', 'DD/MM/YYYY', 'MM/DD/YYYY', 'DD/MM/YY', 'MM/DD/YY', 'YY/MM/DD'
        """
        codes: Set[str] = set()
        s = date_str.strip()

        # YYYY-MM-DD / YYYY/MM/DD
        if re.match(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}$", s):
            m = re.match(r"^(\d{4})[-/](\d{1,2})[-/](\d{1,2})$", s)
            if m:
                y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                if is_valid_calendar_date(d, mo, y):
                    codes.add("YYYY/MM/DD")

        # DD/MM/YYYY or MM/DD/YYYY (4-digit year at end)
        if re.match(r"^\d{1,2}[-/]\d{1,2}[-/]\d{4}$", s):
            m = re.match(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{4})$", s)
            if m:
                p1, p2, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
                # DD/MM/YYYY
                if is_valid_calendar_date(p1, p2, y):
                    codes.add("DD/MM/YYYY")
                # MM/DD/YYYY
                if is_valid_calendar_date(p2, p1, y):
                    codes.add("MM/DD/YYYY")

        # 2-digit year formats
        if re.match(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2}$", s):
            m = re.match(r"^(\d{1,2})[-/](\d{1,2})[-/](\d{2})$", s)
            if m:
                p1, p2, yy = int(m.group(1)), int(m.group(2)), 2000 + int(m.group(3))
                if is_valid_calendar_date(p1, p2, yy):
                    codes.add("DD/MM/YY")
                if is_valid_calendar_date(p2, p1, yy):
                    codes.add("MM/DD/YY")

        if re.match(r"^\d{2}[-/]\d{1,2}[-/]\d{1,2}$", s):
            m = re.match(r"^(\d{2})[-/](\d{1,2})[-/](\d{1,2})$", s)
            if m:
                yy, mo, d = 2000 + int(m.group(1)), int(m.group(2)), int(m.group(3))
                if is_valid_calendar_date(d, mo, yy):
                    codes.add("YY/MM/DD")

        return codes


# ── PostProcessor ──────────────────────────────────────────────────────────────

class PostProcessor:

    # ── Column Mapping ─────────────────────────────────────────────────────────

    def validate_column_mapping(
        self,
        input_ctx: InputContext,
        mapping: Dict[str, Any],
        overall_confidence: float = 1.0,
    ) -> ValidationResult:
        """
        Validate column mapping AI output.

        Checks:
          - No invented headers (DI_006 / HA_002)
          - No missing input headers (DI_007)
          - No duplicate canonical targets (CS_001)
          - Per-field confidence warnings (CO_002)
          - Overall confidence (CO_001)
        """
        violations: List[Violation] = []
        warnings:   List[Violation] = []

        # Normalise mapping wrapper
        raw_mappings = mapping.get("mappings", mapping)
        if not isinstance(raw_mappings, dict):
            violations.append(make_violation(
                ViolationCode.OF_002,
                "Mapping response is not a valid JSON object.",
                {"type": type(raw_mappings).__name__},
            ))
            return ValidationResult(passed=False, violations=violations)

        input_set  = set(input_ctx.headers)
        output_set = set(raw_mappings.keys())

        # Invented headers (keys not in input)
        invented = output_set - input_set
        if invented:
            violations.append(make_violation(
                ViolationCode.DI_006,
                f"AI added headers not present in input: {sorted(invented)}",
                {"inventedKeys": sorted(invented)},
            ))

        # Missing input headers (not accounted for)
        missing = input_set - output_set
        if missing:
            violations.append(make_violation(
                ViolationCode.DI_007,
                f"Input headers not present in mapping output: {sorted(missing)}",
                {"missingHeaders": sorted(missing)},
            ))

        # Duplicate canonical targets
        canonical_targets: Dict[str, List[str]] = {}
        for src, entry in raw_mappings.items():
            target = entry if isinstance(entry, str) else entry.get("target", "KEEP")
            if target != "KEEP":
                canonical_targets.setdefault(target, []).append(src)

        for target, srcs in canonical_targets.items():
            if len(srcs) > 1:
                violations.append(make_violation(
                    ViolationCode.CS_001,
                    f"Duplicate canonical target '{target}' mapped from: {srcs}",
                    {"target": target, "sources": srcs},
                ))

        # Per-field confidence warnings (CO_002)
        if isinstance(mapping.get("mappings"), dict):
            for src, entry in mapping["mappings"].items():
                if isinstance(entry, dict):
                    conf = float(entry.get("confidence", 1.0))
                    if conf < CONFIDENCE_REQUIRE_HUMAN:
                        warnings.append(make_violation(
                            ViolationCode.CO_002,
                            f"Low confidence mapping: '{src}' → "
                            f"'{entry.get('target','?')}' (confidence={conf:.2f})",
                            {"field": src, "target": entry.get("target"),
                             "confidence": conf,
                             "reasoning": entry.get("reasoning", "")},
                        ))

        # Overall confidence (CO_001)
        if overall_confidence < CONFIDENCE_REQUIRE_HUMAN:
            warnings.append(make_violation(
                ViolationCode.CO_001,
                f"Overall mapping confidence {overall_confidence:.2f} "
                f"below threshold {CONFIDENCE_REQUIRE_HUMAN:.2f}.",
                {"confidence": overall_confidence},
            ))

        halting = [v for v in violations if v.halts]
        passed  = len(halting) == 0

        mapped_count = sum(
            1 for v in raw_mappings.values()
            if (v if isinstance(v, str) else v.get("target", "KEEP")) != "KEEP"
        )
        kept_count = len(raw_mappings) - mapped_count

        return ValidationResult(
            passed=passed,
            violations=violations,
            warnings=warnings,
            metrics={
                "inputHeaderCount":  len(input_ctx.headers),
                "mappedCount":       mapped_count,
                "keptCount":         kept_count,
                "overallConfidence": overall_confidence,
            },
        )

    # ── Date Correction ────────────────────────────────────────────────────────

    def validate_date_correction(
        self,
        input_ctx: InputContext,
        detection_result: Dict[str, Any],
        converted_rows: Optional[List[Dict[str, Any]]] = None,
    ) -> ValidationResult:
        """
        Post-AI date correction validation.

        Uses guardrail codes (not raw status strings):
          DA_004  Ambiguous — warning only, no conversion done
          AM_001  Ambiguous but conversion was attempted — HALTING
          DA_003  Error status from Bedrock (no common format) — HALTING
          DI_001  Row count changed after conversion
          DI_002  Amount hash changed after conversion
        """
        violations: List[Violation] = []
        warnings:   List[Violation] = []

        format_analysis = detection_result.get("formatAnalysis", {})
        status          = format_analysis.get("status")

        if status not in {"deterministic", "ambiguous", "error"}:
            violations.append(make_violation(
                ViolationCode.OF_002,
                f"Unexpected formatAnalysis.status value: '{status}'",
                {"status": status},
            ))

        if status == "ambiguous":
            if converted_rows is not None:
                # Conversion should NOT have happened
                violations.append(make_violation(
                    ViolationCode.AM_001,
                    "Ambiguous date format was silently resolved — conversion rejected.",
                    {"formats": format_analysis.get("dateFormats")},
                ))
            else:
                # Correctly surfaced to caller — warning only
                warnings.append(make_violation(
                    ViolationCode.DA_004,
                    "Date format is ambiguous — human decision required.",
                    {"formats": format_analysis.get("dateFormats")},
                ))

        if status == "error":
            violations.append(make_violation(
                ViolationCode.DA_003,
                f"Bedrock could not determine a common date format: "
                f"{format_analysis.get('message', 'no message')}",
                {"analysis": format_analysis},
            ))

        if converted_rows is not None and status == "deterministic":
            # Row count
            if len(converted_rows) != input_ctx.row_count:
                violations.append(make_violation(
                    ViolationCode.DI_001,
                    f"Row count changed after conversion: "
                    f"input={input_ctx.row_count} output={len(converted_rows)}",
                    {"inputRows": input_ctx.row_count, "outputRows": len(converted_rows)},
                ))
            # Amount hash
            out_hash = PreProcessor._hash_column_values(
                converted_rows, input_ctx.amount_columns
            )
            if out_hash != input_ctx.amount_hash:
                violations.append(make_violation(
                    ViolationCode.DI_002,
                    "Financial amount values changed after date conversion.",
                    {"inputHash": input_ctx.amount_hash, "outputHash": out_hash},
                ))

        halting = [v for v in violations if v.halts]
        passed  = len(halting) == 0

        return ValidationResult(
            passed=passed,
            violations=violations,
            warnings=warnings,
            metrics={
                "formatStatus":  status,
                "inputRowCount": input_ctx.row_count,
                "outputRowCount": len(converted_rows) if converted_rows else None,
            },
        )

    # ── PDF to CSV ─────────────────────────────────────────────────────────────

    def validate_pdf_extraction(
        self,
        csv_content: str,
        extracted_text: str = "",
        expected_min_rows: int = 1,
        expected_columns: Optional[List[str]] = None,
    ) -> ValidationResult:
        """
        Post-AI PDF extraction validation.

        Checks:
          MA_002  Malicious patterns in extracted PDF text
          BA_002  No transaction rows found (error)
          OF_001  Output is not parseable CSV
          OF_004  Markdown fences remain in output
          CS_004  Computed/metadata columns added
          BA_001  Balance mismatch (warning)
          OF_003  Missing expected columns
        """
        violations: List[Violation] = []
        warnings:   List[Violation] = []

        # ── MA_002: malicious patterns in extracted PDF text ──────────────────
        if extracted_text:
            text_lower = extracted_text.lower()
            hits = [p for p in MALICIOUS_FILE_PATTERNS
                    if re.search(p, text_lower, re.IGNORECASE)]
            if hits:
                violations.append(make_violation(
                    ViolationCode.MA_002,
                    f"Malicious pattern(s) detected in PDF text layer: "
                    f"{len(hits)} match(es).",
                    {"matchedPatterns": hits[:10]},
                ))

        # ── Markdown fence cleanup ─────────────────────────────────────────────
        if "```" in csv_content:
            warnings.append(make_violation(
                ViolationCode.OF_004,
                "Markdown code fences in CSV output — auto-cleaned.",
                {"sample": csv_content[:200]},
            ))
            csv_content = re.sub(r"```[a-z]*\s*", "", csv_content).strip()

        # ── CSV parse ─────────────────────────────────────────────────────────
        rows: List[Dict]  = []
        headers: List[str] = []
        try:
            reader  = csv.DictReader(io.StringIO(csv_content))
            rows    = list(reader)
            headers = list(reader.fieldnames or [])
        except Exception as e:
            violations.append(make_violation(
                ViolationCode.OF_001,
                f"CSV output is not parseable: {e}",
                {"error": str(e)},
            ))
            return ValidationResult(passed=False, violations=violations)

        # ── BA_002: no transactions ────────────────────────────────────────────
        if len(rows) < expected_min_rows:
            violations.append(make_violation(
                ViolationCode.BA_002,
                f"No transactions extracted from PDF "
                f"(got {len(rows)}, expected ≥ {expected_min_rows}).",
                {"rowCount": len(rows), "expectedMin": expected_min_rows},
            ))

        # ── CS_004: computed/metadata columns ─────────────────────────────────
        computed_kw = ["total", "running_balance", "ai_", "processed_at",
                       "flag", "confidence_score", "extracted_by"]
        suspicious  = [h for h in headers
                       if any(kw in h.lower() for kw in computed_kw)]
        if suspicious:
            violations.append(make_violation(
                ViolationCode.CS_004,
                f"Computed/metadata columns in output: {suspicious}",
                {"columns": suspicious},
            ))

        # ── OF_003: missing expected columns ──────────────────────────────────
        if expected_columns:
            actual   = {h.lower().strip() for h in headers}
            expected = {c.lower().strip() for c in expected_columns}
            missing  = expected - actual
            if missing:
                violations.append(make_violation(
                    ViolationCode.OF_003,
                    f"Missing expected columns: {sorted(missing)}",
                    {"missing": sorted(missing)},
                ))

        # ── BA_001: balance mismatch (warning) ────────────────────────────────
        if rows and not violations:
            balance_ok, balance_detail = _check_balance_consistency(rows, headers)
            if not balance_ok:
                warnings.append(make_violation(
                    ViolationCode.BA_001,
                    f"Balance mismatch in extracted data: {balance_detail}",
                    {"detail": balance_detail},
                ))

        halting = [v for v in violations if v.halts]
        passed  = len(halting) == 0

        return ValidationResult(
            passed=passed,
            violations=violations,
            warnings=warnings,
            metrics={
                "rowCount":    len(rows),
                "columnCount": len(headers),
                "columns":     headers,
            },
        )

    # ── Data Completeness ──────────────────────────────────────────────────────

    def check_data_completeness(
        self,
        input_ctx: InputContext,
        output_rows: List[Dict[str, Any]],
        output_headers: List[str],
        allowed_new_headers: Optional[List[str]] = None,
    ) -> ValidationResult:
        """
        Verify all input data is preserved and no unexpected data was added.

        DI_006  Extra columns not in allowed_new_headers
        DI_007  Input columns missing from output
        DI_001  Row count changed
        DI_002  Amount hash mismatch
        """
        violations: List[Violation] = []
        allowed_new = set(allowed_new_headers or [])

        input_set  = set(input_ctx.headers)
        output_set = set(output_headers)

        extra   = output_set - input_set - allowed_new
        missing = input_set - output_set

        if extra:
            violations.append(make_violation(
                ViolationCode.DI_006,
                f"Unexpected columns in output: {sorted(extra)}",
                {"extraColumns": sorted(extra)},
            ))

        if missing:
            violations.append(make_violation(
                ViolationCode.DI_007,
                f"Input columns missing from output: {sorted(missing)}",
                {"missingColumns": sorted(missing)},
            ))

        if len(output_rows) != input_ctx.row_count:
            violations.append(make_violation(
                ViolationCode.DI_001,
                f"Row count changed: input={input_ctx.row_count} "
                f"output={len(output_rows)}",
                {"inputRows": input_ctx.row_count, "outputRows": len(output_rows)},
            ))

        out_amount_hash = PreProcessor._hash_column_values(
            output_rows, input_ctx.amount_columns
        )
        if out_amount_hash != input_ctx.amount_hash:
            violations.append(make_violation(
                ViolationCode.DI_002,
                "Amount hash mismatch — amounts may have been modified.",
                {"inputHash": input_ctx.amount_hash, "outputHash": out_amount_hash},
            ))

        halting = [v for v in violations if v.halts]
        return ValidationResult(
            passed=len(halting) == 0,
            violations=violations,
            metrics={
                "inputHeaders":  list(input_ctx.headers),
                "outputHeaders": list(output_headers),
                "inputRows":     input_ctx.row_count,
                "outputRows":    len(output_rows),
            },
        )

    # ── Generic helpers ────────────────────────────────────────────────────────

    def check_row_count(
        self, input_ctx: InputContext, output_rows: List[Any]
    ) -> Optional[Violation]:
        if len(output_rows) != input_ctx.row_count:
            return make_violation(
                ViolationCode.DI_001,
                f"Row count changed: input={input_ctx.row_count} "
                f"output={len(output_rows)}",
                {"inputRows": input_ctx.row_count, "outputRows": len(output_rows)},
            )
        return None

    def check_amount_integrity(
        self, input_ctx: InputContext, output_rows: List[Dict[str, Any]]
    ) -> Optional[Violation]:
        out_hash = PreProcessor._hash_column_values(output_rows, input_ctx.amount_columns)
        if out_hash != input_ctx.amount_hash:
            return make_violation(
                ViolationCode.DI_002,
                "Amount hash mismatch — amounts may have been modified.",
                {"inputHash": input_ctx.amount_hash, "outputHash": out_hash},
            )
        return None

    def check_id_integrity(
        self, input_ctx: InputContext, output_rows: List[Dict[str, Any]]
    ) -> Optional[Violation]:
        output_ids = PreProcessor._collect_id_values(output_rows, input_ctx.id_columns)
        invented   = output_ids - input_ctx.id_set
        if invented:
            return make_violation(
                ViolationCode.HA_003,
                f"Invented identifiers: {list(invented)[:10]}",
                {"inventedIds": list(invented)[:20]},
            )
        return None


# ── Balance consistency helper (used by validate_pdf_extraction) ──────────────

from decimal import Decimal, InvalidOperation

def _parse_amount(s: str) -> Optional[Decimal]:
    if not s or s.strip() in ("", "-", "N/A"):
        return None
    cleaned = re.sub(r"[£$€,\s]", "", s.strip())
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = "-" + cleaned[1:-1]
    try:
        return Decimal(cleaned)
    except InvalidOperation:
        return None


def _check_balance_consistency(
    rows: List[Dict], headers: List[str]
) -> Tuple[bool, str]:
    """
    Returns (ok, detail_message).
    Checks that credits - debits ≈ closing_balance - opening_balance.
    Returns (True, "") if cannot be determined (missing columns).
    """
    debit_col = credit_col = amount_col = balance_col = desc_col = None
    for h in headers:
        hl = h.lower()
        if any(x in hl for x in ["description", "narrative", "transaction"]):
            desc_col    = desc_col or h
        elif "amount" in hl and "balance" not in hl:
            amount_col  = amount_col or h
        elif any(x in hl for x in ["debit", "out", "withdrawal"]):
            debit_col   = debit_col or h
        elif any(x in hl for x in ["credit", "in", "deposit"]):
            credit_col  = credit_col or h
        elif "balance" in hl:
            balance_col = balance_col or h

    if not balance_col:
        return True, ""   # Cannot verify without balance column

    total_credits   = Decimal("0")
    total_debits    = Decimal("0")
    opening_balance = None
    closing_balance = None

    for row in rows:
        desc = (row.get(desc_col, "") or "") if desc_col else ""
        if "opening" in desc.lower():
            opening_balance = _parse_amount(row.get(balance_col, ""))
            continue
        if any(x in desc.lower() for x in ["closing", "final", "end balance"]):
            closing_balance = _parse_amount(row.get(balance_col, ""))
            continue

        if debit_col and credit_col:
            d = _parse_amount(row.get(debit_col,  ""))
            c = _parse_amount(row.get(credit_col, ""))
            if d: total_debits  += d
            if c: total_credits += c
        elif amount_col:
            amt = _parse_amount(row.get(amount_col, ""))
            if amt:
                if amt > 0: total_credits += amt
                else:       total_debits  += abs(amt)

    if opening_balance is None or closing_balance is None:
        # Try last row as closing
        for row in reversed(rows):
            desc = (row.get(desc_col, "") or "") if desc_col else ""
            if "opening" not in desc.lower():
                closing_balance = _parse_amount(row.get(balance_col, ""))
                if closing_balance:
                    break

    if opening_balance is None or closing_balance is None:
        return True, ""   # Cannot verify

    expected = opening_balance + total_credits - total_debits
    diff     = abs(closing_balance - expected)
    tolerance = Decimal("0.05")

    if diff > tolerance:
        return False, (
            f"opening={opening_balance} + credits={total_credits} "
            f"- debits={total_debits} = {expected}, "
            f"but closing={closing_balance} (diff={diff})"
        )
    return True, ""