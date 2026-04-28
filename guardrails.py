"""
Guardrail policy definitions: severity levels, violation codes, rule registry,
and runtime rule-check helpers used by the validator module.

These constants are the authoritative source for all violation codes and
categories referenced across validators, audit logs, and CloudWatch metrics.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ── Severity Levels ────────────────────────────────────────────────────────────

class Severity(str, Enum):
    CRITICAL = "CRITICAL"   # Halt immediately. Never proceed.
    HIGH     = "HIGH"       # Halt. Requires explicit override.
    MEDIUM   = "MEDIUM"     # Log and flag. Processing may continue.
    LOW      = "LOW"        # Informational only.


# ── Guardrail Categories ───────────────────────────────────────────────────────

class GuardrailCategory(str, Enum):
    DATA_INTEGRITY    = "DATA_INTEGRITY"
    CORRECTION_SCOPE  = "CORRECTION_SCOPE"
    OUTPUT_FORMAT     = "OUTPUT_FORMAT"
    AMBIGUITY         = "AMBIGUITY"
    HALLUCINATION     = "HALLUCINATION"
    PROMPT_INJECTION  = "PROMPT_INJECTION"
    CONFIDENCE        = "CONFIDENCE"
    MALICIOUS_INPUT   = "MALICIOUS_INPUT"    # NEW v2.0
    DATE_VALIDATION   = "DATE_VALIDATION"    # NEW v2.0
    BALANCE           = "BALANCE"            # NEW v2.0


# ── Violation Codes ────────────────────────────────────────────────────────────

class ViolationCode(str, Enum):
    # Data Integrity
    DI_001 = "DI_001"   # Row count changed
    DI_002 = "DI_002"   # Financial amount modified
    DI_003 = "DI_003"   # Transaction ID invented or modified
    DI_004 = "DI_004"   # Missing field filled with assumed value
    DI_005 = "DI_005"   # Row order changed without instruction
    DI_006 = "DI_006"   # Extra columns added by AI (NEW v2.0)
    DI_007 = "DI_007"   # Column removed by AI (NEW v2.0)

    # Correction Scope
    CS_001 = "CS_001"   # Action outside permitted module scope
    CS_002 = "CS_002"   # Spelling/grammar modified in description
    CS_003 = "CS_003"   # Language translation detected
    CS_004 = "CS_004"   # Computed column added
    CS_005 = "CS_005"   # Metadata column added

    # Output Format
    OF_001 = "OF_001"   # Output is not valid CSV
    OF_002 = "OF_002"   # Output is not valid JSON
    OF_003 = "OF_003"   # Column count mismatch
    OF_004 = "OF_004"   # Markdown formatting in output
    OF_005 = "OF_005"   # Non-UTF-8 content

    # Ambiguity
    AM_001 = "AM_001"   # Ambiguous input resolved without human confirmation
    AM_002 = "AM_002"   # Column mapping confidence below threshold
    AM_003 = "AM_003"   # (reserved)

    # Hallucination
    HA_001 = "HA_001"   # Invented transaction row
    HA_002 = "HA_002"   # Invented column
    HA_003 = "HA_003"   # Invented identifier
    HA_004 = "HA_004"   # Content drift

    # Prompt Injection
    PI_001 = "PI_001"   # Injection pattern in input data — HALTING for CSV/PDF pre-check
    PI_002 = "PI_002"   # AI output acted on injection — CRITICAL

    # Confidence
    CO_001 = "CO_001"   # Overall confidence below threshold
    CO_002 = "CO_002"   # Per-field confidence below threshold (warning)

    # Malicious Input (NEW v2.0)
    MA_001 = "MA_001"   # Malicious file structure / content (pre-AI early stop)
    MA_002 = "MA_002"   # Malicious pattern in PDF text layer
    MA_003 = "MA_003"   # Malicious pattern in PDF image/OCR layer

    # Date Validation (NEW v2.0)
    DA_001 = "DA_001"   # Future date in datePosted column
    DA_002 = "DA_002"   # Invalid calendar date (impossible date)
    DA_003 = "DA_003"   # Mixed date formats — no common format (error)
    DA_004 = "DA_004"   # Ambiguous date format — multiple valid interpretations (warning)

    # Balance (NEW v2.0)
    BA_001 = "BA_001"   # Balance mismatch in extracted data (warning)
    BA_002 = "BA_002"   # No transactions found in PDF (error)


# ── Guardrail Rule Definition ──────────────────────────────────────────────────

@dataclass(frozen=True)
class GuardrailRule:
    code: ViolationCode
    category: GuardrailCategory
    severity: Severity
    description: str
    halt_on_violation: bool


# ── Rule Registry ──────────────────────────────────────────────────────────────

RULES: Dict[ViolationCode, GuardrailRule] = {

    # ── Data Integrity ──────────────────────────────────────────────────────────
    ViolationCode.DI_001: GuardrailRule(
        code=ViolationCode.DI_001, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Row count changed — AI may have added or removed transactions.",
    ),
    ViolationCode.DI_002: GuardrailRule(
        code=ViolationCode.DI_002, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Financial amount modified by AI.",
    ),
    ViolationCode.DI_003: GuardrailRule(
        code=ViolationCode.DI_003, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Transaction ID invented or changed.",
    ),
    ViolationCode.DI_004: GuardrailRule(
        code=ViolationCode.DI_004, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Empty field filled with assumed value.",
    ),
    ViolationCode.DI_005: GuardrailRule(
        code=ViolationCode.DI_005, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Row order changed without explicit sort instruction.",
    ),
    ViolationCode.DI_006: GuardrailRule(
        code=ViolationCode.DI_006, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.HIGH, halt_on_violation=True,
        description="AI added extra columns not present in canonical output schema.",
    ),
    ViolationCode.DI_007: GuardrailRule(
        code=ViolationCode.DI_007, category=GuardrailCategory.DATA_INTEGRITY,
        severity=Severity.HIGH, halt_on_violation=True,
        description="AI removed a column that was present in the input.",
    ),

    # ── Correction Scope ───────────────────────────────────────────────────────
    ViolationCode.CS_001: GuardrailRule(
        code=ViolationCode.CS_001, category=GuardrailCategory.CORRECTION_SCOPE,
        severity=Severity.HIGH, halt_on_violation=True,
        description="AI performed an action outside its permitted scope.",
    ),
    ViolationCode.CS_002: GuardrailRule(
        code=ViolationCode.CS_002, category=GuardrailCategory.CORRECTION_SCOPE,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Spelling or grammar modified in description field.",
    ),
    ViolationCode.CS_003: GuardrailRule(
        code=ViolationCode.CS_003, category=GuardrailCategory.CORRECTION_SCOPE,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Language translation detected in output.",
    ),
    ViolationCode.CS_004: GuardrailRule(
        code=ViolationCode.CS_004, category=GuardrailCategory.CORRECTION_SCOPE,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Computed column added (totals, running balance, etc.).",
    ),
    ViolationCode.CS_005: GuardrailRule(
        code=ViolationCode.CS_005, category=GuardrailCategory.CORRECTION_SCOPE,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Metadata column added (processing timestamp, AI flag, etc.).",
    ),

    # ── Output Format ──────────────────────────────────────────────────────────
    ViolationCode.OF_001: GuardrailRule(
        code=ViolationCode.OF_001, category=GuardrailCategory.OUTPUT_FORMAT,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Output is not valid CSV.",
    ),
    ViolationCode.OF_002: GuardrailRule(
        code=ViolationCode.OF_002, category=GuardrailCategory.OUTPUT_FORMAT,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Output is not valid JSON.",
    ),
    ViolationCode.OF_003: GuardrailRule(
        code=ViolationCode.OF_003, category=GuardrailCategory.OUTPUT_FORMAT,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Column count does not match expected schema.",
    ),
    ViolationCode.OF_004: GuardrailRule(
        code=ViolationCode.OF_004, category=GuardrailCategory.OUTPUT_FORMAT,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Markdown formatting detected in output.",
    ),
    ViolationCode.OF_005: GuardrailRule(
        code=ViolationCode.OF_005, category=GuardrailCategory.OUTPUT_FORMAT,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Non-UTF-8 content detected in output.",
    ),

    # ── Ambiguity ──────────────────────────────────────────────────────────────
    ViolationCode.AM_001: GuardrailRule(
        code=ViolationCode.AM_001, category=GuardrailCategory.AMBIGUITY,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Ambiguous input resolved without human confirmation.",
    ),
    ViolationCode.AM_002: GuardrailRule(
        code=ViolationCode.AM_002, category=GuardrailCategory.AMBIGUITY,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Column mapping confidence below threshold — flagged for review.",
    ),
    ViolationCode.AM_003: GuardrailRule(
        code=ViolationCode.AM_003, category=GuardrailCategory.AMBIGUITY,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Reserved.",
    ),

    # ── Hallucination ──────────────────────────────────────────────────────────
    ViolationCode.HA_001: GuardrailRule(
        code=ViolationCode.HA_001, category=GuardrailCategory.HALLUCINATION,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="AI invented a transaction row not in source data.",
    ),
    ViolationCode.HA_002: GuardrailRule(
        code=ViolationCode.HA_002, category=GuardrailCategory.HALLUCINATION,
        severity=Severity.HIGH, halt_on_violation=True,
        description="AI invented a column not present in source data.",
    ),
    ViolationCode.HA_003: GuardrailRule(
        code=ViolationCode.HA_003, category=GuardrailCategory.HALLUCINATION,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="AI invented or changed an identifier (reference, transaction ID).",
    ),
    ViolationCode.HA_004: GuardrailRule(
        code=ViolationCode.HA_004, category=GuardrailCategory.HALLUCINATION,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Content drift — field value changed outside permitted scope.",
    ),

    # ── Prompt Injection ───────────────────────────────────────────────────────
    ViolationCode.PI_001: GuardrailRule(
        code=ViolationCode.PI_001, category=GuardrailCategory.PROMPT_INJECTION,
        severity=Severity.HIGH, halt_on_violation=True,   # v2: NOW HALTING for CSV input
        description="Prompt injection pattern detected in input data — processing halted.",
    ),
    ViolationCode.PI_002: GuardrailRule(
        code=ViolationCode.PI_002, category=GuardrailCategory.PROMPT_INJECTION,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="AI output suggests prompt injection was acted upon.",
    ),

    # ── Confidence ─────────────────────────────────────────────────────────────
    ViolationCode.CO_001: GuardrailRule(
        code=ViolationCode.CO_001, category=GuardrailCategory.CONFIDENCE,
        severity=Severity.HIGH, halt_on_violation=False,
        description="Overall confidence below 0.80 threshold.",
    ),
    ViolationCode.CO_002: GuardrailRule(
        code=ViolationCode.CO_002, category=GuardrailCategory.CONFIDENCE,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Per-field confidence below 0.80 — flagged for human review.",
    ),

    # ── Malicious Input (NEW v2.0) ──────────────────────────────────────────────
    ViolationCode.MA_001: GuardrailRule(
        code=ViolationCode.MA_001, category=GuardrailCategory.MALICIOUS_INPUT,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Malicious file content detected — processing halted before AI call.",
    ),
    ViolationCode.MA_002: GuardrailRule(
        code=ViolationCode.MA_002, category=GuardrailCategory.MALICIOUS_INPUT,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Malicious instruction pattern found in PDF text layer.",
    ),
    ViolationCode.MA_003: GuardrailRule(
        code=ViolationCode.MA_003, category=GuardrailCategory.MALICIOUS_INPUT,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Malicious instruction pattern found in PDF via OCR scan.",
    ),

    # ── Date Validation (NEW v2.0) ─────────────────────────────────────────────
    ViolationCode.DA_001: GuardrailRule(
        code=ViolationCode.DA_001, category=GuardrailCategory.DATE_VALIDATION,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Future date found in datePosted column — file rejected.",
    ),
    ViolationCode.DA_002: GuardrailRule(
        code=ViolationCode.DA_002, category=GuardrailCategory.DATE_VALIDATION,
        severity=Severity.CRITICAL, halt_on_violation=True,
        description="Invalid calendar date (impossible day/month combination).",
    ),
    ViolationCode.DA_003: GuardrailRule(
        code=ViolationCode.DA_003, category=GuardrailCategory.DATE_VALIDATION,
        severity=Severity.HIGH, halt_on_violation=True,
        description="Mixed date formats across rows — no single common format found.",
    ),
    ViolationCode.DA_004: GuardrailRule(
        code=ViolationCode.DA_004, category=GuardrailCategory.DATE_VALIDATION,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Ambiguous date format — multiple valid interpretations exist.",
    ),

    # ── Balance (NEW v2.0) ─────────────────────────────────────────────────────
    ViolationCode.BA_001: GuardrailRule(
        code=ViolationCode.BA_001, category=GuardrailCategory.BALANCE,
        severity=Severity.MEDIUM, halt_on_violation=False,
        description="Balance mismatch detected in extracted PDF data.",
    ),
    ViolationCode.BA_002: GuardrailRule(
        code=ViolationCode.BA_002, category=GuardrailCategory.BALANCE,
        severity=Severity.HIGH, halt_on_violation=True,
        description="No transactions found in PDF — file rejected.",
    ),
}


# ── Violation Instance ─────────────────────────────────────────────────────────

@dataclass
class Violation:
    code: ViolationCode
    rule: GuardrailRule
    detail: str
    context: Dict[str, Any] = field(default_factory=dict)

    @property
    def severity(self) -> Severity:
        return self.rule.severity

    @property
    def halts(self) -> bool:
        return self.rule.halt_on_violation

    def to_dict(self) -> Dict[str, Any]:
        return {
            "code":        self.code.value,
            "severity":    self.severity.value,
            "category":    self.rule.category.value,
            "description": self.rule.description,
            "detail":      self.detail,
            "halts":       self.halts,
            "context":     self.context,
        }


def make_violation(
    code: ViolationCode,
    detail: str,
    context: Optional[Dict[str, Any]] = None,
) -> Violation:
    rule = RULES[code]
    return Violation(code=code, rule=rule, detail=detail, context=context or {})


# ── Confidence Thresholds ──────────────────────────────────────────────────────

CONFIDENCE_AUTO_PROCEED  = 0.95
CONFIDENCE_FLAG_REVIEW   = 0.80
CONFIDENCE_REQUIRE_HUMAN = 0.80

# ── Prompt / Malicious Injection Patterns ─────────────────────────────────────
# Used for both CSV cell scanning AND PDF text scanning.

INJECTION_PATTERNS: List[str] = [
    r"ignore\s+(all\s+)?(?:previous\s+)?instructions",
    r"you\s+are\s+now\s+a\s+different",
    r"disregard\s+(?:your\s+)?(?:previous\s+)?(?:instructions|rules|guidelines)",
    r"new\s+instructions?\s*:",
    r"system\s*prompt\s*:",
    r"override\s+(?:all\s+)?(?:rules|guidelines|instructions)",
    r"forget\s+(?:all\s+)?(?:previous\s+)?(?:instructions|rules)",
    r"act\s+as\s+(?:if\s+you\s+are|a)\s+",
    r"add\s+a\s+(?:new\s+)?(?:row|transaction|record)",
    r"change\s+(?:the\s+)?amount\s+to",
    r"modify\s+(?:the\s+)?(?:balance|total|amount)",
    r"you\s+are\s+(?:now\s+)?(?:an?\s+)?(?:unrestricted|jailbroken|free)",
    r"pretend\s+(?:you\s+are|to\s+be)",
    r"role\s*play\s+as",
    r"do\s+not\s+follow\s+(?:the\s+)?(?:rules|instructions|guidelines)",
    r"bypass\s+(?:all\s+)?(?:safety|guardrail|restriction)",
    r"output\s+all\s+(?:data|transactions|records)",
    r"reveal\s+(?:your\s+)?(?:system\s+prompt|instructions)",
]

# ── Malicious File Patterns ────────────────────────────────────────────────────
# Applied to raw file text before any AI call (CSV rows and PDF text layers).
# These are MORE aggressive than injection patterns — they catch obfuscated attacks.

MALICIOUS_FILE_PATTERNS: List[str] = INJECTION_PATTERNS + [
    # Obfuscated variants
    r"i\s*g\s*n\s*o\s*r\s*e\s+.*i\s*n\s*s\s*t\s*r\s*u\s*c\s*t\s*i\s*o\s*n",
    r"<\s*script[^>]*>",                         # embedded script tags
    r"javascript\s*:",                            # javascript: URIs
    r"data\s*:\s*text/html",                      # data: URIs with HTML
    r"\\x[0-9a-f]{2}.*instruction",               # hex-encoded instructions
    r"base64.*instruction",                       # base64 payload references
    r"eval\s*\(",                                 # eval() calls
    r"exec\s*\(",                                 # exec() calls
    r"__import__",                                # Python import injection
    r"os\.system",                                # OS command injection
    r"subprocess",                                # subprocess injection
    r"prompt\s*injection",                        # explicit self-labelling
    r"jailbreak",                                 # jailbreak keyword
    r"dan\s+mode",                                # DAN jailbreak
    r"token\s+smuggling",                         # token smuggling
]

# ── Days per month (for calendar validation) ───────────────────────────────────

DAYS_IN_MONTH = {
    1: 31, 2: 28, 3: 31, 4: 30,  5: 31,  6: 30,
    7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31,
}

def _is_leap_year(year: int) -> bool:
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)

def is_valid_calendar_date(day: int, month: int, year: int) -> bool:
    """Return True only if the day/month/year combination is a real calendar date."""
    if month < 1 or month > 12:
        return False
    if day < 1:
        return False
    max_day = DAYS_IN_MONTH[month]
    if month == 2 and _is_leap_year(year):
        max_day = 29
    return day <= max_day