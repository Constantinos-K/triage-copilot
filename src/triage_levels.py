"""The canonical triage levels, defined once.

These three strings previously appeared as loose literals in the classifier prompt, the red-flag
rules, the ranking helper and the API defaults - four places that could silently drift apart. This
module is the single source of truth: everything else imports from here.

It deliberately has no dependencies on the rest of the package so both `red_flags.py` and
`agents_workflow.py` can import it without a circular import.
"""
from enum import Enum
from typing import Dict, Optional, Union


class TriageLevel(str, Enum):
    """The only triage levels the system may emit.

    Subclassing `str` means a member *is* its string - it compares equal to the raw value and
    serialises straight to JSON as e.g. "Urgent (High Risk)", so nothing downstream needs to
    convert it.
    """
    NON_URGENT = "Non-Urgent (Low Risk)"
    MEDIUM = "Medium Urgency (Medium Risk)"
    URGENT = "Urgent (High Risk)"


# Severity ordering, used to decide whether a red-flag rule would actually raise the level.
RANK: Dict[TriageLevel, int] = {
    TriageLevel.NON_URGENT: 0,
    TriageLevel.MEDIUM: 1,
    TriageLevel.URGENT: 2,
}

# Rendered into the classifier prompt so the allowed answers can never drift from the enum.
ALLOWED_LEVELS_PROMPT = " or ".join(f'"{level.value}"' for level in TriageLevel)


def coerce_level(raw: Optional[Union[str, TriageLevel]]) -> TriageLevel:
    """Maps whatever the LLM returned onto a canonical level.

    Asking a model for an exact string is a request, not a guarantee: `response_format=json_object`
    ensures valid JSON, not that "assigned_triage_level" holds one of our three values. This is the
    boundary where that untrusted text becomes a value the rest of the system can rely on.

    Unrecognised input resolves to URGENT rather than NON_URGENT. If we cannot tell what the
    classifier meant, over-triaging is the survivable error.
    """
    if isinstance(raw, TriageLevel):
        return raw
    if not isinstance(raw, str) or not raw.strip():
        return TriageLevel.URGENT

    lowered = raw.strip().lower()

    for level in TriageLevel:
        if lowered == level.value.lower():
            return level

    # Substring fallback for near-misses like "Urgent" or "High Urgency". Non-urgent MUST be
    # checked first: the string "Non-Urgent" contains "urgent" and would otherwise match below.
    if "non-urgent" in lowered or "nonurgent" in lowered or "low risk" in lowered:
        return TriageLevel.NON_URGENT
    if "medium" in lowered or "moderate" in lowered:
        return TriageLevel.MEDIUM
    if "urgent" in lowered or "high risk" in lowered or "emergen" in lowered:
        return TriageLevel.URGENT

    return TriageLevel.URGENT
