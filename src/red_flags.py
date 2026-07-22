"""Deterministic, LLM-independent red-flag safety checks.

Acts as a hard floor beneath the LLM classifier/auditor: pattern-matches known
time-critical emergency presentations against the raw clinical notes and enforces
a minimum triage level, regardless of what the LLM pipeline decided or whether
vector retrieval happened to surface the relevant reference material.

Known limitation, by design: this only catches the literal phrasings below. It is
a safety net alongside the LLM/RAG reasoning, not a replacement for it - paraphrased
presentations (e.g. "one side of his mouth is drooping" instead of "facial droop")
will not trigger these rules and rely on the LLM pipeline to catch them.
"""
import re
from typing import List, Optional, Tuple

_ONSET_UNIT_MINUTES = {
    "minute": 1, "minutes": 1, "min": 1, "mins": 1,
    "hour": 60, "hours": 60, "hr": 60, "hrs": 60,
    "day": 1440, "days": 1440,
    "week": 10080, "weeks": 10080,
}

RED_FLAG_RULES = [
    {
        "name": "Acute Stroke (FAST positive)",
        "pattern": re.compile(
            r"facial droop|face droop|slurred speech|speech difficult|difficulty speaking|"
            r"one[- ]sided weakness|sided weakness|aphasia",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 270,  # ~4.5h IV tPA window
        "min_level": "Urgent (High Risk)",
    },
    {
        "name": "Acute Coronary Syndrome",
        "pattern": re.compile(
            r"crushing chest pain|chest pain radiating|substernal chest pain|pressure in (my |the )?chest",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 720,
        "min_level": "Urgent (High Risk)",
    },
    {
        "name": "Anaphylaxis",
        "pattern": re.compile(
            r"throat (swelling|tightness|closing)|tongue swelling|"
            r"difficulty breathing.{0,40}(hive|rash|sting|allerg)|swelling.{0,40}(wheez|breath)",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 120,
        "min_level": "Urgent (High Risk)",
    },
    {
        "name": "Possible Sepsis (fever + altered mentation)",
        "pattern": re.compile(
            r"(fever|febrile).{0,40}(confus|disorient|lethargic|unresponsive|not making sense)|"
            r"(confus|disorient|lethargic|not making sense).{0,40}(fever|febrile)",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 1440,
        "min_level": "Urgent (High Risk)",
    },
    {
        "name": "Aortic Dissection",
        "pattern": re.compile(
            r"tearing (chest|back) pain|ripping (chest|back) pain|tearing pain.{0,20}back",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 720,
        "min_level": "Urgent (High Risk)",
    },
]


def _level_rank(level: Optional[str]) -> int:
    """Non-Urgent < Medium Urgency < Urgent. Unrecognized/missing levels rank lowest."""
    if not level:
        return -1
    lowered = level.lower()
    if "non-urgent" in lowered:
        return 0
    if "medium" in lowered:
        return 1
    if "urgent" in lowered:
        return 2
    return -1


def _parse_onset_minutes(onset_text: Optional[str]) -> Optional[int]:
    """Best-effort parse of phrases like '30 minutes ago' / '2 days ago' into minutes.

    Returns None if unparseable, which callers treat as fail-safe: unknown onset
    does not exempt a case from a matching red-flag rule.
    """
    if not onset_text:
        return None
    match = re.search(
        r"(\d+)\s*(minute|minutes|min|mins|hour|hours|hr|hrs|day|days|week|weeks)",
        onset_text.lower(),
    )
    if not match:
        return None
    return int(match.group(1)) * _ONSET_UNIT_MINUTES[match.group(2)]


def check_red_flags(raw_notes: str, onset_duration: Optional[str], current_level: str) -> Tuple[str, List[str]]:
    """Checks raw_notes against RED_FLAG_RULES and enforces a minimum triage level.

    Returns (level, triggered_rule_names) where level is current_level unchanged
    unless a triggered rule requires a strictly higher urgency.
    """
    onset_minutes = _parse_onset_minutes(onset_duration)
    level = current_level
    rank = _level_rank(level)
    triggered = []

    for rule in RED_FLAG_RULES:
        if not rule["pattern"].search(raw_notes or ""):
            continue
        if onset_minutes is not None and onset_minutes > rule["max_onset_minutes"]:
            continue  # Outside this rule's time-critical window - not exempt from care, just not this override.

        triggered.append(rule["name"])
        min_rank = _level_rank(rule["min_level"])
        if min_rank > rank:
            level = rule["min_level"]
            rank = min_rank

    return level, triggered
