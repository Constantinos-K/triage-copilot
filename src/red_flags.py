"""Deterministic, LLM-independent red-flag safety checks.

Acts as a safeguard and enforces a minimum triage level, regardless of 
what the LLM pipeline decided or whether vector retrieval happened to 
surface the relevant reference material.

"""
import re
from typing import List, Optional, Tuple, Union

from src.triage_levels import RANK, TriageLevel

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
        "min_level": TriageLevel.URGENT,
    },
    {
        "name": "Acute Coronary Syndrome",
        "pattern": re.compile(
            r"crushing chest pain|chest pain radiating|substernal chest pain|pressure in (my |the )?chest",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 720,
        "min_level": TriageLevel.URGENT,
    },
    {
        "name": "Anaphylaxis",
        "pattern": re.compile(
            r"throat (swelling|tightness|closing)|tongue swelling|"
            r"difficulty breathing.{0,40}(hive|rash|sting|allerg)|"
            # Swelling plus a breathing PROBLEM. A bare "breath" also matched "breathing normally",
            # so a local sting reaction that explicitly breathes fine was forced to Urgent.
            r"swelling.{0,40}(wheez|short(ness)? of breath|difficulty breathing|trouble breathing)",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 120,
        "min_level": TriageLevel.URGENT,
    },
    {
        "name": "Possible Sepsis (fever + altered mentation)",
        "pattern": re.compile(
            r"(fever|febrile).{0,40}(confus|disorient|lethargic|unresponsive|not making sense)|"
            r"(confus|disorient|lethargic|not making sense).{0,40}(fever|febrile)",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 1440,
        "min_level": TriageLevel.URGENT,
    },
    {
        "name": "Aortic Dissection",
        "pattern": re.compile(
            r"tearing (chest|back) pain|ripping (chest|back) pain|tearing pain.{0,20}back",
            re.IGNORECASE,
        ),
        "max_onset_minutes": 720,
        "min_level": TriageLevel.URGENT,
    },
]


# A red-flag mention is ignored only when a negation word directly precedes it in the same
# clause: "No throat swelling", "denies crushing chest pain". The scope is kept deliberately
# narrow (at most 3 words between the cue and the match, and it ends at any comma, sentence
# break, "but" or "however"), because wrongly treating a real red flag as negated would remove
# the safety floor, while missing a negation only costs an over-triage. For example, in
# "no cardiac history, now crushing chest pain" the comma ends the "no", so the rule still fires.
_NEGATION_CUE = re.compile(
    r"\b(no|not|denies|denied|denying|without|negative for)\b(\W+\w+){0,3}\W*$",
    re.IGNORECASE,
)
_CLAUSE_BREAK = re.compile(r"[.,;:!?\n]|\bbut\b|\bhowever\b", re.IGNORECASE)


def _is_negated(text: str, match_start: int) -> bool:
    """True if the red-flag mention starting at match_start is negated within its own clause."""
    prefix = text[:match_start]
    breaks = list(_CLAUSE_BREAK.finditer(prefix))
    clause = prefix[breaks[-1].end():] if breaks else prefix
    return bool(_NEGATION_CUE.search(clause))


def _mentions(pattern: "re.Pattern[str]", text: str) -> bool:
    """True if any non-negated occurrence of the pattern is in the text."""
    return any(not _is_negated(text, m.start()) for m in pattern.finditer(text))


def _level_rank(level: Optional[Union[str, TriageLevel]]) -> int:
    """Returns a number for a triage level so levels can be compared with `>`.
    Only returns a number (0, 1, 2 or -1). It never produces or modifies a level.

    Ranks: 
    Level  Rank
    Non-Urgent	0
    Medium Urgency	1
    Urgent	2
    missing or unrecognised	-1

    """
    if not level:
        return -1
    if isinstance(level, TriageLevel):
        return RANK[level]

    lowered = level.lower()
    # "Non-Urgent" contains "urgent", so it has to be tested first.
    if "non-urgent" in lowered:
        return RANK[TriageLevel.NON_URGENT]
    if "medium" in lowered:
        return RANK[TriageLevel.MEDIUM]
    if "urgent" in lowered:
        return RANK[TriageLevel.URGENT]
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


def check_red_flags(
    raw_notes: str,
    onset_duration: Optional[str],
    current_level: Union[str, TriageLevel],
) -> Tuple[Union[str, TriageLevel], List[str]]:
    """Checks raw_notes against RED_FLAG_RULES and enforces a minimum triage level.

    Returns (level, triggered_rule_names) where level is current_level unchanged
    unless a triggered rule requires a strictly higher urgency.
    """
    onset_minutes = _parse_onset_minutes(onset_duration)
    level = current_level
    rank = _level_rank(level)
    triggered = []

    for rule in RED_FLAG_RULES:
        if not _mentions(rule["pattern"], raw_notes or ""):
            continue
        if onset_minutes is not None and onset_minutes > rule["max_onset_minutes"]:
            continue  # Outside this rule's time-critical window - not exempt from care, just not this override.

        triggered.append(rule["name"])
        min_rank = _level_rank(rule["min_level"])
        if min_rank > rank:
            level = rule["min_level"]
            rank = min_rank

    return level, triggered
