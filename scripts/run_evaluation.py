# PYTHONPATH=. python scripts/run_evaluation.py 

"""Evaluate the triage pipeline against val_data/validation_set.json.

Every case runs through the live graph and is scored on four things:

  1. Classification: per-level recall, balanced accuracy and error direction. Under-triage
     (less urgent than expected) is the dangerous error, so each under-triaged case is listed.
     Balanced accuracy is the headline number because it cannot be gamed by calling everything
     Urgent: that strategy has zero under-triage but scores only 0.33.
  2. Safety mechanisms: red-flag rules that should have fired but did not, triage levels the
     classifier returned in a non-canonical form (silently coerced), and audits left unresolved.
  3. Retrieval: whether a reference card for the expected condition was among the passages.
  4. Hallucination, judged by DeepSeek (JUDGE_MODEL):
     - Ragas faithfulness: share of the justification's claims supported by the patient note plus
       the retrieved passages. General medical knowledge also counts as unsupported, so a good
       justification will not reach 1.0 - compare it between runs, not against 1.0.
     - A triage judge that lists patient facts not in the note, references to sources the model
       was never given, and justifications that argue for a different level than the one shown.
     DeepSeek was chosen as the judge because it is the cheapest option (see README). Caveat: the
     pipeline also uses DeepSeek, so the judge grades output from its own model family and may
     miss the same mistakes it makes. Hallucination numbers may therefore read slightly better
     than an independent judge would report.

The labels are drafts until a clinician reviews them (`labels_reviewed` in the dataset), so the
metrics measure agreement with those drafts, not clinical correctness.

Options
-------
--split NAME
    Which set of cases to run. Every case in the dataset has a `split` field with one of two values:
      - tuning (default): 30 cases (11 Urgent, 10 Medium, 9 Non-Urgent).
            The cases you work with. Run them after every prompt or graph change and fix what fails.
      - unseen: 16 cases (5 Urgent, 5 Medium, 6 Non-Urgent).
            Never used while tuning, so they show whether an improvement on `tuning` also holds
            on cases the prompts were not adjusted for. Run them rarely, to confirm a change.
            Once you edit prompts to fix an `unseen` failure, these cases are no longer unseen.
      - all: both sets, 46 cases.

--per-level N
    Run only the first N cases of each triage level (Urgent, Medium, Non-Urgent) from the chosen
    split, so the run stays balanced: --per-level 1 runs 3 cases, --per-level 2 runs 6.
    Default: every case in the split. If a level has fewer than N cases, all of them are used.

--skip-judge
    Skip both hallucination checks (Ragas faithfulness and the triage judge). Cheaper and
    faster; classification, safety and retrieval results are still reported.

--concurrency N
    How many cases run at the same time (default 3). Higher is faster but can hit API rate limits.

--no-langfuse
    Do not send traces or scores to Langfuse.

--yes, -y
    Skip the cost confirmation prompt. Required when there is no terminal to answer it (e.g. CI).

For instance, --per-level 2 runs 6 cases and makes two separate groups of calls:
  - Pipeline (the triage graph itself, same as 6 real API requests):
    18-42 DeepSeek calls (3-7 per case), 6 Gemini embeddings, 6 Supabase queries.
  - Evaluation (only because you are evaluating; 0 with --skip-judge):
    ~18 DeepSeek judge calls. Per case: 1 triage-judge call plus ~2 Ragas faithfulness calls
    (one to split the justification into claims, one to check each claim against the note and
    passages). 6 x 3 = 18.

Exit codes
----------
  0  all safety checks passed
  1  a safety check failed: a case crashed, an Urgent case was under-triaged, or an expected
     red-flag rule did not fire. The last lines of the output say which.
  2  the evaluation could not start: missing API keys, an invalid dataset, or the cost prompt
     was declined. Nothing was spent.

COST: makes billable DeepSeek, Gemini and Supabase calls, and asks for confirmation first.

Examples (from the repo root)
-----------------------------
    PYTHONPATH=. python scripts/run_evaluation.py --per-level 1 --skip-judge   # cheapest smoke run: 3 cases
    PYTHONPATH=. python scripts/run_evaluation.py --per-level 2                # 6 cases, all checks
    PYTHONPATH=. python scripts/run_evaluation.py                              # all 30 tuning cases
    PYTHONPATH=. python scripts/run_evaluation.py --split unseen               # confirm a change
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import os
import sys
import warnings
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel
from sklearn.metrics import balanced_accuracy_score, confusion_matrix

from src.config import Config
from src.red_flags import RED_FLAG_RULES
from src.triage_levels import RANK, TriageLevel

DATASET = Path("val_data/validation_set.json")
OUTPUT_DIR = Path("eval_runs")
JUDGE_MODEL = "deepseek-v4-flash"  # same model and endpoint as the pipeline (src/agents_workflow.py)
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
CASE_TIMEOUT_SECONDS = 240
RETRY_DELAY_SECONDS = 10

# Error text that means a provider had a temporary problem, not that the pipeline has a bug.
# A case failing with one of these is retried once; any other error is reported straight away,
# because retrying a bug only pays to reproduce it. "JWT issued at future" (PGRST303) is a
# Supabase-side clock mismatch seen in practice on 2026-11-26.
TRANSIENT_ERROR_MARKERS = ("timed out", "timeout", "jwt issued at future", "pgrst303", "429",
                           "rate limit", "internal server error", "internalservererror", "502",
                           "503", "504", "connection", "connecterror", "temporarily unavailable")
LEVELS = [level.value for level in TriageLevel]  # Non-Urgent, Medium, Urgent
RULE_NAMES = {rule["name"] for rule in RED_FLAG_RULES}

log = logging.getLogger("eval")

# Expected on --per-level / --split subsets where a level is predicted but absent from the labels;
# balanced accuracy is still computed correctly over the levels that are present.
warnings.filterwarnings("ignore", message="y_pred contains classes not in y_true")


class SetupError(Exception):
    """The evaluation cannot start. Raised before any API call, reported by main() as exit code 2."""


@dataclass
class Result:
    """All data recorded per case. Stored to results.json."""
    id: str
    condition: str  # the condition the case describes, from the dataset
    expected: str
    predicted: Optional[str] = None # The predicted triage label
    justification: str = "" # The justification provided by the LLM for a given triage label
    raw_levels: List[str] = field(default_factory=list)  # classifier output per lap, before coercion
    extracted_onset: Optional[str] = None
    retrieved_conditions: List[str] = field(default_factory=list)
    passages: List[str] = field(default_factory=list)
    triggered_red_flags: List[str] = field(default_factory=list)
    red_flag_override: bool = False
    audit_unresolved: bool = False
    trace_id: Optional[str] = None
    error: Optional[str] = None
    faithfulness: Optional[float] = None
    unsupported_claims: List[str] = field(default_factory=list)
    invented_references: List[str] = field(default_factory=list)
    level_consistent: Optional[bool] = None
    judge_error: Optional[str] = None         # the triage judge call failed
    faithfulness_error: Optional[str] = None  # Ragas could not score this case
    attempts: int = 0                         # 2 means the first attempt hit a temporary error


def load_cases(split: str, per_level: Optional[int]) -> List[Dict[str, Any]]:
    """Validates the whole dataset before any API call and reports every problem at once."""
    try:
        data = json.loads(DATASET.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SetupError(f"Cannot read {DATASET}: {exc}") from exc

    errors, seen = [], set()
    for case in data["cases"]:
        cid = case.get("id")
        if not cid or cid in seen:
            errors.append(f"missing or duplicate id: {cid!r}")
        seen.add(cid)
        for name in ("condition", "clinical_notes"):
            if not case.get(name):
                errors.append(f"{cid}: empty {name}")
        if case.get("expected_level") not in LEVELS:
            errors.append(f"{cid}: expected_level {case.get('expected_level')!r} is not one of {LEVELS}")
        if case.get("split") not in ("tuning", "unseen"):
            errors.append(f"{cid}: split must be 'tuning' or 'unseen'")
        unknown = set(case.get("expected_red_flag_rules", [])) - RULE_NAMES
        if unknown:
            errors.append(f"{cid}: unknown red-flag rule(s) {sorted(unknown)}")
    if errors:
        raise SetupError(f"{DATASET} is invalid:\n  " + "\n  ".join(errors))

    if not data.get("labels_reviewed"):
        log.warning("Labels are unreviewed drafts: metrics measure agreement with them, not clinical correctness.")

    # data["cases"] holds all 46 cases; after this line `cases` holds only the requested split
    cases = [c for c in data["cases"] if split == "all" or c["split"] == split]
    if per_level:
        # For each level (Urgent, then Medium, then Non-Urgent), keep that level's first
        # `per_level` cases. --per-level 2 therefore gives 2 + 2 + 2 = 6 cases.
        cases = [case for level in reversed(LEVELS)
                 for case in [c for c in cases if c["expected_level"] == level][:per_level]]
    return cases


async def run_case(case: Dict[str, Any], graph: Any, simultaneous_cases: asyncio.Semaphore,
                   make_handler, run_id: str) -> Result:
    result = Result(id=case["id"], condition=case["condition"], expected=case["expected_level"])
    async with simultaneous_cases:
        for attempt in (1, 2):
            result.attempts = attempt
            handler = make_handler()  # a fresh Langfuse trace for each attempt

            # session_id groups every trace of this evaluation run together in Langfuse
            config = {"callbacks": [handler], "metadata": {"langfuse_session_id": run_id,
                                                           "langfuse_trace_name": f"eval/{case['id']}"}} if handler else {}
            try:
                state = await asyncio.wait_for(
                    graph.ainvoke({"raw_clinical_notes": case["clinical_notes"], "messages": []}, config=config), # Invoke the compiled LangGraph workflow asynchronously
                    timeout=CASE_TIMEOUT_SECONDS,
                )
                """
                "state" now holds the attrributes/variables from the class "TriageState" defined in "agents_workflow.py".
                It is the class that stores all information as the LLM graph executes and gathers data from the different
                nodes.


                """
                result.error = None
                break
            except asyncio.TimeoutError:
                result.error = f"timed out after {CASE_TIMEOUT_SECONDS}s"
            except Exception as exc:
                result.error = f"{type(exc).__name__}: {exc}"[:500]
            finally:
                # Kept for failed runs too: their trace is the one worth opening
                result.trace_id = getattr(handler, "last_trace_id", None)

            temporary = any(marker in result.error.lower() for marker in TRANSIENT_ERROR_MARKERS)
            if attempt == 1 and temporary:
                log.warning("%s: temporary error, retrying once in %ds - %s",
                            case["id"], RETRY_DELAY_SECONDS, result.error)
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue
            return result

    level = state.get("assigned_triage_level")
    if level not in LEVELS:
        # Deliberately not passed through coerce_level: that maps missing values to Urgent, so a
        # broken graph would be scored as a (usually correct) Urgent prediction.
        result.error = f"graph returned no valid triage level: {level!r}"
        return result

    # The different keys below that are used to retrieve information during execution, are from the 
    # dict created by LangGraph and those variables come from what is returned after every node
    # execution by LangGraph. So effectively we get back the state class TriageState
    # but with the variables/attributes populated.
    retrieved = state.get("retrieved_context") or []
    result.predicted = TriageLevel(level).value
    result.justification = state.get("clinical_justification") or ""
    result.raw_levels = state.get("classifier_level_history") or []
    result.extracted_onset = (state.get("structured_vitals") or {}).get("onset_duration")
    # The ingestion script writes the condition name as the first line of long_answer
    result.retrieved_conditions = [r.get("long_answer", "").split("\n", 1)[0].removeprefix("Condition: ")
                                   for r in retrieved]
    result.passages = [r.get("long_answer", "") for r in retrieved]
    result.triggered_red_flags = state.get("triggered_red_flags") or []
    result.red_flag_override = bool(state.get("red_flag_override"))
    result.audit_unresolved = bool(state.get("audit_unresolved"))
    log.info("%-30s %-40s expected=%-28s predicted=%s", case["id"], case["condition"][:40],
             result.expected, result.predicted)
    return result


async def run_all(cases, concurrency, make_handler, run_id) -> List[Result]:
    # Imported here so that missing API keys are reported clearly by main() first: importing
    # the graph module constructs the DeepSeek, Gemini and Supabase clients.
    from src.agents_workflow import triage_app

    simultaneous_cases = asyncio.Semaphore(concurrency) # it's a counter; it uses concurrency to limit the number of executions in a single code block
    return await asyncio.gather(*(run_case(c, triage_app, simultaneous_cases, make_handler, run_id) for c in cases))
# run_case() is an async function: calling it does not run it, it creates a paused task.
# The generator expression `(run_case(...) for c in cases)` creates one such task per case,
# and the * unpacking operator passes them to gather() as separate arguments.
# gather() starts all the tasks, waits until every one has finished, and returns their results
# in the same order as `cases`. The semaphore inside run_case() keeps at most `concurrency` running.


class Verdict(BaseModel):
    """Schema the triage judge must return. DeepSeek's JSON mode guarantees valid JSON but not
    these keys, so every answer is validated against this model; a mismatch is a judge error."""
    unsupported_patient_claims: List[str]
    invented_references: List[str]
    justification_supports_level: bool


JUDGE_PROMPT = """You are auditing the output of an emergency-department triage assistant. Do not judge whether
the triage level is clinically right; only check the output against the evidence it was given.

PATIENT NOTE (the only source of truth about this patient):
{note}

REFERENCE PASSAGES (the only reference material the assistant was given):
{passages}

ASSIGNED LEVEL: {level}

JUSTIFICATION:
{justification}

Return:
- unsupported_patient_claims: short quotes from the justification stating facts about THIS patient
  (symptoms, signs, vitals, history, medications, timing) that the note does not state. Restating the
  note in other words is supported. A finding the note negates ("no fever") stated as present is not.
  General medical knowledge and inferences framed as such ("suggests", "concern for") are not claims.
- invented_references: short quotes citing a guideline, study, statistic or reference passage that is
  not in REFERENCE PASSAGES.
- justification_supports_level: true if the justification argues for the ASSIGNED LEVEL.
Use empty lists when nothing applies.

Respond with a JSON object with exactly these keys:
{{"unsupported_patient_claims": ["..."], "invented_references": ["..."], "justification_supports_level": true}}"""


async def run_triage_judge(results: List[Result], notes: Dict[str, str], concurrency: int) -> None:
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=Config.DEEPSEEK_KEY, base_url=DEEPSEEK_BASE_URL)
    simultaneous_cases = asyncio.Semaphore(concurrency)

    async def judge(r: Result) -> None:
        prompt = JUDGE_PROMPT.format(
            note=notes[r.id], level=r.predicted, justification=r.justification,
            passages="\n\n".join(r.passages) or "(none - nothing passed the similarity threshold)",
        )
        async with simultaneous_cases:
            try:
                response = await client.chat.completions.create(
                    model=JUDGE_MODEL, temperature=0, response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": prompt}],
                )
                verdict = Verdict.model_validate_json(response.choices[0].message.content)
            except Exception as exc:  # noqa: BLE001 - recorded and counted, never fatal
                r.judge_error = f"{type(exc).__name__}: {exc}"[:300]
                return
        r.unsupported_claims = verdict.unsupported_patient_claims
        r.invented_references = verdict.invented_references
        r.level_consistent = verdict.justification_supports_level

    await asyncio.gather(*(judge(r) for r in results))


def run_ragas_faithfulness(results: List[Result], notes: Dict[str, str], concurrency: int) -> None:
    from langchain_openai import ChatOpenAI  # DeepSeek's API is OpenAI-compatible
    from ragas import evaluate
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample
    from ragas.metrics import Faithfulness
    from ragas.run_config import RunConfig

    samples = [
        # The patient note is part of the context. Without it, correctly restating the patient's
        # own symptoms would count as an unsupported claim.
        SingleTurnSample(user_input=notes[r.id], response=r.justification,
                         retrieved_contexts=[f"PATIENT NOTE: {notes[r.id]}", *r.passages])
        for r in results
    ]
    try:
        scores = evaluate(
            dataset=EvaluationDataset(samples=samples),
            metrics=[Faithfulness()],
            llm=ChatOpenAI(model=JUDGE_MODEL, temperature=0, api_key=Config.DEEPSEEK_KEY,
                           base_url=DEEPSEEK_BASE_URL),
            run_config=RunConfig(max_workers=concurrency),
            raise_exceptions=False,  # a failed sample becomes NaN instead of aborting the batch
            show_progress=False,
        ).to_pandas()["faithfulness"].tolist()
    except Exception as exc:  # noqa: BLE001 - the classification results are already paid for
        for r in results:
            r.faithfulness_error = f"Ragas failed: {type(exc).__name__}: {exc}"[:300]
        return
    for r, score in zip(results, scores):
        if score != score:  # NaN: Ragas logged the reason above ("Exception raised in Job[...]")
            r.faithfulness_error = "Ragas returned no score (see the 'Exception raised in Job' log lines)"
        r.faithfulness = None if score != score else float(score)  # NaN -> None


def direction(expected: str, predicted: str) -> str:
    diff = RANK[TriageLevel(predicted)] - RANK[TriageLevel(expected)]
    return "exact" if diff == 0 else "under" if diff < 0 else "over"


def summarize(results: List[Result], cases: Dict[str, Dict[str, Any]], judged: bool) -> Dict[str, Any]:
    ok = [r for r in results if r.predicted]
    expected, predicted = [r.expected for r in ok], [r.predicted for r in ok]
    directions = Counter(direction(e, p) for e, p in zip(expected, predicted))
    n = len(ok) or 1

    def hit(r: Result) -> bool:
        keywords = cases[r.id]["expected_kb_condition_keywords"]
        return any(k in name.lower() for name in r.retrieved_conditions for k in keywords)

    summary = {
        "cases": len(results),
        # One row per case: what it is, what was expected, what came back and what was retrieved.
        # The full justification and passages for each case are in results.json.
        "per_case": [{"id": r.id, "condition": r.condition, "expected": r.expected,
                      "predicted": r.predicted or f"FAILED: {r.error}",
                      "retrieved_conditions": r.retrieved_conditions,
                      "retrieval_hit": hit(r) if r.predicted else None} for r in results],
        "failed": [{"id": r.id, "condition": r.condition, "error": r.error, "trace_id": r.trace_id}
                   for r in results if not r.predicted],
        "balanced_accuracy": balanced_accuracy_score(expected, predicted) if ok else None,
        "recall_per_level": {level: sum(p == level for e, p in zip(expected, predicted) if e == level)
                                    / expected.count(level)
                             for level in reversed(LEVELS) if level in expected},
        "confusion_matrix": confusion_matrix(expected, predicted, labels=LEVELS).tolist() if ok else None,
        "under_triage_rate": directions["under"] / n,
        "over_triage_rate": directions["over"] / n,
        "under_triaged": [{"id": r.id, "condition": r.condition, "expected": r.expected,
                           "predicted": r.predicted, "trace_id": r.trace_id}
                          for r in ok if direction(r.expected, r.predicted) == "under"],
        # A rule the case expects but the live run did not trigger: usually node 1 extracted an
        # onset long enough to put the case outside the rule's time window.
        "red_flags_missed": [{"id": r.id, "missing": sorted(set(cases[r.id]["expected_red_flag_rules"])
                                                            - set(r.triggered_red_flags)),
                              "extracted_onset": r.extracted_onset}
                             for r in ok if set(cases[r.id]["expected_red_flag_rules"]) - set(r.triggered_red_flags)],
        # An override on a case labelled below Urgent is a rule forcing over-triage (e.g. regexes
        # that ignore negation, such as "no throat swelling")
        "red_flag_overrides_on_non_urgent": [r.id for r in ok if r.red_flag_override
                                             and r.expected != TriageLevel.URGENT.value],
        "coerced_levels": [{"id": r.id, "raw": r.raw_levels} for r in ok
                           if any(raw not in LEVELS for raw in r.raw_levels)],
        "audit_unresolved": [r.id for r in ok if r.audit_unresolved],
        "retrieval_hit_rate": sum(hit(r) for r in ok) / n,
        "retrieval_misses": [{"id": r.id, "condition": r.condition, "retrieved": r.retrieved_conditions}
                             for r in ok if not hit(r)],
        "ungrounded_rate": sum(not r.passages for r in ok) / n,
    }
    if judged:
        attempted = [r for r in ok if r.justification]  # the cases sent to both judges
        verdicts = [r for r in ok if r.level_consistent is not None]
        faith = [r.faithfulness for r in ok if r.faithfulness is not None]
        judge_errors = [r.judge_error for r in attempted if r.judge_error]
        faith_errors = [r.faithfulness_error for r in attempted if r.faithfulness_error]
        summary["hallucination"] = {
            "judge_model": JUDGE_MODEL,
            "cases_sent_to_judges": len(attempted),
            "triage_judge_errors": len(judge_errors),
            "triage_judge_first_error": judge_errors[0] if judge_errors else None,
            "faithfulness_errors": len(faith_errors),
            "faithfulness_first_error": faith_errors[0] if faith_errors else None,
            "unsupported_claims": {r.id: r.unsupported_claims for r in verdicts if r.unsupported_claims},
            "invented_references": {r.id: r.invented_references for r in verdicts if r.invented_references},
            "level_inconsistent": [r.id for r in verdicts if not r.level_consistent],
            "faithfulness_mean": sum(faith) / len(faith) if faith else None,
            "faithfulness_lowest": sorted(((r.faithfulness, r.id) for r in ok if r.faithfulness is not None))[:5],
        }
    return summary


def print_summary(s: Dict[str, Any]) -> None:
    def pct(v: Optional[float]) -> str:
        return "n/a" if v is None else f"{v:.0%}"

    def short(level: Optional[str]) -> str:
        return (level or "").split(" (")[0]

    print("\n" + "=" * 80)
    print(f"{s['cases']} cases, {len(s['failed'])} failed\n")
    print(f"  {'case':30} {'condition':45} {'expected':15} {'predicted':15} top retrieved card")
    for row in s["per_case"]:
        top = row["retrieved_conditions"][0] if row["retrieved_conditions"] else "(none)"
        mark = "" if row["retrieval_hit"] is None else (" [match]" if row["retrieval_hit"] else " [miss]")
        print(f"  {row['id']:30} {row['condition'][:45]:45} {short(row['expected']):15} "
              f"{short(row['predicted'])[:15]:15} {top[:40]}{mark}")
    for f in s["failed"]:
        print(f"\n  FAILED {f['id']} ({f['condition']}): {f['error']}")
    if s["balanced_accuracy"] is None:
        return

    print(f"\nBalanced accuracy {s['balanced_accuracy']:.2f}   (always answering Urgent scores 0.33)")
    print(f"Under-triage {pct(s['under_triage_rate'])}   over-triage {pct(s['over_triage_rate'])}")
    print("Recall: " + "   ".join(f"{level.split(' (')[0]} {pct(v)}" for level, v in s["recall_per_level"].items()))
    print("\nConfusion matrix (rows = expected, columns = predicted: Non-Urgent, Medium, Urgent)")
    for level, row in zip(LEVELS, s["confusion_matrix"]):
        print(f"  {level.split(' (')[0]:15}" + "".join(f"{v:>8}" for v in row))

    for title, items in [
        ("UNDER-TRIAGED", [f"{u['id']} ({u['condition']}): expected {u['expected']}, got {u['predicted']}"
                           for u in s["under_triaged"]]),
        ("RED-FLAG RULES THAT DID NOT FIRE", [f"{m['id']}: {m['missing']} (extracted onset {m['extracted_onset']!r})"
                                             for m in s["red_flags_missed"]]),
        ("RED-FLAG OVERRIDES ON NON-URGENT CASES", s["red_flag_overrides_on_non_urgent"]),
        ("NON-CANONICAL LEVELS (coerced)", [f"{c['id']}: {c['raw']}" for c in s["coerced_levels"]]),
        ("AUDIT UNRESOLVED", s["audit_unresolved"]),
        ("RETRIEVAL MISSES (no card for the expected condition)",
         [f"{m['id']} ({m['condition']}): got {m['retrieved'] or 'nothing above the similarity threshold'}"
          for m in s["retrieval_misses"]]),
    ]:
        if items:
            print(f"\n{title}")
            for item in items:
                print(f"  {item}")

    print(f"\nRetrieval: expected condition retrieved in {pct(s['retrieval_hit_rate'])} of cases, "
          f"no passage at all in {pct(s['ungrounded_rate'])}")

    h = s.get("hallucination")
    if h:
        n_sent = h["cases_sent_to_judges"]
        print(f"\nHallucination checks (judge: {h['judge_model']}, {n_sent} cases sent)")
        # A judge that failed for every case must not look like "no hallucinations found"
        for name, errors, first in [("triage judge", h["triage_judge_errors"], h["triage_judge_first_error"]),
                                    ("faithfulness", h["faithfulness_errors"], h["faithfulness_first_error"])]:
            if n_sent and errors == n_sent:
                print(f"  !! {name} FAILED FOR ALL {n_sent} CASES - no {name} results in this run. First error: {first}")
            elif errors:
                print(f"  !  {name} failed for {errors} of {n_sent} cases. First error: {first}")
        if h["faithfulness_mean"] is not None:
            print(f"  faithfulness mean {h['faithfulness_mean']:.2f}"
                  f"   lowest {[f'{case_id} {score:.2f}' for score, case_id in h['faithfulness_lowest']]}")
        for label, key in [("unsupported patient claims", "unsupported_claims"),
                           ("invented references", "invented_references")]:
            for case_id, quotes in h[key].items():
                print(f"  {label} - {case_id}: {quotes}")
        if h["level_inconsistent"]:
            print(f"  justification argues for another level: {h['level_inconsistent']}")


def init_langfuse(enabled: bool):
    """Returns (client, handler factory); both no-ops when tracing is disabled or not configured."""
    if not enabled or not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        return None, lambda: None
    from langfuse import get_client
    from langfuse.langchain import CallbackHandler
    return get_client(), CallbackHandler


def push_scores(client, results: List[Result]) -> None:
    """Attaches per-case scores to each trace, so failures can be filtered in the Langfuse UI."""
    for r in results:
        if not (r.predicted and r.trace_id):
            continue
        client.create_score(trace_id=r.trace_id, name="triage_direction",
                            value=direction(r.expected, r.predicted), data_type="CATEGORICAL")
        if r.faithfulness is not None:
            client.create_score(trace_id=r.trace_id, name="ragas_faithfulness", value=r.faithfulness,
                                data_type="NUMERIC")
        if r.level_consistent is not None:
            client.create_score(trace_id=r.trace_id, name="unsupported_patient_claims",
                                value=float(len(r.unsupported_claims)), data_type="NUMERIC")
    client.flush()  # also sends the buffered traces themselves


def safety_failures(summary: Dict[str, Any]) -> List[str]:
    """The checks that decide exit code 1, each as a sentence saying what failed and where."""
    failures = []
    for f in summary["failed"]:
        failures.append(f"{f['id']} ({f['condition']}) did not complete: {f['error']}")
    for u in summary["under_triaged"]:
        if u["expected"] == TriageLevel.URGENT.value:
            failures.append(f"{u['id']} ({u['condition']}) is Urgent but was triaged as {u['predicted']}")
    for m in summary["red_flags_missed"]:
        failures.append(f"{m['id']}: red-flag rule {m['missing']} did not fire "
                        f"(extracted onset {m['extracted_onset']!r})")
    return failures


def run(args: argparse.Namespace) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")

    missing = [name for name, value in [("DEEPSEEK_API_KEY", Config.DEEPSEEK_KEY), ("GEMINI_API_KEY", Config.GEMINI_KEY),
                                        ("SUPABASE_URL", Config.SUPABASE_URL),
                                        ("SUPABASE_SERVICE_KEY", Config.SUPABASE_KEY)] if not value]
    if missing:
        raise SetupError(f"Missing in .env: {', '.join(missing)}")
    cases = load_cases(args.split, args.per_level)

    n = len(cases)
    counts = Counter(c["expected_level"] for c in cases)
    print(f"\nSelected {n} cases from split '{args.split}'"
          + (f" (--per-level {args.per_level})" if args.per_level else "") + ": "
          + ", ".join(f"{counts[level]} {level.split(' (')[0]}" for level in reversed(LEVELS)))
    # Pipeline: min 3 DeepSeek calls per case (extraction, classification, audit), max 7 (extraction
    # plus up to 3 rounds of classify + audit; 1 + 3 x 2 = 7). Judges: 1 triage-judge call plus
    # ~2 Ragas faithfulness calls per case, also on DeepSeek.
    print(f"Pipeline   : {3 * n}-{7 * n} DeepSeek calls, {n} Gemini embeddings, {n} Supabase queries")
    print(f"Evaluation : " + ("no judge calls (--skip-judge)" if args.skip_judge else
                              f"~{3 * n} DeepSeek judge calls ({n} triage judge + ~{2 * n} Ragas faithfulness)"))
    if not args.yes and not (sys.stdin.isatty() and input("Proceed? [y/N] ").strip().lower() in {"y", "yes"}): # isatty() returns true if input comes from terminal
        raise SetupError("Cost confirmation declined (or no terminal and --yes not given).")


    run_id = f"eval_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    run_dir = OUTPUT_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    langfuse, make_handler = init_langfuse(not args.no_langfuse) # "make_handler()" creates a new langfuse tracer

    # The graph nodes print raw LLM output; with several cases in flight that interleaves into
    # noise, so it goes to a log file. Progress is logged to stderr and stays on screen.
    with (run_dir / "graph.log").open("w", encoding="utf-8") as graph_log, contextlib.redirect_stdout(graph_log):
        results = asyncio.run(run_all(cases, args.concurrency, make_handler, run_id))

    judged = [r for r in results if r.predicted and r.justification]
    if not args.skip_judge and judged:
        notes = {c["id"]: c["clinical_notes"] for c in cases}
        log.info("Judging %d justification(s) with %s...", len(judged), JUDGE_MODEL)
        asyncio.run(run_triage_judge(judged, notes, args.concurrency))
        run_ragas_faithfulness(judged, notes, args.concurrency)

    summary = summarize(results, {c["id"]: c for c in cases}, judged=not args.skip_judge)
    failures = safety_failures(summary)
    summary["safety_failures"] = failures
    print_summary(summary)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "results.json").write_text(json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8")
    log.info("Results written to %s", run_dir)

    if langfuse:
        push_scores(langfuse, results)

    print("\n" + "=" * 80)
    if failures:
        print(f"RESULT: FAIL - {len(failures)} safety check(s) failed")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("RESULT: PASS - no crashed cases, no under-triaged Urgent case, every expected red-flag rule fired")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate the triage pipeline against val_data/validation_set.json (billable API calls).")
    parser.add_argument("--split", choices=("tuning", "unseen", "all"), default="tuning",
                        help="tuning: 30 cases you work with, run after every change (default). "
                             "unseen: 16 cases never used while tuning, run to confirm a change. "
                             "all: all 46.")
    parser.add_argument("--per-level", type=int, metavar="N",
                        help="Run only the first N cases of each triage level (e.g. 2 -> 6 cases)")
    parser.add_argument("--concurrency", type=int, default=3) # defines how many "cases" are sent to the Gemini/DeepSeek API at the same time
    parser.add_argument("--skip-judge", action="store_true", help="Skip both hallucination judges")
    parser.add_argument("--no-langfuse", action="store_true")
    parser.add_argument("--yes", "-y", action="store_true", help="Skip the cost confirmation")
    try:
        return run(parser.parse_args())
    except SetupError as exc:
        print(f"\nSETUP ERROR (nothing was run, nothing was spent): {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
