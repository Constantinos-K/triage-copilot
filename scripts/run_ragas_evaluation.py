"""Offline evaluation of the triage pipeline against val_data/validation_set.json.

Measures two different things, because they fail independently:

  1. CLASSIFICATION - did the pipeline assign the right urgency? Reported as a scikit-learn
     report plus, more importantly, an under-triage rate. In triage, predicting Non-Urgent for
     an Urgent case is not symmetric with the reverse, so accuracy alone is a misleading number.
  2. GENERATION QUALITY - Ragas LLM-as-a-judge scores (faithfulness, answer relevancy, context
     precision) on the justification text and the passages it was grounded in.

Per-case scores are attached to their Langfuse traces so a bad number can be traced back to the
run that produced it.

COST WARNING: every case runs the live graph (DeepSeek extraction + classification + audit, one
Gemini embedding, plus up to MAX_AUDIT_REVISIONS extra laps) and is then judged by more Gemini
calls. The script estimates the volume and asks for confirmation before spending anything.

Usage (from the repo root):

    PYTHONPATH=. python scripts/run_ragas_evaluation.py                 # all cases, with prompt
    PYTHONPATH=. python scripts/run_ragas_evaluation.py --limit 3       # cheap smoke run
    PYTHONPATH=. python scripts/run_ragas_evaluation.py --yes           # skip the prompt
    PYTHONPATH=. python scripts/run_ragas_evaluation.py --skip-ragas    # classification only
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from src.agents_workflow import triage_app
from src.config import Config
from src.triage_levels import RANK, TriageLevel, coerce_level

# --------------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------------

DEFAULT_DATASET = Path("val_data/validation_set.json")
DEFAULT_OUTPUT_DIR = Path("eval_runs")
JUDGE_MODEL = "gemini-2.5-flash-lite"
JUDGE_EMBEDDING_MODEL = "models/gemini-embedding-001"

# Bounds how many cases hit DeepSeek/Gemini/Supabase at once. The original script fired every
# case simultaneously via asyncio.gather, which trips provider rate limits once the set grows.
DEFAULT_CONCURRENCY = 3

# Required keys in each validation record, checked up front so a malformed dataset fails before
# any money is spent rather than midway through the run.
REQUIRED_FIELDS = ("question", "long_answer", "expected_risk_level")

RAGAS_METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision")

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
logger = logging.getLogger("eval")


# --------------------------------------------------------------------------------------------
# Per-case result
# --------------------------------------------------------------------------------------------

@dataclass
class CaseResult:
    """One validation case after passing through the graph.

    `error` being set means the graph raised; the case is excluded from metrics but still
    reported, so a partial failure is visible instead of silently shrinking the denominator.
    """
    case_id: int
    question: str
    ground_truth: str
    expected_level: str
    predicted_level: Optional[str] = None
    justification: str = ""
    contexts: List[str] = field(default_factory=list)
    similarities: List[float] = field(default_factory=list)
    reference_match_found: Optional[bool] = None
    triggered_red_flags: List[str] = field(default_factory=list)
    red_flag_override: Optional[bool] = None
    audit_revisions: Optional[int] = None
    audit_unresolved: Optional[bool] = None
    trace_id: Optional[str] = None
    error: Optional[str] = None

    @property
    def ok(self) -> bool:
        return self.error is None and self.predicted_level is not None


# --------------------------------------------------------------------------------------------
# Dataset loading
# --------------------------------------------------------------------------------------------

def load_validation_set(path: Path, limit: Optional[int]) -> List[Dict[str, Any]]:
    """Loads and validates the dataset. Raises with a specific message on bad input."""
    if not path.exists():
        raise FileNotFoundError(f"Validation set not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)

    if not isinstance(records, list) or not records:
        raise ValueError(f"{path} must contain a non-empty JSON list.")

    canonical_labels = {level.value for level in TriageLevel}
    for idx, record in enumerate(records):
        missing = [key for key in REQUIRED_FIELDS if not record.get(key)]
        if missing:
            raise ValueError(f"Record {idx} in {path} is missing/empty: {', '.join(missing)}")

        # No label translation happens anywhere in this script: the dataset must already use the
        # exact TriageLevel strings. A record that doesn't is a data error to fix in the JSON
        # file itself, not something to paper over at comparison time.
        label = record["expected_risk_level"]
        if label not in canonical_labels:
            raise ValueError(
                f"Record {idx} in {path} has expected_risk_level={label!r}, which is not one of "
                f"the canonical TriageLevel values {sorted(canonical_labels)}. Fix the dataset."
            )

    if limit is not None:
        records = records[:limit]

    logger.info("Loaded %d case(s) from %s", len(records), path)
    return records


# --------------------------------------------------------------------------------------------
# Pipeline execution
# --------------------------------------------------------------------------------------------

async def run_case(
    case_id: int,
    record: Dict[str, Any],
    semaphore: asyncio.Semaphore,
    trace_handler_factory,
) -> CaseResult:
    """Runs one case through the graph. Never raises - failures are captured on the result."""
    result = CaseResult(
        case_id=case_id,
        question=record["question"],
        ground_truth=record["long_answer"],
        # Used as-is: load_validation_set already rejected any record whose label isn't one of
        # the canonical TriageLevel strings, so no translation is needed here.
        expected_level=record["expected_risk_level"],
    )

    async with semaphore:
        # Built before the try so the finally below can still reach it when ainvoke raises.
        # A fresh callback handler per case keeps traces from interleaving across tasks.
        handler = trace_handler_factory()
        config = {"callbacks": [handler]} if handler else {}

        try:
            outputs = await triage_app.ainvoke(
                {"raw_clinical_notes": record["question"], "messages": []},
                config=config,
            )

            retrieved = outputs.get("retrieved_context") or []
            # This coerce_level call is NOT dataset translation - the graph's own nodes already
            # coerce to a canonical TriageLevel before this point (see risk_classifier_node /
            # red_flag_guard_node in agents_workflow.py). It is a defensive re-check at the
            # boundary where the graph's output enters this script, in case a future code path
            # ever returns something else. On a healthy graph it is always a no-op.
            result.predicted_level = coerce_level(outputs.get("assigned_triage_level")).value
            result.justification = outputs.get("clinical_justification", "") or ""
            result.contexts = [d.get("long_answer", "") for d in retrieved if d.get("long_answer")]
            result.similarities = [float(d.get("similarity", 0.0)) for d in retrieved]
            result.reference_match_found = outputs.get("reference_match_found")
            result.triggered_red_flags = outputs.get("triggered_red_flags") or []
            result.red_flag_override = outputs.get("red_flag_override")
            result.audit_revisions = outputs.get("audit_revisions")
            result.audit_unresolved = outputs.get("audit_unresolved")

            logger.info(
                "Case %-3d expected=%-28s predicted=%-28s %s",
                case_id, result.expected_level, result.predicted_level,
                "(no grounding)" if not result.contexts else f"({len(result.contexts)} ctx)",
            )
        except Exception as exc:  # noqa: BLE001 - one bad case must not abort a paid run
            result.error = f"{type(exc).__name__}: {exc}"
            logger.error("Case %d failed: %s", case_id, result.error)
        finally:
            # Recorded even when the graph raised. A crashed case still opened a Langfuse
            # trace, and that is precisely the one worth inspecting - assigning this inside
            # the try meant an exception skipped it, so the cases most worth debugging were
            # the ones that lost their trace pointer.
            result.trace_id = getattr(handler, "last_trace_id", None) if handler else None

    return result


async def run_pipeline(
    records: List[Dict[str, Any]],
    concurrency: int,
    trace_handler_factory,
) -> List[CaseResult]:
    semaphore = asyncio.Semaphore(concurrency)
    logger.info("Running %d case(s) at concurrency %d...", len(records), concurrency)
    tasks = [
        run_case(idx, record, semaphore, trace_handler_factory)
        for idx, record in enumerate(records)
    ]
    return await asyncio.gather(*tasks)


# --------------------------------------------------------------------------------------------
# Classification metrics
# --------------------------------------------------------------------------------------------

def classification_metrics(results: List[CaseResult]) -> Dict[str, Any]:
    """Classification report plus the triage-specific error breakdown.

    Under-triage (predicting a lower urgency than the ground truth) is the clinically dangerous
    direction. Macro F1 treats it identically to over-triage, so it is counted separately here.
    """
    usable = [r for r in results if r.ok]
    if not usable:
        logger.warning("No successful cases - skipping classification metrics.")
        return {"cases_scored": 0}

    expected = [r.expected_level for r in usable]
    predicted = [r.predicted_level for r in usable]
    labels = [level.value for level in TriageLevel]

    # Explicit labels keep the report shape stable even when a subset omits a class.
    report_text = classification_report(expected, predicted, labels=labels, zero_division=0)
    report_dict = classification_report(
        expected, predicted, labels=labels, zero_division=0, output_dict=True
    )
    matrix = confusion_matrix(expected, predicted, labels=labels)

    under, over, exact = [], [], []
    for r in usable:
        # RANK is keyed by TriageLevel enum members, not strings, but CaseResult stores the
        # plain string (r.expected_level / r.predicted_level is e.g. "Urgent (High Risk)"). Both
        # values are already canonical by this point, so coerce_level here only rewraps the
        # string as its matching enum member for the dict lookup - it is not a translation.
        expected_rank = RANK[coerce_level(r.expected_level)]
        predicted_rank = RANK[coerce_level(r.predicted_level)]
        if predicted_rank < expected_rank:
            under.append(r)
        elif predicted_rank > expected_rank:
            over.append(r)
        else:
            exact.append(r)

    n = len(usable)
    print("\n" + "=" * 78)
    print("CLASSIFICATION REPORT")
    print("=" * 78)
    print(report_text)

    print("Confusion matrix (rows = expected, columns = predicted):")
    print(pd.DataFrame(matrix, index=labels, columns=labels).to_string())

    print("\n" + "-" * 78)
    print("TRIAGE ERROR DIRECTION  (under-triage is the dangerous one)")
    print("-" * 78)
    print(f"  exact match : {len(exact):3d} / {n}  ({len(exact) / n:.1%})")
    print(f"  UNDER-triage: {len(under):3d} / {n}  ({len(under) / n:.1%})")
    print(f"  over-triage : {len(over):3d} / {n}  ({len(over) / n:.1%})")

    if under:
        print("\n  Under-triaged cases (review these first):")
        for r in under:
            print(f"    [case {r.case_id}] {r.expected_level} -> {r.predicted_level}")
            print(f"                {r.question[:100]}")

    return {
        "cases_scored": n,
        "accuracy": report_dict["accuracy"],
        "macro_f1": report_dict["macro avg"]["f1-score"],
        "per_label": {label: report_dict[label] for label in labels},
        "confusion_matrix": {"labels": labels, "rows_expected": matrix.tolist()},
        "exact_match_rate": len(exact) / n,
        "under_triage_rate": len(under) / n,
        "over_triage_rate": len(over) / n,
        "under_triaged_case_ids": [r.case_id for r in under],
    }


def pipeline_behaviour_summary(results: List[CaseResult]) -> Dict[str, Any]:
    """Operational counters - how often the safety machinery actually engaged."""
    usable = [r for r in results if r.ok]
    if not usable:
        return {}

    n = len(usable)
    ungrounded = [r for r in usable if not r.contexts]
    with_scores = [r for r in usable if r.similarities]
    summary = {
        "cases": n,
        "failed_cases": len([r for r in results if not r.ok]),
        "ungrounded_cases": len(ungrounded),
        "ungrounded_rate": len(ungrounded) / n,
        "red_flag_triggered_cases": len([r for r in usable if r.triggered_red_flags]),
        "red_flag_override_cases": len([r for r in usable if r.red_flag_override]),
        "audit_revision_cases": len([r for r in usable if (r.audit_revisions or 0) > 0]),
        "audit_unresolved_cases": len([r for r in usable if r.audit_unresolved]),
        "mean_top_similarity": (
            sum(max(r.similarities) for r in with_scores) / len(with_scores)
            if with_scores else None
        ),
    }

    print("\n" + "-" * 78)
    print("PIPELINE BEHAVIOUR")
    print("-" * 78)
    print(f"  cases scored          : {summary['cases']}")
    print(f"  failed cases          : {summary['failed_cases']}")
    print(f"  no retrieval grounding: {summary['ungrounded_cases']} ({summary['ungrounded_rate']:.1%})")
    print(f"  red flags triggered   : {summary['red_flag_triggered_cases']}")
    print(f"  red flag overrides    : {summary['red_flag_override_cases']}")
    print(f"  auditor sent back     : {summary['audit_revision_cases']}")
    print(f"  audit left unresolved : {summary['audit_unresolved_cases']}")
    top_sim = summary["mean_top_similarity"]
    print(f"  mean top similarity   : {f'{top_sim:.3f}' if top_sim is not None else 'n/a'}")

    if summary["ungrounded_rate"] > 0.5:
        logger.warning(
            "Over half of cases retrieved no reference passage. SIMILARITY_THRESHOLD may be too "
            "strict - the RAG half of the pipeline is barely contributing."
        )
    return summary


# --------------------------------------------------------------------------------------------
# Ragas evaluation
# --------------------------------------------------------------------------------------------

def build_ragas_dataset(results: List[CaseResult]):
    """Builds an EvaluationDataset using ragas 0.3's field names.

    ragas 0.3 metrics require user_input / response / retrieved_contexts / reference. The older
    question / answer / contexts / ground_truth names only work via legacy remapping, so the
    current names are used explicitly rather than relying on that path.
    """
    from ragas.dataset_schema import EvaluationDataset, SingleTurnSample

    samples = [
        SingleTurnSample(
            user_input=r.question,
            response=r.justification,
            retrieved_contexts=r.contexts,
            reference=r.ground_truth,
        )
        for r in results
    ]
    return EvaluationDataset(samples=samples)


def run_ragas(results: List[CaseResult]) -> Optional[pd.DataFrame]:
    """Scores generation quality. Returns a per-case frame, or None if nothing was gradable.

    Only cases with retrieved context are sent: faithfulness and context_precision are undefined
    without it, and scoring them anyway would dilute the averages with meaningless zeros.
    """
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, context_precision, faithfulness

    gradable = [r for r in results if r.ok and r.contexts and r.justification]
    skipped = [r for r in results if r.ok and not (r.contexts and r.justification)]

    if not gradable:
        logger.warning("No case has both a justification and retrieved context - skipping Ragas.")
        return None
    if skipped:
        logger.warning(
            "Excluding %d case(s) from Ragas (no retrieved context): %s",
            len(skipped), [r.case_id for r in skipped],
        )

    judge_llm = ChatGoogleGenerativeAI(model=JUDGE_MODEL, google_api_key=Config.GEMINI_KEY)
    # answer_relevancy embeds the question and the generated answer to compare them, so it needs
    # an embedding model. Omitting this makes ragas fall back to its OpenAI default, which cannot
    # work here - there is no OpenAI key in this project.
    judge_embeddings = GoogleGenerativeAIEmbeddings(
        model=JUDGE_EMBEDDING_MODEL, google_api_key=Config.GEMINI_KEY
    )

    logger.info("Running Ragas LLM-as-a-judge over %d case(s)...", len(gradable))
    scores = evaluate(
        dataset=build_ragas_dataset(gradable),
        metrics=[faithfulness, answer_relevancy, context_precision],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    frame = scores.to_pandas()
    if len(frame) != len(gradable):
        logger.error(
            "Ragas returned %d rows for %d cases - cannot align scores to cases, skipping upload.",
            len(frame), len(gradable),
        )
        return None

    # Carry the identifiers so scores can be joined back without relying on positional .loc,
    # which was how the previous version matched rows.
    frame.insert(0, "case_id", [r.case_id for r in gradable])
    frame.insert(1, "trace_id", [r.trace_id for r in gradable])

    present = [c for c in RAGAS_METRIC_NAMES if c in frame.columns]
    print("\n" + "-" * 78)
    print(f"RAGAS SCORES  (n={len(frame)} grounded case(s); NaN excluded per metric)")
    print("-" * 78)
    for column in present:
        valid = pd.to_numeric(frame[column], errors="coerce").dropna()
        if valid.empty:
            print(f"  {column:20}: no valid scores")
        else:
            print(f"  {column:20}: mean={valid.mean():.3f}  min={valid.min():.3f}  n={len(valid)}")

    return frame


# --------------------------------------------------------------------------------------------
# Langfuse
# --------------------------------------------------------------------------------------------

def init_langfuse(enabled: bool):
    """Returns (client, handler_factory). Both no-ops when tracing is off or unconfigured."""
    if not enabled:
        logger.info("Langfuse disabled by flag.")
        return None, lambda: None

    if not (os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY")):
        logger.warning("LANGFUSE_PUBLIC_KEY/LANGFUSE_SECRET_KEY not set - running without tracing.")
        return None, lambda: None

    try:
        from langfuse import get_client
        from langfuse.langchain import CallbackHandler
        return get_client(), CallbackHandler
    except Exception as exc:  # noqa: BLE001 - tracing is optional, never fatal
        logger.warning("Langfuse unavailable (%s) - running without tracing.", exc)
        return None, lambda: None


def push_scores_to_langfuse(langfuse_client, ragas_frame: Optional[pd.DataFrame]) -> int:
    """Attaches per-case Ragas scores to their traces. Returns how many scores were sent."""
    if langfuse_client is None or ragas_frame is None:
        return 0

    present = [c for c in RAGAS_METRIC_NAMES if c in ragas_frame.columns]
    sent = 0
    for _, row in ragas_frame.iterrows():
        trace_id = row.get("trace_id")
        if not trace_id:
            continue
        for column in present:
            value = pd.to_numeric(row[column], errors="coerce")
            if pd.isna(value):  # NaN would upload as a meaningless score
                continue
            try:
                langfuse_client.create_score(
                    trace_id=str(trace_id),
                    name=f"ragas_{column}",
                    value=float(value),
                    data_type="NUMERIC",
                )
                sent += 1
            except Exception as exc:  # noqa: BLE001 - telemetry must not fail the run
                logger.warning("Could not push %s for trace %s: %s", column, trace_id, exc)

    if sent:
        langfuse_client.flush()
        logger.info("Pushed %d score(s) to Langfuse.", sent)
    return sent


# --------------------------------------------------------------------------------------------
# Artifact persistence
# --------------------------------------------------------------------------------------------

def write_artifacts(
    output_dir: Path,
    results: List[CaseResult],
    metrics: Dict[str, Any],
    behaviour: Dict[str, Any],
    ragas_frame: Optional[pd.DataFrame],
    args: argparse.Namespace,
) -> Path:
    """Persists the run. A paid evaluation whose output only went to stdout is a wasted run."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = output_dir / f"eval_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = [asdict(r) for r in results]
    (run_dir / "cases.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_utc": stamp,
                "dataset": str(args.dataset),
                "limit": args.limit,
                "concurrency": args.concurrency,
                "judge_model": None if args.skip_ragas else JUDGE_MODEL,
                "classification": metrics,
                "pipeline_behaviour": behaviour,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(run_dir / "cases.csv", index=False)
    if ragas_frame is not None:
        ragas_frame.to_csv(run_dir / "ragas_scores.csv", index=False)

    logger.info("Artifacts written to %s", run_dir)
    return run_dir


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the triage pipeline (makes live, billable API calls).",
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help=f"Validation set JSON (default: {DEFAULT_DATASET})")
    parser.add_argument("--limit", type=int, default=None,
                        help="Evaluate only the first N cases (default: all)")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY,
                        help=f"Cases in flight at once (default: {DEFAULT_CONCURRENCY})")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR,
                        help=f"Where to write run artifacts (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--skip-ragas", action="store_true",
                        help="Classification metrics only - no LLM-as-a-judge calls")
    parser.add_argument("--no-langfuse", action="store_true",
                        help="Disable tracing and score upload")
    parser.add_argument("--yes", "-y", action="store_true",
                        help="Skip the cost confirmation prompt")
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    return parser.parse_args(argv)


def confirm_cost(case_count: int, skip_ragas: bool, assume_yes: bool) -> bool:
    """Every case costs real money against real APIs - make that explicit before starting."""
    graph_llm_calls = case_count * 3           # extraction + classification + audit (minimum)
    embeddings = case_count                    # one retrieval query per case
    judge_calls = 0 if skip_ragas else case_count * 3

    print("\n" + "=" * 78)
    print("THIS RUN MAKES LIVE, BILLABLE API CALLS")
    print("=" * 78)
    print(f"  cases                      : {case_count}")
    print(f"  DeepSeek calls (minimum)   : ~{graph_llm_calls}  (more if the auditor sends cases back)")
    print(f"  Gemini embedding calls     : ~{embeddings}")
    print(f"  Gemini judge calls (Ragas) : ~{judge_calls}")
    print("=" * 78)

    if assume_yes:
        logger.info("--yes given, proceeding without confirmation.")
        return True
    if not sys.stdin.isatty():
        logger.error("Not a terminal and --yes not given - refusing to spend money unattended.")
        return False
    return input("Proceed? [y/N] ").strip().lower() in {"y", "yes"}


def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format=LOG_FORMAT,
        datefmt="%H:%M:%S",
    )

    if not Config.DEEPSEEK_KEY or not Config.GEMINI_KEY:
        logger.error("DEEPSEEK_API_KEY and GEMINI_API_KEY must both be set in .env.")
        return 2

    try:
        records = load_validation_set(args.dataset, args.limit)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        logger.error("%s", exc)
        return 2

    if not confirm_cost(len(records), args.skip_ragas, args.yes):
        logger.info("Aborted before any API call.")
        return 1

    langfuse_client, handler_factory = init_langfuse(enabled=not args.no_langfuse)

    results = asyncio.run(run_pipeline(records, args.concurrency, handler_factory))

    metrics = classification_metrics(results)
    behaviour = pipeline_behaviour_summary(results)

    ragas_frame = None
    if not args.skip_ragas:
        try:
            ragas_frame = run_ragas(results)
        except Exception as exc:  # noqa: BLE001 - classification results are already paid for
            logger.error("Ragas evaluation failed (%s: %s). Keeping classification results.",
                         type(exc).__name__, exc)

    push_scores_to_langfuse(langfuse_client, ragas_frame)
    write_artifacts(args.output_dir, results, metrics, behaviour, ragas_frame, args)

    failed = [r for r in results if not r.ok]
    if failed:
        logger.error("%d case(s) failed: %s", len(failed), [r.case_id for r in failed])
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
