# scripts/fetch_merck_manual_data.py
"""Build the triage knowledge base from the Merck Manual using structured condition cards, in two phases.

Two independent phases run separately so the expensive extraction is decoupled from the
database seed. This way the extracted cards can be inspected before seeding the Supabase database.

    # Phase 1 - offline extraction via the Gemini Batch API (NO database writes) and creation of condition_cards.json:
    PYTHONPATH=. python scripts/fetch_merck_manual_data.py extract

    # Phase 2 - embed + seed into Supabase (writes to knowledge_base):
    PYTHONPATH=. python scripts/fetch_merck_manual_data.py seed

Running with no argument prints usage and does nothing (safe by default).

Phase 1 uses BATCH mode rather than live concurrent calls. The manual produces ~2,200 extraction
windows. Note that multiple batch jobs are created, each with a subset of the requests, because 
submitting all ~2,200 requests in one giant job triggered a RESOURCE_EXHAUSTED error. To check
the status of jobs run the check_batch_status.py script.

Phase 1 is resumable and idempotent. It reuses the cached markdown file of the PDF, so the PDF is not re-parsed. It keeps its state in data/extract_job_state.json:

    run 1:  parse PDF -> build JSONL -> upload -> create batch job -> poll
    ctrl-C or crash at any point
    run 2:  sees the saved job name, reattaches to the SAME job, keeps polling

So re-running 'extract' never resubmits (and never re-pays for) work already in flight. Use
'extract --restart' to deliberately discard the saved job and start a fresh one.

After running extract, the user should see (figures from the last full run; exact counts vary
slightly between runs):
The following 7 submitted batches containing all parsed information from the Merck Manual:
-7 extract request files
-7 extract results files

- ~14,800 usable cards → ~9,350 unique conditions saved to data/condition_cards.json
  (currently 9,351 cards in the file)
- duplicate conditions are resolved by keeping the richer card (the run prints how many were replaced)
- 1,838 cards (~11%) dropped as unretrievable (no symptoms/red flags) — logged in data/extract_dropped_empty.json
- 28 of 2,007 requests failed — details in data/extract_failures.json
- extract_job_state.json should be cleared after all jobs succeed

Run with PYTHONPATH=. python scripts/fetch_merck_manual_data.py extract

"""
import os
import re
import sys
import json
import time
import random
import hashlib
from concurrent.futures import ThreadPoolExecutor, as_completed

import pymupdf4llm
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.db.supabase_client import supabase
from src.config import Config

INPUT_PDF = "Merck_Manual_19th_ed.pdf"

# Cached version of the PDF parsed with pymupdf4llm
CACHED_MARKDOWN = "data/merck_manual.md"

OUTPUT_CARDS_JSON = "data/condition_cards.json"     # where the cards are stored
BATCH_STATE_JSON = "data/extract_job_state.json"    # resume checkpoint (shard job names + manifest)
SEED_PROGRESS_JSON = "data/seed_progress.json"      # phase 2 checkpoint (batch indices already written)

EXTRACT_MODEL = "gemini-2.5-flash-lite"
EMBED_MODEL = "gemini-embedding-001"

EXTRACT_WINDOW_WORDS = 1000 # Number of overlapping words per PDF extraction window 
EXTRACT_OVERLAP_WORDS = 100

# Requests per phase-1 batch job. Submitting the full ~2,000-request job in one shot triggered a
# RESOURCE_EXHAUSTED on batches.create, so the requests are sharded into several smaller batch jobs 
# instead of a single larger one
EXTRACT_SHARD_SIZE = 300

CONCURRENT_WORKERS = 4
BATCH_SIZE = 25
MAX_RETRIES = 5
MAX_BACKOFF_SECONDS = 120

POLL_INTERVAL_SECONDS = 60
POLL_MAX_INTERVAL_SECONDS = 300

ALLOWED_ACUITY = ("Non-Urgent", "Medium Urgency", "Urgent")

_TERMINAL_JOB_STATES = {
    "JOB_STATE_SUCCEEDED",
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "JOB_STATE_PARTIALLY_SUCCEEDED",
}


class ConditionCard(BaseModel):
    """One clinical condition distilled from a slice of the manual."""
    condition: str = Field(description="Name of the medical condition or disease, e.g. 'Ischemic Stroke'.")
    hallmark_symptoms: list[str] = Field(description="Presenting signs and symptoms a patient would report or exhibit.")
    red_flags: list[str] = Field(description="Danger signs that mandate urgent escalation, if any.")
    typical_onset: str = Field(description="Typical timeframe/onset of presentation, e.g. 'sudden, minutes to hours'.")
    acuity: str = Field(description="Triage acuity. Must be exactly one of: 'Non-Urgent', 'Medium Urgency', 'Urgent'.")
    key_treatment: str = Field(description="Concise first-line management / treatment from the text.")


# Response schema for the batch JSONL request bodies.
CARD_LIST_SCHEMA = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "condition": {"type": "STRING"},
            "hallmark_symptoms": {"type": "ARRAY", "items": {"type": "STRING"}},
            "red_flags": {"type": "ARRAY", "items": {"type": "STRING"}},
            "typical_onset": {"type": "STRING"},
            "acuity": {"type": "STRING", "enum": list(ALLOWED_ACUITY)},
            "key_treatment": {"type": "STRING"},
        },
        "required": [
            "condition", "hallmark_symptoms", "red_flags",
            "typical_onset", "acuity", "key_treatment",
        ],
        "propertyOrdering": [
            "condition", "hallmark_symptoms", "red_flags",
            "typical_onset", "acuity", "key_treatment",
        ],
    },
}

# Note: {window_text} is a placeholder variable that gets replaced with the actual text of each excerpt/chunk of the parsed PDF at request time
EXTRACTION_PROMPT = """You are a clinical doctor and ER expert with 25 years of experience working in hospitals, building a triage reference database.
Extract EVERY distinct clinical condition or disease described in the excerpt below.

- Return an empty list if the excerpt is not clinical content (contents page, author/editor list,
  index, references, page headers/footers).
- hallmark_symptoms: presenting signs and symptoms a patient would report or show.
- red_flags: danger signs from the text requiring urgent escalation (empty list if none).
- typical_onset: the timeframe described, e.g. 'sudden, minutes' or 'gradual, weeks'.
- acuity: your triage judgement for a typical presentation.
- key_treatment: the first-line management described, in one or two sentences.

Excerpt:
---
{window_text} 
---
"""


class DailyQuotaExhausted(RuntimeError):
    """Raised when the API reports a per-DAY quota cap rather than a transient per-minute throttle.

    This is deliberately NOT retryable. A per-day cap resets on a ~24h boundary, so sleeping and
    retrying inside the process can only ever waste attempts and mask the real problem.
    """


# Gemini surfaces its retry hint as a google.rpc.RetryInfo block inside the stringified error:
#   {'@type': '...google.rpc.RetryInfo', 'retryDelay': '27s'}
_RETRY_DELAY_PATTERN = re.compile(r"['\"]retryDelay['\"]:\s*['\"](\d+(?:\.\d+)?)s['\"]")

# A per-day cap identifies itself in the quotaId, e.g.
#   GenerateRequestsPerDayPerProjectPerModel-FreeTier
_DAILY_QUOTA_PATTERN = re.compile(r"PerDay|RequestsPerDay|_per_day", re.IGNORECASE)

_TRANSIENT_MARKERS = ("429", "RESOURCE_EXHAUSTED", "timeout", "disconnected", "57014",
                      "500", "502", "503", "504", "UNAVAILABLE")


def parse_retry_delay(err_msg: str):
    """Returns the server-supplied retry delay in seconds, or None if the error carries no hint."""
    match = _RETRY_DELAY_PATTERN.search(err_msg)
    return float(match.group(1)) if match else None


def is_daily_quota_error(err_msg: str) -> bool:
    """True when a 429 is a per-day cap (unfixable in-process) rather than per-minute pacing."""
    return "RESOURCE_EXHAUSTED" in err_msg and bool(_DAILY_QUOTA_PATTERN.search(err_msg))


def execute_with_retry(func, *args, **kwargs):
    """Retries transient failures, honouring the server's own retry hint when it supplies one.

    Three behaviours matter here:
      1. A per-day quota cap raises DailyQuotaExhausted immediately - retrying cannot help.
      2. If the error carries a RetryInfo `retryDelay`, that value is used verbatim. It is a fact
         from the server; blind exponential backoff routinely guesses far too short.
      3. Otherwise fall back to exponential backoff with jitter, capped so a long stall cannot
         wedge the run indefinitely.
    """
    for attempt in range(MAX_RETRIES):
        try:
            return func(*args, **kwargs)
        except DailyQuotaExhausted:
            raise
        except Exception as e:
            err_msg = str(e)

            if is_daily_quota_error(err_msg):
                raise DailyQuotaExhausted(
                    "Per-day request quota exhausted for this project/model. This does not reset "
                    "for up to 24h, so retrying is pointless.\n"
                    f"Original error: {err_msg}"
                ) from e

            is_transient = any(marker in err_msg for marker in _TRANSIENT_MARKERS)
            if not (is_transient and attempt < MAX_RETRIES - 1):
                raise

            server_delay = parse_retry_delay(err_msg)
            if server_delay is not None:
                sleep_time = min(server_delay + random.uniform(0.5, 1.5), MAX_BACKOFF_SECONDS)
                source = "server-requested"
            else:
                sleep_time = min((2 ** attempt) + random.uniform(0.5, 1.5), MAX_BACKOFF_SECONDS)
                source = "exponential backoff"

            print(f"Transient failure. Retrying in {sleep_time:.2f}s ({source}) "
                  f"[attempt {attempt + 1}/{MAX_RETRIES}]")
            time.sleep(sleep_time)


def load_manual_markdown(pdf_path: str = INPUT_PDF) -> str:
    """Returns the manual as markdown, parsing the PDF only if the cached copy is missing."""
    if os.path.exists(CACHED_MARKDOWN):
        print(f"Using cached markdown at '{CACHED_MARKDOWN}' (delete it to force a re-parse).")
        with open(CACHED_MARKDOWN, "r", encoding="utf-8") as f:
            return f.read()

    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Target PDF not found: {pdf_path}")

    print(f"Executing layout-aware markdown parsing on: {pdf_path} (this takes several minutes)...")
    md_text = pymupdf4llm.to_markdown(pdf_path)
    os.makedirs(os.path.dirname(CACHED_MARKDOWN), exist_ok=True)
    with open(CACHED_MARKDOWN, "w", encoding="utf-8") as f:
        f.write(md_text)
    print(f"Cached parsed markdown to '{CACHED_MARKDOWN}'.")
    return md_text


def window_markdown(md_text: str, window_words: int = EXTRACT_WINDOW_WORDS,
                    overlap_words: int = EXTRACT_OVERLAP_WORDS) -> list:
    """Splits the manual into overlapping word windows for the extraction LLM.

    Plain word-count windowing (no header-hierarchy assumptions; pymupdf4llm does not emit
    reliable section headers for this PDF). Windows are intentionally large so each one likely
    contains a full condition write-up; the overlap avoids losing conditions in-between a
    boundary, at the cost of duplicate cards that get deduplicated after collection.
    """
    words = md_text.split()
    windows = []
    i = 0
    while i < len(words):
        window = words[i : i + window_words]
        if not window:
            break
        windows.append(" ".join(window))
        i += (window_words - overlap_words)

    print(f"Split manual into {len(windows)} extraction windows (~{window_words} words each).")
    return windows


def is_meaningful_text(window_text: str) -> bool:
    """Cheap local filter for windows that are unlikely to contain a medical condition.

    The manual's index and reference sections are dense with names, numbers and punctuation.
    Sending them costs a full request each and returns an empty list, so we drop them
    before submission. The threshold is deliberately permissive - a window only has to look like
    sentences at all - because wrongly dropping clinical text is far more costly than the handful
    of requests this saves.

    Two types of filtering are done:
    1) Check if chunk is under 200 chars
    2) Check if majority of chunk consists of alphabet letters, otherwise it likely contains spaces and punctuation, which are not useful

    """
    if len(window_text) < 200:
        return False
    letters = sum(c.isalpha() for c in window_text)
    return (letters / len(window_text)) > 0.6


def build_request_line(key: str, window_text: str) -> str:
    """One line of the batch input JSONL: a user-defined key plus a full GenerateContentRequest."""
    return json.dumps({
        "key": key,
        "request": {
            "contents": [{"role": "user", "parts": [{"text": EXTRACTION_PROMPT.format(window_text=window_text)}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": CARD_LIST_SCHEMA,
                "temperature": 0.2,
            },
        },
    }, ensure_ascii=False)


def shard_requests_path(shard_index: int) -> str:
    return f"data/extract_requests_shard{shard_index:03d}.jsonl"


def shard_results_path(shard_index: int) -> str:
    return f"data/extract_results_shard{shard_index:03d}.jsonl"


def read_job_state():
    if not os.path.exists(BATCH_STATE_JSON):
        return None
    with open(BATCH_STATE_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def write_job_state(state: dict):
    os.makedirs(os.path.dirname(BATCH_STATE_JSON), exist_ok=True)
    with open(BATCH_STATE_JSON, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2)


def submit_extraction_batch(client: genai.Client) -> dict:
    """Builds the JSONL, splits it into shards, and uploads + creates one batch job per shard.

    Re-entrant: if a previous call crashed partway through (e.g. a 429 on batches.create after
    a few shards succeeded - observed in practice, apparently from a concurrent-active-batch-jobs
    cap rather than a per-job size limit), re-running resumes from the first un-submitted shard
    instead of re-creating jobs that already exist. State is written after EVERY shard, not just
    at the end, so a crash can never strand an already-created job with no local record of it.
    """
    md_text = load_manual_markdown()
    windows = window_markdown(md_text)
    manual_sha256 = hashlib.sha256(md_text.encode("utf-8")).hexdigest()[:16]

    kept = [(idx, w) for idx, w in enumerate(windows) if is_meaningful_text(w)] # is_meaningful_text is a function that checks if the window contains useful text
    skipped = len(windows) - len(kept)
    print(f"Pre-filter dropped {skipped} non-prose windows; submitting {len(kept)}.")

    os.makedirs(os.path.dirname(BATCH_STATE_JSON), exist_ok=True)
    shard_chunks = [kept[i:i + EXTRACT_SHARD_SIZE] for i in range(0, len(kept), EXTRACT_SHARD_SIZE)]
    print(f"Split into {len(shard_chunks)} batch job(s) of up to {EXTRACT_SHARD_SIZE} requests each.")

    existing = read_job_state()
    if existing and existing.get("manual_sha256") == manual_sha256 and "shards" in existing:
        shards = existing["shards"]
        submitted_at = existing.get("submitted_at", time.strftime("%Y-%m-%dT%H:%M:%S"))
        start_index = len(shards)
        if start_index:
            print(f"Resuming submission: {start_index}/{len(shard_chunks)} shard job(s) "
                  f"already created in a previous run.")
    else:
        shards = []
        submitted_at = time.strftime("%Y-%m-%dT%H:%M:%S")
        start_index = 0

    # Defined up front so the function can return it even when every shard already exists
    # and the loop below has nothing to do.
    state = {
        "shards": shards,
        "num_shards_total": len(shard_chunks),
        "model": EXTRACT_MODEL,
        "num_requests_total": len(kept),
        "num_windows_total": len(windows),
        "submitted_at": submitted_at,
        "manual_sha256": manual_sha256,
    }

    for shard_index in range(start_index, len(shard_chunks)):
        chunk = shard_chunks[shard_index]
        requests_path = shard_requests_path(shard_index)
        with open(requests_path, "w", encoding="utf-8") as f:
            for idx, window_text in chunk:
                f.write(build_request_line(f"window-{idx}", window_text) + "\n")

        size_mb = os.path.getsize(requests_path) / (1024 * 1024)
        print(f"  Shard {shard_index}: wrote {len(chunk)} requests to '{requests_path}' ({size_mb:.1f} MB).")

        uploaded = execute_with_retry(
            client.files.upload,
            file=requests_path,
            config=types.UploadFileConfig(display_name=f"merck-extract-requests-shard{shard_index}", mime_type="jsonl"),
        )
        job = execute_with_retry(
            client.batches.create,
            model=EXTRACT_MODEL,
            src=uploaded.name,
            config=types.CreateBatchJobConfig(display_name=f"merck-condition-card-extraction-shard{shard_index}"),
        )
        print(f"  Shard {shard_index}: batch job created: {job.name}")

        shards.append({
            "shard_index": shard_index,
            "job_name": job.name,
            "input_file": uploaded.name,
            "num_requests": len(chunk),
        })

        state = {
            "shards": shards,
            "num_shards_total": len(shard_chunks),
            "model": EXTRACT_MODEL,
            "num_requests_total": len(kept),
            "num_windows_total": len(windows),
            "submitted_at": submitted_at,
            "manual_sha256": manual_sha256,
        }
        write_job_state(state)

    print(f"\n{len(shards)} batch job(s) created. Checkpointed to '{BATCH_STATE_JSON}'. "
          f"Safe to ctrl-C - re-run 'extract' to reattach.")
    return state


def poll_all_shards_until_terminal(client: genai.Client, shards: list) -> dict:
    """Blocks until every shard job reaches a terminal state. Returns {job_name: job}."""
    interval = POLL_INTERVAL_SECONDS
    started = time.time()
    jobs = {}
    pending = {shard["job_name"] for shard in shards}

    while pending:
        for job_name in list(pending):
            job = execute_with_retry(client.batches.get, name=job_name)
            if any(str(job.state).endswith(terminal) for terminal in _TERMINAL_JOB_STATES):
                jobs[job_name] = job
                pending.discard(job_name)

        if pending:
            elapsed = (time.time() - started) / 60
            print(f"[{elapsed:6.1f} min] {len(shards) - len(pending)}/{len(shards)} shard(s) terminal; "
                  f"next poll in {interval}s")
            time.sleep(interval)
            interval = min(int(interval * 1.5), POLL_MAX_INTERVAL_SECONDS)

    print(f"\nAll {len(shards)} shard job(s) reached a terminal state.")
    return jobs


def download_shard_results(client: genai.Client, job, shard_index: int) -> str:
    """Downloads one shard job's output JSONL to disk and returns the local path."""
    if job.dest is None or job.dest.file_name is None:
        raise RuntimeError(f"Job {job.name} produced no output file (state={job.state}, error={job.error}).")

    results_path = shard_results_path(shard_index)
    content = execute_with_retry(client.files.download, file=job.dest.file_name)
    with open(results_path, "wb") as f:
        f.write(content)
    print(f"  Shard {shard_index}: saved raw batch output to '{results_path}'.")
    return results_path


def card_key_richness(card: dict) -> int:
    """How much retrievable signal a card carries: the number of symptom + red-flag terms.

    This is deliberately a count of the two fields that `format_card_key` embeds, and nothing
    else. A card's condition name, onset and treatment are all part of the PAYLOAD - they are
    returned to the classifier once a card is found, but they contribute nothing to *finding* it.
    So richness measured against the KEY is the only measure that predicts retrieval quality.

    Used for two things: rejecting unretrievable cards outright (richness 0) and, during
    deduplication, choosing between several cards describing the same condition.
    """
    return len(card.get("hallmark_symptoms") or []) + len(card.get("red_flags") or [])


def parse_batch_results(results_path: str):
    """Turns the output JSONL into (cards, failed_keys, dropped_empty).

    Each line is either a successful GenerateContentResponse or a status/error object. Per-request
    failures are collected rather than swallowed, so a partially successful job is visible instead
    of silently producing a suspiciously small card count.

    Cards with an empty retrieval key are discarded here rather than being passed downstream.
    Rationale: the response schema marks `hallmark_symptoms` and `red_flags` as required, but an
    empty ARRAY satisfies that constraint, so the model legitimately returns symptom-less cards
    whenever a window mentions a condition without describing how it presents - e.g. a passage
    about hypokalemia that names diabetic ketoacidosis only as an underlying cause.

    Such a card embeds as the near-empty string "Symptoms: . Red flags: ", which carries almost no
    semantic content. In a pgvector similarity search that behaves unpredictably: it can surface
    against unrelated patient presentations, and because these cards are frequently high-acuity,
    a spurious match pushes the assigned urgency UP. A card that cannot be meaningfully retrieved
    has no value in the knowledge base, and the overlapping neighbouring window that actually
    describes the condition will supply a properly populated version of it.
    """
    cards = []
    failed_keys = []
    dropped_empty = []
    defaulted_acuity = 0

    with open(results_path, "r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                failed_keys.append({"key": f"line-{line_no}", "reason": "unparseable output line"})
                continue

            key = record.get("key", f"line-{line_no}")

            if "error" in record and record["error"]:
                failed_keys.append({"key": key, "reason": str(record["error"])[:300]})
                continue

            try:
                parts = record["response"]["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts)
                window_cards = json.loads(text)
            except (KeyError, IndexError, TypeError, json.JSONDecodeError) as e:
                failed_keys.append({"key": key, "reason": f"malformed response: {type(e).__name__}: {e}"})
                continue

            if not isinstance(window_cards, list):
                failed_keys.append({"key": key, "reason": "response was not a JSON list"})
                continue

            for card in window_cards:
                # The schema pins acuity to an enum, so this only catches genuinely odd output.
                # Match case-insensitively on the exact label (ignoring hyphen/space differences)
                # so "non urgent" / "URGENT" recover correctly. Anything still unrecognised
                # defaults to "Urgent": over-triaging is the survivable error in triage.
                if card.get("acuity") not in ALLOWED_ACUITY:
                    normalised = re.sub(r"[\s\-_]+", " ", str(card.get("acuity", ""))).strip().lower()
                    canonical = {re.sub(r"[\s\-_]+", " ", a).lower(): a for a in ALLOWED_ACUITY}
                    if normalised in canonical:
                        card["acuity"] = canonical[normalised]
                    else:
                        card["acuity"] = "Urgent"
                        defaulted_acuity += 1

                # Reject cards with nothing to embed (see docstring). Recorded rather than
                # silently dropped so an unexpectedly high rate is visible in the run summary -
                # a sudden spike would suggest a prompt or schema regression, not normal noise.
                if card_key_richness(card) == 0:
                    dropped_empty.append({
                        "key": key,
                        "condition": card.get("condition", "Unknown"),
                        "reason": "empty retrieval key (no symptoms and no red flags)",
                    })
                    continue

                cards.append(card)

    if defaulted_acuity:
        print(f"  WARNING: {defaulted_acuity} card(s) in '{results_path}' had an unrecognised acuity "
              f"and were defaulted to 'Urgent'.")

    return cards, failed_keys, dropped_empty


def run_extraction(restart: bool = False):
    """Phase 1: offline batch extraction of condition cards. No database writes.

    Idempotent and resumable: reattaches to the in-flight shard jobs rather than resubmitting.

    The reason why sharding is introduced is because submitting all 2,007 requests results in a 
    RESOURCE_EXCHAUSTED Gemini error. Each shard contains ~300 API requests, so 7 shards were needed 
    in total for the 2,007 total requests.

    The Merck Manual is ~1.9 million words -> Each 1000-word window advances 900 words with 100 words 
    overlap = 2,113 windows (with 1000 words each). Each window is an API request. After "is_meaningful_text" 
    drops non-prose windows, there are ~2,007 requests and 14,800 cards, and after deduplication there are 9,351 
    conditions left. 
    """
    client = genai.Client(api_key=Config.GEMINI_KEY)

    state = read_job_state()
    if state and restart:
        print(f"--restart given: discarding {len(state.get('shards', []))} saved shard job(s). "
              f"(Jobs already created on the Gemini side are NOT cancelled.)")
        # The state file itself must go: submit_extraction_batch re-reads it and would otherwise
        # silently resume the very shards we are trying to discard.
        os.remove(BATCH_STATE_JSON)
        state = None

    if state and len(state.get("shards", [])) < state.get("num_shards_total", len(state.get("shards", []))):
        print(f"Previous submission was incomplete ({len(state['shards'])}/{state['num_shards_total']} "
              f"shard job(s) created) - resuming submission.")
        state = submit_extraction_batch(client)
    elif state:
        print(f"Reattaching to {len(state['shards'])} existing shard job(s) "
              f"(submitted {state.get('submitted_at', 'unknown')}, "
              f"{state.get('num_requests_total', '?')} requests total).")
    else:
        state = submit_extraction_batch(client)

    shards = state["shards"]
    jobs_by_name = poll_all_shards_until_terminal(client, shards)

    all_cards, failed_keys, dropped_empty = [], [], []
    bad_shards = []
    for shard in shards:
        job = jobs_by_name[shard["job_name"]]
        job_state = str(job.state)

        if job_state.endswith("JOB_STATE_FAILED") or job_state.endswith("JOB_STATE_EXPIRED") \
                or job_state.endswith("JOB_STATE_CANCELLED"):
            print(f"Shard {shard['shard_index']} did not succeed: {job_state}. Error: {job.error}")
            bad_shards.append(shard["shard_index"])
            continue

        results_path = download_shard_results(client, job, shard["shard_index"])
        cards, failed, dropped = parse_batch_results(results_path)
        all_cards.extend(cards)
        failed_keys.extend(failed)
        dropped_empty.extend(dropped)

    if bad_shards:
        print(f"\n{len(bad_shards)} of {len(shards)} shard job(s) did not succeed: {bad_shards}.")
        print(f"State file '{BATCH_STATE_JSON}' left in place for inspection. "
              f"Re-run with 'extract --restart' to submit fresh jobs for everything.")
        return

    # Deduplicate by condition name, keeping the RICHEST card rather than the first one seen. Remember that different extacted
    # text windows may carry the same condition. We keep  the window with the most richness/information.
    #
    # Why richest and not first: consecutive windows overlap (number of overlapping words = EXTRACT_OVERLAP_WORDS), and a
    # condition is frequently described across a window boundary. The window that catches only
    # the tail of a piece of text yields a less informative card (perhaps one symptom); the window containing the
    # full passage yields a complete one. 
    #
    # Ranking by card_key_richness makes the choice deterministic and always picks the variant
    # with the most to embed, which is precisely the variant most likely to be retrieved for the
    # patient presentations it should match. 
    deduped = {}
    upgrades = 0
    for card in all_cards:
        name = str(card.get("condition", "")).strip().lower()
        if not name:
            continue
        incumbent = deduped.get(name)
        if incumbent is None:
            deduped[name] = card
        elif card_key_richness(card) > card_key_richness(incumbent): # if "card" has more symptoms and red flags, it is selected
            deduped[name] = card
            upgrades += 1
    cards = list(deduped.values())

    with open(OUTPUT_CARDS_JSON, "w", encoding="utf-8") as f:
        json.dump(cards, f, indent=2, ensure_ascii=False)

    print(f"\n{len(all_cards)} usable cards -> {len(cards)} unique conditions saved to '{OUTPUT_CARDS_JSON}'.")
    print(f"  {upgrades} duplicate(s) replaced by a richer version of the same condition.")

    if dropped_empty:
        # Expect a low single-digit percentage. A sharp rise means the model stopped populating
        # the symptom fields, which would point at a prompt or schema regression rather than at
        # the manual simply mentioning conditions in passing.
        dropped_path = "data/extract_dropped_empty.json"
        with open(dropped_path, "w", encoding="utf-8") as f:
            json.dump(dropped_empty, f, indent=2, ensure_ascii=False)
        pct = 100 * len(dropped_empty) / max(len(all_cards) + len(dropped_empty), 1)
        print(f"  {len(dropped_empty)} card(s) ({pct:.1f}%) dropped as unretrievable "
              f"(no symptoms, no red flags); listed in '{dropped_path}'.")

    if failed_keys:
        failures_path = "data/extract_failures.json"
        with open(failures_path, "w", encoding="utf-8") as f:
            json.dump(failed_keys, f, indent=2)
        print(f"WARNING: {len(failed_keys)} of {state.get('num_requests_total', '?')} requests failed. "
              f"Details in '{failures_path}'.")
    else:
        print("All requests succeeded.")

    os.remove(BATCH_STATE_JSON)
    print(f"Cleared '{BATCH_STATE_JSON}'.")
    print("Inspect the cards file, then run the 'seed' phase to load it. "
          "If knowledge_base already holds rows, truncate it first (this script does not).")


def format_card_key(card: dict) -> str:
    """Retrieval KEY: what we embed. Symptoms + red flags, to match against patient presentations."""
    return (
        f"Symptoms: {', '.join(card.get('hallmark_symptoms', []))}. "
        f"Red flags: {', '.join(card.get('red_flags', []))}"
    )


def format_card_payload(card: dict) -> str:
    """PAYLOAD: what we store in long_answer and later feed to the risk classifier - the urgency answer."""
    red_flags = ", ".join(card.get("red_flags", [])) or "none noted"
    return (
        f"Condition: {card.get('condition', 'Unknown')}\n"
        f"Acuity: {card.get('acuity', 'Unknown')}\n"
        f"Typical onset: {card.get('typical_onset', 'Unknown')}\n"
        f"Red flags: {red_flags}\n"
        f"Key treatment: {card.get('key_treatment', 'Not specified')}"
    )


def embed_and_seed_cards(client: genai.Client, batch_index: int, cards_batch: list) -> int:
    """Embeds a batch's retrieval keys and inserts key-embedding + payload into Supabase.

    Returns the batch index on success. Raises on failure so the caller can record which batches
    completed - a silently skipped batch would leave a permanent hole in the knowledge base.
    """
    key_texts = [format_card_key(card) for card in cards_batch] # important: only the hallmark_symptoms and red_flags fields from each entire card are embedded. Here each entire card is filtered

    embedding_response = execute_with_retry(
        client.models.embed_content, model=EMBED_MODEL, contents=key_texts
    )

    bulk_insert_data = []
    for card, embedding_obj in zip(cards_batch, embedding_response.embeddings):
        bulk_insert_data.append({
            "question": card.get("condition", "Unknown"),   # short label = condition name
            "long_answer": format_card_payload(card),       # payload the classifier reads (acuity/treatment)
            "category": "merck_condition_card",
            "embedding": embedding_obj.values,              # embedded from symptoms + red_flags (the KEY)
        })

    def _write_to_db():
        supabase.table("knowledge_base").insert(bulk_insert_data).execute()

    execute_with_retry(_write_to_db)
    return batch_index


def run_seeding():
    """Phase 2: embed card keys and write to Supabase. 

    Checkpointed at batch granularity: completed batch indices are recorded to disk as they land,
    so an interrupted run can be resumed without duplicating rows already inserted.
    """
    if not os.path.exists(OUTPUT_CARDS_JSON):
        print(f"No cards file at '{OUTPUT_CARDS_JSON}'. Run the 'extract' phase first.")
        return

    client = genai.Client(api_key=Config.GEMINI_KEY)
    with open(OUTPUT_CARDS_JSON, "r", encoding="utf-8") as f:
        cards = json.load(f)

    batches = [cards[x:x + BATCH_SIZE] for x in range(0, len(cards), BATCH_SIZE)]

    done = set()
    if os.path.exists(SEED_PROGRESS_JSON):
        with open(SEED_PROGRESS_JSON, "r", encoding="utf-8") as f:
            done = set(json.load(f).get("completed_batches", []))
        print(f"Resuming: {len(done)}/{len(batches)} batches already seeded (per '{SEED_PROGRESS_JSON}').")

    pending = [(i, b) for i, b in enumerate(batches) if i not in done]
    if not pending:
        print("All batches already seeded. Delete the progress file to re-seed from scratch.")
        return

    print(f"Seeding {len(pending)} remaining batches ({len(cards)} cards total) with {CONCURRENT_WORKERS} workers...")
    start_time = time.time()
    failures = []

    def _checkpoint():
        with open(SEED_PROGRESS_JSON, "w", encoding="utf-8") as f:
            json.dump({"completed_batches": sorted(done), "total_batches": len(batches)}, f, indent=2)

    try:
        with ThreadPoolExecutor(max_workers=CONCURRENT_WORKERS) as executor:
            futures = {executor.submit(embed_and_seed_cards, client, i, b): i for i, b in pending} # "embed_and_seed_Cards" is where embedding actually happens
            completed = 0
            for future in as_completed(futures):
                idx = futures[future]
                completed += 1
                try:
                    done.add(future.result())
                except DailyQuotaExhausted as e:
                    print(f"\n{e}")
                    failures.append((idx, "daily quota exhausted"))
                    break
                except Exception as e:
                    print(f"Batch {idx} failed: {str(e)[:300]}")
                    failures.append((idx, str(e)[:300]))

                if completed % 5 == 0 or completed == len(pending):
                    _checkpoint()
                    print(f"Progress: {completed}/{len(pending)} batches seeded.")
    finally:
        _checkpoint()

    elapsed = time.time() - start_time
    print(f"\nSeeding stopped after {elapsed/60:.1f} min. {len(done)}/{len(batches)} batches complete.")
    if failures:
        print(f"{len(failures)} batch(es) did not land. Re-run 'seed' to retry only those.")
    else:
        print(f"All cards loaded into knowledge_base. Delete '{SEED_PROGRESS_JSON}' before any future re-seed.")


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else None
    if mode == "extract":
        run_extraction(restart="--restart" in sys.argv[2:])
    elif mode == "seed":
        run_seeding()
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
