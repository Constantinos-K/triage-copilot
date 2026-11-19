# triage-copilot

Triage-copilot is a backend service that takes as input a layperson's description of clinical symptoms and the multi-agent system proceeds to triage this incident as an ER sorting tool. Possible classification are Low Medium or High Urgency.

Example input: *"72yo female with sudden crushing chest pain radiating down her left
arm, started 30 minutes ago"*, and it returns an urgency level plus a written clinical
justification, grounded in reference passages retrieved from the Merck Manual, a medical reference published by Merck & Co. (MSD).

> ⚠️ **Not a medical device.** This is a personal portfolio project. It is not validated for
> clinical use and must not be used to make real triage decisions about real patients.

---

## How it works

The core is a LangGraph pipeline with a self-correction loop and a deterministic safety floor at
the end.

```
START → formulate_case → match_profiles → classify_risk → audit_safety ─┬→ red_flag_guard → END
                                               ▲                        │
                                               └────────────────────────┘
                                          (loop back if review_passed = False)
```

| Node | Where | What it does | LLM call? |
|---|---|---|---|
| `formulate_case` | `src/agents_workflow.py` | Extracts symptoms, anatomy, medications and onset/duration from the raw note into structured JSON | ✅ DeepSeek |
| `match_profiles` | `src/db/vector_retrieval.py` | Embeds the extracted symptoms and pulls the top 3 Merck Manual passages scoring above `SIMILARITY_THRESHOLD` (0.7). May legitimately return nothing | Embedding only (Gemini) |
| `classify_risk` | `src/agents_workflow.py` | Assigns the triage level + justification from the symptoms and retrieved passages. On a loop-back, the auditor's rejection feedback is injected into the prompt | ✅ DeepSeek |
| `audit_safety` | `src/agents_workflow.py` | Safety review — looks for dangerous downgrades of red-flag presentations. If it rejects, the graph loops back to `classify_risk` with `critic_feedback` | ✅ DeepSeek |
| `red_flag_guard` | `src/red_flags.py` | **No LLM.** Regex-matches known time-critical presentations (stroke, ACS, anaphylaxis, sepsis, aortic dissection) against the raw note and enforces a minimum urgency, whatever the model said | ❌ Deterministic |

The last node exists because an LLM auditor can itself be wrong. `red_flags.py` is a hard floor:
it can only raise the urgency, never lower it, and it is time-aware (the stroke rule only fires
inside the ~4.5h thrombolysis window). It deliberately only catches literal phrasings — see the
module docstring for that known limitation.

## Triage levels

`Non-Urgent (Low Risk)` · `Medium Urgency (Medium Risk)` · `Urgent (High Risk)`

Defined once as the `TriageLevel` enum in `src/triage_levels.py` and imported everywhere — the
classifier prompt, the red-flag rules, and the API response schema all derive from it, so the three
strings cannot drift apart. `coerce_level()` maps whatever the model actually returned onto one of
them; anything unrecognisable resolves to `Urgent (High Risk)`, because over-triaging is the
survivable error.

## Stack

- **Python 3.10**, FastAPI + Uvicorn
- **LangGraph** — agent pipeline
- **DeepSeek** (`deepseek-v4-flash`, via the OpenAI-compatible client) — all node LLM calls
- **Gemini** (`gemini-embedding-001`) — embeddings only
- **Supabase / pgvector** — `knowledge_base` table, queried through the `match_knowledge_base` RPC
- **Ragas + Langfuse** — offline evaluation and tracing

## Project structure

```text
triage-copilot/
├── src/
│   ├── main.py                 # FastAPI app: /health and /api/v1/triage
│   ├── agents_workflow.py      # LangGraph state, nodes, routing, compiled `triage_app`
│   ├── red_flags.py            # Deterministic red-flag rules (pure Python, no I/O)
│   ├── triage_levels.py        # TriageLevel enum + coerce_level(): the canonical levels
│   ├── config.py               # Loads .env into Config
│   └── db/
│       ├── supabase_client.py  # Supabase client singleton
│       └── vector_retrieval.py # Embed query + pgvector similarity search
├── scripts/
│   ├── fetch_merck_manual_data.py  # One-off: parse the Merck PDF, embed, seed Supabase
│   └── run_ragas_evaluation.py     # Offline Ragas eval, scores pushed to Langfuse
├── tests/                      # Manual smoke scripts — see caveat below
├── val_data/validation_set.json
├── data/                       # Ingestion artifacts (mostly gitignored)
├── Dockerfile
└── requirements.txt
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` in the repo root (gitignored — never commit it):

```bash
DEEPSEEK_API_KEY=...
GEMINI_API_KEY=...
SUPABASE_URL=https://<project>.supabase.co
SUPABASE_SERVICE_KEY=...
```

The Supabase side needs a `knowledge_base` table with a `vector(3072)` embedding column and the
`match_knowledge_base(query_embedding, match_threshold, match_count)` RPC function.

## Running

```bash
# Local dev
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Docker
docker build -t triage-copilot-service:latest .
docker run -p 8000:8000 --env-file .env triage-copilot-service:latest
```

## API

### `GET /health`

```json
{ "status": "healthy" }
```

### `POST /api/v1/triage`

```bash
curl -X POST http://localhost:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -d '{"raw_clinical_notes": "72yo female, sudden crushing chest pain radiating down left arm, started 30 minutes ago"}'
```

`raw_clinical_notes` must be 10–4000 characters and not blank once trimmed. Violations are
rejected with a `422` before any LLM or database call is made, so malformed input costs nothing.

```json
{
  "assigned_triage_level": "Urgent (High Risk)",
  "clinical_justification": "Sudden-onset crushing substernal chest pain with radiation to the left arm ...",
  "triggered_red_flags": ["Acute Coronary Syndrome"],
  "red_flag_override": true,
  "audit_revisions": 1,
  "retrieved_passages": [
    { "category": "Cardiovascular Disorders", "content": "Acute coronary syndromes result from ...", "similarity": 0.83 }
  ],
  "reference_match_found": true,
  "similarity_threshold": 0.7
}
```

| Field | Meaning |
|---|---|
| `assigned_triage_level` | Final urgency after both the LLM auditor and the deterministic guard |
| `clinical_justification` | The classifier's reasoning. If an override fired, an `[Deterministic Safety Override]` note is appended |
| `triggered_red_flags` | Deterministic rules that matched the note — populated even when no override was needed |
| `red_flag_override` | `true` only when a matched rule actually *raised* the level above the model's answer |
| `audit_revisions` | How many times the auditor rejected a classification and forced a re-run (`0` = accepted first pass) |
| `audit_unresolved` | `true` if the correction loop hit its cap (`MAX_AUDIT_REVISIONS`) with the auditor still objecting — the level shipped without auditor agreement |
| `retrieved_passages` | The Merck Manual passages the justification was grounded in, each with its cosine `similarity` score, for citation display |
| `reference_match_found` | `false` when nothing cleared the similarity threshold — the assessment came from the model's general clinical knowledge, with no retrieved literature behind it |
| `similarity_threshold` | The floor a passage had to clear to be retrieved (`SIMILARITY_THRESHOLD` in `agents_workflow.py`), for context on the scores |

Note the distinction between the last two red-flag fields: `triggered_red_flags` non-empty with
`red_flag_override: false` means the rule matched but the LLM had already reached that urgency on
its own — worth showing as a confirmation, not a warning.

Interactive docs at `http://localhost:8000/docs`.

## Knowledge base ingestion

One-off, run manually — it makes thousands of paid embedding calls and writes to the live database:

```bash
PYTHONPATH=. python scripts/fetch_merck_manual_data.py
```

## Evaluation

`scripts/run_ragas_evaluation.py` runs every case in `val_data/validation_set.json` through the
live graph and scores the result two different ways, because they fail independently:

1. **Classification** — did the pipeline assign the correct urgency? `expected_risk_level` in the
   dataset is compared directly against the pipeline's `assigned_triage_level` — **no label
   translation happens anywhere in this script.** Both sides are required to already be one of the
   three canonical `TriageLevel` strings (`Non-Urgent (Low Risk)` / `Medium Urgency (Medium Risk)`
   / `Urgent (High Risk)`); `load_validation_set()` rejects the dataset outright at startup if any
   record uses a different label, rather than silently coercing it. (An earlier version of this
   script *did* translate between vocabularies at comparison time, via a hand-written mapping
   table with a typo in it — it silently miscompared 11 of the 20 cases. The dataset has since been
   corrected in place to use the canonical strings, and that translation step was deleted rather
   than fixed, so this class of bug can't recur.)
2. **Generation quality** — Ragas LLM-as-a-judge scores (faithfulness, answer relevancy, context
   precision) on the written justification and the passages it cited, judged only on cases that
   actually retrieved reference passages.

```bash
PYTHONPATH=. python scripts/run_ragas_evaluation.py                 # all cases, prompts first
PYTHONPATH=. python scripts/run_ragas_evaluation.py --limit 3       # cheap smoke run
PYTHONPATH=. python scripts/run_ragas_evaluation.py --skip-ragas    # classification only, no judge
PYTHONPATH=. python scripts/run_ragas_evaluation.py --yes           # skip the cost prompt
```

The script prints an estimate of the DeepSeek/Gemini calls it is about to make and waits for
confirmation before spending anything (`--yes` skips the prompt; it refuses to run unattended
without it). It reports:

- **Classification report + confusion matrix** — scikit-learn precision/recall/F1 per level.
- **Triage error direction** — exact-match / under-triage / over-triage rates, with the
  under-triaged cases listed individually. Under-triage (predicting a lower urgency than the
  ground truth) is the clinically dangerous error and macro F1 hides it by treating both
  directions the same, so it is broken out separately.
- **Pipeline behaviour** — how often retrieval found nothing, how often a red flag fired or
  overrode the model, how often the auditor sent a case back or gave up unresolved.
- **Ragas scores** — mean faithfulness / answer relevancy / context precision, with per-case
  scores pushed to their Langfuse traces (skipped automatically if Langfuse isn't configured).

### Files generated per run

Each run writes a new timestamped folder, `eval_runs/eval_<UTC timestamp>/` (gitignored, since
these are regenerable outputs, not source):

| File | Contents | Why it exists |
|---|---|---|
| `cases.json` | Every field of every case — note, expected vs. predicted level, justification, retrieved passages, red-flag/audit flags, error if any | The full, machine-readable record of one run, for scripts or a future UI to consume |
| `cases.csv` | The same per-case data as a flat table | Skimmable in a spreadsheet without writing code |
| `summary.json` | The aggregate numbers only — accuracy, macro F1, under/over-triage rates, pipeline behaviour counts | The small file to diff between two runs to see if a prompt change helped |
| `ragas_scores.csv` | Per-case Ragas scores (only written when Ragas ran) | Row-level judge scores, kept separate since they only exist for grounded cases |

Each run costs real money against DeepSeek and Gemini, and without these files the only record of
a run's results would be whatever scrolled past in the terminal. Saving them is what makes it
possible to compare a prompt change against the run before it.

Useful flags: `--concurrency N` (default 3) bounds how many cases hit the APIs at once;
`--no-langfuse` disables tracing; `--dataset PATH` points at a different validation set.

## Testing caveat

⚠️ Everything under `tests/` is a **manual smoke script**, not a pytest suite: no assertions, no
mocking, and each one hits DeepSeek, Gemini and/or Supabase for real money against real data. Run
them one at a time and read the output:

```bash
PYTHONPATH=. python tests/test_nodes.py                # each node in isolation + the router
PYTHONPATH=. python tests/test_return_top_3_results.py # retrieval quality + full graph run
PYTHONPATH=. python tests/supabase_test.py             # DB connectivity
PYTHONPATH=. python tests/llm_api_test.py              # LLM connectivity
```

`src/red_flags.py` is pure and I/O-free, so it is the one module that can be unit-tested for free.

## Known gaps / roadmap

- No CORS, auth, or rate limiting on the API yet (all needed before a public deployment)
- No CI
