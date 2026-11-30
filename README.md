# triage-copilot

Triage-copilot is a backend service that takes as input a layperson's description of clinical symptoms and the multi-agent system proceeds to triage this incident as an ER sorting tool. Possible classification are Low Medium or High Urgency.

Example input: *"72yo female with sudden crushing chest pain radiating down her left
arm, started 30 minutes ago"*, and it returns an urgency level plus a written clinical
justification, grounded in reference passages retrieved from the Merck Manual, a medical reference published by Merck & Co. (MSD).

> ⚠️ **Not a medical device.** This is a personal portfolio project. It is not validated for
> clinical use and must not be used to make real triage decisions about real patients.



## How it works

The core system is a LangGraph pipeline with a self-correction loop and a deterministic safety floor at
the end.

```
START → formulate_case → match_profiles → classify_risk → audit_safety ─┬→ red_flag_guard → END
                                               ▲                        │
                                               └────────────────────────┘
                                          (loop back if review_passed = False)
```

## Workflow

```mermaid
flowchart TD
    START([START]) --> A["<b>formulate_case</b><br/>LLM: extract symptoms, anatomy,<br/>medications, onset"]
    A --> B["<b>match_profiles</b><br/>Gemini embedding + pgvector<br/>top 3 Merck passages ≥ 0.7"]
    B --> C["<b>classify_risk</b><br/>LLM: triage level + justification"]
    C --> D{"<b>audit_safety</b><br/>LLM safety review"}
    D -- "review_passed = False<br/>and revisions &lt; MAX_AUDIT_REVISIONS (2)<br/>(critic_feedback attached)" --> C
    D -- "approved, or revision cap reached<br/>(audit_unresolved)" --> E["<b>red_flag_guard</b><br/>Deterministic regex rules,<br/>can only raise urgency"]
    E --> END([END])
```

| Node | Where | What it does | LLM call? |
|---|---|---|---|
| `formulate_case` | `src/agents_workflow.py` | Extracts symptoms, anatomy, medications and onset/duration from the raw note into structured JSON | ✅ DeepSeek |
| `match_profiles` | `src/db/vector_retrieval.py` | Embeds the extracted symptoms and pulls the top 3 Merck Manual passages scoring above `SIMILARITY_THRESHOLD` (0.7). May legitimately return nothing | Embedding only (Gemini) |
| `classify_risk` | `src/agents_workflow.py` | Assigns the triage level + justification from the symptoms and retrieved passages. On a loop-back, the auditor's rejection feedback is injected into the prompt | ✅ DeepSeek |
| `audit_safety` | `src/agents_workflow.py` | Safety review — looks for dangerous downgrades of red-flag presentations. If it rejects, the graph loops back to `classify_risk` with `critic_feedback` | ✅ DeepSeek |
| `red_flag_guard` | `src/red_flags.py` | **No LLM.** Regex-matches known time-critical presentations (stroke, ACS, anaphylaxis, sepsis, aortic dissection) against the raw note and enforces a minimum urgency, whatever the model said | ❌ Deterministic |

The last node exists because an LLM auditor can itself be wrong. `red_flags.py` is a hard floor:
it can only raise the urgency, never lower it.

## Triage levels

`Non-Urgent (Low Risk)` · `Medium Urgency (Medium Risk)` · `Urgent (High Risk)`

Defined once as the `TriageLevel` enum in `src/triage_levels.py` and imported everywhere — the
classifier prompt, the red-flag rules, and the API response schema all derive from it, so the three
strings cannot drift apart. `coerce_level()` maps whatever the model actually returned onto one of
them; anything unrecognisable resolves to `Urgent (High Risk)`, because over-triaging is the
survivable error.

## Where the triage level can change

The level is first set by the LLM classifier, then can be changed in four places. Only one of
them, the auditor loop, can lower it.

| # | Where | Can raise? | Can lower? | When |
|---|---|---|---|---|
| 1 | `classify_risk` re-run in the audit loop (`agents_workflow.py`) | ✅ | ⚠️ **Yes** | The auditor rejects and the classifier runs again. It is asked to fix the level, but nothing in the code forces the new answer to be higher. |
| 2 | `coerce_level` in `classify_risk` (`triage_levels.py`) | ✅ | ⚠️ Edge case | The model returns a non-canonical label. Unknown or empty becomes **Urgent**; near-misses are matched by substring. |
| 3 | `check_red_flags` in `red_flag_guard` (`red_flags.py`) | ✅ | ❌ Never | A rule's regex matches the raw note within its onset window. It only ever raises to **Urgent**. |
| 4 | `coerce_level` in the API response (`main.py`) | ✅ | ❌ | Defensive only: if the graph produced no level, it reports **Urgent**. In normal runs the level is already canonical and passes through unchanged. |

`_level_rank` never changes a level. It only converts levels to numbers (0 / 1 / 2, unknown = -1)
so `check_red_flags` can compare them, and that comparison (`rule_rank > current_rank`) is what
makes the guard raise-only.

### Examples

**1. Audit loop (the only real downgrade path)**

Pass 1: classifier → `Urgent`. Auditor rejects ("justification doesn't support the level").
Pass 2: classifier → `Medium Urgency`. Auditor accepts, so the case ends at Medium.
If the note matches a red-flag rule, the guard (example 3) still raises it back to Urgent. If it
doesn't, the lower level ships.

**2. `coerce_level` normalisation**

| Model returned | Result | Effect |
|---|---|---|
| `"Urgent (High Risk)"` | Urgent | unchanged (exact match) |
| `"High Priority"` / `""` / `None` | Urgent | raised (unrecognised → survivable error) |
| `"Semi-Urgent"` | Urgent | raised (contains "urgent") |
| `"Medium-to-High Urgency"` | Medium | possibly lower than the model meant ("medium" is checked before "urgent") |
| `"Urgent, not low risk"` | Non-Urgent | **lowered** ("low risk" is checked first) |

**3. Red-flag guard**

- Note: "crushing chest pain, started 30 minutes ago". LLM said `Medium Urgency`. The ACS rule
  matches and the onset (30 min) is within its 720 min window, so the level is raised to Urgent
  and `red_flag_override = true`.
- Same note, LLM said `Urgent`: the rule matches but the level is already Urgent, so it is
  unchanged. `triggered_red_flags = ["Acute Coronary Syndrome"]`, `red_flag_override = false`.
- Note: "slurred speech since 2 days ago". The stroke rule's window is 270 min, so the rule is
  skipped and there is no override. Not firing never lowers a level; it just leaves the LLM's
  answer.

**4. API fallback**

The graph returns no `assigned_triage_level`, so the response says `Urgent`. In practice this
can't happen in the current pipeline, because a missing key in the classifier's JSON raises an
error first and the API returns a 500.

## Stack

- **Python 3.10**, FastAPI + Uvicorn
- **LangGraph** — agent pipeline
- **DeepSeek** (`deepseek-v4-flash`, via the OpenAI-compatible client) — all node LLM calls
- **Gemini** (`gemini-embedding-001`) — embeddings only
- **Supabase / pgvector** — `knowledge_base` table, queried through the `match_knowledge_base` RPC
- **Ragas + Langfuse** — offline evaluation and tracing

## Running Instructions

Two servers must be running simultaneously, in separate terminals:

```bash
# Terminal 1 - backend (repo root)
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 - frontend
cd frontend
npm run dev
```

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
│   ├── fetch_merck_manual_data.py  # Two-phase ingestion: `extract` (Gemini Batch → cards), `seed` (embed → Supabase)
│   └── run_evaluation.py           # Offline evaluation, scores pushed to Langfuse
├── frontend/                   # Vite + React + shadcn/ui client (talks to the API on :8000)
│   ├── src/
│   │   ├── App.jsx             # Main UI
│   │   ├── main.jsx            # React entry point
│   │   ├── index.css
│   │   ├── components/ui/      # shadcn components (accordion, alert, badge, button, card, textarea)
│   │   ├── lib/utils.js
│   │   └── assets/
│   ├── public/                 # favicon.svg
│   ├── index.html
│   ├── vite.config.js
│   └── package.json
├── tests/                      # Manual smoke scripts — see caveat below
│   ├── llm_api_test.py
│   ├── supabase_test.py
│   ├── test_nodes.py
│   └── test_return_top_3_results.py
├── val_data/validation_set.json    # Ground-truth cases for the Ragas evaluation
├── data/
│   ├── condition_cards.json        # Extracted condition cards (tracked: expensive to regenerate)
│   ├── extract_dropped_empty.json  # Cards dropped for having no symptoms/red flags (tracked)
│   ├── check_batch_status.py       # Read-only: lists the Gemini batch jobs for the extraction
│   └── …                           # merck_manual.md, shard *.jsonl, state/progress files (gitignored)
├── eval_runs/                  # Per-run evaluation outputs (gitignored, created by the eval script)
├── Merck_Manual_19th_ed.pdf    # Source manual (gitignored, local only)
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

## Data

- The agent system is the LangGraph pipeline in src/agents_workflow.py
- Besides the main pipeline, prior to creating the Agentic system and the RAG component, the dataset had to be preprocessed and created from the Merck manual PDF. Each condition in the Merck manual was turned into a card. Example card:
```
Condition: fever of unknown origin
Acuity: Medium Urgency
Typical onset: unknown
Red flags: none noted
Key treatment: Unknown
```
Each card is turned into numbers (an "embedding") and inserted as a row in the Supabase knowledge_base table. The cards are stored at data/condition_cards.json. The script to create the cards is scripts/fetch_merck_manual_data.py. 

Embeddings happen in two places for two reasons:
1. Embedding all pairs of ```hallmark_symptoms``` and ```red_flags``` that we can later use to index conditions stored on the Supabase database. This is what is stored in the "embedding" column on supabase and serves as our index for search later with RAG - happens in the embed_and_seed_cards() function in the fetch_merck_manual_data.py script
2. Embedding every new user query, again with the pair of ```hallmark_symptoms``` and ```red_flags``` that we will use to search the Supabase database - happens inside similarity_search() in the file vector_retrieval.py

The exact method that triggers the embedding creation in both cases is ```embed_content``` and embeddings always contain ```hallmark_symptoms``` and ```red_flags```.

Extraction (Gemini reading the manual) is slow and costly, so its output is saved to this file. Seeding then reads the file and writes to Supabase. The code only reads the JSON during seeding. The running API never reads it. So the json cards are what is created during the extraction phase from the PDF, and subsequently the information is seeded from there to the Supabase database.

The database (Supabase) contains 5 columns: id, long_answer, category, embedding, question.

-- id: unique identified
-- category: a string "merck_condition_card"
-- embedding: the embedding that stores the ```hallmark_symptoms``` and ```red_flags```. This is the index we use to search the database and this is the only column stored in vector format. The information in the rest of the columns is in text format. Hence the embeddings only act as the search index.
-- question: the condition name
-- long answer: all useful info regarding a condition (```condition, acuity, typical_onset, red_flags, key_treatment```)

Example long_answer:
```
Condition: Envenomation
Acuity: Urgent
Typical onset: variable, serum sickness 7-21 days after treatment
Red flags: hypersensitivity reactions, serum sickness, anaphylactoid reactions, compartment syndrome
Key treatment: Equine-derived antivenom, H1 and H2 blockers, epinephrine, IV fluid, tetanus prophylaxis, antibiotics if infected, wound care, fasciotomy for compartment syndrome.
```

Instead of embedding raw textbook chunks, and hoping that the relevant treatments are inside retrieved chunks, this approach runs a
one-time offline LLM pass that converts the manual into structured "condition cards", of the form:

```{condition, hallmark_symptoms, red_flags, typical_onset, acuity, key_treatment}```
    
The retrieval KEY (what gets embedded) is the card's hallmark_symptoms + red_flags, while the PAYLOAD
(what gets stored and later fed to the risk classifier) is the condition + acuity + typical_onset + key_treatment. This
way a symptom-based similarity search returns the urgency/treatment answer directly, because the
answer was deliberately bound to the symptoms at build time.

- The API is defined by FastAPI in src/main.py. It wraps the pipeline so other programs, such as the frontend, can send it a case over the network. The host server is uvivorn
- Future plan: use docker + Azure to deploy the system

Red flags are danger signs requiring urgent escalation. 

### Returned JSON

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

`scripts/run_evaluation.py` runs the cases in `val_data/validation_set.json` through the live triage
graph, scores every result, and ends with `RESULT: PASS` or `RESULT: FAIL`. The 46 cases (16 Urgent,
15 Medium, 15 Non-Urgent) each carry a condition name, an expected level, the red-flag rules that
should fire, and keywords for the knowledge-base card that should be retrieved. The labels are
unreviewed drafts (`labels_reviewed: false`) until a clinician checks them.

```
validation_set.json → load_cases → cost prompt → run_case ×N ─→ triage judge → Ragas faithfulness → summarize → RESULT
                       (validate,                (triage graph,   └──── skipped with --skip-judge ───┘   (report,     (exit 0/1)
                        --split,                  retry once on                                            files,
                        --per-level)              temporary error)                                         Langfuse)
```

## Evaluation workflow

```mermaid
flowchart TD
    DS[("<b>val_data/validation_set.json</b><br/>46 cases")] --> L["<b>load_cases</b><br/>validate every case, then select<br/>--split and --per-level"]
    L -- "invalid dataset<br/>or missing API keys" --> X(["SETUP ERROR · exit 2<br/>nothing spent"])
    L --> C{"<b>cost prompt</b><br/>pipeline + judge call estimate"}
    C -- "declined" --> X
    C -- "yes, or --yes" --> R["<b>run_all → run_case</b><br/>each case through the triage graph,<br/>--concurrency cases at a time"]
    R --> G["<b>triage graph</b> (src/agents_workflow.py)<br/>formulate_case → match_profiles →<br/>classify_risk ⇄ audit_safety → red_flag_guard"]
    G -- "temporary error<br/>(Supabase PGRST303, 429, 5xx, timeout)" --> W["wait 10 s,<br/>retry once"]
    W --> G
    G --> RS["<b>Result</b> per case<br/>level, justification, raw classifier levels,<br/>extracted onset, retrieved cards, red flags"]
    RS --> J{"--skip-judge?"}
    J -- "no" --> TJ["<b>run_triage_judge</b> · DeepSeek<br/>unsupported patient claims,<br/>invented references, level consistency"]
    TJ --> RF["<b>run_ragas_faithfulness</b> · DeepSeek<br/>share of claims supported by<br/>patient note + retrieved passages"]
    RF --> S
    J -- "yes" --> S["<b>summarize</b><br/>classification · safety · retrieval · hallucination"]
    S --> O["<b>report</b><br/>screen · summary.json · results.json ·<br/>graph.log · Langfuse scores"]
    O --> V{"<b>safety checks</b><br/>case crashed? Urgent under-triaged?<br/>expected red flag did not fire?"}
    V -- "none" --> P(["RESULT: PASS · exit 0"])
    V -- "any" --> F(["RESULT: FAIL · exit 1<br/>each failure named"])
```

| Step | Function | What it does | LLM calls |
|---|---|---|---|
| Load | `load_cases` | Validates the whole dataset before anything is spent (ids, levels, splits, rule names), then selects `--split` and `--per-level` | none |
| Confirm | `run` | Prints the pipeline and judge call estimate and asks before spending | none |
| Run | `run_all` → `run_case` | Sends each case through the real triage graph, `--concurrency` at a time. A temporary provider error is retried once after 10 s; any other error is recorded and the case is reported as failed | pipeline: 3–7 DeepSeek, 1 Gemini embedding, 1 Supabase query per case |
| Judge | `run_triage_judge` | Quotes patient facts the note does not contain, references to sources the model was not given, and justifications that argue for a different level | 1 DeepSeek per case |
| Judge | `run_ragas_faithfulness` | Ragas faithfulness: share of the justification's claims supported by the patient note plus retrieved passages | ~2 DeepSeek per case |
| Score | `summarize` | Computes every metric and list below | none |
| Verdict | `safety_failures` | Exit 1 if a case crashed, an Urgent case was under-triaged, or an expected red-flag rule did not fire | none |

**What it reports**

- **Classification** - balanced accuracy (mean recall per level; answering Urgent for everything
  scores 0.33), per-level recall, confusion matrix, under/over-triage rates, every under-triaged case.
- **Safety mechanisms** - expected red-flag rules that did not fire (with the extracted onset),
  red-flag overrides on cases labelled below Urgent, non-canonical levels that were silently
  coerced, unresolved audits.
- **Retrieval** - how often a card for the expected condition was retrieved, every miss, and how
  often nothing passed the similarity threshold.
- **Hallucination** - the two judges above. If a judge fails for every case, the report says so
  explicitly rather than showing empty results.

**Options**

| Option | Values | Meaning |
|---|---|---|
| `--split` | `tuning` (default) | 30 cases (11 Urgent, 10 Medium, 9 Non-Urgent) you work with; run after every change |
| | `unseen` | 16 cases (5 / 5 / 6) never used while tuning; run rarely to confirm a change |
| | `all` | all 46 |
| `--per-level N` | e.g. `2` | first N cases of each level from the split (`2` → 6 cases) |
| `--skip-judge` | | skip both hallucination judges |
| `--concurrency N` | default `3` | cases run at the same time |
| `--no-langfuse` | | no traces or scores sent to Langfuse |
| `--yes`, `-y` | | skip the cost prompt (needed without a terminal) |

```bash
PYTHONPATH=. python scripts/run_evaluation.py --per-level 1 --skip-judge   # cheapest smoke run: 3 cases
PYTHONPATH=. python scripts/run_evaluation.py --per-level 2                # 6 cases, all checks
PYTHONPATH=. python scripts/run_evaluation.py                              # all 30 tuning cases
PYTHONPATH=. python scripts/run_evaluation.py --split unseen               # confirm a change; never tune on it
```

**Outputs** - each run writes `eval_runs/eval_<UTC>/`: `summary.json` (every metric and list),
`results.json` (every field of every case, including the full justification and retrieved
passages) and `graph.log` (the graph's own printed output). With Langfuse configured, each case is
traced under one session id and scored (`triage_direction`, `ragas_faithfulness`,
`unsupported_patient_claims`).

**Exit codes** - `0` all safety checks passed · `1` a safety check failed (the last lines name
each one) · `2` could not start (missing keys, invalid dataset, cost prompt declined).

**Judge model and cost** - both judges use DeepSeek V4 Flash, the cheapest option at the time of
writing (DeepSeek $0.15 / $0.60 per 1M input / output tokens off-peak vs. $0.25 / $1.50 for the
cheapest Gemini model). The trade-off: the judge grades output from its own model family and may
share its blind spots, so hallucination results can read slightly better than an independent
judge would report. Approximate cost per run (estimated from prompt sizes, not measured):

| Run | Pipeline | Judges | Total |
|---|---|---|---|
| `--per-level 2` (6 cases) | $0.004 – $0.02 | $0.008 – $0.016 | ≈ $0.01 – $0.04 |
| `tuning` (30 cases) | $0.02 – $0.11 | $0.04 – $0.08 | ≈ $0.06 – $0.19 |
| `all` (46 cases) | $0.03 – $0.16 | $0.06 – $0.12 | ≈ $0.09 – $0.28 |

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



### Models Used
- Embeddings: gemini-embedding-001
- DeepSeek v4 Flash: pipeline nodes and evaluation judges

