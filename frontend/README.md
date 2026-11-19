# triage-copilot frontend

A React + Vite UI for the `triage-copilot` FastAPI backend (see the root
[README.md](../README.md) for the API contract and pipeline this talks to).

**Collaboration note:** the original scaffolding was hand-written by the project owner as a
learning exercise, but `src/App.jsx` in its current form was written with AI assistance in a
later session. Do not read this file's history as a record of what was typed by hand. The
owner's standing preference is still to *learn* this code rather than accumulate more of it —
if you're an assistant picking this up fresh, explain and review before offering to write, and
ask if you're unsure which mode is wanted.

## Stack

- **React 19** + **Vite 8** (JavaScript/JSX, no TypeScript)
- **Tailwind CSS v4** via `@tailwindcss/vite` — no `tailwind.config.js`; theme tokens are declared
  in `src/index.css` with `@theme`, including a light/dark palette driven by
  `prefers-color-scheme` and a `.dark` class variant
- **shadcn/ui** (`base-nova` style, configured in `components.json`) — components are *copied into*
  `src/components/ui/`, not imported from `node_modules`, so they are ours to edit
- **Base UI** primitives underneath those components, **lucide-react** icons,
  **Geist** variable font
- `@` is aliased to `src/` in `vite.config.js`

## Local dev

Two servers must be running simultaneously, in separate terminals:

```bash
# Terminal 1 - backend (repo root)
uvicorn src.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2 - frontend
cd frontend
npm run dev
```

Open `http://localhost:5173`. CORS in `src/main.py` allows both `localhost:5173` and
`127.0.0.1:5173` as origins - keep both if that ever needs editing, since browsers treat the two
as different origins even though they're the same machine.

`App.jsx` also has a **"Load mock result (no API call)"** button that populates the result card
from a hardcoded response. Use it for layout and styling work - it costs nothing and doesn't need
the backend running.

## Status

Working end to end: type or pick an example note, submit, and the real pipeline result renders.

- [x] Vite + React scaffold running (`npm run dev` serves at `localhost:5173`)
- [x] Backend reachable - CORS configured, `/health` round-trip confirmed
- [x] Textarea bound to state as a controlled input
- [x] Real `POST` to `/api/v1/triage` with the note as a JSON body
- [x] Loading state - button disabled and spinner shown while the pipeline runs
- [x] Renders the `TriageResponse` fields: `assigned_triage_level` (colour-coded badge),
      `clinical_justification`, `triggered_red_flags` / `red_flag_override` (destructive alert for
      an override vs. plain badges otherwise), `audit_unresolved`, `reference_match_found`, and
      `retrieved_passages` in an accordion with similarity scores
- [x] Error state for a failed request (network failure, 500, or a string `detail`)
- [x] Styling pass - Tailwind v4 + shadcn/ui, responsive two-column grid, light/dark theme.
      This supersedes the earlier "plain CSS for now" plan; `App.css` is down to 3 lines
- [x] Sidebar with three example notes (one per urgency level) and a "How this works" summary of
      the five pipeline stages
- [x] Standing non-medical-device disclaimer in the header

### Open

- [ ] **API base URL is hardcoded** to `http://localhost:8000` in `App.jsx` - must move to a Vite
      env var (`import.meta.env.VITE_API_BASE_URL`) before any deploy
- [ ] **422 responses render as `[object Object]`** - FastAPI returns validation errors as
      `detail: [{loc, msg, type}, ...]`, but the error handler passes `detail` straight into
      `new Error()`, which stringifies an array of objects. Needs a branch for the list shape
- [ ] Build (`npm run build`) + deploy
- [ ] `src/assets/hero.png` is unreferenced - use it or delete it
- [ ] No tests
