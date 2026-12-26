# Agent Orchestration System

A small multi-agent orchestrator in pure Python — **zero runtime dependencies**. A supervisor plans a goal and delegates steps to specialist agents (researcher, analyst, writer); agents call schema-validated, allow-listed tools with timeouts and retries; long-term memory and every run live in one SQLite file; and any step flagged as a write pauses for a human to approve, reject, or edit — including across process restarts. Every transition lands in an append-only audit trail.

It runs fully offline by default. The default provider is deterministic and rule-based, and says so: it is not a language model, it exists so the whole system can be run and tested with no key and no network. Optional OpenAI and Anthropic adapters are included and tested against a fake transport.

## Quickstart

Requires Python 3.11+.

```bash
git clone https://github.com/shashankvardhan170300-dotcom/agent-orchestration-system.git && cd agent-orchestration-system
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
agent-orch --db /tmp/demo.db demo
```

`pytest` → `78 passed`. The demo (invented sample data; run/memory ids will differ):

```text
Seeded 3 sample memories (invented demo data).
Run run_8bc07b0f587c: supervisor planned 4 steps (recall->researcher, compute->analyst, draft->writer, save->writer).
  [recall] [mem_e5c20928ffc8 score=0.341] Invoice dashboard decision: the late-payment fee is 8 percent of the overdue balance, and finance reviews it monthly.
  [compute] 100
  [draft] Summary for: Recall the invoice dashboard late-payment decision, compute 1250 * 0.08, and save a note with the summary
Status: waiting_approval — step 'save' (save_note) is waiting for a human.
After restart + approval: completed.
  [save] Saved memory mem_6e43bc528475.
Memory now holds 4 notes; top recall hits:
  score=0.5615 Invoice dashboard decision: the late-payment fee is 8 percent of the overdue balance, and finance reviews it monthly.
  score=0.4884 Summary for: Recall the invoice dashboard late-payment decision, compute 1250 * 0.08, and save a note with the summary
Audit trail: 13 events (run_created, plan_created, step_started, step_completed, step_started, step_completed, step_started, step_completed, approval_requested, approval_granted, step_started, step_completed, run_completed).
```

One scenario, all of it: planning and delegation, memory recall, a real calculator tool call (`1250 * 0.08 = 100`), an approval gate, a simulated restart (a brand-new `Orchestrator` reading state from SQLite alone), and recall of the saved note. The demo refuses a database that already has data — pick a fresh `--db` path to rerun it.

## CLI

```bash
agent-orch --db /tmp/ex.db remember "Deploy window is Tuesday evening."
agent-orch --db /tmp/ex.db run "Compute 20 + 22 and save a note"
```

```text
Stored mem_fda5c661c72d.
run_94263d3c6660  waiting_approval  Compute 20 + 22 and save a note
  recall (researcher) tool=memory_search: completed
      No relevant memories found.
  compute (analyst) tool=calculator: completed
      42
  draft (writer): completed
      Summary for: Compute 20 + 22 and save a note
      - [recall via researcher] No relevant memories found.
      - [compute via analyst] 42
  save (writer) tool=save_note [approval required]: waiting_approval
Next: agent-orch approve run_94263d3c6660   (or reject / edit)
```

Other commands: `status <id>`, `events <id>` (full audit trail), `approve <id> [--note]`, `reject <id>`, `edit <id> --tool-args '{"text": "..."}'`, `runs`, `stats` (aggregate metrics, below), `recall "<query>"`. The default database is `./agent_orchestration.db`; pass `--db` to choose another. `python examples/python_api.py` shows the Python API, including registering a custom tool.

### Audit-log export

The audit trail can leave the SQLite file as JSON Lines — one JSON object
per line, joined with each run's goal and current status — for log
pipelines, diffs, or `grep`. Filters compose: run, run status, event
kind (repeatable; the pseudo-kind `step` adds step records), an inclusive
ISO-8601 time window, and a record limit.

```bash
agent-orch --db /tmp/ex.db export --status failed --steps -o audit.jsonl
agent-orch --db /tmp/ex.db export --kind run_created --kind approval_granted
```

```python
from agent_orchestration import export_audit_log
from agent_orchestration.store import RunStore

count = export_audit_log(RunStore("agent_orchestration.db"), "audit.jsonl",
                         status="completed", include_steps=True)
```

`audit_records(store, ...)` returns the same records as dicts and
`audit_jsonl(store, ...)` as a string, with the same filters.

### Run metrics

The audit export answers "what happened, in order?"; `stats` answers
"how is it doing in aggregate?" — runs by status, completion/failure
rates over terminal runs, steps by agent, per-tool completed/failed/
skipped counts with failure rates, approval requested/granted/
rejected/edited counts with the approval rate, terminal-run duration
(mean/median/min/max), and which runs are currently waiting for a
human. Everything is derived from the same runs + events store, so it
cannot disagree with the audit trail. Rates with a zero denominator
are `null`/`n/a`, never a fabricated 0%.

```bash
agent-orch --db /tmp/ex.db stats            # text summary
agent-orch --db /tmp/ex.db stats --json     # same metrics as JSON
agent-orch --db /tmp/ex.db stats --since 2026-01-01T00:00:00+00:00
```

```python
from agent_orchestration import Orchestrator, render_metrics_text, run_metrics

orch = Orchestrator("agent_orchestration.db")
metrics = run_metrics(orch.store)           # plain dict; since=/until= window by run creation
print(render_metrics_text(metrics))
print(metrics["tools"]["calculator"]["failure_rate"])
```

`summarise_runs(runs, events)` is the pure core underneath, for
callers who already hold the records.

## Architecture

```mermaid
flowchart TD
    CLI["CLI (agent-orch) / Python API"] --> ORCH["Orchestrator<br/>supervisor + state machine"]
    ORCH -->|"plan prompt"| PROV["Provider<br/>offline default · OpenAI · Anthropic"]
    PROV -->|"JSON plan, validated"| ORCH
    ORCH --> AGENTS["Specialists<br/>researcher · analyst · writer"]
    AGENTS --> TOOLS["Tool registry<br/>schema · allow-list · timeout · retries"]
    TOOLS --> MEM[("SQLite<br/>runs · events · memories")]
    ORCH -->|"persist every transition"| MEM
    ORCH -->|"approval_requested"| HUMAN["Human<br/>approve / reject / edit"]
    HUMAN -->|"resume from DB"| ORCH
```

| Module | Responsibility |
|---|---|
| `orchestrator.py` | Supervisor planning, plan validation, the run state machine, placeholder substitution (`{previous_output}`, `{step:<id>}`) |
| `tools.py` | Registry, argument-schema validation, allow-lists, timeouts, retries; built-in `calculator` (AST allow-list, never `eval`) and `text_stats` |
| `agents.py` | The three specialists and the memory-backed tools |
| `memory.py` | SQLite memories, TF-IDF cosine retrieval |
| `store.py` | Runs as JSON documents, events as append-only rows |
| `providers.py` | Offline provider; OpenAI/Anthropic HTTP adapters (stdlib `urllib`) |
| `audit.py`, `metrics.py` | JSONL audit export; aggregate run/step/tool/approval metrics |
| `cli.py`, `demo.py` | Command line and the end-to-end demo |

State machine: `created → running → completed | failed`, with `running ⇄ waiting_approval` whenever a gated step is reached. Rejecting skips that step and continues; editing records before/after in the audit trail, then approves.

## Using a real model (optional)

```bash
export OPENAI_API_KEY=... OPENAI_MODEL=...        # or ANTHROPIC_API_KEY / ANTHROPIC_MODEL
agent-orch --provider openai run "your goal"
```

Keys and model names come only from the environment (see `.env.example`); no model name is hard-coded, because catalogues change faster than repos. The supervisor prompt lists the agents and tool schemas and demands JSON; the returned plan is validated (known agents/tools, unique ids, ≤20 steps) before anything runs. Adapter tests inject a fake transport, so the suite never touches the network. Note honestly: the adapters are tested against mocked responses shaped like the real APIs — they have not been exercised against the live services in this repo's tests.

## Design decisions

- **Own state machine, no agent framework.** The interesting part of this project is pause/persist/resume and the audit trail; writing it directly (~250 lines) keeps it inspectable and dependency-free instead of hiding it behind a framework's checkpointing. The cost: no framework ecosystem, no built-in graph visualisation.
- **SQLite, one file, no services.** Runs, events, and memories together make "restart and resume" trivially testable and deployment a single file. It is the wrong choice for many concurrent writers; the store classes are the seam to swap for Postgres.
- **TF-IDF retrieval, not embeddings.** No model download, no API key, identical results offline and in tests. The real cost: it matches words, not meaning — a query sharing no vocabulary with a stored note misses it, and `search` returns nothing rather than guessing. `MemoryStore.search` is the single seam for embeddings.
- **Sequential steps.** Plans here are chains where later steps consume earlier outputs, and sequential execution keeps the audit trail one readable story. Independent-step parallelism is future work, not implied.
- **No queue, no web server.** A CLI plus a library covers the actual capability; Celery/Redis/FastAPI would be infrastructure in search of a load problem this project does not have.
- **Tools fail closed.** Validation and permission errors are never retried (repeating a malformed call cannot help); timeouts are not retried either, because a Python thread cannot be killed and a retry would stack a second runaway thread. Transient tool exceptions retry with exponential backoff.

## Failure handling

Invalid plan JSON, unknown agents/tools, duplicate step ids, unresolvable placeholders, tool validation/permission/timeout/execution errors, and provider errors all fail the run (or step) with the reason persisted and audited — never a silent skip. Illegal state actions (approving a run that is not waiting, advancing a completed run) raise `StateError`. Advancing a waiting run is idempotent. Every transition is written before the next step starts, so a crash mid-run loses at most the in-flight step.

## Limitations

- The offline provider is rule-based: it recalls memory, computes arithmetic found in the goal (or measures the text), drafts from actual step outputs, and gates write-intent goals. It does not understand arbitrary goals — use a real provider for that.
- Retrieval is lexical (see above); memory has no deduplication, expiry, or editing.
- Single-process, single-writer assumptions; no auth, no multi-user separation, no rate limiting.
- Tool timeouts abandon the thread rather than killing it (a Python constraint); a tool stuck forever leaks that thread until process exit.
- The schema validator implements the JSON-Schema subset used here (properties, required, primitive types, enums, bounds, closed objects), not the full spec.
- No streaming, no token/cost accounting for real providers, no parallel steps yet.

## Extending

Register a tool (`Tool(name, description, schema, func, allowed_agents=..., timeout_seconds=..., max_retries=...)` — see `examples/python_api.py`), add an `Agent` to the dict passed to `Orchestrator`, or implement the two-member `Provider` protocol (`name`, `complete(system, user)`) for another model. New tools appear in the supervisor prompt automatically via `ToolRegistry.describe()`.

## Docker

```bash
docker build -t agent-orchestration-system .
docker run --rm -v agent-orch-data:/data agent-orchestration-system demo
```

## Tests

78 tests, no network, no keys: tool validation/permissions/timeouts/retries and calculator safety, memory persistence and ranking, provider adapters against fake transports, the full state machine (gate, restart, approve/reject/edit, illegal transitions, audit-trail order), plan validation, audit-log export filtering, run-metrics aggregation (rates, tool/approval breakdowns, durations, time windows), CLI round-trips, and the demo itself. The included CI workflow is configured to run them plus the demo on Python 3.11–3.13.

## License

MIT — see [LICENSE](LICENSE).
