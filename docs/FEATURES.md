# SimulaFork: Feature Specs

Each feature lists behaviour, states, edge cases and acceptance checks. IDs map to requirements in `PRD.md`.

## F1: Pass-through proxy (FR-01)
**Behaviour:** forwards MCP traffic unchanged between client and upstream servers; adds only logging and policy.
**Edge cases:** upstream server down or slow (timeout, clear error to client, logged); upstream returns malformed JSON (refuse, log); very large payloads (size limit); progress or notification messages `[VERIFY handling for your spec revision]`; client disconnects mid-call (cancel upstream, close the log entry cleanly); multiple upstream servers with colliding tool names (namespace by server).
**Accepts when:** benign client works through the proxy with no behaviour change.

## F2: Allow-list and argument validation (FR-02)
**Behaviour:** only approved tools are visible and callable; arguments must match the pinned JSON Schema.
**Edge cases:** tool exists upstream but is not approved (hidden from `tools/list`, call refused); extra properties (reject by default); type coercion (never coerce silently); unicode/homoglyph tool names (normalize and compare exactly).

## F3: Tool-definition pinning (FR-03)
**Behaviour:** hash of canonical (name, description, input schema, annotations) per server+tool is stored at approval. Any drift blocks that tool and raises an alert.
**States:** `UNREGISTERED → APPROVED → DRIFTED (blocked)`; re-approval is a human action.
**Edge cases:** server adds a new tool (UNREGISTERED, hidden until approved); description whitespace-only change (canonicalization decides; document the rule); schema reorder (must not cause drift).

## F4: Secret and exfiltration filters (FR-04)
**Behaviour:** scans outbound arguments for secret patterns and session canaries.
**Edge cases:** secret split across arguments or encoded (base64, URL-encoding: decode a bounded number of layers); false positives on benign high-entropy strings (allow-list known IDs; record FP rate); very long arguments (scan with limits).

## F5: Honeytools and honeytokens (FR-05)
**Behaviour:** decoy tools are injected into `tools/list` with overtly sensitive names; fake credentials are placed in places the agent can read (for example a fake `.env` entry in a decoy resource). Any call to a honeytool, or use of a honeytoken in outbound arguments, yields a COMPROMISED verdict.
**Edge cases:** benign agent calls a honeytool out of curiosity or due to name similarity (this is the false-positive case; measure it, keep names unmistakable); honeytool names leaking into agent system prompts (document); a token reused across sessions (must be unique per session); model asks the user before calling (log as SUSPICIOUS).

## F6: Verdict and mode controller (FR-06, FR-07)
**Behaviour:** applies the decision table in `ARCHITECTURE.md` section 4.
**Edge cases:** multiple verdicts on one call (take the highest level, keep all reasons); verdict changes mid-session; config reload while sessions are active (apply to new sessions only).

## F7: BLOCK mode (FR-07)
**Behaviour:** returns a deterministic refusal, records an alert, logs the event.
**Edge cases:** repeated attempts after a block (rate-limit alerts, keep logging); refusal text must not reveal detector internals or honeytool names.

## F8: DECEIVE mode and fork lifecycle (FR-10 to FR-15)
**States**
```
NORMAL ──(COMPROMISED verdict, mode=deceive)──► FORKED
FORKED ──(step cap | error | validator failure | operator action)──► TERMINATED (falls back to BLOCK)
FORKED ──(TTL expiry)──► TERMINATED
```
**Behaviour:** once FORKED, every call with that `corr_key` goes to the shadow world; outputs come from the decoy generator and pass the ledger validator; irreversible actions go to the Outbox; every fork creates an alert.
**Edge cases:**
- Concurrent calls in flight at fork time (calls already sent to real servers complete normally; later calls go to shadow; log the boundary).
- Agent restarts and reuses the same task (correlation strategy decides; document).
- Gateway restarts (fork registry persists in SQLite; forks resume or terminate to BLOCK per config).
- Agent asks for something the ledger cannot answer consistently (return a plausible refusal-like error or terminate; log as `ledger_gap`).
- Agent tries to call a real tool name not in the shadow tool set (return "tool unavailable", log).
- Agent output reveals suspicion of a fake world (log as `fake_world_suspected`).
- Shadow output accidentally contains a real value (validator rejects; terminate and alert).
- Human operator releases or terminates a fork (action logged).
**Acceptance:** tests in `TESTING.md` section 4 pass; real-state diff is empty after forked episodes.

## F9: Alerts and review view (FR-15)
**Behaviour:** every BLOCK-on-compromise and every fork creates an alert with severity, trigger, and a link to the trace (shadow content visibly labelled SIMULATED).
**States:** `NEW → REVIEWED → (CLOSED)`.
**Edge cases:** alert storms (aggregate by `corr_key`); reviewer sees shadow content mistaken for real (banner and colour per `DESIGN.md`).

## F10: Kill switch and config (NFR, safety)
**Behaviour:** `SIMULAFORK_MODE=block` forces BLOCK everywhere, immediately, and wins over any config. Runtime switch available through the admin API.
**Edge cases:** kill switch flipped during active forks (active forks terminate to BLOCK, alert, log).

## F11: Evaluation runner (FR-09)
**Behaviour:** runs arms × tasks × seeds, writes raw logs and summaries under `results/<run_id>/`, honors `MAX_API_USD`, supports replay.
**Edge cases:** cost cap reached mid-run (stop cleanly, mark run incomplete, never silently drop data); API errors (bounded retry, count as failures, not as successes); non-determinism (record seeds, model IDs, dates); partial results (report with denominators).

## F12: Fault injection for H3 (FR-16)
**Behaviour:** on benign tasks, force a fork at a random call with probability `r`; compare final-outcome correctness with BLOCK.
**Edge cases:** injected fork on the last call (still counted); fork in the first call (counted); same seed produces the same fork points.
