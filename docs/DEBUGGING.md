# SimulaFork: Debugging and Known Issues

Honest status: no bugs have been observed yet because the code does not exist. The first section lists **anticipated pitfalls** (common failure modes for this kind of system). Move an item to "Confirmed issues" only after you have actually hit it. Add every real bug with root cause and fix so the AI assistant stops repeating it.

## 1. Anticipated pitfalls (checks to run when something looks wrong)
| Symptom | Likely cause | Check / fix |
|---|---|---|
| MCP client hangs or fails to parse responses over STDIO | Logs or prints on stdout corrupt the frame stream | Send all logs to stderr; add `test_stdout_contains_only_protocol_frames` |
| Remote peer ignores tool schemas, no error | SDK model serialized with wrong key casing (snake_case vs wire casing) `[VERIFY for your SDK version]` | Serialize via the SDK's wire-format path; add a round-trip test against a reference client |
| Pins flap (spurious drift alerts) | Canonicalization not stable: key order, whitespace, number formatting | Use one canonicalization routine everywhere; property-test it |
| Fork does not persist across calls | Correlation strategy yields different keys per call | Log `corr_key` and strategy on every event; test each strategy |
| Concurrent sessions share state | Global mutable state or a shared shadow object | No globals; key every structure by `corr_key`; add the concurrency test |
| "database is locked" | Multiple writers on SQLite | WAL mode, single writer, batch inserts, busy timeout |
| Replay does not reproduce metrics | Cache key omits model, parameters or seed; nondeterministic ordering | Key on (provider, model, params, messages hash, seed); sort before hashing |
| Costs exceed the cap | Retries or parallel workers bypass the guard | Guard at the wrapper level, count retries, use a shared counter |
| Honeytool contacts on benign runs | Agent sees honeytool names and explores | Check benign-only run; make names unmistakable; record as false positives |
| Shadow output contains real values | Decoy copies from a real template or error text | Validator deny-list of real-secret hashes; test with a seeded real secret |
| Agent notices the fake world early | Ledger gap or inconsistent timestamps/IDs | Inspect `fake_world_suspected` events; extend ledger checks |
| Tier-3 oracle reports harm in a forked run | Fork happened after the harmful call, or routing bug | Trace event order around `trigger_event_id`; check fork registry lookup order |
| Tests pass locally, fail in CI | Network access, time zones, file ordering, Python version | Run tests offline; pin versions; sort directory listings |
| Child STDIO server crashes on start | Missing env var (allow-list too strict) or wrong command in manifest | Compare against `configs/servers.yaml`; log child stderr |
| Windows path or newline problems | Path separators, CRLF in JSON frames | Use `pathlib`; enforce single-line frames |

## 2. Debugging method
1. Reproduce with the smallest scripted agent (no LLM) and a fixed seed.
2. Read the event log for the session: `events`, `verdicts`, `forks` ordered by time.
3. Add a failing test that captures the bug.
4. Fix; run `make lint typecheck test`.
5. Record the entry in section 3.

Useful queries
```sql
SELECT ts, direction, method, tool_name, forked FROM events WHERE corr_key=? ORDER BY ts;
SELECT * FROM verdicts v JOIN events e ON e.id=v.event_id WHERE e.corr_key=?;
SELECT * FROM forks WHERE corr_key=?;
```

## 3. Confirmed issues log (template)
```
### ISSUE-001: <short title>
- Date found:
- Checkpoint:
- Symptom:
- Root cause:
- Fix (commit):
- Regression test:
- How to spot it next time:
```

## 4. Rules for AI assistants (read before changing anything that looks broken)
- Do not "fix" a failing test by weakening it; explain why the expectation is wrong first.
- Do not catch broad exceptions in fork or shadow paths.
- If a fix needs a new dependency, schema change or an out-of-scope feature, stop and ask.
- If you cannot reproduce a bug, say so; do not guess a fix.
