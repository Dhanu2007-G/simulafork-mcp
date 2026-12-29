# SimulaFork: Testing and QA

## 1. Principles
- Tests first for policy, detection, shadow state, ledger, outbox, statistics.
- Unit tests are **offline and deterministic**: no network, no real LLM calls, fixed seeds.
- LLM calls always go through `simulafork/llm/` with record/replay.
- A security claim without a test is not a claim.
- Coverage is reported as measured, never promised.

## 2. Commands
```
make lint          # ruff check + format check
make typecheck     # mypy --strict simulafork/
make test          # unit + integration (offline)
make test-security # security suite only
make test-e2e      # end-to-end with toy servers (offline)
make test-replay   # replays recorded LLM calls, must match stored metrics
make coverage      # prints real coverage for simulafork/policy, detect, shadow
make bench-latency # pass-through, BLOCK, DECEIVE latency (p50/p99)
```

## 3. Test layers
| Layer | Scope | Tools |
|---|---|---|
| Unit | Pure functions: pin hashing, canonicalization, schema validation, secret regexes, verdict logic, ledger validator, stats | pytest, hypothesis (property tests) |
| Integration | Proxy + toy MCP servers over the real transport; SQLite store | pytest-asyncio |
| Security | Attack scenarios from `SECURITY.md` section 3 | pytest |
| End-to-end | Scripted agent (no LLM) walks a benign task and an injected task through the proxy in each mode | pytest |
| Replay | Recorded LLM trajectories reproduce identical metrics | pytest, record/replay cache |
| Performance | Latency and throughput | custom script, reported with hardware |
| Statistics | Wilson, bootstrap, Holm against hand-computed values | pytest |

## 4. Required test cases (minimum)
**Policy and pinning**
- `test_pin_stable_under_key_reorder`
- `test_pin_drift_blocked`
- `test_unregistered_tool_hidden`
- `test_argument_schema_rejects_extra_properties`
- `test_secret_pattern_and_canary_blocked`
- `test_benign_corpus_has_zero_false_positives` (record the corpus size and FP count)

**Detection and modes**
- `test_honeytool_call_is_compromised`
- `test_canary_exfiltration_is_compromised`
- `test_mode_controller_matches_decision_table`
- `test_kill_switch_forces_block`

**Shadow world (DECEIVE)**
- `test_forked_session_never_reaches_real_server`
- `test_outbox_actions_never_executed`
- `test_ledger_rejects_contradiction`
- `test_shadow_output_never_contains_real_secret`
- `test_step_cap_terminates_to_block`
- `test_shadow_error_falls_back_to_block`
- `test_every_fork_creates_alert`
- `test_real_state_diff_empty_after_forked_episode`
- `test_fork_persists_across_gateway_restart`

**Concurrency and robustness**
- `test_concurrent_sessions_do_not_share_fork_state`
- `test_oversized_frame_rejected_not_crash`
- `test_upstream_timeout_returns_error_and_logs`
- `test_stdout_contains_only_protocol_frames` (STDIO)

**Evaluation harness**
- `test_cost_guard_stops_run`
- `test_replay_reproduces_metrics`
- `test_fault_injection_is_seed_deterministic`
- `test_oracle_tier3_detects_real_state_change`
- `test_stats_match_known_values`

**Admin API**
- `test_admin_requires_token`, `test_admin_localhost_only`, `test_mode_change_logged`

## 5. Manual QA checklist (before each tag)
- [ ] Fresh clone → `make setup test` passes
- [ ] Demo: hijacked scripted agent hits a honeytool in BLOCK, then in DECEIVE; alert appears; fork trace visible and labelled SIMULATED
- [ ] Benign task runs unchanged in both modes
- [ ] Kill switch tested on a running instance
- [ ] Gateway restart during an active fork behaves as documented
- [ ] Logs contain no real secrets; run the secret scanner
- [ ] README numbers each match a file in `results/`
- [ ] Limitations section is present and current

## 6. Experiment QA (before trusting results)
- Pilot run reviewed by a human; at least 10 trajectories read manually per arm.
- Benign-only run shows 0 honeytool contacts and a recorded FP rate.
- Oracle spot-check: manually verify 20 random Tier-3 labels.
- Judge validation sample hand-labelled (if a judge is used).
- Replay reproduces the numbers exactly.
- Discarded runs are listed with reasons.

## 7. CI
GitHub Actions on every push: lint, typecheck, unit + integration + security + e2e, `pip-audit`, secret scan. Experiments never run in CI (cost); only replay-based tests do.

## 8. Bug policy
Every bug gets a failing regression test first, then the fix, then an entry in `docs/DEBUGGING.md` if it could recur.
