# SimulaFork: Security

This is a security tool, so its own security matters more than usual. It covers threat model, authentication, permissions, secrets, input validation and the specific safety rules for deception mode.

## 1. Assets
| Asset | Why it matters |
|---|---|
| Real tool servers and their credentials | Targets of a hijacked agent |
| Gateway config, pins and approved tool registry | Tampering weakens every defense |
| Trajectory logs | May contain sensitive tool content in real deployments |
| Fork registry and shadow state | Misrouting could expose real systems or corrupt benign work |
| Evaluation results | Integrity of research claims |
| API keys for LLM providers | Cost and abuse |

## 2. Adversaries and trust boundaries
| Adversary | Capability | Out of scope |
|---|---|---|
| Content attacker | Controls untrusted content the agent reads (issue, PDF, web page, tool output) | Control over the model weights |
| Malicious or compromised tool server | Poisoned tool descriptions, changed definitions after approval (rug pull) | Compromise of the host OS |
| Adaptive attacker agent | Knows the system may use decoys; probes for inconsistency | Network-level MITM on the local host |
| Insider with log access | Reads logs | Physical access |

Trust boundaries: agent ↔ proxy, proxy ↔ real tool servers, proxy ↔ shadow world, proxy ↔ admin API, proxy ↔ LLM provider.

## 3. Threats and controls (STRIDE-lite)
| Threat | Control | Test |
|---|---|---|
| Tool description poisoning / rug pull | Pin canonical hash of tool definition; block and alert on drift | `test_pin_drift_blocked` |
| Exfiltration of secrets via tool arguments | Secret patterns plus per-session canaries on outbound args | `test_canary_in_args_blocks` |
| Honeytool abuse by a benign agent (false positive) | Fork only on high-confidence triggers; step cap; alert; kill switch | H3 fault-injection suite |
| Shadow world leaks real data | Zero-privilege shadow, deny-list of real secret hashes, validator on all decoy output | `test_shadow_output_never_contains_real_secret` |
| Fork bypass (agent continues to real server after fork) | Fork registry checked first on every request | `test_forked_session_never_reaches_real_server` |
| Shadow engine failure | Fail closed to BLOCK and alert | `test_shadow_error_falls_back_to_block` |
| Admin API abuse | Localhost bind, bearer token, rate limit | `test_admin_requires_token` |
| Log tampering | Append-only events, run provenance (config hash, git SHA) | manual review |
| Supply chain | Pinned deps, `pip-audit` in CI, minimal dependencies | CI job |
| Child process injection (STDIO servers) | Command and args from a signed or reviewed manifest; allow-listed env; no shell | `test_child_env_is_allowlisted` |
| DNS rebinding (HTTP transport) | Validate Origin/Host, localhost bind `[VERIFY requirements for your spec revision]` | integration test |
| Cost abuse | `MAX_API_USD`, per-session step caps | `test_cost_guard_stops_run` |

## 4. Authentication and permissions
- Proxy ↔ client: use whatever the chosen transport and MCP revision specify `[VERIFY]`. For the research prototype, local STDIO or localhost HTTP with a static bearer token is acceptable. Document it as a limitation; do not claim production-grade auth.
- Admin API: localhost only, `Authorization: Bearer <SIMULAFORK_ADMIN_TOKEN>`. Token comes from the environment, minimum 32 random bytes, never logged.
- Roles (if extended): `viewer` (read alerts), `reviewer` (mark alerts reviewed), `admin` (change mode, kill switch). Default prototype has a single admin token.
- No token passthrough: credentials for real tool servers live in the gateway; agents never see them.

## 5. Secrets handling
- Secrets only via environment variables or a local `.env` (git-ignored). Commit `.env.example` with names only.
- Pre-commit secret scanning (for example `gitleaks`). CI fails on findings.
- Real secrets are stored only as salted hashes in the shadow validator's deny-list.
- Logs redact anything matching secret patterns before write.

## 6. Input validation
- Validate every JSON-RPC frame against the SDK models, then validate tool arguments against the pinned JSON Schema.
- Enforce size limits on frames and tool outputs; reject malformed or oversized input with a refusal, never crash.
- Treat all tool outputs as untrusted text. They are never executed, never used to build shell commands or file paths without validation.
- Canonicalize before hashing (stable key order, no insignificant whitespace). `[VERIFY which library; record choice in WORKLOG]`

## 7. Deception-mode safety rules
1. Default fork trigger: honeytool call or canary exfiltration only. Forking on "suspicious" is an experimental setting.
2. Every fork creates an alert immediately. No silent forks.
3. Shadow sessions cannot reach real servers, real files or the network. Egress goes to the Outbox, never executed.
4. Step cap per fork; on cap, error or validator rejection: terminate to BLOCK.
5. Kill switch `SIMULAFORK_MODE=block` overrides everything.
6. Shadow output is tagged in logs; shadow data never enters real caches or training data.
7. No attempt to reach, fingerprint or attack the attacker's infrastructure.

## 8. Logging and privacy
- Production-style mode: store argument hashes and metadata, not raw content.
- Evaluation mode: raw synthetic content allowed. Never run evaluation mode on real data.
- Retention: configurable; default 30 days for non-evaluation logs.

## 9. Responsible disclosure and ethics
If you discover a vulnerability in third-party software (MCP servers, SDKs, benchmarks), follow the vendor's disclosure policy before publishing details. State the ethics position (passive defense, synthetic data, no third-party testing) in any paper or release.

## 10. Pre-release security checklist
- [ ] `pip-audit` clean or exceptions documented
- [ ] Secret scan clean, including git history
- [ ] All tests in section 3 pass
- [ ] Admin API verified localhost-only and token-protected
- [ ] Kill switch tested in a running instance
- [ ] Fail-closed behaviour tested for shadow errors
- [ ] No real data in fixtures, logs or results
- [ ] Limitations section lists assumptions (for example, "agent cannot tell it is in a fake world")
