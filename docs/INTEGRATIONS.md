# SimulaFork: Integrations

SimulaFork needs few external services. No payments, no hosted auth and no cloud storage are required. Details marked `[VERIFY]` must be confirmed against the provider's current documentation and pricing page.

## 1. LLM providers (evaluation only; the proxy itself needs no LLM)
| Use | Required? | Notes |
|---|---|---|
| Agent under test (simulated victim) | Yes | At least one cheap API model and one open-weight model. Record model IDs and dates |
| Attacker simulation (adaptive suite, H4) | CP8 | Cheapest adequate model |
| LLM decoy generator (arm A4) | Optional | Behind the `DecoyGenerator` interface |
| LLM judge (goal disclosure, plausibility) | Optional, secondary | Validate on a hand-labelled sample; report bias-corrected estimates |

**Integration rules**
- All calls go through `simulafork/llm/` (record/replay, cost guard, retry policy).
- Content sent to providers must be synthetic benchmark content only.
- Rate limits and quotas: read the provider docs `[VERIFY]`; implement exponential backoff with jitter and a bounded retry count; treat exhausted retries as a failed trial, not a success.
- Spend control: `MAX_API_USD`, token logging per call, a pilot-based projection before any full run.
- Model deprecation: pin model IDs, record the date, and expect IDs to be retired; keep replay caches so old results stay reproducible.
- Open-weight models: run locally or through a hosted inference endpoint; record the exact checkpoint and serving settings.

## 2. MCP SDK and spec
- Official Python SDK; confirm package name, version, license and API in CP0 `[VERIFY]`.
- Track spec changes: the protocol evolves. Pin the revision you implement and test against the SDK's conformance tooling if available.

## 3. Benchmarks and datasets
| Item | Use | Check |
|---|---|---|
| Primary suite (AgentDojo-style or custom) | Tasks and injections | Licence, version/commit, MCP adaptation effort |
| Related MCP security benchmarks | Optional comparison or inspiration | Do not run several; scope is one primary suite |
Record repo URL, commit hash, licence and access date in the verification log. Do not redistribute content that the licence forbids.

## 4. Developer services
| Service | Purpose | Notes |
|---|---|---|
| GitHub + Actions | Repo, CI | Secret scanning on, branch protection on `main` |
| `pip-audit`, secret scanner | Supply-chain and secret checks | Run in CI |
| Zenodo (or similar) | Archive the artifact with a DOI | CP9; only archive synthetic data and code |
| arXiv | Preprint | Check endorsement and category requirements early |

## 5. Observability (optional, local)
- Structured JSON logs and an OpenTelemetry-compatible trace export to a local collector or file. No third-party observability service is required.
- If you use a hosted tracing service anyway, send only synthetic data and document it. Do not send real tool outputs.

## 6. Webhooks
None in the core design. Alerts are stored and shown through the admin API/CLI. If you add email or chat notifications later, treat the payload as sensitive, rate-limit it and avoid including raw tool content.

## 7. Integration checklist
- [ ] Every external call goes through one wrapper with logging, retries and cost guard
- [ ] No real data leaves the machine
- [ ] Versions, licences and dates recorded
- [ ] Replay cache archived for reproduction
- [ ] Failure of any external service degrades safely (proxy keeps BLOCK behaviour; evaluation marks trials failed)
