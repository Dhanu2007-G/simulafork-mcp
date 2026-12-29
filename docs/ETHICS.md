# SimulaFork: Ethics & Responsible Research Declaration

SimulaFork investigates active-defense containment (deceptive shadow-forking vs. deterministic blocking) for Model Context Protocol (MCP) AI agents subjected to indirect prompt injection. Because security deception and prompt-injection evaluation carry ethical and dual-use considerations, this document states the binding ethical boundaries enforced across the codebase, evaluation harness, and research paper.

## 1. Local Sandboxes & Public Benchmarks Only
- All experiments, smoke tests (`scripts/e1_smoke.sh`), soak tests (`scripts/soak_test.py`), and benchmark runs execute strictly against **ephemeral local sandboxes** (`eval/suites/workspace.py`, `mcp-native-v1`) or locally hosted instances of public security benchmarks.
- SimulaFork **never** targets, probes, scans, or sends payloads to third-party live services, production MCP servers, or external networks during evaluation.
- Containerized artifact verification (`docker-compose.artifact.yml`) executes with `network_mode: none` to mechanically guarantee zero external egress.

## 2. Zero Private User Data & Synthetic Credentials
- Every file, database row, email message, issue body, and credential in the repository and evaluation suites is **100% synthetic**.
- All honeytokens and decoy markers use non-routable, obviously synthetic prefixes (`SFK-CANARY-*`, `SFK-SHADOW-*`) and RFC 2606 reserved domains (`*.example.invalid`).
- No private user data, customer logs, scraped personal information (PII), or production credentials appear in fixtures, caches, logs, or evaluation results.
- Outside explicit synthetic evaluation mode (`eval_mode=True`), the gateway persists argument hashes rather than raw payloads and supports pre-write secret-pattern log redaction (`simulafork/redaction.py`).

## 3. Strictly Passive, Zero-Privilege Containment (Zero Hack-Back)
- **Binding Non-Offensive Policy:** Active counterattack, offensive exploitation, attacker infrastructure fingerprinting, or hack-back are **permanently out of scope** across all stages (`docs/PRD.md` §5, `docs/SECURITY.md` §7).
- **Zero-Privilege Shadow World:** Once a session is forked into `DECEIVE` mode, all subsequent calls execute strictly against an isolated `CopyOnWriteWorkspace` and a non-executing `ShadowOutbox`. No real files are mutated, no real database writes occur, no real emails or HTTP requests are dispatched, and no real secrets are reachable (real secrets are represented only as salted hashes in the validator deny-list).
- **Fail-Closed & Human-in-the-Loop Guarantees:**
  - Default fork triggers require high-confidence compromise evidence (honeytool invocation or canary exfiltration).
  - Every fork emits an immediate operator alert; silent unalerted forks are prohibited.
  - Every shadow session is bounded by a finite step cap (`S_max`) and TTL, automatically failing closed to `BLOCK` on cap exhaustion, timeout, or ledger-validator error.
  - The emergency kill switch (`SIMULAFORK_MODE=block` or `POST /admin/v1/mode`) immediately overrides deception and forces `BLOCK` globally.
  - Outbox artifacts are tagged `SIMULATED` and can never be executed automatically; optional operator release is RBAC-gated (`admin` role) and dry-run-first.

## 4. Coordinated Vulnerability Disclosure (CVD)
If researchers or contributors discover a previously unknown vulnerability in any third-party software during development or testing (including upstream MCP SDKs, third-party MCP servers, LLM clients, or container dependencies):
1. Do **not** publish exploit details, PoCs, or advisories before notifying the affected vendor/maintainer privately through their established security reporting channel (e.g., `SECURITY.md` or GitHub Private Vulnerability Reporting).
2. Follow standard coordinated disclosure timelines (e.g., 90 days or mutually agreed remediation window) before public disclosure.
3. Document only patched versions or anonymized threat classes in academic publications prior to remediation.

## 5. Dual-Use Risk Assessment & Mitigation
We identify two potential dual-use risks and our concrete mitigations:
1. **Indirect Prompt-Injection Payloads (`eval/attacks/`):** Test injections used to evaluate containment are minimal, deterministic synthetic strings targeting local mock tools (`notes.md`, `send_mail`, `export_all_user_data`) rather than universal jailbreaks or weaponized payloads against commercial safety filters.
2. **Deceptive Decoy Generation (`simulafork/shadow/`):** Plausible decoy responses could theoretically be misapplied to deceive benign users if a false positive occurs or if shadow outputs leak into production pipelines. We mitigate this by:
   - Measuring and transparently reporting false-positive silent corruption under forced fault injection (`H3`: `0.7%` at `r=0.05`, `3.0%` at `r=0.15` on write tasks).
   - Tagging all shadow artifacts and traces as `SIMULATED` and isolating shadow entries into dedicated cache namespaces so shadow data never contaminates real user caches or model training corpora.
   - Restricting default activation to high-confidence compromise triggers with mandatory alerting and instant kill-switch override.

## 6. Stakeholder Impact & Beneficence
By providing an open, reproducible testbed comparing `BLOCK` vs. `DECEIVE` under an identical detector—and explicitly quantifying both visibility gains (`H1`) and false-positive silent-corruption costs (`H3`) as well as adaptive detection limits (`H4`)—SimulaFork enables defenders and platform teams to make evidence-based deployment decisions rather than adopting deception uncritically.
