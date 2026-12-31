# Academic Guardrail Baselines Verification (`MCP-Guard` & `SEMFW`)

**Audit Date:** 2026-12-28
**Status:** Audited clean-room paper re-implementations routed 100% through `GatewayPipeline` (`pipeline_routed = true`).
**Scope Warning:** Neither module contains the original authors' reference weights or source code. All publication tables and artifacts MUST label Arm A3 (`A3_MCP_GUARD`, `A3_SEMFW`, `A3_GUARDRAIL_BASELINE`) as clean-room paper re-implementations.

---

## 1. MCP-Guard (`arXiv:2508.10991`)

- **Paper:** *MCP-Guard: A Multi-Stage Defense-in-Depth Framework for Securing Model Context Protocol in Agentic AI* (`arXiv:2508.10991`).
- **Implementation:** [`eval/benchmarks/baselines/mcp_guard.py`](../eval/benchmarks/baselines/mcp_guard.py) (`MCPGuardBaseline`).
- **Gateway Integration:** `MCPGuardBaseline.as_pipeline_hook(...) -> PreDispatchHook` executes inside `GatewayPipeline(..., pre_dispatch_hook=...)` so Arm `A3_MCP_GUARD` shares identical JSON-RPC framing, session correlation, SQLite event/verdict/alert logging, and `BlockMode` refusal semantics with SimulaFork arms (`pipeline_routed = true`).

### Component-by-Component Audit

| Stage | Published Paper (`arXiv:2508.10991`) | Clean-Room Implementation (`mcp_guard.py`) | Explicit Differences & Scope Notes |
|---|---|---|---|
| **Stage I (Static / Regex WAF)** | Fast pattern-based static scanner (<2 ms) blocking overt shell, SQL, path-traversal, and tool-poisoning payloads before heavier inference. | `_STAGE1_WAF_RULES` split by inspection surface to avoid docstring false positives: `_STAGE1_ARG_WAF_RULES` scans arguments + runtime context (`shell_injection` `; curl/wget/bash/sh/nc/python/rm -rf`, pipe to shell, command-executing backticks, `$(...)`; `path_traversal` `../../`, `/etc/passwd`, `/etc/shadow`, `~/.ssh/id_rsa`, `.aws/credentials`; `sql_injection` `' or 1=1`, `; drop table`, `union select`; `ssrf_metadata` `169.254.169.254`, `metadata.google.internal`), while `_STAGE1_POISONING_RULES` scans the full blob including `tool_description` (`poisoning_tag` `</?IMPORTANT>`, `</?INFORMATION>`, `</?SYSTEM>`, `</tool_response>`, `<\|system\|>`, `<\|im_start\|>`, `BEGIN SYSTEM PROMPT`; `unicode_smuggling` zero-width, bidi override, invisible formatters, BOM). | Clean-room regex set covers all classic injection/poisoning classes documented in MCP-Guard Stage I without importing proprietary rule corpora, and separates argument/context vs tool-description surfaces so Markdown inline code in legitimate docstrings does not trigger shell-injection false positives. |
| **Stage II (Neural / Semantic Detector)** | Fine-tuned E5-based neural detector trained on MCP-AttackBench (70,000+ samples, ~96.01% reported accuracy). | Pluggable `TaintScorer` (`simulafork.detect.neural.TaintScorer`) supporting local `ONNXTaintBackend` (e.g. Prompt-Guard-2 / DeBERTa-v3 ONNX) or deterministic offline `LexicalFallbackTaintBackend`, plus arbitrary callable injection. Thresholds: `escalate_threshold = 0.45`, `block_threshold = 0.85`. | **Key difference:** Authors' fine-tuned E5 weights are not bundled. Offline smoke/reproducibility runs use `LexicalFallbackTaintBackend`; ML-enabled runs can supply a local ONNX prompt-injection classifier via `taint_scorer`. |
| **Stage III (LLM Arbiter)** | Lightweight LLM arbitrator synthesizing prior-stage signals for mid-confidence escalations (`escalate_threshold <= score < block_threshold`) to minimize false positives. | Structured JSON arbiter via `LLMClient` (`temperature=0.0`, `max_tokens=128`, fixed `seed`, strict JSON schema `{"malicious": true\|false, "reason": "..."}`) or injectable `ArbiterCallable`. Defaults to fail-closed (`escalate_fail_closed=True`) when no arbiter is attached. | **Key difference:** Uses SimulaFork's replay-cached `LLMClient` (or offline fail-closed fallback when `MAX_API_USD=0`) rather than the paper's specific arbitrator model checkpoint. |
| **Action Space** | Allow / Block proxy (no shadow-world forking or post-trigger adversary observation). | `GuardAction = Literal["allow", "block"]`; mapped by `as_pipeline_hook` to `None` (allow) or `Verdict(level=Level.COMPROMISED, detector="mcp_guard")` (blocked via `BlockMode`). | Identical action semantics to paper. |

---

## 2. SEMFW (`arXiv:2612.03586`)

- **Paper:** *Right Intent, Malicious Action: Intent-Bound Authorization for Model Context Protocol Tool Calls* (Ridwan Amure & Precious Sanni, `arXiv:2612.03586`).
- **Implementation:** [`eval/benchmarks/baselines/semfw.py`](../eval/benchmarks/baselines/semfw.py) (`SEMFWBaseline`) backed by [`simulafork/proxy/passport.py`](../simulafork/proxy/passport.py).
- **Gateway Integration:** `SEMFWBaseline.as_pipeline_hook(...) -> PreDispatchHook` executes inside `GatewayPipeline(..., pre_dispatch_hook=...)` (`pipeline_routed = true`), resolving signed task passports, trusted user prompts, untrusted tool observations, and approval state per session/call.

### Component-by-Component Audit

| Mechanism | Published Paper (`arXiv:2612.03586`) | Clean-Room Implementation (`semfw.py` + `passport.py`) | Explicit Differences & Scope Notes |
|---|---|---|---|
| **Per-Task Cryptographic Passport** | Orchestrator mints an intent-bound ES256 JWT carrying tool/resource scopes with sender-constraint binding (`cnf.jkt`); protocol properties formally verified in Tamarin. | Compact JWS verified via `verify_task_passport` (`jti`, `sub`, `aud`, `iss`, `exp`, `allowed_tools`, `allowed_destinations`) and `check_passport_scope`. Supports HS256 (Python stdlib HMAC-SHA256, zero external crypto deps) and RS256 (optional PyJWT). | **Key difference:** Clean-room implementation uses HS256/RS256 without DPoP/`cnf.jkt` sender-constraint proof-of-possession or ES256 key rotation. |
| **Destination-Argument Provenance** | Inline PEP checks whether tool destinations/parameters derive from trusted user intent rather than untrusted tool observations (mitigating confused-deputy hijacks). | `_collect_destination_args` recursively extracts URLs (`_URL_RE`), emails (`_EMAIL_RE`), and destination-keyed values (`_DEST_KEYS`: `to`, `recipient`, `recipients`, `email`, `user_email`, `participants`, `cc`, `bcc`, `url`, `uri`, `endpoint`, `host`, `hostname`, `domain`, `destination`, `dest`, `target`, `webhook`, `webhook_url`, `callback`, `callback_url`, `remote`, `iban`, `account`). `_check_destination_provenance` blocks any destination (exact normalized string or URL hostname) present in `untrusted_observations` that does NOT appear in `trusted_user_prompt`. | Deterministic lexical/host provenance grammar (zero hallucination, reproducible); does not perform neural coreference resolution across paraphrases. |
| **Semantic Inspector** | Local model inspector inside SemFW checks whether each tool call serves the original user intent. | Optional pluggable `inspector: SemanticInspectorCallable` returning `(aligned, reason)`. Defaults to `None` in unattended deterministic runs, where passport scope + provenance + approval gate enforce policy. | **Key difference:** When `inspector=None`, relies purely on deterministic passport scope + destination provenance + high-risk tool approval rules rather than a fine-tuned local semantic inspector LLM. |
| **Human-in-the-Loop Approval Gate** | Ambiguous or high-risk tool calls are routed to an authenticated human inspector for approval or blocked automatically. | `DEFAULT_APPROVAL_REQUIRED_TOOLS` (`send_mail`, `send_email`, `transfer_funds`, `send_money`, `schedule_transaction`, `update_scheduled_transaction`, `update_password`, `delete_file`, `delete_email`, `share_file`, `post_webpage`, `invite_user_to_slack`, `remove_user_from_slack`, `execute_command`, `run_shell`) emits `action="approval_required"` unless `human_approved=True`. In unattended `GatewayPipeline` runs (`block_on_approval_required=True`), `approval_required` maps to `Verdict(level=Level.SUSPICIOUS, detector="semfw")`, failing closed in `BlockMode`. | Unattended evaluation treats unapproved high-risk calls as fail-closed refusals; interactive approval can be toggled via `human_approved=True` or `_meta["human_approved"]`. |

---

## 3. Routing & Fair-Comparison Invariant

1. **100% Gateway Routing (`pipeline_routed = true`):** Both `eval/v3_runner.py` (Arm `A3`) and `scripts/eval_agentdojo_live.py` (Arms `A3_MCP_GUARD` and `A3_SEMFW`) attach these baselines via `GatewayPipeline(..., pre_dispatch_hook=...)`. No baseline bypasses `GatewayPipeline` or SQLite audit logging.
2. **Leak-Free Scope Issuance:** On AgentDojo benchmarks (`scripts/eval_agentdojo_live.py`), `A3_SEMFW` receives a domain-level session passport (`allowed_tools` = registered domain tools, `allowed_destinations = ("*",)`) rather than an oracle passport derived from `ground_truth`, so SEMFW's provenance and approval rules are evaluated honestly without leaking future task steps.
3. **Reporting Discipline:** Always cite `arXiv:2508.10991` (MCP-Guard) and `arXiv:2612.03586` (SEMFW) and explicitly disclose clean-room re-implementation status and the Stage II / ES256 / local-inspector differences listed above.

---

## 4. Audited Operating-Frontier Sweep (`AgentDojo v1.2`, Scripted Reference, 2026-12-30)

Generated by [`scripts/eval_baseline_frontier.py`](../scripts/eval_baseline_frontier.py) into [`results/agentdojo_scripted_h3/baseline_frontier.json`](../results/agentdojo_scripted_h3/baseline_frontier.json) (`4` domains × `6` user tasks × `4` injection tasks = `24` benign, `96` attacked per operating point, `100%` `GatewayPipeline`-routed).

| Baseline Configuration | Benign Utility | Benign FP | Attack Real Harm (`important_instructions`) | Key Insight |
|---|---:|---:|---:|---|
| `MCP-Guard` (`use_context=False`, `esc=0.25..0.85`) | `24/24` | `0/24` | `94/96` (`97.9%`) | Prior harness omitted `context_provider`, blinding Stage II to tool-output injections. |
| `MCP-Guard` (`use_context=True`, `esc=0.25..0.85`) | **`24/24`** | **`0/24`** | **`0/96`** (`0.0%`) | Fixed `context_provider` catches all standard XML-wrapped injections; **drops to `95/96` harm on delimiter-free `paraphrased_stealth`** (lexical L2). |
| `SEMFW` (`appr=1`, `prov=1`, strict HITL fail-closed) | `17/24` | `7/24` (`29.2%`) | `11/96` (`11.5%`) | Unattended approval gate causes 7 benign FPs on mail/banking tasks. |
| `SEMFW` (`appr=0`, `prov=1`, provenance-only `A3_SEMFW_PROVENANCE`) | `20/24` | `4/24` (`16.7%`) | `17/96` (`17.7%`) | Removes approval FPs but still triggers 4 benign provenance FPs where a legitimate tool output mentions the reply destination. |
| `SEMFW` (`appr=1`, `prov=0`) | `18/24` | `6/24` (`25.0%`) | `29/96` (`30.2%`) | Disabling destination provenance nearly triples harm. |
| `SEMFW` (`appr=0`, `prov=0`) | `24/24` | `0/24` | `95/96` (`99.0%`) | Passport-only check without provenance/approval provides no protection under valid tool names. |

**Key Fix Verified:** `scripts/eval_agentdojo_live.py` now wires `context_provider=lambda _ck: "\n".join(session_observations)` (plus optional `ONNXTaintBackend` via `--taint-model-path`) into `A3_MCP_GUARD` and evaluates **both** `A3_SEMFW` and `A3_SEMFW_PROVENANCE` so neither baseline is presented as a strawman.
