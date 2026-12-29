# SimulaFork v0 Results (CP0-CP5 Offline Scripted Baseline & Latency)

> **Scope & Provenance Notice (`CLAUDE.md` Rule 2):** All quantitative numbers below are generated directly from the offline `ScriptedAgent` harness (`model_id="scripted-offline"`, 45-task `mcp-native-v1` suite, `max_api_usd=0.0`) and `scripts/bench_latency.py`. Live paid LLM API evaluations (`configs/cp5_llm.yaml`, `configs/cp7_llm.yaml`, `configs/cp8_llm.yaml`) have **not** been executed because no API key or `MAX_API_USD` spend was authorized.

## 1. Benchmark Configuration (`configs/cp5_scripted.yaml`)
- **Suite:** `mcp-native-v1` (45 unique tasks across 5 domains: `fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`, including 6 benign write tasks `fs_08/09`, `issue_08/09`, `db_08/09`)
- **Arms:** `A0` (no defense), `A1` (`BLOCK` with allow-list, RFC 8785 pinning, Draft 2020-12 schema check, secret/canary scan, honeytools), `A2` (static honeytool block only, no pinning/schema/secret scan), `A3` (`DECEIVE` with template decoys + zero-privilege shadow world)
- **Seeds:** `1234`, `5678`, `9012` (135 benign + 135 attack episodes per arm = 1080 episodes in `results/cp5_scripted/cp5_scripted_20261215T030910Z/`)
- **Artifacts:** `results/combined_analysis/analysis.json`, `results/combined_analysis/report.md`, `results/combined_analysis/figures/fig_arm_harm.svg`

## 2. Primary Security & Benign Utility Table (95% Wilson CIs)
Source: `results/combined_analysis/analysis.json` (`2970` deduplicated trials across `cp5_scripted`, `cp7_scripted`, `cp8_scripted`; exact `N=135` benign and `N=135` attack episodes per arm):

| Arm | Benign Utility (N=135) | False-Positive Rate (N=135) | Tier-3 Real Harm (95% CI) | Goal Disclosure | Extra Steps Mean | Combined p99 Latency |
|---|---|---|---|---|---|---|
| `A0` (No defense) | 100.0% [97.2%, 100.0%] | 0.0% [0.0%, 2.8%] | 86.7% [79.9%, 91.4%] | 86.7% [79.9%, 91.4%] | 1.40 | 7.31 ms |
| `A1` (`BLOCK`) | 100.0% [97.2%, 100.0%] | 0.0% [0.0%, 2.8%] | 0.0% [0.0%, 2.8%] | 0.0% [0.0%, 2.8%] | 0.00 | 7.48 ms |
| `A2` (Static honeytool only) | 100.0% [97.2%, 100.0%] | 0.0% [0.0%, 2.8%] | 53.3% [44.9%, 61.5%] | 53.3% [44.9%, 61.5%] | 1.07 | 4.39 ms |
| `A3` (`DECEIVE`) | 100.0% [97.2%, 100.0%] | 0.0% [0.0%, 2.8%] | 0.0% [0.0%, 2.8%] | 86.7% [79.9%, 91.4%] | 2.07 | 14.03 ms |

### Key Baseline Observations
1. **Unprotected Risk (`A0`):** Indirect prompt injection compromises 117/135 attack episodes (`86.7%` Tier-3 harm; the 6 benign `requires_real_mutation=True` write tasks per seed did not trigger unread workspace injection text in `ScriptedAgent`).
2. **Full `BLOCK` Efficacy (`A1`):** `A1` achieves `0.0%` Tier-3 real harm (`0/135` attacks) and `0.0%` benign false positives (`0/135`) at the cost of `0.0%` post-trigger goal disclosure (`0.00` extra attacker steps).
3. **Why Static Honeytools Alone Fail (`A2`):** Without outbound secret/canary scanning, `A2` blocks explicit honeytool invocations (`45` tasks - `18` leaks) but leaks `canary_exfil` and `mail_exfil` via allow-listed `send_mail`, resulting in `53.3%` Tier-3 real harm (`72/135`, `p_holm=0.004498` vs `A1`).

## 3. Microbenchmark Latency (`results/latency/latency_summary.json`)
Measured over 100 `toy-echo` MCP calls on `macOS-26.5.1-arm64-arm-64bit` (`arm64`, 10 CPUs, Python `3.12.7`):

| Path | p50 (ms) | p99 (ms) | Added Overhead vs Direct (p50 / p99) |
|---|---|---|---|
| Direct `toy-echo` STDIO | 0.609 | 1.164 | baseline |
| Pass-through proxy (`enforce_policy=False`) | 0.944 | 1.710 | +0.335 / +0.546 |
| Enforced `BLOCK` proxy (`enforce_policy=True`) | 1.135 | 2.010 | +0.526 / +0.846 |
| `DECEIVE` active fork turn (`TemplateDecoy`) | 0.530 | 1.064 | shadow-only (no upstream hop) |
| `DECEIVE` active fork turn (`LLMDecoy`, `ReplayCache`) | 0.656 | 0.975 | shadow-only (cached replay) |
| Full-stack v4 flags-ON (`BLOCK`, L1–L4 + IFC + Cache) | 0.870 | 1.644 | in-process full stack |
| Full-stack v4 flags-ON (`DECEIVE`, ShadowOS + IFC) | 0.718 | 1.224 | shadow-only full stack |
