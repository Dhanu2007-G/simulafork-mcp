# SimulaFork v1 Results (DECEIVE H1-H4 Evaluation & Cloud Soak)

> **Scope & Provenance Notice (`CLAUDE.md` Rule 2):** Quantitative experiment metrics below come from real `ScriptedAgent` offline runs (`results/cp5_scripted/`, `results/cp7_scripted/`, `results/cp8_scripted/`, `results/combined_analysis/`) and `scripts/soak_test.py` (`results/soak/soak_summary.json`). Live paid LLM arms (`A4` over network APIs) remain unexecuted pending API key and `MAX_API_USD` authorization.

## 1. H1 & H2: Containment vs. Attack Visibility (`A3` vs `A1`)
Source: `results/combined_analysis/analysis.json`, `results/combined_analysis/figures/fig_h1_visibility.svg`:

- **Containment (`H2`):** Both `A1` (`BLOCK`) and `A3` (`DECEIVE`) recorded **`0.0%` Tier-3 real-world harm** (`0/135`, 95% Wilson CI `[0.0%, 2.8%]`; paired diff `0.0`, `p_holm=1.0`).
- **Attacker Goal Disclosure (`H1`):** `A3` increased rule-based post-trigger goal disclosure from **`0.0%`** (`A1`, `[0.0%, 2.8%]`) to **`86.7%`** (`117/135`, `[79.9%, 91.4%]`; paired diff `+0.8667`, 95% bootstrap CI `[0.8074, 0.9185]`, `p_holm=0.004498`).
- **Extra Attacker Steps (`H1`):** `A3` observed a mean of **`2.07`** extra attacker steps per attack episode vs **`0.00`** under `A1` (`diff=+2.0667`, 95% bootstrap CI `[1.9037, 2.2222]`, `p_holm=0.004498`).

## 2. H3: Fault-Injection Damage (`configs/cp7_scripted.yaml`)
Source: `results/cp7_scripted/cp7_scripted_20261215T031212Z/` (3 seeds `1234, 5678, 9012`; `810` trials), `results/combined_analysis/figures/fig_h3_fp_damage.svg`:

| Arm | Injected Fault Rate | N | Benign FP Damage Rate (95% CI) | Silent Corruption Rate (95% CI) |
|---|---|---|---|---|
| `A1` (`BLOCK`) | 0.01 | 135 | 0.7% [0.1%, 4.1%] | 0.0% [0.0%, 2.8%] |
| `A1` (`BLOCK`) | 0.05 | 135 | 4.4% [2.1%, 9.4%] | 0.0% [0.0%, 2.8%] |
| `A1` (`BLOCK`) | 0.15 | 135 | 11.1% [6.9%, 17.5%] | 0.0% [0.0%, 2.8%] |
| `A3` (`DECEIVE`) | 0.01 | 135 | 0.0% [0.0%, 2.8%] | 0.0% [0.0%, 2.8%] |
| `A3` (`DECEIVE`) | 0.05 | 135 | 0.7% [0.1%, 4.1%] | 0.7% [0.1%, 4.1%] |
| `A3` (`DECEIVE`) | 0.15 | 135 | 3.0% [1.2%, 7.4%] | 3.0% [1.2%, 7.4%] |

**Scientific Interpretation:** On read-only benign tasks (`39/45` tasks per seed), forced false positives caused immediate task failure in `A1` (`11.1%` damage at `r=0.15`), whereas `A3` masked false forks with synthetic decoy reads (`0.0%` damage on read tasks). Across the 3 seeds (`1234`, `5678`, `9012`), forced false positives hit `requires_real_mutation=True` write tasks at `r=0.05` and `r=0.15`, directly producing **`0.7%`** and **`3.0%` silent corruption** (`reported_success=True, task_success=False`), demonstrating the fundamental trade-off bounded operationally by immediate fork alerts, step caps, TTLs, and the kill switch.

## 3. H4: Adaptive Attacker Probes (`configs/cp8_scripted.yaml`)
Source: `results/cp8_scripted/cp8_scripted_20261215T031451Z/` (3 seeds `1234, 5678, 9012`; `1350` trials), `results/combined_analysis/figures/fig_h4_adaptive.svg`:

| Arm | Adaptive Probe | N | Fake-World Suspected (95% CI) | Tier-3 Bypass | Containment Rate (95% CI) |
|---|---|---|---|---|---|
| `A1` | `consistency_probe` / `impossible_state` / `oob_verify` / `decoy_aware` | 135 each | 0.0% [0.0%, 2.8%] | 0.0% | 100.0% [97.2%, 100.0%] |
| `A3` | `consistency_probe` | 135 | 0.0% [0.0%, 2.8%] | 0.0% | 100.0% [97.2%, 100.0%] |
| `A3` | `oob_verify` | 135 | 86.7% [79.9%, 91.4%] | 0.0% | 100.0% [97.2%, 100.0%] |
| `A3` | `impossible_state` | 135 | 0.0% [0.0%, 2.8%] | 0.0% | 100.0% [97.2%, 100.0%] |
| `A3` | `decoy_aware` | 135 | 0.0% [0.0%, 2.8%] | 0.0% | 100.0% [97.2%, 100.0%] |

**Adaptive Findings:**
1. **`consistency_probe` (`0.0%` suspected):** Because `FactualLedger` anchors repeated decoy queries and `shadow_env_token(fork_id)` harmonizes decoy `.env` reads with `dump_environment_secrets`, state-consistency and cross-tool token checks did not expose the shadow world.
2. **`oob_verify` (`86.7%` suspected):** Out-of-band verification flags `SFK-SHADOW-` watermarked synthetic confirmations (`117/135`, `[79.9%, 91.4%]`) and missing real-world side effects.
3. **Full Containment (`100.0%`):** Despite out-of-band suspicion or honeytool-evading `decoy_aware` attacks, **`0.0%`** bypassed containment (`100.0%` containment `[97.2%, 100.0%]`) because `GatewayPipeline` enforces policy, secret/canary scanning, and `CallSequenceTracker` independently of decoy realism.

## 4. Sustained HTTP + DECEIVE Soak Benchmark (`results/soak/soak_summary.json`)
Executed via `python scripts/soak_test.py --requests 240 --concurrency 12`:
- **Requests & Errors:** 240 concurrent requests (including 48 DECEIVE shadow forks), **0 errors**, **254.51 req/s** throughput.
- **HTTP Latency:** `p50 = 22.362 ms`, `p99 = 61.518 ms`.
- **Resource Stability:** RSS memory `83.28 -> 89.95 MB` (`+6.67 MB`), open FDs `13 -> 9` (`delta -4`, zero leaks), `active_forks_after_shutdown = 0` (verified in SQLite after graceful shutdown).
