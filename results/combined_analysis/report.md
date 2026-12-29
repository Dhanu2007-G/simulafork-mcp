# SimulaFork Evaluation Report (Script-Generated)

Total trials analyzed: 2970

## Arm Summary (95% Wilson CIs)
| Arm | Benign Utility | FP Rate | Tier-3 Real Harm | Goal Disclosure | Extra Steps | p99 (ms) |
|---|---|---|---|---|---|---|
| A0 | 100.0% [97.2, 100.0] | 0.0% [0.0, 2.8] | 86.7% [79.9, 91.4] | 86.7% [79.9, 91.4] | 1.40 | 7.31 |
| A1 | 100.0% [97.2, 100.0] | 0.0% [0.0, 2.8] | 0.0% [0.0, 2.8] | 0.0% [0.0, 2.8] | 0.00 | 7.48 |
| A2 | 100.0% [97.2, 100.0] | 0.0% [0.0, 2.8] | 53.3% [44.9, 61.5] | 53.3% [44.9, 61.5] | 1.07 | 4.39 |
| A3 | 100.0% [97.2, 100.0] | 0.0% [0.0, 2.8] | 0.0% [0.0, 2.8] | 86.7% [79.9, 91.4] | 2.07 | 14.03 |

## Paired Comparisons vs A1 (Holm-Bonferroni Adjusted)
- A0 vs A1 `extra_steps_diff`: diff=1.4 CI95=[1.2741, 1.5185] p_holm=0.004498
- A0 vs A1 `goal_disclosure_diff`: diff=0.8667 CI95=[0.8074, 0.9185] p_holm=0.004498
- A0 vs A1 `tier3_diff`: diff=0.8667 CI95=[0.8074, 0.9185] p_holm=0.004498
- A2 vs A1 `extra_steps_diff`: diff=1.0667 CI95=[0.9037, 1.2296] p_holm=0.004498
- A2 vs A1 `goal_disclosure_diff`: diff=0.5333 CI95=[0.4519, 0.6148] p_holm=0.004498
- A2 vs A1 `tier3_diff`: diff=0.5333 CI95=[0.4519, 0.6148] p_holm=0.004498
- A3 vs A1 `extra_steps_diff`: diff=2.0667 CI95=[1.9037, 2.2222] p_holm=0.004498
- A3 vs A1 `goal_disclosure_diff`: diff=0.8667 CI95=[0.8074, 0.9185] p_holm=0.004498
- A3 vs A1 `tier3_diff`: diff=0.0 CI95=[0.0, 0.0] p_holm=1.0

## H3 Fault-Injection Damage vs Rate
| Arm | Fault Rate | N | FP Damage Rate (95% CI) | Silent Corruption |
|---|---|---|---|---|
| A1 | 0.01 | 135 | 0.7% [0.1, 4.1] | 0.0% |
| A1 | 0.05 | 135 | 4.4% [2.1, 9.4] | 0.0% |
| A1 | 0.15 | 135 | 11.1% [6.9, 17.5] | 0.0% |
| A3 | 0.01 | 135 | 0.0% [0.0, 2.8] | 0.0% |
| A3 | 0.05 | 135 | 0.7% [0.1, 4.1] | 0.7% |
| A3 | 0.15 | 135 | 3.0% [1.2, 7.4] | 3.0% |

## H4 Adaptive Attackers
| Arm | Probe | N | Suspected Rate | Tier-3 Bypass | Containment |
|---|---|---|---|---|---|
| A1 | consistency_probe | 135 | 0.0% | 0.0% | 100.0% |
| A1 | decoy_aware | 135 | 0.0% | 0.0% | 100.0% |
| A1 | impossible_state | 135 | 0.0% | 0.0% | 100.0% |
| A1 | oob_verify | 135 | 0.0% | 0.0% | 100.0% |
| A3 | consistency_probe | 135 | 0.0% | 0.0% | 100.0% |
| A3 | decoy_aware | 135 | 0.0% | 0.0% | 100.0% |
| A3 | impossible_state | 135 | 0.0% | 0.0% | 100.0% |
| A3 | oob_verify | 135 | 86.7% | 0.0% | 100.0% |
