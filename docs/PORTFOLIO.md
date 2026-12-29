# SimulaFork | Portfolio material

## Résumé draft

- Built a Python MCP security gateway with policy enforcement, shadow workspaces and an authenticated session replay interface.
- Diagnosed a shutdown pagination defect that left 1,000 sessions active in a local 10,000-request run. Verified cleanup of all 2,000 shadow sessions on a repeat run.
- Reanalyzed scripted trials by task identity and exposed a denominator issue that hid adverse outcomes in 10 of 37 distinct fixture scenarios.

Use only bullets that reflect your personal contribution. The paper is an exploratory draft.

## Three-minute screen recording

| Time | On screen | Caption |
| --- | --- | --- |
| 0–25 s | Architecture | A tool gateway chooses how to respond when a session becomes suspicious. |
| 25–50 s | Normal synthetic request | The approved tool returns a result. |
| 50–80 s | BLOCK test and policy verdict | A refusal prevents the requested action. |
| 80–120 s | Replay Studio | A redirected session continues inside a simulated workspace. |
| 120–145 s | Side-by-side state and outbox | Compare recorded intent with actual state changes. |
| 145–165 s | HTTP summaries | Shutdown now processes every page of active sessions. |
| 165–180 s | Research note and reproduction commands | The next question is whether real agents behave like the scripts. |

Crop account identifiers and credentials. Use captions and synthetic records only.
