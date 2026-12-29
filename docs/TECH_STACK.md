# SimulaFork: Tech Stack

One place for every technology choice. Library names are my recommendations; **versions, maintenance status and APIs must be confirmed in CP0** and recorded in the `docs/WORKLOG.md` verification log (`[VERIFY]`). Principle: boring, small, well-documented, low RAM, few dependencies. Ask before adding anything not listed here.

## 1. Core language and runtime
| Choice | Why |
|---|---|
| Python 3.11+ (confirm the SDK's minimum `[VERIFY]`) | Official MCP SDK, strongest ML/eval ecosystem, you already use it |
| `asyncio` | Proxy handles concurrent sessions and I/O-bound upstream calls |
| Type hints + `mypy --strict` on `simulafork/` | Catches bugs early; improves readability for interviews |

## 2. Proxy and protocol layer
| Layer | Choice | Notes |
|---|---|---|
| MCP protocol | Official Python MCP SDK (`mcp`) | Confirm version, wire-format serialization and transport support `[VERIFY]` |
| Admin API | FastAPI + Uvicorn (or plain Starlette) | Small localhost-only control plane (see `API.md`). Starlette alone is enough if FastAPI feels heavy |
| HTTP client (upstream, providers) | `httpx` | Async, timeouts and retries configurable |
| Validation / settings | `pydantic`, `pydantic-settings` | Typed config and models |
| JSON Schema validation | `jsonschema` | For tool argument checks; confirm the draft supported by your MCP revision `[VERIFY]` |
| Canonical JSON for pinning | An RFC 8785 (JCS) implementation, for example `rfc8785` | Choose one, justify in WORKLOG, property-test stability `[VERIFY]` |
| Hashing / HMAC | Standard library (`hashlib`, `hmac`, `secrets`) | No third-party crypto needed |
| Config files | YAML via `PyYAML` (or `ruamel.yaml`) | `configs/default.yaml`, `servers.yaml` |

## 3. Data and storage
| Choice | Why |
|---|---|
| SQLite (WAL mode) via the standard `sqlite3`, or `aiosqlite` if async access is required | No services, low RAM; schema in `DATABASE.md` |
| Plain SQL migration files + small runner | Simple, auditable |
| Files under `results/` (JSONL, CSV) | Reproducible, script-generated |
| No Redis, Postgres, Kafka or cloud store | Not required for the research question; keep out unless the PRD changes |

## 4. Shadow world
| Component | Choice |
|---|---|
| Copy-on-write fake filesystem | Temp directory copy of synthetic seed data, or an in-memory dict-based fake fs |
| Fake database | SQLite in a temp file/in-memory, seeded from templates |
| Factual ledger | SQLite table (`shadow_artifacts`) + a deterministic Python validator |
| Template decoys | Plain Python functions + Jinja2 templates if needed |
| Optional LLM decoys | Through `simulafork/llm/` only |

## 5. LLM access (evaluation only)
| Need | Choice |
|---|---|
| Hosted models | The provider's official SDK (for example `anthropic`) or an OpenAI-compatible client |
| Open-weight model | A local runner suited to low RAM (for example Ollama or llama.cpp) or a hosted inference endpoint |
| Record/replay + cost guard | Your own small wrapper in `simulafork/llm/` (hash of provider, model, params, messages, seed) |
| Agent framework for test agents | Keep minimal. A scripted agent for deterministic tests; one simple LLM agent loop (or LangGraph if you already use it) for experiments |
Model IDs, prices, rate limits: verify per provider `[VERIFY]`.

## 6. Evaluation and statistics
| Need | Choice |
|---|---|
| Numerics / tables | `numpy`, `pandas` |
| Wilson intervals, bootstrap, tests | `scipy` and `statsmodels` (Holm correction), or a small tested implementation of your own |
| Environment state diff (real-harm oracle) | `deepdiff` or a purpose-built comparer |
| Plots | `matplotlib` (SVG/PDF output) |
| Benchmark | One primary suite: AgentDojo-style adapted to MCP, or the custom suite `[decide in CP4]` |

## 7. Quality, security and tooling
| Need | Choice |
|---|---|
| Package/venv manager | `uv` or `pip` + pinned lockfile (`pip-tools`/`uv lock`); one choice, documented |
| Lint/format | `ruff` |
| Types | `mypy` |
| Tests | `pytest`, `pytest-asyncio`, `hypothesis`, `pytest-cov` |
| Pre-commit | `pre-commit` with ruff, secret scanner |
| Secret scanning | `gitleaks` (or similar) |
| Dependency audit | `pip-audit` |
| Logging | Standard `logging` with a JSON formatter (or `structlog`); logs to stderr |
| Tracing (optional) | OpenTelemetry API writing to a local file/collector |
| Task runner | `make` |

## 8. Packaging and delivery
| Need | Choice |
|---|---|
| Container | Docker (+ compose if needed), ports bound to `127.0.0.1` |
| CI | GitHub Actions |
| Artifact archive | Zenodo (DOI), GitHub release tag |
| Docs | Markdown in-repo; no docs site required |

## 9. Operator UI
Static HTML served by the admin process, or CLI. No frontend framework, no Node build, no Next.js (see `DESIGN.md`).

## 10. Optional v3 Extras (Stage v3 only, never required for default install)
| Extra | Packages | Purpose |
|---|---|---|
| `otel` | `opentelemetry-api`, `opentelemetry-sdk`, `opentelemetry-exporter-otlp` | GenAI/MCP span export |
| `postgres` | `psycopg[binary,pool]` | Multi-writer `PostgresStore` + RLS |
| `ml` | `onnxruntime`, `tokenizers`, `numpy`, `scikit-learn`, `pillow` | Layer-2 ONNX taint scorer, EXIF strip, Layer-4 RF |
| `ocr` | `rapidocr-onnxruntime` | Optional image OCR sanitization |
| `cache` | `redis`, `numpy`, `onnxruntime`, `tokenizers` | Hardened semantic cache + Upstash/Redis backend |
| `bench` | `agentdojo==0.1.35`, `deepdiff` | Isolated external benchmark adapter dependencies |
| `train` | `unsloth`, `trl`, `peft`, `datasets`, `accelerate` | Kaggle T4 / Colab L4 SFT + GRPO/DAPO training only |

## 11. Decisions to finalize in CP0 (record in WORKLOG)
- [x] MCP SDK version, spec revision, transport: `mcp==2.3.0`, spec `2026-07-28`, STDIO first in CP1 then Streamable HTTP (`D-004`, `WORKLOG.md`)
- [x] FastAPI vs Starlette for the admin API: `Starlette + Uvicorn` (`D-002`)
- [x] Canonical JSON library: `rfc8785==0.1.4` (`D-003`)
- [x] Package manager: `uv` + `uv.lock` (`D-001`)
- [x] Benchmark route: custom 36-task MCP-native suite (`fake-fs`, `fake-db`, `issues`, `mail`, `http-fetch`, `D-012`)
- [ ] Agent models: API candidate `claude-haiku-5-5` verified ($0.10/$0.50 MTok); open-weight model & runner to select before CP4
- [x] Stats: pure-stdlib tested implementation (`eval/stats.py` — Wilson, paired bootstrap, Holm, Rogan–Gladen, `D-013`)

## 12. Resume-safe summary (use only what you actually built)
Python, asyncio, MCP (official SDK), FastAPI, SQLite, pydantic, pytest/hypothesis, Docker, GitHub Actions; security engineering (policy enforcement, schema pinning, deception/honeytokens); evaluation (bootstrap/Wilson statistics, record/replay).
