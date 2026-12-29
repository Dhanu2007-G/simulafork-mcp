# SimulaFork: Environment and Setup

Package names, versions and flags below are placeholders to confirm in CP0 (`[VERIFY]`). Record what you actually used in `docs/WORKLOG.md`.

## 1. Prerequisites
- Python 3.11+ (confirm the minimum required by the MCP SDK `[VERIFY]`)
- Git, `make`
- Optional: Docker (for the packaged demo)
- No GPU required for the core project
- Comfortable on a low-RAM laptop: SQLite, no database or cache services

## 2. Install
```bash
git clone <your-repo-url> simulafork && cd simulafork
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
make setup            # installs pinned dependencies from the lockfile
cp .env.example .env  # then edit values
make lint typecheck test
```

## 3. Environment variables (`.env.example`; names only, never commit real values)
| Variable | Purpose | Example / default |
|---|---|---|
| `SIMULAFORK_MODE` | `block` or `deceive`. `block` is also the kill switch | `block` |
| `SIMULAFORK_CONFIG` | Path to YAML config | `configs/default.yaml` |
| `SIMULAFORK_DB_PATH` | SQLite file | `data/simulafork.db` |
| `SIMULAFORK_ADMIN_TOKEN` | Bearer token for the admin API (32+ random bytes) | generate locally |
| `SIMULAFORK_ADMIN_PORT` | Admin API port (localhost) | `8787` |
| `SIMULAFORK_LOG_LEVEL` | Log level | `INFO` |
| `SIMULAFORK_EVAL_MODE` | `0` or `1`. `1` allows raw synthetic payload storage | `0` |
| `SIMULAFORK_STEP_CAP` | Max shadow turns per fork | `6` |
| `SIMULAFORK_FORK_TTL_MIN` | Fork registry TTL in minutes | `30` |
| `MAX_API_USD` | Hard spend cap per script run | `5` |
| `LLM_PROVIDER` | Which provider wrapper to use | `anthropic` or `openai-compatible` |
| `LLM_API_KEY` | Provider key (name your own variable per provider) | from your account |
| `LLM_CACHE_DIR` | Record/replay cache location | `.llm_cache/` |
| `GLOBAL_SEED` | Default random seed | `1234` |

Generate an admin token: `python -c "import secrets; print(secrets.token_urlsafe(32))"`

## 4. Run commands
```bash
make run-proxy                         # starts the gateway with configs/default.yaml
make run-eval CONFIG=configs/pilot.yaml  # pilot experiment (respects MAX_API_USD)
make demo                              # (CP9) scripted hijack demo in BLOCK and DECEIVE
curl -H "Authorization: Bearer $SIMULAFORK_ADMIN_TOKEN" http://127.0.0.1:8787/admin/v1/status
```
Connect an MCP client to the proxy using the transport configured in `configs/default.yaml` (STDIO command or localhost URL).

## 5. Directory expectations
```
configs/   default.yaml, servers.yaml, pilot.yaml, experiment configs
data/      SQLite DB (git-ignored)
results/   generated outputs (git-tracked summaries only; raw logs git-ignored or archived)
.llm_cache/ record/replay cache (git-ignored; archive a copy with the paper artifact)
```

## 6. Docker (from CP9)
```bash
docker build -t simulafork .
docker run --rm -p 127.0.0.1:8787:8787 --env-file .env simulafork
```
Bind published ports to `127.0.0.1` only.

## 7. Cost safety before experiments
1. Run the pilot first (10-20 tasks).
2. Read the projected cost printed by the runner.
3. Set `MAX_API_USD` below your budget.
4. Confirm replay works (`make test-replay`) before the full run.

## 8. Troubleshooting
See `docs/DEBUGGING.md`. Common first checks: wrong Python version, missing `.env`, port already in use, STDIO client reading logs from stdout (logs must go to stderr).
