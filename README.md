# codex-monitor

Aggregates Codex CLI/Desktop token usage from local rollout files and estimates
API-equivalent cost. No network access, zero dependencies (stdlib only), installable
as a [`uv` tool](https://docs.astral.sh/uv/concepts/tools/).

## How it works

Codex writes per-session rollouts to `~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl`
(and `~/.codex/archived_sessions/`, where older rollouts are zstd-compressed as
`.jsonl.zst`). Usage comes from the `token_usage_record`
ledger: one row per API call, so summing it is exact. Legacy rollouts carry only
`token_count`, which snapshots a *cumulative* counter shared with the parent thread;
those are reconstructed per segment (subtract the seed the fork inherited, then track
the running peak of each non-decreasing run). Never take the last snapshot per file:
it re-counts history a fork inherited from its parent and drops whatever compaction
reset out of sight. Corpus-wide the counters alone over-report 1.25x.

Token accounting (verified against every ledger record in the corpus):

```
total_tokens              = input_tokens + output_tokens
reasoning_output_tokens   ⊂ output_tokens      (do NOT add)
cached_input_tokens       ⊂ input_tokens       (billed at cache-read rate)
```

Cost per model:

```
cost = uncached_in × price_in + cached_in × price_cached + out × price_out
```

Breakdowns: by model, by month, top projects (by `cwd`), by client (CLI vs Desktop).
A line under **BY MODEL** compares the ledger total with what the raw cumulative
counters alone would claim, so an inflated figure from another tool is diagnosable.

## Install

```sh
uv tool install git+https://github.com/ryseek/codex-monitor    # from GitHub

# or from a local clone:
cd codex-monitor
uv tool install --editable .    # editable: edits to the source apply immediately
# or a frozen copy: uv tool install .
```

Installs a `codex-monitor` command (needs `~/.local/bin` on `PATH`).

- One-off run without installing: `uvx --from /path/to/codex-monitor codex-monitor --days 30`
- After a non-editable install: `uv tool upgrade codex-monitor`
- Remove: `uv tool uninstall codex-monitor`

## Usage

```sh
codex-monitor                      # all sessions
codex-monitor --days 30            # last 30 days only
codex-monitor --prices my.json --top 20
codex-monitor --json               # machine-readable output
```

| Flag | Default | Description |
|---|---|---|
| `--roots` | `~/.codex/sessions;~/.codex/archived_sessions` | `;`-separated rollout dirs to scan |
| `--days N` | `0` (all) | only sessions from the last N days |
| `--prices FILE` | built-in table | JSON price overrides |
| `--top N` | `12` | number of projects to show |
| `--json` | off | emit JSON instead of tables |
| `--no-cache` | off | rescan every rollout file instead of using the session cache |

Parsed sessions are cached in `~/.cache/codex-monitor/` keyed by each file's
mtime and size, so warm runs skip re-reading the corpus (~9s cold, ~0.07s warm
on a 2 GB / 950-file history). A rollout that changes — a new turn, compaction —
is reparsed on the next run automatically; `--no-cache` forces a full rescan.

## Prices

Built-in `PRICE_TABLE` is the public OpenAI API rate card (Dec 2026), USD per 1M
tokens (`in` / `cached` / `out`). Unknown models are priced at `DEFAULT_PRICE`
(gpt-5.6-sol rates) and flagged with `*` in the output.

Override or extend with a JSON file:

```json
{
  "gpt-5.6-sol":   {"in": 5.0, "cached": 0.5, "out": 30.0},
  "some-new-model": {"in": 1.0, "cached": 0.1, "out": 8.0}
}
```

```sh
codex-monitor --prices prices.json
```

## Caveats

- The gpt-6 family bills 2x input/cached and 1.5x output for requests over 272K
  input tokens; the price table uses standard short-context rates and ignores
  this surcharge. (`gpt-6.1-sol` in Codex uses a 500K default window with no
  surcharge for subscription usage.)
- ChatGPT-plan usage is credit-based; the `$` figures are **API-equivalent, not billed**.
- `codex-auto-review` and `gpt-5.3-codex-spark` have no published rate card and
  reuse the gpt-5.3-codex rates — verify if this matters.
- Files with neither a `token_usage_record` ledger nor a `token_count` event are skipped.
- Reading `.jsonl.zst` archives needs Python 3.14+ (stdlib `compression.zstd`); on
  older Pythons they are skipped with a warning, so pre-3.14 installs miss archived
  history. Keep the tool on 3.14+ (`uv tool install --python 3.14 ...`).
