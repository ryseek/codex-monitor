"""codex-monitor: aggregate Codex CLI/Desktop token usage from rollout files.

Codex writes per-session rollouts to ~/.codex/sessions/YYYY/MM/DD/rollout-*.jsonl
(and ~/.codex/archived_sessions/, where old ones may be zstd-compressed as
.jsonl.zst -- read via the stdlib `compression.zstd` module, Python 3.14+).
Usage is read from the `token_usage_record`
ledger: one row per API call, so summing it is exact. Legacy rollouts only carry
`token_count`, which snapshots a *cumulative* counter that a fork inherits from
its parent and that compaction resets; those are reconstructed per segment, so the
last snapshot alone neither re-counts inherited history nor drops reset segments.

Token accounting (verified against every ledger record in the corpus):
    total_tokens              = input_tokens + output_tokens
    reasoning_output_tokens   subset of output_tokens   (do NOT add)
    cached_input_tokens       subset of input_tokens     (billed at cache-read rate)

Cost = (input - cached) * price_in + cached * price_cached + output * price_out

`cache_write_input_tokens` is never observed non-zero in this corpus. Treat it as
ordinary (uncached) input: it is absent from OpenAI's published rate card, so the
input rate is the safe floor under either reading -- subset of input or separate.


Usage:
    codex-monitor                      # all sessions
    codex-monitor --days 30            # last 30 days only
    codex-monitor --prices my.json --top 20
    codex-monitor --json               # machine-readable output

Prices are USD per 1M tokens (public API rate card, Dec 2026). Override with a
JSON file: {"model": {"in": 5.0, "cached": 0.5, "out": 30.0}}.
Unknown models price at DEFAULT_PRICE and are flagged with *.
"""

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

try:  # Python 3.14+: stdlib zstd, for Codex's compressed archived rollouts.
    from compression import zstd as _zstd
except ImportError:  # older Pythons: .zst files are skipped with a warning
    _zstd = None

# USD per 1M tokens: input / cached-read / output
PRICE_TABLE = {
    # gpt-6.3-astra launched Dec 11 2026 on gpt-6.2-astra's rate card.
    "gpt-6.3-astra":      {"in": 8.00,  "cached": 0.40,  "out": 40.00},
    "gpt-6.2-astra":      {"in": 8.00,  "cached": 0.40,  "out": 40.00},
    "gpt-6.2-sol":        {"in": 2.00,  "cached": 0.10,  "out": 10.00},
    "gpt-6-astra":        {"in": 10.00, "cached": 1.00,  "out": 50.00},
    "gpt-6.1-sol":        {"in": 2.00,  "cached": 0.10,  "out": 10.00},
    "gpt-6.1-terra":      {"in": 1.00,  "cached": 0.05,  "out": 5.00},
    "gpt-6-sol":          {"in": 2.00,  "cached": 0.20,  "out": 10.00},
    "gpt-6-luna":         {"in": 0.10,  "cached": 0.01,  "out": 0.50},
    "gpt-5.6-sol":        {"in": 5.00,  "cached": 0.50,  "out": 30.00},
    "gpt-5.6-terra":      {"in": 2.00,  "cached": 0.20,  "out": 12.00},
    "gpt-5.6-luna":       {"in": 0.20,  "cached": 0.02,  "out": 1.20},
    "gpt-5.5":            {"in": 5.00,  "cached": 0.50,  "out": 30.00},
    "gpt-5.4":            {"in": 2.50,  "cached": 0.25,  "out": 15.00},
    "gpt-5.4-mini":       {"in": 0.75,  "cached": 0.075, "out": 4.50},
    "gpt-5.3-codex":      {"in": 1.75,  "cached": 0.175, "out": 14.00},
    "gpt-5.2-codex":      {"in": 1.75,  "cached": 0.175, "out": 14.00},
    # codex-auto-review runs the code-review model (5.3-codex rate card);
    # gpt-5.3-codex-spark has no published rate -> same card. Verify if unsure.
    "codex-auto-review":  {"in": 1.75,  "cached": 0.175, "out": 14.00},
    "gpt-5.3-codex-spark": {"in": 1.75, "cached": 0.175, "out": 14.00},
}
DEFAULT_PRICE = {"in": 5.00, "cached": 0.50, "out": 30.00}

USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_write_input_tokens",
              "output_tokens", "reasoning_output_tokens", "total_tokens")


def _int(v):
    try:
        return int(v or 0)
    except (TypeError, ValueError):
        return 0


def _zero():
    return {k: 0 for k in USAGE_KEYS}


def _open_rollout(fp):
    """Open a rollout file, decompressing .jsonl.zst archives transparently.

    Returns None when zstd is unavailable (needs Python 3.14's stdlib module) so
    callers can warn instead of silently dropping compressed history.
    """
    if fp.endswith(".zst"):
        return _zstd.open(fp, "rt", encoding="utf-8", errors="replace") if _zstd else None
    return open(fp, encoding="utf-8", errors="replace")


def own_usage(events, ledger):
    """Tokens a single rollout itself consumed -- the number the counters must yield.

    `ledger` (per-call `token_usage_record` usages) is exact, so prefer it.
    `events` (`token_count` snapshots) need care because the counter they read is
    cumulative and shared: a fork starts at its parent's value, and compaction
    resets it to zero mid-file. Taking the last snapshot therefore both over-counts
    (inherited history that the parent's own rollout already bills) and under-counts
    (everything before a reset). Reconstruction: subtract the seed -- whatever the
    counter already held before our first call, i.e. first total minus its own last
    usage -- then accumulate the running peak of each non-decreasing segment and bank
    that peak the moment the counter drops.
    """
    if ledger:
        acc = _zero()
        for usage in ledger:
            for k in USAGE_KEYS:
                acc[k] += _int(usage.get(k))
        return acc
    acc, peak, seed = _zero(), _zero(), _zero()
    seeded = False
    prev = None
    for ev in events:
        total, last = ev[0], ev[1]
        cur = {k: _int(total.get(k)) for k in USAGE_KEYS}
        if prev is not None and cur["total_tokens"] < prev:
            for k in USAGE_KEYS:
                acc[k] += max(peak[k] - seed[k], 0)
            peak, seed, seeded = _zero(), _zero(), False
        if not seeded:
            for k in USAGE_KEYS:
                seed[k] = max(cur[k] - _int(last.get(k)), 0)
            seeded = True
        for k in USAGE_KEYS:
            peak[k] = max(peak[k], cur[k])
        prev = cur["total_tokens"]
    for k in USAGE_KEYS:
        acc[k] += max(peak[k] - seed[k], 0)
    return acc


def _snapshot_timeline(events, model, default_ts="?"):
    """Date legacy cumulative snapshots: attribute each counter increment to its event.

    Mirrors own_usage's seed/reset rules, but splits consumption across event
    timestamps so long-lived rollouts can be windowed and bucketed by when usage
    actually happened rather than when the file was created.
    """
    timeline = []
    peak, seed = _zero(), _zero()
    seeded = False
    prev = None
    for ev in events:
        total, last = ev[0], ev[1]
        ets = ev[2] if len(ev) > 2 else None
        cur = {k: _int(total.get(k)) for k in USAGE_KEYS}
        inc = _zero()
        if prev is not None and cur["total_tokens"] < prev:
            peak, seed, seeded = _zero(), _zero(), False
        if not seeded:
            for k in USAGE_KEYS:
                seed[k] = max(cur[k] - _int(last.get(k)), 0)
                inc[k] = max(cur[k] - seed[k], 0)
            seeded = True
        else:
            for k in USAGE_KEYS:
                if cur[k] > peak[k]:
                    inc[k] = cur[k] - peak[k]
        for k in USAGE_KEYS:
            peak[k] = max(peak[k], cur[k])
        prev = cur["total_tokens"]
        if any(inc.values()):
            timeline.append([model, ets or default_ts, inc])
    return timeline


def _parse_rollout(fp):
    """Parse one rollout file into a session dict; None if it carries no usage.

    Unreadable files report as None too -- they are skipped, not fatal.
    """
    ts = cwd = origin = None
    votes = defaultdict(int)
    turn_model = {}
    events = []
    ledger = []
    f = _open_rollout(fp)
    if f is None:  # zstd archive without the 3.14+ stdlib module
        return None
    try:
        with f:
            for line in f:
                if '"session_meta"' in line:
                    try:
                        p = json.loads(line).get("payload") or {}
                    except (ValueError, KeyError):
                        continue
                    if ts is None:
                        ts, cwd, origin = p.get("timestamp"), p.get("cwd"), p.get("originator")
                elif '"token_count"' in line:
                    try:
                        obj = json.loads(line)
                        p = obj["payload"]
                        if p.get("type") == "token_count" and p.get("info"):
                            info = p["info"]
                            events.append((info.get("total_token_usage") or {},
                                           info.get("last_token_usage") or {},
                                           obj.get("timestamp")))
                    except (ValueError, KeyError):
                        pass
                elif '"token_usage_record"' in line:
                    try:
                        obj = json.loads(line)
                        p = obj["payload"] or {}
                        ledger.append((p.get("turn_id"), p.get("usage") or {},
                                       p.get("model"), obj.get("timestamp")))
                    except (ValueError, KeyError):
                        pass
                elif '"turn_context"' in line:
                    try:
                        p = json.loads(line)["payload"] or {}
                        m = p.get("model")
                        if m:
                            votes[m] += 1
                            tid = p.get("turn_id")
                            if tid:
                                turn_model.setdefault(tid, m)
                    except (ValueError, KeyError):
                        pass
    except OSError:
        return None
    if not events and not ledger:
        return None
    fallback = max(votes, key=votes.get) if votes else "?"
    if ledger:
        # Prefer the model recorded on the ledger row itself (the model that
        # actually answered that call). Older rows lack it, so fall back to the
        # model of that turn's context: a guardian fork bills under
        # codex-auto-review while its parent's turns ran on the main model.
        agg = defaultdict(_zero)
        timeline = []
        for turn, usage, model, ets in ledger:
            m = model or turn_model.get(turn) or fallback
            u = {k: _int(usage.get(k)) for k in USAGE_KEYS}
            if not any(u.values()):
                continue
            timeline.append([m, ets or ts or "?", u])
            for k in USAGE_KEYS:
                agg[m][k] += u[k]
        rows = [(m, u) for m, u in agg.items() if any(u.values())]
    else:
        timeline = _snapshot_timeline(events, fallback, default_ts=ts or "?")
        agg = defaultdict(_zero)
        for m, _ets, u in timeline:
            for k in USAGE_KEYS:
                agg[m][k] += u[k]
        rows = [(m, u) for m, u in agg.items() if any(u.values())]
    if not rows:
        return None
    last = events[-1][0] if events else {}
    return {"file": fp, "ts": ts or "?", "cwd": cwd or "?",
            "origin": origin or "?", "rows": rows, "timeline": timeline,
            "counter": {k: _int(last.get(k)) for k in USAGE_KEYS}}


CACHE_VERSION = 2


def _cache_path():
    base = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return os.path.join(base, "codex-monitor", f"sessions-v{CACHE_VERSION}.json")


def _load_cache(fp):
    """Previously parsed sessions keyed by rollout realpath; {} when unusable."""
    try:
        with open(fp, encoding="utf-8") as f:
            d = json.load(f)
        files = d.get("files")
        return files if d.get("version") == CACHE_VERSION and isinstance(files, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_cache(fp, files):
    """Persist the cache atomically; best-effort, never fatal."""
    try:
        os.makedirs(os.path.dirname(fp), exist_ok=True)
        tmp = f"{fp}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"version": CACHE_VERSION, "files": files}, f)
        os.replace(tmp, fp)
    except OSError:
        pass


def load_sessions(roots, use_cache=True):
    """One dict per rollout file, carrying per-model usage `rows` and metadata.

    With `use_cache`, each file's parsed session is persisted under its
    (mtime, size) -- stat-ed before parsing, so a file appended to mid-scan is
    re-parsed next run, not trusted -- and reused while it is unchanged. Warm
    runs therefore skip decompressing and re-reading the whole corpus. Entries
    for files that left the roots are pruned on save.
    """
    paths = []
    for root in roots:
        root = os.path.expanduser(root)
        paths += glob.glob(root + "/**/*.jsonl", recursive=True)
        paths += glob.glob(root + "/**/*.jsonl.zst", recursive=True)
    cache_fp = _cache_path()
    cache = _load_cache(cache_fp) if use_cache else {}
    sessions, seen = [], set()
    skipped_zst = hits = parsed = 0
    for fp in paths:
        real = os.path.realpath(fp)
        if real in seen:
            continue
        seen.add(real)
        if fp.endswith(".zst") and _zstd is None:
            skipped_zst += 1
            continue
        st = None
        if use_cache:
            try:
                st = os.stat(fp)
            except OSError:
                continue
            entry = cache.get(real)
            if (entry is not None and entry.get("mtime") == st.st_mtime
                    and entry.get("size") == st.st_size):
                hits += 1
                if entry.get("session"):
                    sessions.append(entry["session"])
                continue
        session = _parse_rollout(fp)
        if use_cache and st is not None:
            cache[real] = {"mtime": st.st_mtime, "size": st.st_size, "session": session}
        parsed += 1
        if session:
            sessions.append(session)
    if use_cache:
        for real in list(cache):
            if real not in seen:
                del cache[real]
        _save_cache(cache_fp, cache)
        print(f"codex-monitor: {hits} cached, {parsed} parsed, "
              f"{len(sessions)} sessions with usage", file=sys.stderr)
    if skipped_zst and _zstd is None:
        print(f"warning: skipped {skipped_zst} compressed (.jsonl.zst) rollout files: "
              f"zstd archives need Python 3.14+ (stdlib compression.zstd)", file=sys.stderr)
    return sessions


def price_of(model, table):
    return table.get(model), model in table


def cost_of(tok, model, table):
    """tok: input/cached/output sums for one model's usage; returns USD.

    cached_input_tokens is a subset of input_tokens, so only the remainder is
    billed at the full input rate.
    """
    p, _known = price_of(model, table)
    p = p or DEFAULT_PRICE
    billed = tok["input_tokens"] - tok["cached_input_tokens"]
    return (max(billed, 0) * p["in"] + tok["cached_input_tokens"] * p["cached"]
            + tok["output_tokens"] * p["out"]) / 1e6


def bucket_cost(bucket_, table):
    return sum(cost_of(md, mm, table) for mm, md in bucket_["by_model"].items())


def fmt_tok(n):
    for u, v in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(n) >= v:
            return f"{n / v:.2f}{u}"
    return str(n)


def table(headers, rows, aligns=None):
    widths = [max(len(str(r[i])) for r in [headers] + rows) for i in range(len(headers))]
    aligns = aligns or ["<"] * len(headers)

    def render(cells):
        return "  ".join(f"{str(c):{a}{w}}" for c, a, w in zip(cells, aligns, widths))
    out = [render(headers), render(["-" * w for w in widths])]
    out += [render(r) for r in rows]
    return "\n".join(out)


def bucket(rows, keyfn):
    def new():
        return {k: 0 for k in USAGE_KEYS} | {"files": set(), "sessions": 0,
                                              "by_model": defaultdict(_zero)}
    agg = defaultdict(new)
    for r in rows:
        b = agg[keyfn(r)]
        if r["file"] not in b["files"]:
            b["files"].add(r["file"])
            b["sessions"] += 1
        for k in USAGE_KEYS:
            b[k] += r[k]
            b["by_model"][r["model"]][k] += r[k]
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--roots", default="~/.codex/sessions;~/.codex/archived_sessions",
                    help="';'-separated rollout dirs (default: %(default)s)")
    ap.add_argument("--days", type=int, default=0, help="only usage from the last N days")
    ap.add_argument("--prices", metavar="FILE", help="JSON price overrides (model -> {in,cached,out})")
    ap.add_argument("--top", type=int, default=12, help="projects to show (default: %(default)s)")
    ap.add_argument("--json", action="store_true", help="emit JSON instead of tables")
    ap.add_argument("--no-cache", action="store_true",
                    help="rescan every rollout file instead of reusing the parsed-session cache")
    args = ap.parse_args()

    table_prices = dict(PRICE_TABLE)
    if args.prices:
        with open(os.path.expanduser(args.prices)) as f:
            table_prices.update(json.load(f))

    sessions = load_sessions([r.strip() for r in args.roots.split(";") if r.strip()],
                             use_cache=not args.no_cache)
    if args.days:
        from datetime import datetime, timezone, timedelta
        cutoff = (datetime.now(timezone.utc) - timedelta(days=args.days)).strftime("%Y-%m-%dT%H:%M:%S")
        # Threads persist across days (Codex resumes one rollout file for weeks),
        # so window the individual usage rows by event time, not the session's
        # creation timestamp.
        filtered = []
        for s in sessions:
            tl = [r for r in s.get("timeline", [])
                  if r[1] != "?" and r[1] >= cutoff]
            if tl:
                filtered.append(dict(s, timeline=tl))
        sessions = filtered
    if not sessions:
        print("no sessions with usage found", file=sys.stderr)
        return 1

    rows = [{"file": s["file"], "cwd": s["cwd"], "origin": s["origin"],
             "model": m, "ts": ets, **u}
            for s in sessions for m, ets, u in s["timeline"]]
    total = {k: sum(r[k] for r in rows) for k in USAGE_KEYS}
    total["sessions"] = len(sessions)
    by_model = bucket(rows, lambda r: r["model"])
    by_month = bucket(rows, lambda r: r["ts"][:7])
    by_project = bucket(rows, lambda r: r["cwd"])
    by_client = bucket(rows, lambda r: r["origin"])

    grand_cost = sum(cost_of(d, m, table_prices) for m, d in by_model.items())
    # The cumulative counters' own claim, kept to contrast with the ledger sum: it
    # exceeds it by inherited fork history (double-billed) and falls short of it by
    # everything compaction reset out of sight. Either way it is not consumption.
    # Only comparable to a session's full (unwindowed) history.
    own = total["total_tokens"]
    if args.days:
        claimed = inherited = hidden = 0
    else:
        claimed = sum(s["counter"]["total_tokens"] for s in sessions)
        inherited = sum(max(s["counter"]["total_tokens"]
                            - sum(u["total_tokens"] for _, u in s["rows"]), 0) for s in sessions)
        hidden = sum(max(sum(u["total_tokens"] for _, u in s["rows"])
                         - s["counter"]["total_tokens"], 0) for s in sessions)

    if args.json:
        def slim(agg):
            return {k: {kk: vv for kk, vv in v.items() if kk not in ("by_model", "files")}
                    | {"cost_usd": round(sum(cost_of(md, mm, table_prices)
                                             for mm, md in v["by_model"].items()), 2)}
                    for k, v in agg.items()}
        print(json.dumps({
            "total": total | {"cost_usd": round(grand_cost, 2),
                              "avg_price_per_mtok": round(grand_cost / (total["total_tokens"] / 1e6), 3) if total["total_tokens"] else 0},
            "counters": {"claimed_total_tokens": claimed, "inherited_tokens": inherited,
                        "reset_hidden_tokens": hidden,
                        "ledger_share_of_claim": round(own / claimed, 4) if claimed else 0},
            "by_model": slim(by_model), "by_month": slim(by_month),
            "by_project": slim(by_project), "by_client": slim(by_client),
        }, indent=2))
        return 0

    def model_rows(agg):
        rows = []
        for m in sorted(agg, key=lambda m: -agg[m]["total_tokens"]):
            d = agg[m]
            p, known = price_of(m, table_prices)
            p = p or DEFAULT_PRICE
            cost = cost_of(d, m, table_prices)
            avg = cost / (d["total_tokens"] / 1e6) if d["total_tokens"] else 0
            flag = "" if known else "*"
            rows.append([f"{m}{flag}", d["sessions"], fmt_tok(d["total_tokens"]),
                         f"{100 * d['cached_input_tokens'] / max(d['input_tokens'], 1):.0f}%",
                         fmt_tok(d["output_tokens"]),
                         f"${cost:,.2f}", f"${avg:.2f}",
                         f"${p['in']:.2f}/${p['cached']:.2f}/${p['out']:.2f}"])
        return rows

    hdr = ["key", "sessions", "tokens", "cache%", "out", "cost", "avg $/Mtok", "rate in/cache/out"]
    al = ["<", ">", ">", ">", ">", ">", ">", ">"]

    stamps = [r["ts"] for r in rows if r["ts"] != "?"] or [s["ts"] for s in sessions]
    print(f"CODEX USAGE — {total['sessions']} sessions, "
          f"{min(stamps)[:10]} -> {max(stamps)[:10]}"
          + (f" (last {args.days} days)" if args.days else ""))
    print(f"TOTAL: {fmt_tok(total['input_tokens'])} in ({fmt_tok(total['cached_input_tokens'])} cached, "
          f"{100 * total['cached_input_tokens'] / max(total['input_tokens'], 1):.1f}%) | "
          f"{fmt_tok(total['output_tokens'])} out ({fmt_tok(total['reasoning_output_tokens'])} reasoning) | "
          f"{fmt_tok(total['total_tokens'])} total | "
          f"${grand_cost:,.2f} API-equivalent | "
          f"avg ${grand_cost / (total['total_tokens'] / 1e6):.2f}/Mtok\n")
    print("=== BY MODEL ===")
    print(table(hdr, model_rows(by_model), al))

    if claimed and (inherited or hidden):
        print(f"\ncumulative counters alone would report {fmt_tok(claimed)} "
              f"({claimed / own:.2f}x actual): {fmt_tok(inherited)} inherited from fork "
              f"parents double-billed, {fmt_tok(hidden)} hidden by compaction resets.")

    print("\n=== BY MONTH ===")
    rows = []
    for mo in sorted(by_month):
        d = by_month[mo]
        cost = bucket_cost(d, table_prices)
        avg = cost / (d["total_tokens"] / 1e6) if d["total_tokens"] else 0
        rows.append([mo, d["sessions"], fmt_tok(d["total_tokens"]), "", fmt_tok(d["output_tokens"]),
                     f"${cost:,.2f}", f"${avg:.2f}", ""])
    print(table(hdr, rows, al))

    print(f"\n=== TOP PROJECTS (top {args.top}) ===")
    top = sorted(by_project, key=lambda p: -by_project[p]["total_tokens"])[:args.top]
    rows = []
    for p in sorted(top, key=lambda p: -by_project[p]["total_tokens"]):
        d = by_project[p]
        cost = bucket_cost(d, table_prices)
        avg = cost / (d["total_tokens"] / 1e6) if d["total_tokens"] else 0
        rows.append([p, d["sessions"], fmt_tok(d["total_tokens"]), "", fmt_tok(d["output_tokens"]),
                     f"${cost:,.2f}", f"${avg:.2f}", ""])
    print(table(hdr, rows, al))

    print("\n=== BY CLIENT ===")
    rows = []
    for o in sorted(by_client, key=lambda o: -by_client[o]["total_tokens"]):
        d = by_client[o]
        cost = bucket_cost(d, table_prices)
        avg = cost / (d["total_tokens"] / 1e6) if d["total_tokens"] else 0
        rows.append([o, d["sessions"], fmt_tok(d["total_tokens"]), "", fmt_tok(d["output_tokens"]),
                     f"${cost:,.2f}", f"${avg:.2f}", ""])
    print(table(hdr, rows, al))

    unknown = sorted(m for m in by_model if m not in table_prices)
    if unknown:
        print(f"\n* priced with default rate: {', '.join(unknown)} "
              f"(override via --prices)")
    print("\nRates: public API rate card (Dec 2026), USD/1M tokens. ChatGPT-plan usage "
          "is credit-based; this is API-equivalent, not billed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
