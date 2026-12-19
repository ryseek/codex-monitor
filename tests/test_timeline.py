"""Guard per-event timestamps and model attribution in parsed rollouts.

Regression: Codex reuses one rollout file for a thread across weeks. `--days`
filtered on session_meta's creation timestamp, so usage recorded today in an
old thread vanished from the window; monthly buckets inherited the same wrong
date. Ledger rows also carry their own `model`, which is the authoritative
attribution when present.

Run with: python3 -m unittest    (stdlib only, no test dependency)
"""

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import codex_monitor.cli as cm


def usage(inp, out=0, cached=0):
    return {"input_tokens": inp, "cached_input_tokens": cached,
            "cache_write_input_tokens": 0, "output_tokens": out,
            "reasoning_output_tokens": 0, "total_tokens": inp + out}


def write_ledger_rollout(dirpath, name, meta_ts, calls):
    """calls: dicts with ts, usage, optional turn_id/model/turn_model."""
    fp = os.path.join(dirpath, name)
    lines = [json.dumps({"timestamp": meta_ts, "type": "session_meta",
                         "payload": {"timestamp": meta_ts, "cwd": "/proj",
                                     "originator": "test"}})]
    for c in calls:
        tid = c.get("turn_id", "turn-1")
        if c.get("turn_model"):
            lines.append(json.dumps({"timestamp": c["ts"], "type": "turn_context",
                                     "payload": {"turn_id": tid,
                                                 "model": c["turn_model"]}}))
        lines.append(json.dumps({"timestamp": c["ts"], "type": "token_usage_record",
                                 "payload": {"turn_id": tid, "model": c.get("model"),
                                             "usage": c["usage"]}}))
    with open(fp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return fp


def iso(dt):
    return dt.strftime("%Y-%m-%dT%H:%M:%S") + ".000Z"


class Timeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def test_ledger_model_wins_over_turn_context(self):
        # The ledger says what actually answered; a shared turn_context can differ.
        fp = write_ledger_rollout(
            self.tmp.name, "a.jsonl", "2026-11-29T20:33:06Z",
            [{"ts": "2026-12-19T10:00:00Z", "turn_id": "t1",
              "turn_model": "codex-auto-review", "model": "gpt-6.3-astra",
              "usage": usage(100, 10)}])
        s = cm._parse_rollout(fp)
        self.assertEqual([(m, u["total_tokens"]) for m, u in s["rows"]],
                         [("gpt-6.3-astra", 110)])
        self.assertEqual(s["timeline"][0][0], "gpt-6.3-astra")
        self.assertEqual(s["timeline"][0][1], "2026-12-19T10:00:00Z")

    def test_ledger_without_model_falls_back_to_turn_context(self):
        fp = write_ledger_rollout(
            self.tmp.name, "a.jsonl", "2026-11-29T20:33:06Z",
            [{"ts": "2026-11-29T20:34:45Z", "turn_id": "t1",
              "turn_model": "gpt-6.2-astra", "model": None,
              "usage": usage(50, 5)}])
        s = cm._parse_rollout(fp)
        self.assertEqual(s["timeline"][0][0], "gpt-6.2-astra")

    def test_each_ledger_call_keeps_its_own_timestamp(self):
        fp = write_ledger_rollout(
            self.tmp.name, "a.jsonl", "2026-11-29T20:33:06Z",
            [{"ts": "2026-12-18T10:00:00Z", "model": "gpt-6.3-astra",
              "usage": usage(10, 1)},
             {"ts": "2026-12-19T10:00:00Z", "model": "gpt-6.3-astra",
              "usage": usage(20, 2)}])
        s = cm._parse_rollout(fp)
        self.assertEqual([r[1] for r in s["timeline"]],
                         ["2026-12-18T10:00:00Z", "2026-12-19T10:00:00Z"])

    def test_legacy_snapshot_timeline_matches_own_usage(self):
        ts = ["2026-12-01T00:00:00Z", "2026-12-01T01:00:00Z", "2026-12-19T00:00:00Z"]
        events = [(usage(100), usage(100), ts[0]),
                  (usage(300), usage(200), ts[1]),
                  (usage(30), usage(30), ts[2])]  # compaction reset
        timeline = cm._snapshot_timeline(events, "m", default_ts="?")
        self.assertEqual([r[1] for r in timeline], ts)
        self.assertEqual(sum(r[2]["total_tokens"] for r in timeline),
                         cm.own_usage(events, [])["total_tokens"])

    def test_days_window_uses_usage_timestamps_not_session_start(self):
        now = datetime.now(timezone.utc)
        old_meta = iso(now - timedelta(days=5))
        old_call = iso(now - timedelta(days=4))
        recent = iso(now - timedelta(hours=1))
        write_ledger_rollout(
            self.tmp.name, "long-lived.jsonl", old_meta,
            [{"ts": old_call, "turn_id": "t1", "model": "gpt-6.2-astra",
              "usage": usage(1000, 100)},
             {"ts": recent, "turn_id": "t2", "model": "gpt-6.3-astra",
              "usage": usage(200, 20)}])

        cache_fp = os.path.join(self.tmp.name, "cache.json")
        orig_cache_path = cm._cache_path
        cm._cache_path = lambda: cache_fp
        self.addCleanup(setattr, cm, "_cache_path", orig_cache_path)

        def run(*argv):
            out = io.StringIO()
            orig_argv = sys.argv
            try:
                sys.argv = ["codex-monitor", "--roots", self.tmp.name, "--json", *argv]
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(cm.main(), 0)
            finally:
                sys.argv = orig_argv
            return json.loads(out.getvalue())

        day = run("--days", "1")
        self.assertEqual(list(day["by_model"]), ["gpt-6.3-astra"])
        self.assertEqual(day["total"]["total_tokens"], 220)
        self.assertEqual(day["counters"]["claimed_total_tokens"], 0)
        self.assertEqual(list(day["by_month"]), [now.strftime("%Y-%m")])

        full = run()
        self.assertEqual(set(full["by_model"]), {"gpt-6.2-astra", "gpt-6.3-astra"})
        self.assertEqual(full["total"]["total_tokens"], 1000 + 100 + 200 + 20)


if __name__ == "__main__":
    unittest.main()
