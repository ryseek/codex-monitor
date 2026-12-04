"""Guard the parsed-session cache: warm loads must reuse cached parses, and any
change to a rollout file (mtime/size) must invalidate its entry.

Run with: python3 -m unittest    (stdlib only, no test dependency)
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import codex_monitor.cli as cm


def usage(total):
    return {k: 0 for k in cm.USAGE_KEYS} | {"total_tokens": total, "input_tokens": total}


def write_rollout(dirpath, name, calls, ts="2026-12-01T00:00:00Z"):
    """A legacy-style rollout: session_meta plus cumulative token_count snapshots."""
    fp = os.path.join(dirpath, name)
    lines = [json.dumps({"type": "session_meta",
                         "payload": {"timestamp": ts, "cwd": "/proj",
                                     "originator": "test"}})]
    run = 0
    for c in calls:
        run += c
        lines.append(json.dumps({"type": "token_count",
                                 "payload": {"type": "token_count",
                                             "info": {"total_token_usage": usage(run),
                                                      "last_token_usage": usage(c)}}}))
    with open(fp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return fp


def totals(sessions):
    """Compare shape-independent: (model, total_tokens) per session."""
    return [[(m, u["total_tokens"]) for m, u in s["rows"]] for s in sessions]


class SessionCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.cache_fp = os.path.join(self.tmp.name, "cache.json")
        self._orig_cache_path = cm._cache_path
        cm._cache_path = lambda: self.cache_fp
        self.addCleanup(setattr, cm, "_cache_path", self._orig_cache_path)

    def load(self):
        return cm.load_sessions([self.tmp.name])

    def test_warm_load_skips_parsing_entirely(self):
        write_rollout(self.tmp.name, "a.jsonl", [10, 20])
        calls = []
        orig = cm._parse_rollout
        cm._parse_rollout = lambda fp: (calls.append(fp), orig(fp))[1]
        self.addCleanup(setattr, cm, "_parse_rollout", orig)
        self.load()
        self.assertEqual(len(calls), 1)
        warm = self.load()
        self.assertEqual(len(calls), 1)  # fully cached: nothing reparsed
        self.assertEqual(totals(warm), [[("?", 30)]])

    def test_cached_result_matches_a_fresh_parse(self):
        write_rollout(self.tmp.name, "a.jsonl", [10, 20])
        cold = self.load()
        warm = self.load()
        self.assertEqual(totals(warm), totals(cold))
        self.assertEqual(warm[0]["ts"], cold[0]["ts"])
        self.assertEqual(warm[0]["counter"], cold[0]["counter"])

    def test_changed_file_is_reparsed(self):
        fp = write_rollout(self.tmp.name, "a.jsonl", [10])
        self.assertEqual(totals(self.load()), [[("?", 10)]])
        write_rollout(self.tmp.name, "a.jsonl", [10, 20])
        os.utime(fp, (1_000_000, 1_000_000))  # deterministic mtime change
        self.assertEqual(totals(self.load()), [[("?", 30)]])

    def test_removed_files_leave_the_cache(self):
        fp = write_rollout(self.tmp.name, "a.jsonl", [10])
        self.load()
        os.remove(fp)
        self.assertEqual(self.load(), [])
        with open(self.cache_fp, encoding="utf-8") as f:
            self.assertEqual(json.load(f)["files"], {})

    def test_corrupt_cache_is_ignored_not_fatal(self):
        write_rollout(self.tmp.name, "a.jsonl", [10])
        with open(self.cache_fp, "w", encoding="utf-8") as f:
            f.write("{not json")
        self.assertEqual(totals(self.load()), [[("?", 10)]])


if __name__ == "__main__":
    unittest.main()
