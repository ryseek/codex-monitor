"""Guard the token accounting against the two failure modes that inflated reports:

* counting a fork's inherited history as if the child thread consumed it, and
* billing `cached_input_tokens` twice (once inside `input_tokens`, once on top).

Run with: python3 -m unittest    (stdlib only, no test dependency)
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from codex_monitor.cli import DEFAULT_PRICE, USAGE_KEYS, cost_of, own_usage


def snap(total, last):
    """A token_count event: (total_token_usage, last_token_usage) as Codex writes them."""
    def d(v):
        return {k: 0 for k in USAGE_KEYS} | {"total_tokens": v, "input_tokens": v}
    return d(total), d(last)


def calls(usages, seed=0, resets=(), dups=()):
    """Replay per-call usages into a snapshot stream.

    `seed` is the cumulative value a fork inherits from its parent at spawn,
    `resets` marks the call index before which compaction zeroed the counter,
    `dups` re-emits that call's snapshot verbatim.
    """
    out = []
    cur = seed
    for i, u in enumerate(usages):
        if i in resets:
            cur = 0
        cur += u
        out.append(snap(cur, u))
        if i in dups:
            out.append(snap(cur, u))
    return out


def ledger(usages):
    return [{k: 0 for k in USAGE_KEYS} | {"total_tokens": u, "input_tokens": u}
            for u in usages]


def total(events):
    return own_usage(events, [])["total_tokens"]


class OwnUsage(unittest.TestCase):
    def test_fresh_thread_sums_its_calls(self):
        self.assertEqual(total(calls([10, 20, 30])), 60)

    def test_no_events_counts_nothing(self):
        self.assertEqual(total([]), 0)

    def test_fork_does_not_bill_its_parents_history(self):
        # Counter starts at the parent's 1000; only the child's own 30 belongs to it.
        self.assertEqual(total(calls([10, 20], seed=1000)), 30)

    def test_seeded_fork_that_never_called_contributes_nothing(self):
        self.assertEqual(total(calls([], seed=5000)), 0)

    def test_compaction_reset_banks_both_segments(self):
        # Counter drops to zero before the third call, so the peak before the drop
        # must be kept rather than lost with the tail.
        self.assertEqual(total(calls([100, 200, 30, 40], resets={2})), 370)

    def test_two_compactions_keep_every_segment(self):
        self.assertEqual(total(calls([100, 200, 50, 30, 20], resets={2, 3})), 400)

    def test_repeated_snapshot_is_counted_once(self):
        self.assertEqual(total(calls([10, 20], dups={0})), 30)

    def test_ledger_is_exact_and_overrides_the_snapshots(self):
        # Snapshots claiming 99999 describe calls the ledger already itemises; the
        # per-call rows are the authoritative account.
        events = [snap(99999, 99999)]
        acc = own_usage(events, ledger([7, 5]))
        self.assertEqual(acc["total_tokens"], 12)
        self.assertEqual(acc["input_tokens"], 12)


class Cost(unittest.TestCase):
    RATES = {"m": {"in": 5.0, "cached": 0.5, "out": 30.0}}

    def tok(self, **kw):
        return {k: 0 for k in USAGE_KEYS} | {"cache_write_input_tokens": 0} | kw

    def test_cached_input_is_billed_once_at_the_cache_rate(self):
        # 100 input of which 100 cached: charging the full rate on top of the
        # cache rate would return 100x this.
        self.assertAlmostEqual(cost_of(self.tok(input_tokens=100, cached_input_tokens=100),
                                      "m", self.RATES), 100 * 0.5 / 1e6)

    def test_uncached_remainder_bills_at_the_input_rate(self):
        self.assertAlmostEqual(cost_of(self.tok(input_tokens=100, cached_input_tokens=40),
                                      "m", self.RATES), (60 * 5.0 + 40 * 0.5) / 1e6)

    def test_output_bills_at_the_output_rate(self):
        self.assertAlmostEqual(cost_of(self.tok(output_tokens=10), "m", self.RATES),
                              10 * 30.0 / 1e6)

    def test_unknown_model_falls_back_to_default_price(self):
        # An unlisted model must still be priced, off DEFAULT_PRICE, not skipped.
        tok = self.tok(input_tokens=100, cached_input_tokens=40, output_tokens=10)
        want = ((100 - 40) * DEFAULT_PRICE["in"]
                + 40 * DEFAULT_PRICE["cached"]
                + 10 * DEFAULT_PRICE["out"]) / 1e6
        self.assertAlmostEqual(cost_of(tok, "unlisted", self.RATES), want)
        self.assertGreater(cost_of(tok, "unlisted", self.RATES), 0)


if __name__ == "__main__":
    unittest.main()
