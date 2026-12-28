import csv
import io
import unittest
from contextlib import redirect_stdout
from statistics import fmean

from qor.metrics import design_metrics, load_density
from qor.replay import EXAMPLES, choose, replay
from qor.train import features


class Results(unittest.TestCase):
    def test_live_decisions(self):
        for case, expected in [("known", 5.23), ("unseen", 2.28)]:
            with self.subTest(case=case), redirect_stdout(io.StringIO()):
                g, i, change = replay(case)
                self.assertEqual((g, i), ("g_relaxed", "A_shape"))
                self.assertAlmostEqual(change, expected, places=2)

    def test_timing_guard_is_not_zero(self):
        rows = {"small": {"area": 10, "wns": .019}, "safe": {"area": 15, "wns": .1}}
        self.assertEqual(choose(rows, "area", {"wns": .1}), "safe")
        self.assertEqual(choose(rows, "area", {"wns": 0}), "small")
        self.assertIsNone(choose(rows, "area", {"wns": .2}))

    def test_abstain_on_missing_or_invalid_measure(self):
        for item in [{"wl": 2}, {"wl": float("nan"), "hold": 1}, {"wl": 2, "hold": -1}]:
            self.assertIsNone(choose({"test": item}, "wl", {"hold": 0}))

    def test_no_target_or_prediction_as_input(self):
        row = {"baseline": 50, "preset": "A_shape"}
        self.assertEqual(features(row), [50, 0, 1, 0])
        self.assertEqual(features(row), features(dict(row, actual=2, direct=5, adjusted=3)))

    def test_density_results(self):
        rows = load_density()
        self.assertEqual(len(rows), 399)
        self.assertEqual(len({r["design"] for r in rows}), 20)
        for name, r2, mae in [("direct", .625, 5.61), ("baseline", .223, 8.85),
                              ("adjusted", .941, 1.88)]:
            score, error = design_metrics(rows, name)
            self.assertAlmostEqual(score, r2, places=3)
            self.assertAlmostEqual(error, mae, places=2)

    def test_constant_design_still_counts_for_mae(self):
        rows = [dict(design="flat", actual=0, x=1),
                dict(design="other", actual=1, x=1), dict(design="other", actual=2, x=2)]
        self.assertEqual(design_metrics(rows, "x"), (1, .5))

    def test_genus_scores_match_folds(self):
        with (EXAMPLES.parent / "results/genus_validation_folds.csv").open() as stream:
            folds = list(csv.DictReader(stream))
        for stage, n, r2 in [("genus_strict", 3184, .809), ("genus_reference", 2998, .856)]:
            scores = [r for r in folds if r["validation"] == "lodo" and
                      r["target"] == "wns_ns" and r["workflow"] == stage]
            self.assertEqual(len({r["designs"] for r in scores}), 31)
            self.assertEqual(sum(int(r["rows"]) for r in scores), n)
            self.assertAlmostEqual(fmean(float(r["r2"]) for r in scores), r2, places=3)
