import csv
import io
import unittest
from contextlib import redirect_stdout
from statistics import fmean

from qor.metrics import design_metrics, load_density
from qor.replay import EXAMPLES, choose, replay
from qor.train import features
from tools import scorecards


class Results(unittest.TestCase):
    def test_published_tables_match_metrics(self):
        self.assertEqual(len({r[0] for r in scorecards.GENUS}), 13)
        self.assertEqual(len(scorecards.INNOVUS), 15)
        table = scorecards.ROOT / "docs/scorecards.md"
        self.assertEqual(table.read_text(encoding="utf-8").strip(), scorecards.render().strip())

    def test_genus_research_coverage(self):
        data = scorecards.read("genus_research_folds.csv")
        for target, method, *_ in scorecards.GENUS:
            rows = [r for r in data if r["target"] == target and r["method"] == method]
            matched = target in {"total_power_w", "internal_power_w", "switching_power_w"}
            expected = 2739 if matched else 2998
            with self.subTest(target=target):
                for protocol in ("design_groupcv", "lodo"):
                    folds = [r for r in rows if r["validation"] == protocol]
                    self.assertEqual(sum(int(r["rows"]) for r in folds), expected)
                    held = [d for r in folds for d in r["held_out_design"].split(",")]
                    self.assertEqual(len(held), 30 if matched else 31)
                    self.assertEqual(len(held), len(set(held)))
                n = scorecards.summarize(data, target, method)[3]
                self.assertEqual(n, 16 if target == "sequential_instances" else len(held))

    def test_timing_decisions_use_the_same_folds(self):
        data = scorecards.read("genus_research_folds.csv")
        coverage = None
        for method, false_passes in [("direct_saved_catboost", 50), ("direct_with_reference_input", 49),
                                     ("change_from_reference", 35), ("repeat_reference_wns", 565)]:
            rows = [r for r in data if r["target"] == "wns_ns" and r["validation"] == "lodo"
                    and r["method"] == method]
            counts = {r["held_out_design"]: (r["rows"], r["failing_rows"]) for r in rows}
            if coverage is None:
                coverage = counts
            self.assertEqual(counts, coverage)
            self.assertEqual(sum(int(r["failing_rows"]) for r in rows), 1204)
            self.assertEqual(sum(int(r["false_pass"]) for r in rows), false_passes)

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
