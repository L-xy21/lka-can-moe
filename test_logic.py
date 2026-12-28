"""Small in-memory checks. No vehicle files or estimator fitting required."""
import unittest
import numpy as np
import pandas as pd
from features import record_keys, ARRAYS, INPUTS, change, features, split_ids
from models import combine, view, standardize


from background import sequence, CHANNELS
from report_stats import describe, cm, exclusion, blend_sweep, choose_blend
from tune import tree_inputs, search_view
from reproduce import log_split


class TestLogic(unittest.TestCase):
    def test_independent_check(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from lane_check import audit_split
        with TemporaryDirectory(dir=Path.cwd()) as tmp:
            record = Path(tmp)/"record1"
            record.mkdir()
            (record/"can_0000.csv").write_text(
                "op_left_laneline,op_right_laneline,LKA_error\n-1.5,2,0.25\n", encoding="utf8")
            self.assertEqual(audit_split(Path(tmp)), dict(eligible=1, matching=1,
                                                          comparable_rows=1, unequal_rows=0))

    def test_group_order(self):
        np.testing.assert_array_equal(np.unique(record_keys([1, 2, 10])),
                                      ["record1", "record10", "record2"])

    def test_search_features(self):
        h = np.arange(85).reshape(1, 85)
        x = np.arange(27).reshape(1, 27)
        table = tree_inputs(dict(h=h, x=x))
        self.assertEqual([t.shape[1] for t in table.values()], [7, 33, 85, 31, 25])
        self.assertEqual(table["rich"][0, 7], sum(range(7, 11)))
        self.assertEqual(table["relative"][0, -1], 24)
        v = search_view(h)[0]
        np.testing.assert_array_equal(sorted(v), np.arange(85))
        np.testing.assert_array_equal(sorted(v[6:70]), np.arange(7, 71))

    def test_gate_grid(self):
        rows = list(blend_sweep([0, 1], [.1, .5], [.1, .5]))
        self.assertEqual(len(rows), 891)
        row = choose_blend(rows)
        self.assertEqual(row["threshold"], .5)
        self.assertEqual(row["tp"], 1)
        self.assertEqual(row["fp"], 0)

    def test_report(self):
        d = dict(label=np.array([0, 1, 0, 1]), record=np.array([1, 1, 2, 2]),
                 rows=[1, 2, 3, 4], files=5)
        self.assertEqual(describe(d)["excluded"], 1)
        self.assertEqual(describe(d)["single"], 1)
        p = dict(fixed=[0, 0, 0, 1], gate=[0, 1, 1, 1])
        out = exclusion(d, p)
        self.assertEqual(out["remaining"], 2)
        self.assertEqual(out["fixed"], cm([0, 1], [0, 1]))
        self.assertEqual(out["gate"]["fp"], 1)
        scores = {k:np.array([.56, .5]) for k in ("fixed","gate","reselect")}
        log = []
        log_split(log, "fold", 1, d, np.array([0,1]), scores, {"local":(1,4)})
        self.assertEqual(log[0]["selected"], "path+control")
        self.assertEqual(log[0]["fixed_fp"], 1)
        self.assertEqual(log[0]["gate_fn"], 1)

    def test_sequence_filter(self):
        x = pd.DataFrame({k: np.arange(32)*.01 for k in ["Time", *CHANNELS]})
        self.assertIsNone(sequence(x.iloc[:31]))
        self.assertEqual(sequence(x).shape, (8,64))
        x.loc[31, "Time"] = 1
        self.assertIsNone(sequence(x))

    def test_one_window(self):
        self.assertNotIn("LKA_error", INPUTS)
        self.assertNotIn("op_left_laneline", INPUTS)
        self.assertNotIn("op_right_laneline", INPUTS)
        row = {name: 0.5 for name in INPUTS}
        for k in ARRAYS:
            row[k] = str(list(range(33)))
        h, x, g, lr = features(pd.DataFrame([row]))
        self.assertTrue(np.isnan(g).all())
        self.assertEqual(lr.shape, (32,))
        self.assertTrue(np.allclose(x[23:25], 8))
        data = dict(h=h[None, :], x=x[None, :])
        for dim in (13, 19, 27, 61, 85):
            self.assertEqual(view(data, dim)[0].shape, (1, dim))

    def test_gates(self):
        self.assertAlmostEqual(change(np.arange(12.)), 10)
        z = standardize(np.array([[0., 0.], [2., 2.]]), np.array([[np.nan, np.nan], [8., 8.]]))
        p, w = combine(np.array([[.25, .75], [.25, .75]]), z[2:], np.array([.9, .6]))
        self.assertAlmostEqual(w[0], .6)
        self.assertAlmostEqual(p[0], .45)
        self.assertTrue((z[-1] == 3).all() and w[1] > w[0])

    def test_groups(self):
        group = np.repeat(np.arange(10), 2)
        data = dict(record=group, label=np.tile([0, 1], 10),
                    start=group * 900 + (group >= 5), day=group // 5)
        folds, blocks = split_ids(data)
        self.assertEqual(len(set(folds)), 5)
        self.assertEqual(len(set(blocks)), 2)
        self.assertTrue(np.array_equal(folds[::2], folds[1::2]))


if __name__ == "__main__":
    unittest.main()
