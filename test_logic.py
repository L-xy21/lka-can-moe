"""Small in-memory checks. No vehicle files or estimator fitting required."""
import unittest
import numpy as np
import pandas as pd
from features import ARRAYS, INPUTS, change, features, split_ids
from models import combine, view, standardize


class TestLogic(unittest.TestCase):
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
