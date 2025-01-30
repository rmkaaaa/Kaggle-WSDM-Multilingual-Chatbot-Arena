import unittest

import numpy as np
import pandas as pd
import train as t


class PairTests(unittest.TestCase):
    def test_groups(self):
        df = pd.DataFrame({"prompt": ["One ", "one", "Two", "Three", "four"]})
        fit, val = t.split_pairs(df)
        self.assertEqual(0 in fit, 1 in fit)

    def test_bad_label(self):
        df = pd.DataFrame(dict(prompt=["q"], response_a=["a"], response_b=["b"], winner=["tie"]))
        with self.assertRaises(ValueError):
            t.validate(df)

    def test_empty(self):
        x = t.features(pd.Series(["тест", "问"]), pd.Series(["", "答"]))
        self.assertTrue(np.isfinite(x).all().all())

    def test_swap(self):
        df = pd.DataFrame(dict(prompt=["q"], response_a=["a"], response_b=["b b"]))
        other = df.rename(columns={"response_a": "response_b", "response_b": "response_a"})
        np.testing.assert_allclose(t.compare(df), -t.compare(other))

    def test_labels(self):
        x, y = t.mirrored(pd.DataFrame({"x": [1, 2]}), np.array([1, 1]))
        self.assertEqual(y.sum(), len(x) / 2)

    def test_probability(self):
        x = pd.DataFrame({"x": [1, -2, 0]})
        model = t.linear().fit(x, [1, 0, 0])
        np.testing.assert_allclose(t.predict(model, x) + t.predict(model, -x), 1)

    def test_submission(self):
        result = pd.read_csv("submission.csv")
        self.assertTrue(result.id.equals(pd.read_csv(t.DATA / "sample_submission.csv").id))
        self.assertTrue(result.winner.isin(["model_a", "model_b"]).all())
