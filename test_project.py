import unittest

import numpy as np
import pandas as pd
import train as t


class PairTests(unittest.TestCase):
    def test_groups(self):
        df = pd.DataFrame({"prompt": ["One ", "one", "Two", "Three", "four"]})
        fit, val = t.split_pairs(df)
        self.assertEqual(0 in fit, 1 in fit)
