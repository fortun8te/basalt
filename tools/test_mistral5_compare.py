import unittest

import numpy as np

from mistral5_compare import compare


class CompareTest(unittest.TestCase):
    def test_shift_and_disagreement(self):
        ref = np.array([[10., 9.], [1., 2.]])
        self.assertAlmostEqual(compare(ref, ref + 1000)["mean_kl"], 0.)
        result = compare(ref, np.array([[2., 4.], [1., 2.]]))
        self.assertEqual(result["top1_matches"], 1)
        self.assertEqual(result["mismatches"], [dict(row=0, expected=0, got=1, reference_margin=1.)])
        self.assertGreater(result["mean_kl"], 0.)

    def test_invalid(self):
        for bad in (np.zeros((2, 1)), np.array([[np.nan]]), np.array([[np.inf]])):
            with self.assertRaises(ValueError):
                compare(np.zeros((1, 1)), bad)
