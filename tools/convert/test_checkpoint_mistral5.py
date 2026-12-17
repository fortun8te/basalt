"""Small malformed checkpoints must fail before staging a Nano pack."""
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint_mistral5 as M  # noqa: E402


class NanoTest(unittest.TestCase):
    def test_scales(self):
        for value in (0, -1, 1.5, np.inf, np.nan):
            with self.subTest(value=value), self.assertRaises(M.S.ConvertError):
                M.mxfp8_scaled(np.ones((1, 128)), np.full((1, 4), value))
        packed = M.mxfp8_scaled(np.ones((1, 128)), np.full((1, 4), 2))
        self.assertEqual(packed, bytes([128] * 4 + [0x30] * 128))

    def test_middle_expert(self):
        g = SimpleNamespace(latent=32, ff_exp=32, moe=[2], mtp=False, n_expert=3)
        ck = M.Checkpoint.__new__(M.Checkpoint)
        ck.t = {f"layers.2.experts.{e}.{role}.{suffix}": ("shard", 0, "U8", [32, cols], 32 * cols)
                for e in range(3) for role in ("w1", "w2") for suffix, cols in (("weight", 16), ("weight_scale", 1))}
        self.assertEqual(M.Experts(ck, g).total, 3 * 2 * 32 * 17)
        key = "layers.2.experts.1.w2.weight_scale"
        ck.t[key] = (*ck.t[key][:-1], 31)
        with self.assertRaisesRegex(M.S.ConvertError, "31 bytes"):
            M.Experts(ck, g)
        del ck.t[key]
        with self.assertRaisesRegex(M.S.ConvertError, "missing tensor"):
            M.Experts(ck, g)
