"""Focused standard-format checks; uses gguf's independent reference quantizer."""
import unittest
import numpy as np
import gguf
from export_minilm_gguf import pack_q8, verified_sources
from pathlib import Path
import tempfile

class MiniLmExportTests(unittest.TestCase):
    def test_standard_q8_reference_bytes(self):
        rng = np.random.default_rng(178)
        values = rng.normal(size=(4096,384)).astype(np.float32)
        values[0] = 0
        expected = gguf.quants.quantize(values,gguf.GGMLQuantizationType.Q8_0)
        np.testing.assert_array_equal(pack_q8(values),expected)
    def test_halfway_away_and_zero(self):
        v = np.zeros((1,32),np.float32); v[0,:5] = [127,.5,-.5,1.5,-1.5]
        b = pack_q8(v).reshape(-1)
        self.assertEqual(bytes(b[:2]),b'\x00\x3c')
        self.assertEqual(list(b[2:7].view(np.int8)),[127,1,-1,2,-2])
        self.assertFalse(np.any(pack_q8(np.zeros((2,32),np.float32))))
    def test_ggml_reciprocal_before_rounding(self):
        # Frozen real position-embedding block 1806: division differs at a half tie.
        bits=[3176202240,1016963072,3142631424,1016930304,1025671168,1024499712,3174989824,3158007808,3174572032,3160522752,1005912064,3153920000,3173711872,3138625536,3161432064,3165388800,3162914816,3159916544,1024565248,1028767744,3164528640,3158228992,3137552384,3156525056,3147399168,3163914240,3168722944,994754560,1000357888,3167862784,3163463680,3170508800]
        v=np.array(bits,dtype=np.uint32).view(np.float32).reshape(1,32)
        np.testing.assert_array_equal(pack_q8(v),gguf.quants.quantize(v,gguf.GGMLQuantizationType.Q8_0))
    def test_unverified_nonempty_source_fails(self):
        with tempfile.TemporaryDirectory() as d:
            (Path(d)/'model.safetensors').write_bytes(b'cached-but-wrong')
            with self.assertRaisesRegex(ValueError,'length/SHA256 mismatch'):
                verified_sources(Path(d))

if __name__ == '__main__': unittest.main()
