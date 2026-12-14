"""Run with python -m unittest discover -s tools/model-export -p test_hunyuan_gguf.py."""
import unittest

import gguf
import numpy as np

from export_hunyuan_gguf import expand, q4_k, q6_k, q8_0, matrix_type


class HunyuanQuantTest(unittest.TestCase):
    def test_bf16_extension(self):
        bits = np.arange(65536, dtype=np.uint16)
        np.testing.assert_array_equal(expand(bits).view(np.uint32), bits.astype(np.uint32) << 16)

    def test_q4_layout(self):
        # Exact 1/64 and 1/32 bases. All six bits of each scale and minimum
        # occur at every group position. Adjacent nibble streams differ.
        sc = np.array([3, 18, 35, 63, 7, 29, 44, 62], dtype=np.float32)
        mn = np.array([5, 2, 63, 16, 33, 50, 0, 27], dtype=np.float32)
        sc = np.stack([np.roll(sc, i % 8) for i in range(64)])
        mn = np.stack([np.roll(mn, i % 8) for i in range(64)])
        codes = np.arange(32)[None, None, :] + np.arange(8)[None, :, None]
        source = ((codes % 16).astype(np.float32) * (sc / 64)[:, :, None] - (mn / 32)[:, :, None])
        self.roundtrip(source.reshape(8, 2048))

    def test_q6_layout(self):
        # Each 256-value block uses every possible code and a known Half base.
        scales = np.array([1, 3, 5, 7, 9, 11, 13, 127, 0, 33, 64, 80, 2, 4, 6, 8], dtype=np.float32)
        codes = np.arange(64).reshape(4, 16) - 32
        codes[:, 0] = -32
        codes[:, 1] = 31
        source = np.tile(codes, (4, 1)).astype(np.float32) * (scales / 128)[:, None]
        x = np.vstack([source, -source * 0, source * (2 ** -14)]).reshape(3, 256)
        packed = q6_k(x)
        self.assertEqual(packed.shape, (3, 210))
        decoded = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q6_K)
        np.testing.assert_array_equal(x, decoded)

    def test_tiny_q8(self):
        x = np.full((1, 64), np.float32(1e-39))
        x[0, 32:] = 127
        with np.errstate(over="raise", invalid="raise"):
            decoded = gguf.quants.dequantize(q8_0(x), gguf.GGMLQuantizationType.Q8_0)
        np.testing.assert_array_equal(decoded[0, :32], 0)
        np.testing.assert_array_equal(decoded[0, 32:], 127)

    def test_mixed_layout(self):
        for suffix in ("lm_head", "model.embed_tokens", "a.qkv_proj", "a.in_proj_qkv", "a.v_proj", "a.down_proj"):
            self.assertEqual(matrix_type("Q4_K_M", suffix + ".weight"), gguf.GGMLQuantizationType.Q6_K)
        for suffix in ("a.q_proj", "a.k_proj", "a.gate_up_proj", "a.o_proj"):
            self.assertEqual(matrix_type("Q4_K_M", suffix + ".weight"), gguf.GGMLQuantizationType.Q4_K)

    def test_zero_and_one_sided(self):
        rows = np.zeros((3, 6144), dtype=np.float32)
        # Make the block bases exactly representable in Half.
        rows[1] = 15 * 63 / 64
        rows[2] = -15 * 63 / 64
        self.roundtrip(rows)

    def roundtrip(self, source):
        packed = q4_k(source)
        self.assertEqual(packed.shape, (source.shape[0], source.shape[1] // 256 * 144))
        restored = gguf.quants.dequantize(packed, gguf.GGMLQuantizationType.Q4_K)
        np.testing.assert_array_equal(restored, source)


if __name__ == "__main__":
    unittest.main()
