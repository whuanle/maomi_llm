import unittest
from metrics import edit_distance, ocr_scores, classification_scores, percentiles, decision_scores
from inventory import cache_formula
from download import safe_path, selected
from pathlib import Path


class MetricTests(unittest.TestCase):
    def test_unicode_edit_distance_and_insertions(self):
        self.assertEqual(edit_distance("猫咪", "猫猫咪!"), 2)
        self.assertEqual(edit_distance("", "abc"), 3)
        self.assertEqual(edit_distance("kitten", "sitting"), 3)

    def test_cer_is_corpus_weighted_and_not_clipped(self):
        score = ocr_scores([("a", "xyz"), ("123456789", "123456789")])
        self.assertEqual(score["cer"], .3)
        self.assertEqual(ocr_scores([("a", "xyz")])["cer"], 3)
        self.assertEqual(ocr_scores([("a b", "ab")])["nonWhitespaceCer"], 0)
        self.assertEqual(ocr_scores([])["cer"], None)

    def test_invalid_predictions_count_as_errors(self):
        score = classification_scores(["a", "b"], ["a", None], ["a", "b"])
        self.assertEqual(score["accuracy"], .5)
        self.assertEqual(score["macroF1"], .5)

    def test_percentiles_nearest_rank(self):
        self.assertEqual(percentiles([4, 1, 3, 2]), {"p50Ms": 2, "p95Ms": 4, "p99Ms": 4})

    def test_decision_failures_and_invalid_probabilities_remain_visible(self):
        rows = [{"kind": "noul", "truth": True}, {"kind": "noul", "truth": False}, {"kind": "score", "truth": 2}]
        scores = decision_scores(rows, [{"noul": .8}, {"noul": float("nan")}, {"score": 1.5}])
        self.assertEqual(scores["noul"]["accuracy"], .5)
        self.assertEqual(scores["noul"]["valid"], 1)
        self.assertAlmostEqual(scores["noul"]["brierOnValid"], .04)
        self.assertEqual(scores["score"]["maeOnValid"], .5)

    def test_cache_is_payload_and_hybrid_layers_are_not_all_full_attention(self):
        marian = cache_formula({"is_encoder_decoder": True, "decoder_layers": 6, "d_model": 512}, "translation")
        self.assertEqual(marian["decoderSelfBytesPerOutputTokenF32"], 24576)
        hybrid = cache_formula({"text_config": {"num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2, "hidden_size": 512,
                                               "layer_types": ["linear_attention", "full_attention", "linear_attention", "full_attention"]}}, "ocr")
        self.assertEqual(hybrid["fullAttentionLayers"], 2)
        self.assertEqual(hybrid["fullAttentionKvBytesPerTokenF32"], 2048)

    def test_paths_and_complete_assets(self):
        for relative in ("../escape", "C:/escape", "a/../../escape", "foo\\bar", "/escape"):
            with self.assertRaises(ValueError):
                safe_path(Path.cwd(), relative)
        self.assertTrue(selected("1_Pooling/config.json", {}))
        self.assertTrue(selected("modeling.py", {}))
        self.assertFalse(selected("lora/adapter_model.safetensors", {}))


if __name__ == "__main__":
    unittest.main()
