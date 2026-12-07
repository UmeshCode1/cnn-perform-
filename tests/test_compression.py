import unittest

import torch

from cnnbench.compression import materialize_masks, prune_mobilenet
from cnnbench.registry import model_for


class CompressionTests(unittest.TestCase):
    def test_pruned_variants_run_and_preserve_source(self):
        torch.set_num_threads(1)
        source = model_for("mobilenet_v2", 10).eval()
        input_batch = torch.randn(2, 3, 32, 32)
        original_parameters = sum(p.numel() for p in source.parameters())
        for method in ("structured", "unstructured"):
            for fraction in (0.1, 0.2, 0.3, 0.4):
                with self.subTest(method=method, fraction=fraction):
                    variant, masks, achieved = prune_mobilenet(source, method, fraction)
                    self.assertAlmostEqual(achieved, fraction, places=2)
                    with torch.no_grad():
                        before_export = variant(input_batch)
                        self.assertEqual(before_export.shape, (2, 10))
                        materialize_masks(masks)
                        torch.testing.assert_close(variant(input_batch), before_export)
                    if method == "structured":
                        self.assertLess(sum(p.numel() for p in variant.parameters()),
                                        original_parameters)
        self.assertEqual(sum(p.numel() for p in source.parameters()), original_parameters)
