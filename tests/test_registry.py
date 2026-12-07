import unittest

import torch

from cnnbench.manifest import ARCHITECTURES, compression, primary
from cnnbench.registry import CLASSES, model_for, stratified_indices


class RegistryTests(unittest.TestCase):
    def test_manifest(self):
        self.assertEqual(len({tuple(r.items()) for r in primary()}), 480)
        self.assertEqual(len({tuple(r.items()) for r in compression()}), 32)
        self.assertEqual({r["dataset"] for r in primary()}, CLASSES.keys())

    def test_partitions(self):
        labels = [0] * 80 + [1] * 20
        first = stratified_indices(labels, test_fraction=0.2)
        self.assertEqual(first, stratified_indices(labels, test_fraction=0.2))
        self.assertEqual(tuple(map(len, first)), (70, 10, 20))
        self.assertEqual(sorted(sum(first, [])), list(range(100)))

    def test_classifiers(self):
        torch.set_num_threads(1)
        with torch.inference_mode():
            for name in ARCHITECTURES:
                with self.subTest(name=name):
                    model = model_for(name, 8).eval()
                    self.assertEqual(model(torch.zeros(1, 3, 32, 32)).shape, (1, 8))
                    del model
