import unittest

import torch
from torchvision.models.vgg import VGG

from cnnbench.compression import materialize_masks, prune_mobilenet, prune_registered_channels
from cnnbench.inference import prepare_precision
from cnnbench.registry import model_for
from cnnbench.registry import VGGAdaptivePool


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

    def test_shufflenet_pruning_preserves_branch_output_widths(self):
        torch.set_num_threads(1)
        arch = "shufflenet_v2_x1_0"
        source = model_for(arch, 10).eval()
        variant, _, achieved = prune_registered_channels(source, arch, 0.3)
        self.assertAlmostEqual(achieved, 0.3, places=2)
        for source_block, block in zip(source.stage2[:2], variant.stage2[:2]):
            expand, norm, _, depthwise, depthwise_norm, project = block.branch2[:6]
            self.assertLess(expand.out_channels, source_block.branch2[0].out_channels)
            self.assertEqual(project.out_channels, source_block.branch2[5].out_channels)
            self.assertEqual(
                (norm.num_features, depthwise.groups, depthwise_norm.num_features, project.in_channels),
                (expand.out_channels,) * 4,
            )
        with torch.inference_mode():
            self.assertEqual(variant(torch.zeros(2, 3, 32, 32)).shape, (2, 10))

    def test_efficientnet_pruning_couples_squeeze_excitation_gate(self):
        torch.set_num_threads(1)
        arch = "efficientnet_b0"
        source = model_for(arch, 10).eval()
        variant, _, achieved = prune_registered_channels(source, arch, 0.5)
        self.assertAlmostEqual(achieved, 0.5)
        expand, depthwise, gate, project = variant.features[2][0].block
        width = expand[0].out_channels
        self.assertEqual((depthwise[0].groups, gate.fc1.in_channels, gate.fc2.out_channels,
                          gate.fc2.bias.numel(), project[0].in_channels), (width,) * 5)
        self.assertEqual(project[0].out_channels, source.features[2][0].block[-1][0].out_channels)
        with torch.inference_mode():
            self.assertEqual(variant(torch.zeros(2, 3, 32, 32)).shape, (2, 10))

    def test_shufflenet_quantized_pool_can_feed_linear_classifier(self):
        if not {"x86", "fbgemm", "onednn"}.intersection(torch.backends.quantized.supported_engines):
            self.skipTest("Static INT8 backend unavailable")
        torch.set_num_threads(1)
        arch = "shufflenet_v2_x1_0"
        source = model_for(arch, 10).eval()
        variant, _, _ = prune_registered_channels(source, arch, 0.3)
        images = torch.randn(2, 3, 32, 32)
        converted = prepare_precision(variant, "int8", torch.device("cpu"), [images])
        with torch.inference_mode():
            self.assertEqual(converted(images).shape, (2, 10))

    def test_vgg_pruning_preserves_classifier_input(self):
        layers = torch.nn
        source = layers.Sequential()
        source.add_module("features", layers.Sequential(
            layers.Conv2d(3, 8, 3, padding=1), layers.ReLU(),
            layers.Conv2d(8, 12, 3, padding=1), layers.ReLU(),
            layers.Conv2d(12, 16, 3, padding=1),
        ))
        source.add_module("classifier", layers.Sequential(
            layers.AdaptiveAvgPool2d(1), layers.Flatten(), layers.Linear(16, 10),
        ))
        variant, _, achieved = prune_registered_channels(source, "vgg16", 0.5)
        self.assertEqual(achieved, 0.5)
        self.assertEqual(variant.features[0].bias.numel(), 4)
        self.assertEqual(variant.features[2].in_channels, 4)
        self.assertEqual(variant.features[4].in_channels, 6)
        self.assertEqual(variant.features[4].out_channels, 16)
        with torch.inference_mode():
            self.assertEqual(variant(torch.zeros(1, 3, 32, 32)).shape, (1, 10))

    def test_vgg_pool_supports_inference_fx_conversion(self):
        if not {"x86", "fbgemm", "onednn"}.intersection(torch.backends.quantized.supported_engines):
            self.skipTest("Static INT8 backend unavailable")
        torch.set_num_threads(1)
        layers = torch.nn
        model = VGG.__new__(VGG)
        layers.Module.__init__(model)
        model.features = layers.Sequential(layers.Conv2d(3, 2, 1), layers.AdaptiveAvgPool2d(1))
        model.avgpool = VGGAdaptivePool((7, 7))
        model.classifier = layers.Linear(2 * 7 * 7, 10)
        images = torch.randn(2, 3, 32, 32)
        finalized = prepare_precision(model, "int8", torch.device("cpu"), [images])
        with torch.inference_mode():
            self.assertEqual(finalized(images).shape, (2, 10))
