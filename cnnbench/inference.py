"""Precision conversion and synchronized device-resident inference measurements."""
import statistics
import time

import torch
from torchvision.models.shufflenetv2 import ShuffleNetV2
from torchvision.models.vgg import VGG

from .baseline import sync
from .telemetry import gpu_energy_counter


class UnsupportedPrecision(ValueError):
    pass


def prepare_model_for_fx(model):
    """Use traceable VGG pooling for inference-only calibration and conversion."""
    if isinstance(model, VGG):
        # The training pool's 1x1 fast path avoids nondeterministic CUDA
        # backward. FX needs a leaf module and the inference result is identical.
        model.avgpool = torch.nn.AdaptiveAvgPool2d(model.avgpool.output_size)
    return model


def preserve_shufflenet_pool_rank(graph_model):
    """Keep the quantized spatial mean 4-D until the classifier flatten."""
    for node in graph_model.graph.nodes:
        if node.op != "call_method" or node.target != "mean" or len(node.args) != 2:
            continue
        if not isinstance(node.args[1], (list, tuple)) or tuple(node.args[1]) != (2, 3):
            continue
        consumers = list(node.users)
        node.kwargs = {**node.kwargs, "keepdim": True}
        with graph_model.graph.inserting_after(node):
            flattened = graph_model.graph.call_method("flatten", (node, 1))
        for consumer in consumers:
            consumer.replace_input_with(node, flattened)
        break
    else:
        raise UnsupportedPrecision("Could not identify ShuffleNetV2 spatial pooling in the quantized graph")
    graph_model.graph.lint()
    graph_model.recompile()
    return graph_model


def prepare_precision(model, precision, device, calibration=None):
    model.eval().to(device)
    if precision == "fp32":
        return model.float()
    if precision == "fp16":
        if device.type != "cuda":
            raise UnsupportedPrecision("This FP16 protocol requires CUDA")
        return model.half()
    if precision == "int8":
        engines = torch.backends.quantized.supported_engines
        engine = next((name for name in ("x86", "fbgemm", "onednn") if name in engines), None)
        if device.type != "cpu" or engine is None:
            raise UnsupportedPrecision("Static INT8 requires an x86 CPU quantization backend")
        if not calibration:
            raise ValueError("Static INT8 requires validation-only calibration inputs")
        from torch.ao.quantization import get_default_qconfig_mapping
        from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

        previous = torch.backends.quantized.engine
        try:
            torch.backends.quantized.engine = engine
            prepared = prepare_fx(prepare_model_for_fx(model.float()),
                                  get_default_qconfig_mapping(engine), (calibration[0],))
            with torch.inference_mode():
                for images in calibration:
                    prepared(images)
            converted = convert_fx(prepared)
            if isinstance(model, ShuffleNetV2):
                return preserve_shufflenet_pool_rank(converted)
            return converted
        finally:
            torch.backends.quantized.engine = previous
    if precision == "int4":
        raise UnsupportedPrecision("No validated INT4 convolution backend is configured")
    raise ValueError(f"Unknown precision: {precision}")


@torch.inference_mode()
def benchmark(model, images, *, warmups, repeats):
    if warmups < 1 or repeats < 2:
        raise ValueError("Provide at least one warmup and two timed repetitions")
    device = images.device
    for _ in range(warmups):
        model(images)
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    energy_before = gpu_energy_counter(device)
    for _ in range(repeats):
        start = time.perf_counter()
        model(images)
        sync(device)
        samples.append(time.perf_counter() - start)
    energy_after = gpu_energy_counter(device)
    energy = None
    if energy_before is not None and energy_after is not None and energy_after >= energy_before:
        energy = energy_after - energy_before
    return {
        "batch_size": len(images),
        "warmups": warmups,
        "timed_repetitions": repeats,
        "median_batch_latency_s": statistics.median(samples),
        "p95_batch_latency_s": statistics.quantiles(samples, n=100, method="inclusive")[94],
        "images_per_second": repeats * len(images) / sum(samples),
        "raw_batch_latency_s": samples,
        "peak_cuda_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                      if device.type == "cuda" else None),
        "gpu_only_energy_j": energy,
        "gpu_only_energy_per_image_j": (energy / (repeats * len(images))
                                         if energy is not None else None),
        "whole_device_energy_j": None,
    }

class HalfConv(torch.nn.Module):
    """FP16 CUDA convolution with FP32 inputs and outputs at its boundaries."""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv.half()

    def forward(self, images):
        return self.conv(images.half()).float()


def apply_mixed_precision(model, assignment, device):
    """Export an independently configured FP32/FP16 inference variant."""
    from copy import deepcopy

    layers = {name for name, layer in model.named_modules()
              if isinstance(layer, torch.nn.Conv2d)}
    if set(assignment) - layers or set(assignment.values()) - {"fp32", "fp16"}:
        raise ValueError("Mixed precision assignment must name convolution layers and precisions")
    if "fp16" in assignment.values() and device.type != "cuda":
        raise UnsupportedPrecision("Layer-specific FP16 requires CUDA")
    variant = deepcopy(model).eval().float().to(device)
    for name, precision in assignment.items():
        if precision == "fp16":
            variant.set_submodule(name, HalfConv(variant.get_submodule(name)))
    return variant


def fuse_conv_batch_norm(model):
    """Fold adjacent Conv2d/BatchNorm2d sequences for inference."""
    from copy import deepcopy

    from torch import nn
    from torch.nn.utils.fusion import fuse_conv_bn_eval

    fused = deepcopy(model).eval()
    pairs = []
    for parent, module in fused.named_modules():
        if not isinstance(module, nn.Sequential):
            continue
        children = list(module.named_children())
        for (conv_name, conv), (bn_name, bn) in zip(children, children[1:]):
            if isinstance(conv, nn.Conv2d) and isinstance(bn, nn.BatchNorm2d):
                module.add_module(conv_name, fuse_conv_bn_eval(conv, bn))
                module.add_module(bn_name, nn.Identity())
                pairs.append(f"{parent}.{conv_name}".lstrip("."))
    return fused, pairs
