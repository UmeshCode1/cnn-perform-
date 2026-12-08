"""Magnitude pruning primitives for the MobileNetV2 compression matrix."""
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite

import torch
from torch import nn
from torch.nn.utils import prune
from torchvision.models.efficientnet import MBConv
from torchvision.models.mobilenetv2 import InvertedResidual, MobileNetV2
from torchvision.models.shufflenetv2 import InvertedResidual as ShuffleBlock


STRUCTURED_ARCHITECTURES = ("mobilenet_v2", "simple_cnn", "resnet18", "shufflenet_v2_x1_0",
                            "efficientnet_b0", "vgg16")


def unstructured(model, fraction):
    """Keep masks attached during fine-tuning and materialize them for export."""
    eligible = [(m, "weight") for m in model.modules()
                if isinstance(m, (nn.Conv2d, nn.Linear))]
    prune.global_unstructured(eligible, pruning_method=prune.L1Unstructured, amount=fraction)
    kept = sum(int(m.weight_mask.sum().item()) for m, _ in eligible)
    total = sum(m.weight_mask.numel() for m, _ in eligible)
    return eligible, 1 - kept / total


def materialize_masks(eligible):
    for module, parameter in eligible:
        prune.remove(module, parameter)


def narrow_conv(conv, keep, axis):
    weights = conv.weight.index_select(axis, keep)
    depthwise = conv.groups == conv.in_channels == conv.out_channels
    if depthwise:
        conv.in_channels = conv.out_channels = conv.groups = len(keep)
    elif axis == 0:
        conv.out_channels = len(keep)
    else:
        conv.in_channels = len(keep)
    conv.weight = nn.Parameter(weights.detach().clone(), requires_grad=conv.weight.requires_grad)
    if axis == 0 and conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.index_select(0, keep).detach().clone(),
                                 requires_grad=conv.bias.requires_grad)


def narrow_batch_norm(norm, keep):
    norm.num_features = len(keep)
    for name in ("weight", "bias"):
        parameter = getattr(norm, name)
        setattr(norm, name, nn.Parameter(parameter.index_select(0, keep).detach().clone(),
                                         requires_grad=parameter.requires_grad))
    norm.running_mean = norm.running_mean.index_select(0, keep)
    norm.running_var = norm.running_var.index_select(0, keep)


def valid_fraction(fraction):
    return isfinite(fraction) and 0 <= fraction < 1


def structured(model, fraction):
    """Remove coupled expansion channels inside inverted residual blocks."""
    removed, eligible = 0, 0
    blocks = {f"features.{index}": block for index, block in enumerate(model.features)
              if isinstance(block, InvertedResidual) and len(block.conv) == 4}
    adaptive = isinstance(fraction, Mapping)
    if adaptive and (set(fraction) - blocks.keys()
                     or not all(valid_fraction(value) for value in fraction.values())):
        raise ValueError("Invalid expansion block or pruning fraction in layer plan")
    per_block = {}
    for name, block in blocks.items():
        target = fraction.get(name, 0) if adaptive else fraction
        expand, depthwise, project, _ = block.conv
        channels = expand[0].out_channels
        count = min(round(channels * target), channels - 1)
        score = expand[0].weight.detach().abs().flatten(1).sum(dim=1)
        keep = score.argsort(descending=True, stable=True)[:channels - count].sort().values
        narrow_conv(expand[0], keep, axis=0)
        narrow_batch_norm(expand[1], keep)
        narrow_conv(depthwise[0], keep, axis=0)
        narrow_batch_norm(depthwise[1], keep)
        narrow_conv(project, keep, axis=1)
        per_block[name] = dict(target_fraction=target, original_channels=channels,
                               retained_channels=len(keep), achieved_fraction=count / channels)
        removed += count
        eligible += channels
    if not eligible:
        raise ValueError("No eligible MobileNetV2 expansion channels")
    return removed / eligible, per_block


def prune_mobilenet(model, method, fraction):
    """Return an independent trainable variant, its masks and realized pruning fraction."""
    if not isinstance(model, MobileNetV2):
        raise TypeError("Expected a torchvision MobileNetV2")
    if method not in {"structured", "unstructured"} or not valid_fraction(fraction):
        raise ValueError("Invalid pruning method or pruning fraction")
    variant = deepcopy(model)
    if method == "structured":
        achieved, _ = structured(variant, fraction)
        return variant, [], achieved
    masks, achieved_fraction = unstructured(variant, fraction)
    return variant, masks, achieved_fraction


def apply_channel_plan(model, fractions):
    """Apply individually selected eligible expansion-block ratios and report retention."""
    if not isinstance(model, MobileNetV2):
        raise TypeError("Expected a torchvision MobileNetV2")
    variant = deepcopy(model)
    achieved, per_block = structured(variant, fractions)
    return variant, {"achieved_fraction": achieved, "blocks": per_block}


def registered_channel_groups(model, architecture):
    if architecture == "simple_cnn":
        return {"0": (model[0], model[1], model[4]), "4": (model[4], model[5], model[9])}
    if architecture == "resnet18":
        from torchvision.models.resnet import BasicBlock
        return {name: (m.conv1, m.bn1, m.conv2) for name, m in model.named_modules()
                if isinstance(m, BasicBlock)}
    if architecture == "shufflenet_v2_x1_0":
        # Narrow the hidden branch only. Branch output widths still match
        # the split, concatenation, and channel shuffle in the block.
        return {name: (branch[0], branch[1], branch[5], branch[3], branch[4])
                for name, block in model.named_modules() if isinstance(block, ShuffleBlock)
                for branch in (block.branch2,)}
    if architecture == "efficientnet_b0":
        # An expanded MBConv has a private width shared by depthwise
        # convolution and the squeeze-excitation gate.
        return {name: (expand[0], expand[1], project[0], depthwise[0], depthwise[1], gate)
                for name, block in model.named_modules()
                if isinstance(block, MBConv) and len(block.block) == 4
                for expand, depthwise, gate, project in (tuple(block.block),)}
    if architecture == "vgg16":
        # Keep the final feature width fixed for the existing classifier.
        convolutions = [(name, layer) for name, layer in model.features.named_children()
                        if isinstance(layer, nn.Conv2d)]
        return {f"features.{name}": (layer, None, consumer)
                for (name, layer), (_, consumer) in zip(convolutions, convolutions[1:])}
    raise ValueError(f"No registered channel groups for {architecture}")


def prune_registered_channels(model, architecture, fraction):
    """Narrow internal channels while preserving registered residual interfaces."""
    if architecture == "mobilenet_v2":
        return prune_mobilenet(model, "structured", fraction)
    variant = deepcopy(model)
    groups = registered_channel_groups(variant, architecture)
    adaptive = isinstance(fraction, Mapping)
    if adaptive:
        if set(fraction) - groups.keys() or not all(valid_fraction(value) for value in fraction.values()):
            raise ValueError("Invalid channel pruning assignment")
    elif not valid_fraction(fraction):
        raise ValueError("Invalid pruning fraction")
    original, removed = 0, 0
    for name, (producer, norm, consumer, *depthwise_path) in groups.items():
        width = producer.out_channels
        target = fraction.get(name, 0) if adaptive else fraction
        count = min(round(width * target), width - 1)
        score = producer.weight.detach().abs().flatten(1).sum(dim=1)
        keep = score.argsort(descending=True, stable=True)[:width-count].sort().values
        narrow_conv(producer, keep, axis=0)
        if norm is not None:
            narrow_batch_norm(norm, keep)
        if depthwise_path:
            depthwise, depthwise_norm, *gates = depthwise_path
            narrow_conv(depthwise, keep, axis=0)
            narrow_batch_norm(depthwise_norm, keep)
            for gate in gates:
                narrow_conv(gate.fc1, keep, axis=1)
                narrow_conv(gate.fc2, keep, axis=0)
        if isinstance(consumer, nn.Linear):
            consumer.in_features = len(keep)
            consumer.weight = nn.Parameter(consumer.weight.detach().index_select(1, keep).clone(),
                                           requires_grad=consumer.weight.requires_grad)
        else:
            narrow_conv(consumer, keep, axis=1)
        original += width
        removed += count
    if not original:
        raise ValueError("No eligible channels in the registered architecture")
    return variant, [], removed / original
