"""Layer-wise statistics and validation-only zero-ablation sensitivity."""
import torch
from torch import nn

from .baseline import epoch_pass


def tensor_statistics(value):
    value = value.detach().float()
    return {
        "elements": value.numel(),
        "mean": value.mean().item(),
        "rms": value.square().mean().sqrt().item(),
        "zero_fraction": (value == 0).float().mean().item(),
        "max_absolute": value.abs().max().item(),
    }


@torch.inference_mode()
def layer_sensitivity(model, validation_loader, device):
    """Measure the change from the reference when one layer is zeroed at a time."""
    model.eval()
    layers = [(name, module) for name, module in model.named_modules()
              if isinstance(module, (nn.Conv2d, nn.Linear))]
    loss = nn.CrossEntropyLoss()
    reference = epoch_pass(model, validation_loader, device, loss)
    sample, _ = next(iter(validation_loader))
    activation_statistics = {}
    handles = [
        module.register_forward_hook(
            lambda _module, _inputs, output, layer=name:
                activation_statistics.update({layer: tensor_statistics(output)}))
        for name, module in layers
    ]
    try:
        model(sample.to(device))
    finally:
        for handle in handles:
            handle.remove()

    results = []
    for name, module in layers:
        weights = module.weight.detach().clone()
        try:
            module.weight.zero_()
            weight_ablated = epoch_pass(model, validation_loader, device, loss)
        finally:
            module.weight.copy_(weights)
        handle = module.register_forward_hook(
            lambda _module, _inputs, output: torch.zeros_like(output))
        try:
            activation_ablated = epoch_pass(model, validation_loader, device, loss)
        finally:
            handle.remove()
        results.append({
            "layer": name,
            "weights": tensor_statistics(weights),
            "first_validation_batch_activation": activation_statistics[name],
            "weight_ablation_accuracy_delta": weight_ablated["accuracy"] - reference["accuracy"],
            "activation_ablation_accuracy_delta": activation_ablated["accuracy"] - reference["accuracy"],
        })
    return {"validation_reference": reference, "layers": results}
