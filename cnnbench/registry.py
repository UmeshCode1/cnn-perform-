"""Model constructors and deterministic, stratified dataset partitions."""
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import Subset
from torchvision import datasets, models, transforms

CLASSES = dict(cifar10=10, cifar100=100, mnist=10, fashion_mnist=10, svhn=10,
               stl10=10, eurosat=10, bloodmnist=8)
SPLIT_SEED = 90210


class VGGAdaptivePool(nn.AdaptiveAvgPool2d):
    def forward(self, inputs):
        if inputs.shape[-2:] == (1, 1):
            # Every adaptive pooling bin contains the same single value.
            return inputs.expand(-1, -1, *self.output_size)
        return super().forward(inputs)


def model_for(name, classes):
    from .manifest import ARCHITECTURES
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown architecture: {name}")
    if name == "simple_cnn":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(64, classes),
        )
    model = models.get_model(name, weights=None, num_classes=classes)
    if name == "vgg16":
        model.avgpool = VGGAdaptivePool(model.avgpool.output_size)
    return model


def stratified_indices(labels, *, test_fraction=0):
    labels = torch.as_tensor(labels).flatten()
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    train, validation, test = [], [], []
    for label in labels.unique():
        group = torch.where(labels == label)[0]
        group = group[torch.randperm(len(group), generator=generator)].tolist()
        n_test = round(len(group) * test_fraction)
        n_validation = round(len(group) * 0.1)
        test.extend(group[:n_test])
        validation.extend(group[n_test:n_test + n_validation])
        train.extend(group[n_test + n_validation:])
    return train, validation, test


def load_splits(name, root, image_size, *, download):
    ops = [transforms.Resize((image_size, image_size), antialias=True)]
    if name in {"mnist", "fashion_mnist"}:
        ops.append(transforms.Grayscale(num_output_channels=3))
    ops.extend([transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)])
    common = dict(root=str(root), transform=transforms.Compose(ops), download=download)
    if name == "bloodmnist":
        if download:
            Path(root).mkdir(parents=True, exist_ok=True)
        from medmnist import BloodMNIST
        splits = tuple(BloodMNIST(split=s, **common) for s in ("train", "val", "test"))
        indices = {s: list(range(len(d))) for s, d in zip(("train", "validation", "test"), splits)}
    elif name == "eurosat":
        full = datasets.EuroSAT(**common)
        train, validation, test = stratified_indices(full.targets, test_fraction=0.2)
        indices = dict(train=train, validation=validation, test=test)
        splits = tuple(Subset(full, ids) for ids in indices.values())
    else:
        train_flag = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100,
                      "mnist": datasets.MNIST, "fashion_mnist": datasets.FashionMNIST}
        if name in train_flag:
            full = train_flag[name](train=True, **common)
            held_out = train_flag[name](train=False, **common)
            labels = full.targets
        else:
            factory = {"svhn": datasets.SVHN, "stl10": datasets.STL10}[name]
            full, held_out = (factory(split=s, **common) for s in ("train", "test"))
            labels = full.labels
        train, validation, _ = stratified_indices(labels)
        splits = Subset(full, train), Subset(full, validation), held_out
        indices = dict(train=train, validation=validation, test=list(range(len(held_out))))
    return splits, indices


def split_digest(indices):
    return hashlib.sha256(json.dumps(indices, sort_keys=True).encode()).hexdigest()
