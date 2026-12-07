"""Experiment identities, independent of the runtime and assigned budgets."""
from itertools import product

ARCHITECTURES = ("mobilenet_v2", "resnet18", "shufflenet_v2_x1_0", "vgg16",
                 "simple_cnn", "efficientnet_b0")
DATASETS = ("cifar10", "cifar100", "mnist", "fashion_mnist", "svhn",
            "stl10", "eurosat", "bloodmnist")
ALGORITHMS = ("ALO", "WOA", "MGO", "GOA", "GWO", "GMO", "MVO", "MFO", "SCA", "AOA")


def primary():
    return [
        dict(architecture=model, dataset=dataset, algorithm=algorithm, status="pending")
        for model, dataset, algorithm in product(ARCHITECTURES, DATASETS, ALGORITHMS)
    ]


def compression():
    return [
        dict(architecture="mobilenet_v2", dataset="cifar10", pruning=pruning,
             target_fraction=fraction, precision=precision, status="pending")
        for pruning, fraction, precision in product(
            ("structured", "unstructured"), (0.1, 0.2, 0.3, 0.4),
            ("fp32", "fp16", "int8", "int4")
        )
    ]


if __name__ == "__main__":
    import json
    print(json.dumps({"primary": primary(), "compression": compression()}, indent=2))
