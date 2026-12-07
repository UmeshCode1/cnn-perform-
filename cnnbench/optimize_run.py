"""Run one seeded architecture-dataset-optimizer search."""
import argparse
import json
import os
import platform
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .baseline import epoch_pass, hashes, phase, write_json
from .manifest import ALGORITHMS, ARCHITECTURES, DATASETS
from .optimizers import search
from .registry import CLASSES, load_splits, model_for, split_digest


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.use_deterministic_algorithms(True)
    (train, validation, held_out), indices = load_splits(
        args.dataset, args.data, args.image_size, download=args.download)
    validation_loader = DataLoader(validation, batch_size=args.batch_size)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "checksums.json").exists():
        raise FileExistsError("This search is finalized")
    config = {k: v for k, v in vars(args).items() if k not in {"output", "data", "download"}}
    config.update(split_sha256=split_digest(indices), torch=str(torch.__version__),
                  platform=platform.platform(), numpy=np.__version__, cuda=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None,
                  objective="minimum final candidate validation cross-entropy",
                  encoded_bounds=dict(log10_lr=args.log10_lr, log10_weight_decay=args.log10_wd))
    config_path = output / "config.json"
    if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
        raise ValueError("Search configuration differs from persisted run")
    write_json(config_path, config)
    write_json(output / "splits.json", indices)
    loss = nn.CrossEntropyLoss()
    candidates_path = output / "candidates.json"
    candidates = (json.loads(candidates_path.read_text(encoding="utf-8"))
                  if candidates_path.exists() else [])
    cursor = 0

    def train_candidate(point, epochs):
        torch.manual_seed(args.seed)
        model = model_for(args.architecture, CLASSES[args.dataset]).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=10**point[0],
                                      weight_decay=10**point[1])
        stages = []
        for epoch in range(epochs):
            loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                                generator=torch.Generator().manual_seed(args.seed + epoch),
                                drop_last=len(train) % args.batch_size == 1)
            stages.append(phase(device, lambda: epoch_pass(model, loader, device, loss, optimizer)))
        return model, stages

    def objective(point):
        nonlocal cursor
        cursor += 1
        if cursor <= len(candidates):
            row = candidates[cursor - 1]
            if row["point"] != point.tolist():
                raise ValueError("Recovered candidate sequence does not match")
            return row["validation"]["loss"]
        model, training = train_candidate(point, args.candidate_epochs)
        measured = phase(device, lambda: epoch_pass(model, validation_loader, device, loss))
        candidates.append(dict(point=point.tolist(), training=training, validation=measured))
        write_json(candidates_path, candidates)
        return measured["loss"]

    lower = [args.log10_lr[0], args.log10_wd[0]]
    upper = [args.log10_lr[1], args.log10_wd[1]]
    result = search(args.algorithm, objective, lower, upper, population=args.population,
                    blocks=args.blocks, seed=args.seed,
                    on_evaluation=lambda row: print(json.dumps(row), flush=True))
    model, training = train_candidate(result["winner"]["candidate"], args.final_epochs)
    test_loader = DataLoader(held_out, batch_size=args.batch_size)
    measured = phase(device, lambda: epoch_pass(model, test_loader, device, loss))
    torch.save(model.state_dict(), output / "weights.pt")
    write_json(output / "result.json", dict(status="completed", test=measured,
                                           final_training=training, search=result))
    write_json(output / "checksums.json", hashes(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=ARCHITECTURES, required=True)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--algorithm", choices=ALGORITHMS, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--data", default="data")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate-epochs", type=int, required=True)
    parser.add_argument("--final-epochs", type=int, required=True)
    parser.add_argument("--image-size", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--population", type=int, required=True)
    parser.add_argument("--blocks", type=int, required=True)
    parser.add_argument("--log10-lr", type=float, nargs=2, required=True)
    parser.add_argument("--log10-wd", type=float, nargs=2, required=True)
    args = parser.parse_args()
    if (min(args.candidate_epochs, args.final_epochs, args.blocks) < 1 or args.population < 5
            or args.image_size < 32 or args.batch_size < 2):
        parser.error("Invalid training or search budget")
    run(args)


if __name__ == "__main__":
    main()
