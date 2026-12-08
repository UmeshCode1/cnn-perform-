"""Dispatch queued benchmark batches through two free Kaggle GPU slots."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

BATCHES = {
    "cnn-cifar10-shufflenetv2-master": None,
    **{"cnn-master-" + name.replace("_", "-"): name for name in (
        "cifar10", "mnist", "cifar100", "fashion_mnist", "svhn", "stl10", "eurosat", "bloodmnist")},
    "cnn-mnist-vgg16-master-retry": "mnist-vgg16-retry",
}
TERMINAL = {"collected", "error", "cancelled", "canceled"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact_root", type=Path)
    args = parser.parse_args()
    root = args.artifact_root
    root.mkdir(parents=True, exist_ok=True)
    state_file = root / "dispatch-status.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    cli = Path(".venv/Scripts/kaggle.exe").resolve()

    def call(*command):
        result = subprocess.run([str(cli), "kernels", *command], capture_output=True, text=True,
                                errors="replace", timeout=1200 if command[0] == "output" else 60)
        return result.stdout + result.stderr, result.returncode

    deadline = time.monotonic() + 40 * 3600
    while time.monotonic() < deadline:
        active, unknown, waiting = 0, False, []
        for name, package in BATCHES.items():
            if state.get(name) in TERMINAL:
                continue
            slug = "ummeshpatel/" + name
            try:
                response, _ = call("status", slug)
                match = re.search(r"KernelWorkerStatus\.(\w+)", response)
                if match:
                    status = state[name] = match.group(1).lower()
                    if status == "complete":
                        _, code = call("output", slug, "-p", str(root / name))
                        if code == 0:
                            state[name] = "collected"
                    elif status in {"running", "queued"}:
                        active += 1
                    elif status not in TERMINAL:
                        unknown = True
                elif "404 Client Error" in response and package and state.get(name) not in {"running", "queued"}:
                    state[name] = "pending_slot"
                    waiting.append((name, package))
                else:
                    unknown = True
            except (OSError, subprocess.TimeoutExpired) as error:
                print(slug, str(error), flush=True)
                unknown = True
        if not unknown:
            for name, package in waiting:
                if active >= 2:
                    break
                try:
                    folder = Path("runs/master-kaggle-batches") / package
                    if not (folder / "kernel-metadata.json").is_file():
                        print(name, f"Missing Kaggle package: {folder}", flush=True)
                        continue
                    response, _ = call("push", "-p", str(folder),
                                       "--accelerator", "NvidiaTeslaT4", "--timeout", "14400")
                except (OSError, subprocess.TimeoutExpired) as error:
                    print(name, str(error), flush=True)
                    break
                if "successfully pushed" not in response.lower():
                    print(name, response[:500], flush=True)
                    break
                state[name] = "queued"
                active += 1
        temporary = state_file.with_suffix(".tmp")
        temporary.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temporary.replace(state_file)
        if all(state.get(name) in TERMINAL for name in BATCHES):
            return
        time.sleep(60)
    raise TimeoutError("Dispatcher window elapsed; saved status can be resumed")


if __name__ == "__main__":
    main()
