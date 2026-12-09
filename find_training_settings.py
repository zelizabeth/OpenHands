"""
find_training_settings.py
Finds the values for Table 3.x (training environment) in an OpenHands project.

Run from the project root (MP_09_openhands) with the venv active:
    uv run python find_training_settings.py
or
    .venv\Scripts\python.exe find_training_settings.py

It prints:
  1. Python + key package versions
  2. Optimiser, learning rate, batch size, max epochs, keypoint settings from every pose_lstm YAML
  3. Checkpoints found (with epoch numbers) and the highest epoch each run reached
  4. Last epoch + best val accuracy from Lightning CSV / TensorBoard logs, if present
"""

import os
import re
import sys
import platform
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", "node_modules", "data"}

# Keys worth reporting from the YAML (matched anywhere in the nested config)
YAML_KEYS = {
    "lr", "learning_rate", "batch_size", "max_epochs", "min_epochs",
    "weight_decay", "num_workers", "num_points", "in_channels",
    "num_class", "num_classes", "hidden_size", "num_layers",
    "patience", "monitor", "split_file", "class_mappings_file_path",
}


def header(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def walk_files(pattern_fn):
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for name in filenames:
            if pattern_fn(name):
                yield Path(dirpath) / name


# ---------------------------------------------------------------- 1. versions
def show_versions():
    header("1. SOFTWARE VERSIONS")
    print(f"Python        : {platform.python_version()}")
    print(f"OS            : {platform.system()} {platform.release()}")
    try:
        from importlib.metadata import version, PackageNotFoundError
    except ImportError:
        print("importlib.metadata not available")
        return
    for pkg in ["torch", "pytorch-lightning", "lightning", "mediapipe",
                "openhands", "omegaconf", "numpy", "torchmetrics"]:
        try:
            print(f"{pkg:<14}: {version(pkg)}")
        except PackageNotFoundError:
            print(f"{pkg:<14}: (not installed)")
    try:
        import torch
        print(f"CUDA available: {torch.cuda.is_available()}")
    except Exception:
        pass
    print(f"CPU           : {platform.processor() or 'see Task Manager'}")


# ---------------------------------------------------------------- 2. YAML
def find_keys(obj, path=""):
    """Yield (dotted_path, value) for interesting keys anywhere in the config."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else str(k)
            if str(k) in YAML_KEYS and not isinstance(v, (dict, list)):
                yield p, v
            if str(k) in ("optimizer", "optim") :
                yield p, v
            yield from find_keys(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from find_keys(v, f"{path}[{i}]")


def show_yaml():
    header("2. CONFIG FILES (pose_lstm / lstm YAMLs)")
    try:
        import yaml
    except ImportError:
        print("PyYAML not installed -> run: uv pip install pyyaml")
        return
    files = list(walk_files(lambda n: n.endswith((".yaml", ".yml")) and "lstm" in n.lower()))
    if not files:
        print("No lstm YAML files found under", ROOT)
        return
    for f in files:
        print(f"\n--- {f.relative_to(ROOT)}")
        try:
            cfg = yaml.safe_load(f.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  could not parse: {e}")
            continue
        found = list(find_keys(cfg))
        if not found:
            print("  (no matching keys)")
        for p, v in found:
            print(f"  {p} = {v}")


# ---------------------------------------------------------------- 3. checkpoints
def show_checkpoints():
    header("3. CHECKPOINTS (.ckpt)")
    ckpts = list(walk_files(lambda n: n.endswith(".ckpt")))
    if not ckpts:
        print("No .ckpt files found.")
        return
    by_dir = {}
    for c in ckpts:
        by_dir.setdefault(c.parent, []).append(c)
    for d, files in by_dir.items():
        print(f"\n--- {d.relative_to(ROOT)}")
        epochs = []
        for f in sorted(files):
            m = re.search(r"epoch=(\d+)", f.name)
            ep = int(m.group(1)) if m else None
            if ep is not None:
                epochs.append(ep)
            print(f"  {f.name}")
        # Try reading the epoch stored inside the newest checkpoint (last.ckpt etc.)
        try:
            import torch
            newest = max(files, key=lambda p: p.stat().st_mtime)
            state = torch.load(newest, map_location="cpu", weights_only=False)
            if "epoch" in state:
                print(f"  -> newest file ({newest.name}) stored epoch = {state['epoch']}"
                      f"  (0-indexed; epochs completed = {state['epoch'] + 1})")
            cb = state.get("callbacks", {})
            for k, v in cb.items():
                if "ModelCheckpoint" in k and isinstance(v, dict):
                    print(f"  -> best_model_score = {v.get('best_model_score')}"
                          f"  ({v.get('best_model_path', '')})")
        except Exception as e:
            print(f"  (could not open checkpoint: {e})")
        if epochs:
            print(f"  -> epochs in filenames: min {min(epochs)}, max {max(epochs)}")


# ---------------------------------------------------------------- 4. logs
def show_logs():
    header("4. TRAINING LOGS")
    csvs = list(walk_files(lambda n: n == "metrics.csv"))
    for f in csvs:
        import csv
        rows = list(csv.DictReader(f.open(encoding="utf-8")))
        if not rows:
            continue
        epochs = [int(float(r["epoch"])) for r in rows if r.get("epoch")]
        print(f"\n--- {f.relative_to(ROOT)}")
        print(f"  last epoch logged: {max(epochs)} (0-indexed) -> {max(epochs) + 1} epochs run")
        acc_cols = [c for c in rows[0] if "acc" in c.lower() and "val" in c.lower()]
        for col in acc_cols:
            vals = [(float(r[col]), r.get("epoch")) for r in rows if r.get(col)]
            if vals:
                best = max(vals)
                print(f"  best {col}: {best[0]:.4f} at epoch {best[1]}")

    events = list(walk_files(lambda n: n.startswith("events.out.tfevents")))
    if events:
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
        except ImportError:
            print("\nTensorBoard event files found but tensorboard isn't installed.")
            print("Run: uv pip install tensorboard   then re-run this script.")
            events = []
    for f in events:
        ea = EventAccumulator(str(f))
        ea.Reload()
        tags = ea.Tags().get("scalars", [])
        if not tags:
            continue
        print(f"\n--- {f.relative_to(ROOT)}")
        for tag in tags:
            if "epoch" in tag.lower() and "acc" not in tag.lower():
                ev = ea.Scalars(tag)
                print(f"  {tag}: last value {ev[-1].value:.0f} (0-indexed)")
            if "acc" in tag.lower():
                ev = ea.Scalars(tag)
                best = max(ev, key=lambda e: e.value)
                print(f"  {tag}: best {best.value:.4f} at step {best.step}, "
                      f"{len(ev)} points logged")
    if not csvs and not events:
        print("No metrics.csv or TensorBoard event files found.")


if __name__ == "__main__":
    print(f"Searching: {ROOT}")
    show_versions()
    show_yaml()
    show_checkpoints()
    show_logs()
    print("\nDone.")