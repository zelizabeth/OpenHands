"""Apply compatibility patches to installed packages. Safe to re-run.

Run from the OpenHands folder with the virtual environment active:
    python setup_patches.py
"""
import importlib.util
import pathlib


def package_dir(name):
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit(f"{name} is not installed in this environment")
    return pathlib.Path(list(spec.submodule_search_locations)[0])


def patch_pytorchvideo():
    """torchvision renamed functional_tensor -> _functional_tensor."""
    try:
        import torchvision.transforms.functional_tensor  # noqa: F401
        print("pytorchvideo: not needed (old torchvision)")
        return
    except ImportError:
        pass
    old = "torchvision.transforms.functional_tensor"
    new = "torchvision.transforms._functional_tensor"
    changed = 0
    for path in package_dir("pytorchvideo").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if old in text:
            path.write_text(text.replace(old, new), encoding="utf-8")
            changed += 1
            print("pytorchvideo: patched", path)
    if not changed:
        print("pytorchvideo: already patched")


def patch_lightning():
    """Lightning 1.7.x rejects CosineAnnealingLR on recent torch."""
    path = package_dir("pytorch_lightning") / "core" / "optimizer.py"
    text = path.read_text(encoding="utf-8")
    old = "not isinstance(scheduler, LRSchedulerTypeTuple) and "
    if old in text:
        path.write_text(text.replace(old, "False and "), encoding="utf-8")
        print("pytorch_lightning: patched", path)
    else:
        print("pytorch_lightning: already patched")


if __name__ == "__main__":
    patch_pytorchvideo()
    patch_lightning()
    print("done")