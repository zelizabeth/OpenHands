"""
visualize_pose_pkl.py
Visualise OpenHands / MediaPipe pose .pkl files as stick-figure animations.

Run from the OpenHands folder with the venv active:
    uv pip install matplotlib pillow

    # Look at what's inside a file
    uv run python visualize_pose_pkl.py path\to\video.pkl --inspect

    # Animate one file -> GIF (saved next to this script)
    uv run python visualize_pose_pkl.py path\to\video.pkl

    # Show only the 27 keypoints your pose_lstm model uses
    uv run python visualize_pose_pkl.py path\to\video.pkl --subset27

    # Point it at a folder: makes a still frame grid for the first 6 files
    uv run python visualize_pose_pkl.py path\to\folder --grid

    # No path: searches this folder for the first .pkl it can find
    uv run python visualize_pose_pkl.py

Outputs (all saved in ./pose_viz/):
    <name>.gif          animated skeleton
    <name>_frames.png   8 evenly spaced frames from the clip
    grid.png            first frame of several clips (with --grid)
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "pose_viz"

# ------------------------------------------------------------------ skeleton
# MediaPipe Holistic as stored by OpenHands: 33 pose + 21 hand + 21 hand = 75 points
POSE_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),  # face
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),                         # arms
    (11, 23), (12, 24), (23, 24),                                             # torso
    (15, 17), (15, 19), (15, 21), (17, 19), (16, 18), (16, 20), (16, 22), (18, 20),
]
HAND_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),
]
HAND1_OFFSET, HAND2_OFFSET = 33, 54

# OpenHands' 27-keypoint subset (mediapipe_holistic_minimal_27):
# nose, eyes, shoulders, elbows, then 10 points on each hand
SUBSET_27 = [0, 2, 5, 11, 12, 13, 14,
             33, 37, 38, 41, 42, 45, 46, 49, 50, 53,
             54, 58, 59, 62, 63, 66, 67, 70, 71, 74]


def edges_for(num_points):
    """Return (edge list, colour per edge) for a 75-point layout, else none."""
    if num_points < 75:
        return [], []
    edges, colours = [], []
    for a, b in POSE_EDGES:
        edges.append((a, b)); colours.append("tab:blue")
    for a, b in HAND_EDGES:
        edges.append((a + HAND1_OFFSET, b + HAND1_OFFSET)); colours.append("tab:orange")
    for a, b in HAND_EDGES:
        edges.append((a + HAND2_OFFSET, b + HAND2_OFFSET)); colours.append("tab:green")
    return edges, colours


# ------------------------------------------------------------------ loading
def describe(obj, indent=0, max_items=12):
    pad = "  " * indent
    if isinstance(obj, dict):
        print(f"{pad}dict with {len(obj)} keys")
        for i, (k, v) in enumerate(obj.items()):
            if i >= max_items:
                print(f"{pad}  ...")
                break
            print(f"{pad}  [{k!r}] ->", end=" ")
            describe(v, indent + 2)
    elif isinstance(obj, (list, tuple)):
        print(f"{type(obj).__name__} of length {len(obj)}")
        if obj:
            print(f"{pad}  first item ->", end=" ")
            describe(obj[0], indent + 2)
    elif isinstance(obj, np.ndarray):
        print(f"ndarray shape={obj.shape} dtype={obj.dtype} "
              f"min={np.nanmin(obj):.3f} max={np.nanmax(obj):.3f}" if obj.size else
              f"ndarray shape={obj.shape} (empty)")
    else:
        print(f"{type(obj).__name__}: {str(obj)[:80]}")


def find_keypoints(obj):
    """Find a (T, V, C) array with C in {2, 3}. Also returns confidences if present."""
    conf = None
    if isinstance(obj, dict):
        for key in ("confidences", "confidence", "scores"):
            if key in obj:
                conf = np.asarray(obj[key])
        for key in ("keypoints", "kps", "pose", "data", "landmarks"):
            if key in obj:
                arr = np.asarray(obj[key], dtype=float)
                return normalise_shape(arr), conf
        for v in obj.values():
            if isinstance(v, np.ndarray) and v.ndim in (3, 4):
                return normalise_shape(np.asarray(v, dtype=float)), conf
    arr = np.asarray(obj, dtype=float)
    return normalise_shape(arr), conf


def normalise_shape(arr):
    """Bring the array to (T, V, C)."""
    if arr.ndim == 4:                      # (C, T, V, M) or (T, V, C, M)
        if arr.shape[0] in (2, 3):
            arr = arr[..., 0].transpose(1, 2, 0)
        else:
            arr = arr[..., 0]
    elif arr.ndim == 3 and arr.shape[0] in (2, 3) and arr.shape[-1] not in (2, 3):
        arr = arr.transpose(1, 2, 0)       # (C, T, V) -> (T, V, C)
    if arr.ndim != 3 or arr.shape[-1] not in (2, 3):
        raise ValueError(f"Can't interpret keypoint array with shape {arr.shape}. "
                         "Run with --inspect and send me the output.")
    return arr[..., :2]                    # x, y only for plotting


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


# ------------------------------------------------------------------ plotting
def prepare(kps, subset27):
    """Mask missing points, optionally keep only the 27-point subset."""
    kps = kps.copy()
    missing = np.all(np.abs(kps) < 1e-6, axis=-1)
    kps[missing] = np.nan
    if subset27 and kps.shape[1] >= 75:
        kps = kps[:, SUBSET_27]
        edges, colours = [], []
    else:
        edges, colours = edges_for(kps.shape[1])
    return kps, edges, colours


def axis_limits(kps):
    xs, ys = kps[..., 0], kps[..., 1]
    pad = 0.05
    xmin, xmax = np.nanmin(xs), np.nanmax(xs)
    ymin, ymax = np.nanmin(ys), np.nanmax(ys)
    dx, dy = (xmax - xmin) * pad + 1e-3, (ymax - ymin) * pad + 1e-3
    return (xmin - dx, xmax + dx), (ymax + dy, ymin - dy)   # y flipped: image coords


def draw_frame(ax, frame, edges, colours, title=None):
    ax.clear()
    for (a, b), c in zip(edges, colours):
        p, q = frame[a], frame[b]
        if not (np.isnan(p).any() or np.isnan(q).any()):
            ax.plot([p[0], q[0]], [p[1], q[1]], color=c, linewidth=1.6)
    ax.scatter(frame[:, 0], frame[:, 1], s=8, color="black", zorder=3)
    ax.set_aspect("equal")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)


def animate(kps, edges, colours, name, fps=15):
    xlim, ylim = axis_limits(kps)
    fig, ax = plt.subplots(figsize=(4, 4.5))

    def update(t):
        draw_frame(ax, kps[t], edges, colours, f"{name}  frame {t + 1}/{len(kps)}")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)

    anim = FuncAnimation(fig, update, frames=len(kps), interval=1000 / fps)
    out = OUT_DIR / f"{name}.gif"
    anim.save(out, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return out


def frame_strip(kps, edges, colours, name, n=8):
    xlim, ylim = axis_limits(kps)
    idx = np.linspace(0, len(kps) - 1, min(n, len(kps))).astype(int)
    fig, axes = plt.subplots(1, len(idx), figsize=(2.2 * len(idx), 2.8))
    axes = np.atleast_1d(axes)
    for ax, t in zip(axes, idx):
        draw_frame(ax, kps[t], edges, colours, f"frame {t + 1}")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    fig.suptitle(name, fontsize=10)
    fig.tight_layout()
    out = OUT_DIR / f"{name}_frames.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


def grid(files, subset27):
    files = files[:6]
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.5))
    for ax, f in zip(axes.flat, files):
        try:
            kps, _ = find_keypoints(load_pkl(f))
            kps, edges, colours = prepare(kps, subset27)
            mid = len(kps) // 2
            draw_frame(ax, kps[mid], edges, colours, f"{f.stem} (mid frame)")
            xlim, ylim = axis_limits(kps)
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        except Exception as e:
            ax.set_title(f"{f.stem}: {e}"[:40], fontsize=8); ax.axis("off")
    for ax in list(axes.flat)[len(files):]:
        ax.axis("off")
    fig.tight_layout()
    out = OUT_DIR / "grid.png"
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description="Visualise OpenHands pose .pkl files")
    ap.add_argument("path", nargs="?", help=".pkl file or folder of .pkl files")
    ap.add_argument("--inspect", action="store_true", help="print the file's structure only")
    ap.add_argument("--subset27", action="store_true", help="show only the 27 model keypoints")
    ap.add_argument("--grid", action="store_true", help="folder mode: mid frame of 6 clips")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    if args.path:
        target = Path(args.path)
    else:
        found = next(ROOT.rglob("*.pkl"), None)
        if found is None:
            sys.exit("No .pkl files found here. Pass a path: "
                     "python visualize_pose_pkl.py path\\to\\file.pkl")
        target = found
        print(f"Using: {target}")

    if target.is_dir():
        files = sorted(target.rglob("*.pkl"))
        if not files:
            sys.exit(f"No .pkl files in {target}")
        print(f"{len(files)} .pkl files found in {target}")
        if args.grid:
            print(f"Saved: {grid(files, args.subset27)}")
            return
        target = files[0]
        print(f"Using first file: {target.name} (add --grid for a multi-clip overview)")

    data = load_pkl(target)
    if args.inspect:
        print(f"\nStructure of {target.name}:")
        describe(data)
        return

    kps, conf = find_keypoints(data)
    print(f"{target.name}: {kps.shape[0]} frames, {kps.shape[1]} keypoints")
    if kps.shape[1] not in (27, 75):
        print("Note: unexpected keypoint count, drawing points without bones.")
    kps, edges, colours = prepare(kps, args.subset27)
    if np.isnan(kps).all():
        sys.exit("Every keypoint is zero/missing in this file.")

    name = target.stem + ("_27pts" if args.subset27 else "")
    print(f"Saved: {frame_strip(kps, edges, colours, name)}")
    print(f"Saved: {animate(kps, edges, colours, name, args.fps)}")


if __name__ == "__main__":
    main()