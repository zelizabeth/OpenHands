"""Record a webcam clip and run it through a trained OpenHands model.

Run from the OpenHands folder:
    python webcam_test.py <checkpoint.ckpt> [config.yaml] [seconds]

Controls (click the video window first):
    SPACE = 3-second countdown, then record
    Q     = quit
"""
import faulthandler
import os
import shutil
import sys
import time
import traceback

faulthandler.enable()  # prints a native traceback if the process crashes

import cv2
import torch
from omegaconf import OmegaConf
from openhands.apis.inference import InferenceModel

CAMERA_INDEX = 0  # try 1 if you have several cameras
CLIP_DIR = os.path.abspath("webcam_clips")
CLIP_PATH = os.path.join(CLIP_DIR, "clip.mp4")
COUNTDOWN_SECONDS = 3


def build_cfg(ckpt, cfg_path):
    cfg = OmegaConf.load(cfg_path)
    cfg.pretrained = ckpt
    test = OmegaConf.create(OmegaConf.to_container(cfg.data.valid_pipeline))
    test.dataset.root_dir = CLIP_DIR.replace("\\", "/")
    test.dataset.inference_mode = True
    cfg.data.test_pipeline = test
    return cfg


def run_inference(ckpt, cfg_path, topk=5):
    """Returns a list of (word, probability) for the recorded clip."""
    print("Extracting keypoints and loading the model...", flush=True)
    # A fresh model each time, so the dataset sees the newly saved clip.
    model = InferenceModel(cfg=build_cfg(ckpt, cfg_path))
    model.init_from_checkpoint_if_available()
    dataloader = model.datamodule.test_dataloader()
    id_to_gloss = dataloader.dataset.id_to_gloss

    predictions = []
    with torch.no_grad():
        for batch in dataloader:
            logits = model.model(batch["frames"].to(model._device)).cpu()
            probs = torch.softmax(logits, dim=-1)
            top_p, top_i = probs.topk(min(topk, probs.shape[-1]), dim=-1)
            for row in range(top_i.shape[0]):
                predictions.append(
                    [(str(id_to_gloss[int(i)]), float(p)) for i, p in zip(top_i[row], top_p[row])]
                )
    if not predictions:
        raise RuntimeError("No clip was processed - check the webcam_clips folder")
    return predictions[0]


def save_clip(frames, fps):
    shutil.rmtree(CLIP_DIR, ignore_errors=True)
    os.makedirs(CLIP_DIR, exist_ok=True)
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(CLIP_PATH, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


def put_text(img, text, y, color=(0, 255, 0)):
    cv2.putText(img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    ckpt = sys.argv[1]
    cfg_path = sys.argv[2] if len(sys.argv) > 2 else "examples/configs/wlasl/pose_lstm_100.yaml"
    record_seconds = float(sys.argv[3]) if len(sys.argv) > 3 else 3.0

    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit("Could not open the camera. Try CAMERA_INDEX = 1.")

    state, state_start, frames = "idle", 0.0, []
    result_lines = ["Press SPACE to record"]

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        shown = cv2.flip(frame, 1)  # mirrored preview; the saved clip is NOT mirrored
        now = time.time()

        if state == "countdown":
            left = COUNTDOWN_SECONDS - (now - state_start)
            if left <= 0:
                state, state_start, frames = "recording", now, []
            else:
                put_text(shown, f"Get ready... {int(left) + 1}", 30, (0, 255, 255))
        elif state == "recording":
            frames.append(frame.copy())
            put_text(shown, f"RECORDING {now - state_start:.1f}s", 30, (0, 0, 255))
            if now - state_start >= record_seconds:
                put_text(shown, "Processing...", 60, (0, 255, 255))
                cv2.imshow("OpenHands webcam test", shown)
                cv2.waitKey(1)
                try:
                    measured_fps = len(frames) / max(now - state_start, 1e-6)
                    save_clip(frames, measured_fps)
                    top = run_inference(ckpt, cfg_path)
                    print("\n=== TOP 5 ===")
                    for word, p in top:
                        print(f"{word:<20} {p * 100:5.1f}%")
                    result_lines = [f"{w}: {p * 100:.0f}%" for w, p in top[:3]]
                except Exception:
                    traceback.print_exc()
                    result_lines = ["Error - see the terminal"]
                state = "idle"
        else:
            for k, line in enumerate(result_lines):
                put_text(shown, line, 30 + 30 * k)
            put_text(shown, "SPACE = record   Q = quit", shown.shape[0] - 15, (255, 255, 255))

        cv2.imshow("OpenHands webcam test", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord(" ") and state == "idle":
            state, state_start = "countdown", time.time()

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()