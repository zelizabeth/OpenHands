"""Real-time sign recognition from a webcam using a trained OpenHands pose model.

Usage:
    python realtime_demo.py --config examples/wlasl100_lstm_fast.yaml --ckpt <path-to-.ckpt>
"""
import argparse
import collections
import json
import time

import cv2
import mediapipe as mp
import numpy as np
import torch
from omegaconf import OmegaConf

from openhands.apis.inference import InferenceModel
from openhands.datasets import pose_transforms as T

N_BODY, N_HAND = 33, 21


def load_labels(split_file):
    """Class names in the order of the split file (verify against your dataset's label order)."""
    with open(split_file, "r") as f:
        data = json.load(f)
    if isinstance(data, list):
        return [str(e.get("gloss", i)) if isinstance(e, dict) else str(e) for i, e in enumerate(data)]
    return None


def load_model(config_path, ckpt_path):
    cfg = OmegaConf.load(config_path)
    cfg.pretrained = ckpt_path
    # InferenceModel expects a test pipeline; reuse the validation one
    cfg.data.test_pipeline = cfg.data.valid_pipeline
    wrapper = InferenceModel(cfg=cfg, stage="test")
    wrapper.init_from_checkpoint_if_available()
    net = wrapper.model if hasattr(wrapper, "model") else wrapper
    net.eval()
    return cfg, net


def landmarks_xy(component, n):
    if component is None:
        return np.zeros((n, 2), dtype=np.float32)
    return np.array([[p.x, p.y] for p in component.landmark], dtype=np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--window", type=int, default=48, help="frames kept in the ring buffer")
    ap.add_argument("--stride", type=int, default=6, help="run the classifier every N frames")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2])
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    cfg, net = load_model(args.config, args.ckpt)
    labels = load_labels(cfg.data.train_pipeline.dataset.split_file)

    tf = T.Compose([
        T.PoseSelect(preset="mediapipe_holistic_minimal_27"),
        T.PoseUniformSubsampling(num_frames=32),
        T.CenterAndScaleNormalize(reference_points_preset="shoulder_mediapipe_holistic_minimal_27"),
    ])

    holistic = mp.solutions.holistic.Holistic(
        static_image_mode=False, model_complexity=args.complexity
    )
    buf = collections.deque(maxlen=args.window)
    probs_ema, n_frames = None, 0
    label_text, last_fps_t, fps = "...", time.time(), 0.0

    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("Running. Press q in the video window to quit.")
    with torch.inference_mode():
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Do NOT mirror before inference (it would swap left and right hands)
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hands_seen = res.left_hand_landmarks is not None or res.right_hand_landmarks is not None

            buf.append(np.concatenate([
                landmarks_xy(res.pose_landmarks, N_BODY),
                landmarks_xy(res.left_hand_landmarks, N_HAND),
                landmarks_xy(res.right_hand_landmarks, N_HAND),
            ]))
            n_frames += 1

            if len(buf) == args.window and n_frames % args.stride == 0:
                if hands_seen:
                    x = torch.from_numpy(np.stack(buf)).float().permute(2, 0, 1)  # T,V,C -> C,T,V
                    x = tf({"frames": x})["frames"].unsqueeze(0)                  # 1,C,T,V
                    p = net(x).softmax(-1)[0]
                    probs_ema = p if probs_ema is None else 0.6 * probs_ema + 0.4 * p
                    conf, idx = probs_ema.max(0)
                    idx = int(idx)
                    name = labels[idx] if labels and idx < len(labels) else f"class {idx}"
                    label_text = f"{name} ({conf:.2f})" if conf >= args.threshold else "..."
                else:
                    probs_ema, label_text = None, "no hands"

            now = time.time()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last_fps_t, 1e-6))
            last_fps_t = now

            view = cv2.flip(frame, 1)  # mirror only the display copy
            cv2.putText(view, label_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 0), 2)
            cv2.putText(view, f"{fps:.0f} fps", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("OpenHands realtime", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    holistic.close()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()