#!/usr/bin/env python3
"""
live_jsl.py - live JSL word recogniser (camera or video file) using your trained checkpoint.

The model is loaded ONCE. MediaPipe runs on every frame, the last couple of seconds of keypoints
are kept in a rolling buffer, and every ~0.3 s the buffer is resampled to 25 fps and classified.
A word is only added to the transcript when hands are visible and moving, the model is confident,
and the same word wins on consecutive checks. Then it waits briefly so one sign is not repeated.

Put this file in the INNER OpenHands folder (next to evaluate_checkpoint.py), .venv active:

  python live_jsl.py CKPT --config examples/configs/jsl/pose_lstm_jsl.yaml --source 0
  python live_jsl.py CKPT --config examples/configs/jsl/pose_lstm_jsl.yaml --source ..\\jsl_data\\raw\\VIDEO.mp4

  --source 0          camera 0 (try 1 if it opens the wrong camera)
  --source file.mp4   run on a video instead (no signer needed; this is the safest demo)

Keys: Q quits, C clears the transcript. The transcript is also saved to live_transcript.txt.
The model only knows the words it was trained on and has no "unknown" class, so signing anything
else will be forced onto the nearest known word unless the confidence threshold rejects it.
"""
import argparse
import collections
import sys
import time

import numpy as np

N_POSE, N_HAND = 33, 21
POSE_LINKS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24),
              (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8)]
HAND_LINKS = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


# ---------------------------------------------------------------- keypoints (same layout as training)
def landmarks_to_array(landmarks, n, use_visibility=False):
    data = np.zeros((n, 3), dtype=np.float32)
    conf = np.zeros(n, dtype=np.float32)
    if landmarks is None:
        return data, conf
    for i, lm in enumerate(landmarks.landmark):
        if i >= n:
            break
        data[i] = (lm.x, lm.y, lm.z)
        conf[i] = lm.visibility if use_visibility else 1.0
    return data, conf


def activity(kp, cf):
    """How much signing-like activity is in this window: hands visible, body visible, hands moving."""
    hands_frac = float((cf[:, 33:75].max(axis=1) > 0).mean())
    pose_ok = float(((cf[:, 11] > 0.5) & (cf[:, 12] > 0.5)).mean())
    sh = np.linalg.norm(kp[:, 11, :2] - kp[:, 12, :2], axis=1)
    sh = sh[sh > 0]
    if len(sh) == 0:
        return hands_frac, pose_ok, 0.0
    shoulder = float(np.median(sh))
    motion = 0.0
    for a, b in ((33, 54), (54, 75)):
        vis = cf[:, a:b].max(axis=1) > 0
        both = vis[1:] & vis[:-1]
        if both.sum() >= 3:
            cen = kp[:, a:b, :2].mean(axis=1)
            step = np.linalg.norm(cen[1:] - cen[:-1], axis=1)[both].mean() / shoulder
            motion = max(motion, float(step))
    return hands_frac, pose_ok, motion


# ---------------------------------------------------------------- the recogniser logic (no camera, no torch)
class LiveRecogniser:
    def __init__(self, predict_fn, glosses, windows=(1.5, 2.0, 2.5), fps=25.0, interval=0.3,
                 threshold=0.55, stable=2, cooldown=1.2, min_hands=0.5, min_motion=0.008):
        self.predict_fn = predict_fn          # (T, 75, 3) float32 -> probabilities over glosses
        self.glosses = glosses
        self.windows, self.fps, self.interval = sorted(windows), fps, interval
        self.threshold, self.stable, self.cooldown = threshold, stable, cooldown
        self.min_hands, self.min_motion = min_hands, min_motion
        self.buf = collections.deque()        # (t, keypoints (75,3), confidences (75,))
        self.next_eval = 0.0
        self.cooldown_until = 0.0
        self.recent = collections.deque(maxlen=3)
        self.cand, self.streak = None, 0
        self.status = {"state": "buffering", "top": [], "hands": 0.0, "motion": 0.0}

    def add_frame(self, t, kp, cf):
        self.buf.append((t, kp, cf))
        while self.buf and t - self.buf[0][0] > max(self.windows) + 1.0:
            self.buf.popleft()

    def _window(self, t_end, seconds):
        if len(self.buf) < 3 or t_end - self.buf[0][0] < seconds * 0.9:
            return None
        n = max(8, int(round(seconds * self.fps)))
        times = t_end - np.arange(n)[::-1] / self.fps
        bt = np.array([b[0] for b in self.buf])
        idx = np.clip(np.searchsorted(bt, times), 1, len(bt) - 1)
        left, right = idx - 1, idx
        pick = np.where(np.abs(bt[left] - times) <= np.abs(bt[right] - times), left, right)
        if np.abs(bt[pick] - times).mean() > 0.15:      # camera stalled: do not trust this window
            return None
        kp = np.stack([self.buf[i][1] for i in pick]).astype(np.float32)
        cf = np.stack([self.buf[i][2] for i in pick]).astype(np.float32)
        return kp, cf

    def _reset(self):
        self.recent.clear()
        self.cand, self.streak = None, 0

    def step(self, t):
        """Call once per frame. Evaluates every `interval` seconds. Returns an event or None."""
        if t < self.next_eval:
            return None
        self.next_eval = t + self.interval
        if t < self.cooldown_until:
            self.status.update(state="cooldown")
            return None
        wins = [self._window(t, w) for w in self.windows]
        if any(w is None for w in wins):
            self.status.update(state="buffering")
            return None
        hands, pose_ok, motion = activity(*wins[0])           # judged on the shortest, most recent window
        self.status.update(hands=hands, motion=motion)
        if hands < self.min_hands or pose_ok < 0.8 or motion < self.min_motion:
            self.status.update(state="waiting for a sign", top=[])
            self._reset()
            return None

        probs = np.mean([self.predict_fn(kp) for kp, _ in wins], axis=0)
        self.recent.append(probs)
        avg = np.mean(self.recent, axis=0)
        order = np.argsort(avg)[::-1][:3]
        self.status.update(state="signing", top=[(self.glosses[i], float(avg[i])) for i in order])
        best = int(order[0])
        if avg[best] >= self.threshold:
            self.streak = self.streak + 1 if best == self.cand else 1
            self.cand = best
        else:
            self.cand, self.streak = None, 0
        if self.streak >= self.stable:
            event = (t, self.glosses[best], float(avg[best]))
            self.cooldown_until = t + self.cooldown
            self._reset()
            return event
        return None


# ---------------------------------------------------------------- OpenHands model loading
def load_model(config_path, ckpt_path):
    import torch
    from omegaconf import OmegaConf
    from openhands.apis.inference import InferenceModel

    cfg = OmegaConf.load(config_path)
    OmegaConf.set_struct(cfg, False)
    cfg.data.test_pipeline = OmegaConf.create(OmegaConf.to_container(cfg.data.valid_pipeline))
    cfg.pretrained = ckpt_path
    model = InferenceModel(cfg=cfg)
    model.init_from_checkpoint_if_available()
    model.eval()
    ds = model.datamodule.test_dataset
    transforms, device = ds.transforms, model._device
    glosses = [ds.id_to_gloss[i] for i in range(len(ds.id_to_gloss))]

    @torch.no_grad()
    def predict(window_kp):
        x = torch.tensor(window_kp[:, :, :2], dtype=torch.float32).permute(2, 0, 1)   # (C, T, V)
        frames = transforms({"frames": x})["frames"].unsqueeze(0).to(device)          # (1, C, T, 27)
        return torch.softmax(model.model(frames), dim=-1)[0].cpu().numpy()

    return predict, glosses


# ---------------------------------------------------------------- drawing
def draw_skeleton(img, kp, cf):
    import cv2
    h, w = img.shape[:2]
    pts = np.stack([kp[:, 0] * w, kp[:, 1] * h], axis=1).astype(int)
    for a, b in POSE_LINKS:
        if cf[a] > 0.5 and cf[b] > 0.5:
            cv2.line(img, tuple(pts[a]), tuple(pts[b]), (80, 220, 80), 2, cv2.LINE_AA)
    for off, color in ((33, (255, 160, 60)), (54, (60, 140, 255))):
        for a, b in HAND_LINKS:
            if cf[off + a] > 0 and cf[off + b] > 0:
                cv2.line(img, tuple(pts[off + a]), tuple(pts[off + b]), color, 2, cv2.LINE_AA)


def put(img, text, org, scale=0.6, color=(255, 255, 255), thick=1):
    import cv2
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt")
    ap.add_argument("--config", default="examples/configs/jsl/pose_lstm_jsl.yaml")
    ap.add_argument("--source", default="0", help="camera number, or a video file path")
    ap.add_argument("--windows", type=float, nargs="+", default=[1.5, 2.0, 2.5], help="window lengths in seconds")
    ap.add_argument("--interval", type=float, default=0.3, help="seconds between predictions")
    ap.add_argument("--threshold", type=float, default=0.55, help="minimum confidence to accept a word")
    ap.add_argument("--stable", type=int, default=2, help="consecutive agreeing predictions needed")
    ap.add_argument("--cooldown", type=float, default=1.2, help="seconds to wait after a word")
    ap.add_argument("--min-hands", type=float, default=0.5)
    ap.add_argument("--min-motion", type=float, default=0.008, help="raise if it fires while you rest your hands")
    ap.add_argument("--complexity", type=int, default=1, choices=[0, 1, 2],
                    help="MediaPipe model; 1 matches how the training keypoints were made")
    ap.add_argument("--dshow", action="store_true", help="Windows: open the camera with DirectShow")
    ap.add_argument("--no-window", action="store_true", help="print only, no video window")
    args = ap.parse_args()

    import cv2
    import mediapipe as mp

    print("Loading model ...", flush=True)
    predict, glosses = load_model(args.config, args.ckpt)
    print(f"Vocabulary ({len(glosses)} words): {', '.join(glosses)}\n", flush=True)
    rec = LiveRecogniser(predict, glosses, windows=args.windows, interval=args.interval,
                         threshold=args.threshold, stable=args.stable, cooldown=args.cooldown,
                         min_hands=args.min_hands, min_motion=args.min_motion)

    is_cam = args.source.isdigit()
    if is_cam:
        cap = cv2.VideoCapture(int(args.source), cv2.CAP_DSHOW) if args.dshow else cv2.VideoCapture(int(args.source))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    else:
        cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        sys.exit(f"Could not open {'camera ' if is_cam else ''}{args.source}")
    file_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    holistic = mp.solutions.holistic.Holistic(static_image_mode=False, model_complexity=args.complexity,
                                              min_detection_confidence=0.5, min_tracking_confidence=0.5)
    transcript, idx, t0, fps_est = [], 0, time.perf_counter(), 0.0
    last = t0
    print("Running. Press Q in the video window to quit." if not args.no_window else "Running. Ctrl+C to quit.")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = (time.perf_counter() - t0) if is_cam else idx / file_fps
            idx += 1
            res = holistic.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            pose, pose_c = landmarks_to_array(res.pose_landmarks, N_POSE, use_visibility=True)
            lh, lh_c = landmarks_to_array(res.left_hand_landmarks, N_HAND)
            rh, rh_c = landmarks_to_array(res.right_hand_landmarks, N_HAND)
            kp, cf = np.concatenate([pose, lh, rh]), np.concatenate([pose_c, lh_c, rh_c])

            rec.add_frame(t, kp, cf)
            event = rec.step(t)
            if event:
                transcript.append(event)
                print(f"[{event[0]:6.1f}s] {event[1]}  ({event[2]:.0%})", flush=True)

            now = time.perf_counter()
            fps_est = 0.9 * fps_est + 0.1 / max(now - last, 1e-6)
            last = now
            if args.no_window:
                continue
            canvas = frame.copy()
            draw_skeleton(canvas, kp, cf)
            if is_cam:
                canvas = cv2.flip(canvas, 1)           # mirror for display only; the model saw the unflipped frame
            h, w = canvas.shape[:2]
            st = rec.status
            put(canvas, f"{st['state']}   hands {st['hands']:.0%}  motion {st['motion']:.3f}  {fps_est:.0f} fps", (10, 22), 0.5)
            for k, (g, p) in enumerate(st["top"]):
                put(canvas, f"{g}: {p:.0%}", (10, 50 + 24 * k), 0.6, (120, 255, 120) if k == 0 else (210, 210, 210))
            put(canvas, "  ".join(e[1] for e in transcript[-6:]) or "(no words yet)", (10, h - 14), 0.8, (60, 220, 255), 2)
            cv2.imshow("JSL live", canvas)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("c"):
                transcript.clear()
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        holistic.close()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

    print("\nTranscript:", " ".join(e[1] for e in transcript) or "(nothing recognised)")
    with open("live_transcript.txt", "w", encoding="utf-8") as f:
        for e in transcript:
            f.write(f"{e[0]:.1f}s\t{e[1]}\t{e[2]:.2f}\n")
    print("Saved live_transcript.txt")


if __name__ == "__main__":
    main()