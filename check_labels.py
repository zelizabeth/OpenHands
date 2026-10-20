import json, pickle, sys
import numpy as np
import torch
from openhands.datasets import pose_transforms as T
from realtime_demo import load_model

cfg_path, ckpt = sys.argv[1], sys.argv[2]
cfg, net = load_model(cfg_path, ckpt)
split_file = cfg.data.train_pipeline.dataset.split_file
root = cfg.data.train_pipeline.dataset.root_dir
data = json.load(open(split_file))

tf = T.Compose([
    T.PoseSelect(preset="mediapipe_holistic_minimal_27"),
    T.PoseUniformSubsampling(num_frames=32),
    T.CenterAndScaleNormalize(reference_points_preset="shoulder_mediapipe_holistic_minimal_27"),
])

correct = total = 0
with torch.inference_mode():
    for i, e in enumerate(data):
        for inst in e["instances"]:
            if inst["split"] != "test":
                continue
            try:
                k = pickle.load(open(f"{root}/{inst['video_id']}.pkl", "rb"))["keypoints"]
            except FileNotFoundError:
                continue
            x = torch.from_numpy(k[..., :2]).float().permute(2, 0, 1)
            x = tf({"frames": x})["frames"].unsqueeze(0)
            pred = int(net(x).argmax(-1))
            correct += pred == i
            total += 1
            if total <= 10:
                print(f"true={e['gloss']:<12} pred={data[pred]['gloss']}")
print(f"\nmapping accuracy: {correct}/{total} = {correct/max(total,1):.1%}")