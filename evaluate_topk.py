"""Top-1 / top-5 / top-10 accuracy and a per-class report for a checkpoint.

Run from the inner OpenHands folder with the virtual environment active:
    python evaluate_topk.py <checkpoint.ckpt> <config.yaml>

Example:
    python evaluate_topk.py "slr_experiments\\WLASL2000\\LSTM\\experiments\\wlasl2000\\lstm\\epoch=48-step=43757.ckpt" examples/configs/wlasl/pose_lstm_2000.yaml

Writes per_class_accuracy.csv (one row per word, worst first) to the current folder.
"""
import csv
import sys

import torch
from omegaconf import OmegaConf
from openhands.apis.inference import InferenceModel

if len(sys.argv) < 3:
    raise SystemExit(__doc__)

ckpt, cfg_path = sys.argv[1], sys.argv[2]

cfg = OmegaConf.load(cfg_path)
cfg.pretrained = ckpt
# The docs require a test_pipeline section in the same format as valid_pipeline
cfg.data.test_pipeline = OmegaConf.create(OmegaConf.to_container(cfg.data.valid_pipeline))

model = InferenceModel(cfg=cfg)
model.init_from_checkpoint_if_available()
dataloader = model.datamodule.test_dataloader()
id_to_gloss = dataloader.dataset.id_to_gloss

KS = (1, 5, 10)
correct = {k: 0 for k in KS}
total = 0
per_class = {}  # word -> [top-1 hits, number of test clips]

with torch.no_grad():
    for batch in dataloader:
        logits = model.model(batch["frames"].to(model._device)).cpu()
        top_ids = logits.topk(min(max(KS), logits.shape[-1]), dim=-1).indices
        for row, label in zip(top_ids, batch["labels"]):
            label = int(label)
            ranked = row.tolist()
            total += 1
            for k in KS:
                if label in ranked[:k]:
                    correct[k] += 1
            word = id_to_gloss[label]
            stats = per_class.setdefault(word, [0, 0])
            stats[1] += 1
            stats[0] += int(ranked[0] == label)

print(f"\nTest clips: {total}")
for k in KS:
    print(f"Top-{k:<2} accuracy: {100.0 * correct[k] / total:6.2f}%  ({correct[k]} correct)")

rows = sorted(
    ((word, hits, n, hits / n) for word, (hits, n) in per_class.items()),
    key=lambda r: (r[3], r[0]),
)
never_right = sum(1 for r in rows if r[1] == 0)
print(f"Words with at least one test clip: {len(rows)}")
print(f"Words the model never gets right (top-1): {never_right}")

with open("per_class_accuracy.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["word", "correct", "test_clips", "top1_accuracy"])
    for word, hits, n, acc in rows:
        writer.writerow([word, hits, n, f"{acc:.3f}"])
print("Saved per_class_accuracy.csv")

print("\nBest 10 words:")
for word, hits, n, acc in rows[::-1][:10]:
    print(f"  {word:<20} {hits}/{n}")