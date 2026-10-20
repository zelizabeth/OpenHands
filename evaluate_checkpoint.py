"""Compute test accuracy for a trained checkpoint.

Run from the OpenHands folder:
    python evaluate_checkpoint.py <path-to-checkpoint.ckpt> [config.yaml]
"""
import sys

from omegaconf import OmegaConf
from openhands.apis.inference import InferenceModel

ckpt = sys.argv[1]
cfg_path = sys.argv[2] if len(sys.argv) > 2 else "examples/configs/wlasl/pose_lstm_100.yaml"

cfg = OmegaConf.load(cfg_path)
cfg.pretrained = ckpt
# The docs require a test_pipeline section in the same format as valid_pipeline
cfg.data.test_pipeline = OmegaConf.create(OmegaConf.to_container(cfg.data.valid_pipeline))

model = InferenceModel(cfg=cfg)
model.init_from_checkpoint_if_available()
model.compute_test_accuracy()
