import sys
from omegaconf import OmegaConf
from openhands.core.exp_utils import get_trainer
from openhands.apis.classification_model import ClassificationModel

if __name__ == "__main__":
    cfg = OmegaConf.load(sys.argv[1])
    trainer = get_trainer(cfg)
    model = ClassificationModel(cfg=cfg, trainer=trainer)
    model.init_from_checkpoint_if_available()
    model.fit()