# 👐OpenHands: Sign Language Recognition Library

> _Making Sign Language Recognition Accessible_

Check the documentation on how to use the library:  
**[ReadTheDocs: 👐OpenHands](https://openhands.readthedocs.io)**

## Installation

- For stable version: `pip install --upgrade OpenHands`
- For latest development version: `pip install git+https://github.com/AI4Bharat/OpenHands`

## License

This project is released under the [Apache 2.0 license](LICENSE.txt).

## Datasets used

Please cite the respective datasets if you used them in your research. Also check the licensing terms for the dataset used.

| Dataset         | Link |
| --------------- | ----------- |
| AUTSL           | [Link](https://chalearnlap.cvc.uab.es/dataset/40/description/)       |
| CSL             | [Link](http://home.ustc.edu.cn/~pjh/openresources/cslr-dataset-2015/index.html)        |
| DEVISIGN         | [Link](http://vipl.ict.ac.cn/homepage/ksl/data.html)       |
| GSL             | [Link](https://vcl.iti.gr/dataset/gsl/)        |
| INCLUDE         | [Link](https://sign-language.ai4bharat.org/#/INCLUDE)       |
| LSA64           | [Link](http://facundoq.github.io/datasets/lsa64/)        |
| WLASL           | [Link](https://dxli94.github.io/WLASL/)        |

## Extraction of poses

For datasets without the pose data, poses can be extracted from the videos using [this script](scripts/mediapipe_extract.py). 
## Citation

If you find our work useful in your research, please consider citing us:

```BibTeX
@misc{2021_openhands_slr_preprint,
      title={OpenHands: Making Sign Language Recognition Accessible with Pose-based Pretrained Models across Languages}, 
      author={Prem Selvaraj and Gokul NC and Pratyush Kumar and Mitesh Khapra},
      year={2021},
      eprint={2110.05877},
      archivePrefix={arXiv},
      primaryClass={cs.CL}
}

@inproceedings{
      nc2022addressing,
      title={Addressing Resource Scarcity across Sign Languages with Multilingual Pretraining and Unified-Vocabulary Datasets},
      author={Gokul NC and Manideep Ladi and Sumit Negi and Prem Selvaraj and Pratyush Kumar and Mitesh M Khapra},
      booktitle={Thirty-sixth Conference on Neural Information Processing Systems Datasets and Benchmarks Track},
      year={2022},
      url={https://openreview.net/forum?id=zBBmV-i84Go}
}
```










###########################################EDIT###############################################################
------------------------------------------MY README----------------------------------------------------------
##############################################################################################################
# OpenHands sign-language recognition (WLASL baseline)

Pose-based sign recognition using AI4Bharat's OpenHands library, trained on the
WLASL (American Sign Language) pose files. This is the baseline for the Jamaican
Sign Language (JSL) translator project.

Everything below is run in **PowerShell** on Windows, using **uv** and **Python 3.9**,
on a CPU-only machine (Ryzen 7, no NVIDIA GPU).

---

## 0. Folder layout

```
MP_09_openhands\                  <- outer folder, holds the virtual environment
├── .venv\                        <- Python 3.9 environment (created with uv)
└── OpenHands\                    <- inner folder: RUN EVERYTHING FROM HERE
    ├── data\wlasl_poses_pickle\  <- 21,095 pose .pkl files (not committed to git)
    ├── examples\run_classifier.py          <- training entry point
    ├── examples\configs\wlasl\             <- yaml configs
    │   ├── pose_lstm_100.yaml              <- 100-class run
    │   └── pose_lstm_2000.yaml             <- 2000-class run (largest)
    ├── openhands\datasets\assets\wlasl_metadata\splits\
    │                                       <- asl100 / asl300 / asl1000 / asl2000 .json
    ├── evaluate_checkpoint.py              <- test accuracy for a checkpoint
    ├── webcam_test.py                      <- record a clip from the webcam and predict
    ├── setup_patches.py                    <- re-applies fixes inside installed packages
    └── slr_experiments\                    <- training outputs (checkpoints, logs)
```

Common mistake: running a command from the outer `MP_09_openhands` folder.
Scripts and config paths only work from the **inner** `OpenHands` folder.

---

## 1. Start a session (every time)

```powershell
cd C:\Users\eliza\Desktop\MP_09_openhands
.venv\Scripts\Activate.ps1
cd OpenHands
```

The prompt should start with `(.venv)` and end with `\OpenHands>`.

Quick check that the data is in place (should print `21095`):

```powershell
(Get-ChildItem data\wlasl_poses_pickle -Filter *.pkl).Count
```

---

## 2. Train

### Largest dataset: WLASL2000 (2000 classes)

```powershell
python examples/run_classifier.py --config-path=configs/wlasl/ --config-name=pose_lstm_2000 hydra.run.dir=./slr_experiments/WLASL2000/LSTM/
```

- Measured on this machine: about 5 minutes 10-25 seconds per epoch.
- 100 epochs is roughly 8.5-9 hours. Early stopping (patience 30) may end it sooner.
- Keep the laptop plugged in and turn off sleep/hibernate. Do not close the terminal.
- Expect modest accuracy (2000 classes, ~7 training clips each). Treat it as a baseline.
- Checkpoints: `slr_experiments\WLASL2000\LSTM\experiments\wlasl2000\lstm\`

### Smaller dataset: WLASL100 (100 classes)

```powershell
python examples/run_classifier.py --config-path=configs/wlasl/ --config-name=pose_lstm_100 hydra.run.dir=./slr_experiments/WLASL100/LSTM/
```

- Much faster per epoch than the 2000-class run, and the best choice for demos.
- Checkpoints: `slr_experiments\WLASL100\LSTM\experiments\wlasl100\lstm\`

### Quick smoke test

Set `max_epochs: 2` in the yaml, run the command, then set it back. If the progress
bar runs and `val_acc` is logged, the setup works. (Accuracy near zero after 2 epochs
is normal.)

### Resume an interrupted run

In the yaml, uncomment `resume_from_checkpoint` under `trainer:` and point it at the
full path of a `.ckpt` file. Then run the same command.

### Config settings worth knowing

| Setting | Where | Notes |
|---|---|---|
| `trainer.gpus` | yaml | `0` = CPU. Use `1` only with an NVIDIA GPU and a CUDA build of torch |
| `trainer.max_epochs` | yaml | 100 for real runs, 2 for smoke tests |
| `num_workers` | yaml (both dataloaders) | Keep `0` on Windows |
| `split_file` | yaml (both pipelines) | Chooses the dataset: `asl100.json`, `asl300.json`, `asl1000.json`, `asl2000.json` |
| `dirpath` | yaml (`exp_manager`) | Where checkpoints go, relative to the run folder |
| `hydra.run.dir` | command line | The run folder for this experiment |

To train another size (300 or 1000 classes): copy a yaml, change `split_file` in BOTH
pipelines (train and valid), change `dirpath`, and use a new `hydra.run.dir`.

Note: Hydra changes the working directory to `hydra.run.dir` while training, so
outputs (`logs\`, `experiments\`) appear inside the run folder, not in `OpenHands\`.

---

## 3. Find checkpoints and measure test accuracy

List checkpoints:

```powershell
Get-ChildItem -Recurse slr_experiments -Filter *.ckpt | Select-Object FullName
```

Evaluate every checkpoint of a run (change `$dir` for other runs):

```powershell
$dir = "C:\Users\eliza\Desktop\MP_09_openhands\OpenHands\slr_experiments\WLASL100\LSTM\experiments\wlasl100\lstm"
Get-ChildItem $dir -Filter *.ckpt | ForEach-Object {
    Write-Host "=== $($_.Name)"
    python evaluate_checkpoint.py $_.FullName examples/configs/wlasl/pose_lstm_100.yaml
}
```

For the 2000-class model, use the `pose_lstm_2000.yaml` config and that run's checkpoint folder.

### Results so far (WLASL100, pose LSTM, test split, 258 videos)

| Checkpoint | Test accuracy |
|---|---|
| `epoch=88-step=8010.ckpt` | 41.09% |
| `epoch=89-step=8100.ckpt` | 40.70% |
| `epoch=95-step=8640.ckpt` | 41.09% (best, used for the webcam test) |

Chance level for 100 classes is 1%. The checkpoints in `experiments\wlasl\lstm\`
(`epoch=0`, `epoch=1`) come from a 2-epoch smoke test on the 2000-class split and
should be ignored.

The best checkpoint was chosen on the same test videos, so the number is slightly
optimistic. Expect lower accuracy on webcam clips.

### WLASL2000, pose LSTM, test split (2878 videos)
| epoch=48 | 12.27% (best) |
| epoch=66 | 12.13% |
| epoch=69 | 12.13% |
---


## 4. Webcam test

```powershell
python webcam_test.py "C:\Users\eliza\Desktop\MP_09_openhands\OpenHands\slr_experiments\WLASL100\LSTM\experiments\wlasl100\lstm\epoch=95-step=8640.ckpt"
```

- Click the video window, press `SPACE` (3-second countdown, then it records), `Q` quits.
- Sign one of the 100 ASL words in the WLASL100 vocabulary. The model only knows those.
- Keep both hands, upper body and face in frame, with good front lighting.
- The result is the top 5 words with confidence in the terminal and top 3 on the video.

Status when this README was written: the environment fixes in section 8 had been
applied (MediaPipe 0.10.14 works without crashing), but a successful live prediction
had not yet been confirmed. If it fails, start with the troubleshooting table.

Also known: the script reloads the model for every clip, so it is slow, and it
predicts one word per clip. A faster live version (model loaded once, rolling buffer,
smoothing) was planned but needs the repo's keypoint-extraction code
(`generate_pose.py`) and the layout of the training pickles to match exactly. The
pickles hold `keypoints` of shape (T, 75, 3) and `confidences` of shape (T, 75).

---

## 5. Training curves

```powershell
tensorboard --logdir slr_experiments\WLASL2000\LSTM
```

Open the address it prints. Use `slr_experiments\WLASL100\LSTM` for the other run.

---

## 6. Rebuild the environment from scratch

Use this on a new computer or if `.venv` breaks. Needs git and [uv](https://docs.astral.sh/uv/).

```powershell
cd C:\Users\eliza\Desktop\MP_09_openhands
uv venv --python 3.9
.venv\Scripts\Activate.ps1
cd OpenHands

# 1. PyTorch (CPU build)
uv pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cpu

# 2. Build tools, then the repo itself (build isolation breaks on this old setup.py)
uv pip install "setuptools<81" wheel
uv pip install -e . --no-build-isolation

# 3. Pinned versions that work together (versions seen working on this machine)
uv pip install hydra-core omegaconf "pytorch-lightning==1.7.7" "torchmetrics==0.10.3" "numpy<1.24" "tensorboard==2.16.2" "mediapipe==0.10.14" "opencv-contrib-python<4.10"

# 4. Re-apply the fixes inside installed packages
python setup_patches.py
```

If `-e .` fails because of a dependency pin, run it again with `--no-deps` and install
any `ModuleNotFoundError` packages one by one with `uv pip install <name>`.

After step 3, check that nothing moved the important versions:

```powershell
uv pip list | findstr /i "numpy mediapipe protobuf tensorboard torch opencv lightning"
```

You want numpy 1.23.x, mediapipe 0.10.14, protobuf 4.25.x, tensorboard 2.16.2,
pytorch-lightning 1.7.7. If numpy changed, run `uv pip install "numpy<1.24"` again.

Dataset: download the pre-extracted WLASL pose files from the dataset table in
https://github.com/AI4Bharat/OpenHands and extract the `.pkl` files into
`OpenHands\data\wlasl_poses_pickle\`.

Save the environment for GitHub (run inside the activated venv, not globally):

```powershell
uv pip freeze > requirements.txt
```

Then open `requirements.txt` and delete any `-e file:///...` line. If torch shows
`+cpu`, remove that suffix and put `--extra-index-url https://download.pytorch.org/whl/cpu`
on the first line.

---

## 7. Edits made to the repo itself

These are already applied in the working copy and are committed with it. If you start
from a fresh clone of the original OpenHands, reapply them.

1. `openhands\models\ssl\dpc_rnn.py` (two places, around lines 57 and 196): in the
   `__init__` argument lists, change `encoder,` to `encoder=None,`. The original has a
   parameter without a default after parameters with defaults, which is a SyntaxError.
2. `openhands\core\exp_utils.py`: remove the line
   `from pytorch_lightning.loggers.base import LoggerCollection`, and at the end of
   `configure_loggers` replace
   `logger_list = LoggerCollection(logger_list)` and
   `trainer.logger_connector.configure_logger(logger_list)` with the single line
   `trainer._logger_connector.configure_logger(logger_list)`.

`setup_patches.py` handles two more fixes inside installed packages:

- `pytorchvideo`: renames `torchvision.transforms.functional_tensor` to
  `torchvision.transforms._functional_tensor`.
- `pytorch_lightning\core\optimizer.py`: disables the strict scheduler type check
  (`not isinstance(scheduler, LRSchedulerTypeTuple) and ` becomes `False and `).

Run `python setup_patches.py` again after reinstalling or upgrading those packages.

---

## 8. Troubleshooting

| Error | Fix |
|---|---|
| `No module named 'hydra'` | `uv pip install hydra-core omegaconf`. Do not install the package called `hydra`; it needs a C++ compiler |
| `No module named 'pkg_resources'` | `uv pip install "setuptools<81"` |
| `No module named 'openhands'` | From the inner folder: `uv pip install -e . --no-build-isolation` |
| `No module named 'torchvision.transforms.functional_tensor'` | `python setup_patches.py` |
| `SyntaxError: non-default argument follows default argument` | Fix 1 in section 7 |
| `Primary config directory not found` | Use `--config-path=configs/wlasl/` (relative to the `examples` folder, not `examples/configs/...`) |
| `can't open file '...\examples\run_classifier.py'` or a script "not found" | You are in the outer folder. `cd OpenHands` |
| `Neither tensorboard nor tensorboardX is available` | `uv pip install "tensorboard==2.16.2"` |
| `cannot import name 'runtime_version' from 'google.protobuf'` | tensorboard is too new for protobuf 4.x: `uv pip install "tensorboard==2.16.2"` |
| `LoggerCollection was deprecated ... removed` | `uv pip install "pytorch-lightning==1.7.7"` |
| `np.Inf was removed in the NumPy 2.0 release` | `uv pip install "numpy<1.24"` |
| `'Trainer' object has no attribute 'logger_connector'` | Fix 2 in section 7 |
| `lr scheduler CosineAnnealingLR doesn't follow PyTorch's LRScheduler API` | `python setup_patches.py` |
| `accuracy() missing 1 required positional argument: 'task'` | `uv pip install "torchmetrics==0.10.3"` |
| `cv2.error ... The function is not implemented` (imshow) | Keep exactly one OpenCV: `uv pip uninstall opencv-python opencv-python-headless opencv-contrib-python`, then `uv pip install "opencv-contrib-python<4.10"` |
| Webcam script exits silently after `Found 100 classes` | MediaPipe 1.x crashes. Use `uv pip install "mediapipe==0.10.14"` (0.8.x versions have no wheel for this setup) |
| `Microsoft Visual C++ 14.0 or greater is required` | You tried to build a package from source. Check the package name; you should not need C++ tools |
| `Missing logger folder: logs\lightning_logs` | Informational, not an error |
| Many `pin_memory` / `num_workers` / `gpus` deprecation warnings | Harmless |

---

## 9. Where this is heading: Jamaican Sign Language

The ASL model cannot recognise JSL signs. What carries over is the pipeline (video, then
MediaPipe keypoints, then a classifier), the training and evaluation code, and possibly
the ASL weights as a starting point for fine-tuning. The vocabulary and grammar must be
learned from JSL data.

Deliverables, roughly in order:

1. Scope and vocabulary spec (which signs and phrases, accuracy and latency targets)
2. Data collection protocol, consent forms and ethics approval
3. JSL dataset: videos, keypoints, labels, splits that hold out whole signers
4. Trained JSL recognizer with experiments (from scratch vs ASL-initialised; LSTM vs ST-GCN vs transformer)
5. Real-time engine (model loaded once, live MediaPipe, rolling buffer, sign start/end detection)
6. Language layer (smoothing, phrases, JSL to English for the supported set)
7. Web app (live captions, speech, a "that was wrong" feedback button)
8. Avatar module for text to sign (parallel track)
9. Evaluation with Deaf and hearing users, with fluent signers reviewing translations
10. Final package: repo, requirements, demo video, report, limitations

Use the same MediaPipe version for extracting training keypoints and for the live
engine, otherwise accuracy drops silently.

---

## 10. Git notes

Do not commit `data\`, `.venv\`, `logs\`, `experiments\`, `slr_experiments\` or `*.ckpt`.
`OpenHands` was cloned from AI4Bharat's repo and contains its own `.git` folder: either
fork the original on GitHub and push there, or delete `OpenHands\.git` before committing
it as part of the outer project. The original is Apache 2.0, so keep its LICENSE file.