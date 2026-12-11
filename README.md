# AIP201TC Coursework 2 — Weichu Zeng (2470669)

Track A: 37-breed classification on Oxford-IIIT Pet.

## Run one-image inference

From the extracted submission directory, run this single command in the Python environment described below:

```bash
ipython code/inference.ipynb
```

It uses `sample/example.jpg`, loads `models/frozen_seed42.pth`, processes the image from its original RGB/JPEG representation to the trained classifier, and prints the predicted breed, species, softmax confidence and top three alternatives. It defaults to CPU. The notebook contains the whole inference pipeline and does not depend on variables in the training notebook, a dataset directory, a pretrained-model cache, or an internet connection. No file edits are needed.

The same notebook also opens and runs in Jupyter. Its optional environment variables are:

| Variable | Default | Values |
|---|---|---|
| `CW_INPUT` | `sample/example.jpg` | One PNG or JPEG path; relative paths are resolved from the submission directory |
| `CW_METHOD` | `frozen` | `scratch`, `frozen_random`, `frozen`, `finetune` |
| `CW_SEED` | `42` | `42`, `43`, `44` |
| `CW_DEVICE` | `cpu` | `cpu`, or `cuda` when available |

For example, on Linux/macOS:

```bash
CW_INPUT=sample/example.jpg CW_METHOD=finetune CW_SEED=42 ipython code/inference.ipynb
```

Or on PowerShell:

```powershell
$env:CW_INPUT='sample/example.jpg'; $env:CW_METHOD='finetune'; ipython code/inference.ipynb
```

The reported confidence is the classifier's softmax score over the 37 known breeds. Each checkpoint contains the full encoder and head, the class-to-index and species mappings, preprocessing settings, training configuration and selected epoch. `weights=None` is used when reconstructing the network for inference; no additional weights are downloaded.

## Environment

I used Python 3.12.3, PyTorch 2.3.0+cu121 and torchvision 0.18.0+cu121 on one NVIDIA GeForce RTX 4080 SUPER, with 31.48 GiB reported device memory. Other tested versions are pinned in `requirements.txt`. The inference command assumes that this standard Python/Jupyter environment is available. For a new environment, the dependency list can be installed with `python -m pip install -r requirements.txt`; choose the appropriate official PyTorch wheel for the intended CPU/CUDA platform.

The server uses `TORCH_CUDNN_V8_API_DISABLED=1` before importing PyTorch to select the compatible cuDNN API. The code sets this itself. GPU training uses BF16 autocast when the device supports it, with FP32 parameters and optimizer state. Validation, final testing and the default CPU inference use FP32.

## Files

| Location | Contents |
|---|---|
| `report/` | Compiled IEEE report, `main.tex`, complete bibliography, supplied `IEEEtran.cls`/`.bst`, and figure sources |
| `code/training.ipynb` | Data-processing and training calls for all strategies, with result review |
| `code/inference.ipynb` | The single standalone inference entry point |
| `code/src/coursework.py` | Raw extraction, annotation parser, custom PyTorch Dataset, model construction, training, checkpointing and evaluation |
| `code/src/statistics.py` | Exact paired McNemar test, paired breed-stratified bootstrap and Holm adjustment |
| `code/train_experiments.py` | Command-line entry point for the complete experiment |
| `code/analyze_results.py` | Numerical summaries, plots, subgroup calculations and deterministic audit-case selection |
| `models/` | Twelve selected checkpoints: four strategies × three seeds (seed 42 in this zip; seeds 43–44 in the public GitHub release, see `MODELS.md`) |
| `results/` | Split manifest, class counts, epoch histories, per-image predictions, statistical comparisons and manual error-audit log |
| `sample/` | One example raw image, with its source identified in `sample/source.txt` |
| `AIP201TC_CW2_Cover_sheet_2470669.*` | Filled original cover sheet in editable and PDF form |

No dataset or pretrained cache is included. The example is the only dataset image in the submission.

## Re-run training

The supplied checkpoints and predictions are sufficient to review and run inference. To train from raw data, put the original `images.tar.gz` and `annotations.tar.gz` in a data directory outside the submission zip. Their official sources are:

- [Image archive](https://thor.robots.ox.ac.uk/pets/images.tar.gz)
- [Annotation archive](https://thor.robots.ox.ac.uk/pets/annotations.tar.gz)

The parser also supports the raw `oxford-iiit-pet.tgz` archive from the [fast.ai mirror](https://s3.amazonaws.com/fast-ai-imageclas/oxford-iiit-pet.tgz). It extracts original JPEGs and annotation text itself; no dataset download/preprocessing wrappers are used.

Run from the submission directory:

```bash
python code/train_experiments.py --data-root /absolute/path/to/raw_data --output-root . --stage all --epochs 40 --batch-size 64 --workers 6
python code/analyze_results.py --data-root /absolute/path/to/raw_data --output-root .
python code/plot_learning_curves.py --output-root .
python code/plot_subgroups_and_effects.py --output-root .
```

Completed training runs are reused when their checkpoint and 40-epoch history are present. For a fresh experiment, set `--output-root` to a new empty directory. The second command creates the plots and selects audit cases; it preserves an existing completed manual audit. It cannot replace the visual inspection recorded in `results/error_audit.csv`.

The last two commands render the final paper figures from the saved histories and comparisons; they need no dataset or GPU. An additional implementation check can be run with `python code/verify_implementation.py --output-root . --data-root /absolute/path/to/raw_data --pretrained-weight /absolute/path/to/resnet18-f37072fd.pth`. This optional check uses CUDA and verifies raw labels/splits, cached preprocessing, all twelve checkpoints and selected epochs, frozen encoder states, and a fresh full-test pass for the three main seed-42 models. Its saved output is `results/implementation_audit.json`.

The training-only pretrained weight is `ResNet18_Weights.IMAGENET1K_V1`, file `resnet18-f37072fd.pth`, from torchvision 0.18.0. Its SHA-256 is `f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec`. A first training run needs that weight to be available in the PyTorch cache or downloadable; inference uses only the supplied checkpoints.

## Experimental protocol

The official 3,669-image test split is unchanged. Within the official 3,680-image trainval list, each breed is split 80/20 using split seed `2470669`. Exact memberships are in `results/manifest.json`. RGB conversion, 256-pixel short-side bilinear resizing, ImageNet normalization and 224-pixel input size are shared. Training adds random cropping and horizontal flipping; validation/test/inference use a center crop.

All four methods use the same ResNet-18 architecture and a 512-to-37 linear classifier. The baseline trains all parameters from random initialization; `frozen` learns only the classifier on ImageNet features; `frozen_random` is a matched control using random frozen features; `finetune` adapts the complete pretrained network. Both frozen modes keep BatchNorm in evaluation mode. All receive 40 epochs, batch size 64 and the same per-seed batch/augmentation process. Adam uses weight decay 1e-4 and initial learning rate 1e-3, except full fine-tuning uses 1e-4. StepLR reduces the rate by 0.1 after epochs 15 and 30. The earliest minimum validation-cross-entropy checkpoint is selected.

Seeds are `42`, `43`, `44`. I train and select all twelve models before examining the test set. Reported seed variation is sample standard deviation. The seed-42 paired comparisons use the same held-out images, 10,000 paired bootstrap resamples within true-breed strata (seed `2470669`), and an exact two-sided McNemar test. Holm adjustment covers the three prespecified comparisons: frozen minus scratch, frozen minus frozen-random, and fine-tuned minus frozen. Very small probabilities are retained in log space and scientific notation, avoiding a reported zero caused by floating-point underflow. Seed variation and test-case uncertainty answer different questions.

## Compile the report

Open `report/main.tex` as the main file in Overleaf and choose pdfLaTeX. The supplied IEEE class and bibliography style are included; no system fonts, absolute paths or shell escape are required. In a local TeX Live installation:

```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The cover sheet is separate from the scientific report's page limit.

## Dataset attribution

Oxford-IIIT Pet was created by O. M. Parkhi, A. Vedaldi, A. Zisserman and C. V. Jawahar: “Cats and Dogs,” CVPR 2012, pp. 3498–3505. [Dataset page](https://www.robots.ox.ac.uk/~vgg/data/pets/). The raw archive's README retains the original website image-usage conditions; the current dataset page identifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Copyright in individual images remains with their original owners. The included example is unchanged, and its dataset identifier is recorded with it.
