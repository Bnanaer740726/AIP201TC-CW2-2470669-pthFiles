# Model checkpoints: what is in this zip, and what is on GitHub

Submission: AIP201TC Coursework 2, Weichu Zeng, 2470669.

Learning Mall caps a single upload at **250 MB**. The course brief allows 800 MB, but the
platform limit is the binding one. Twelve full-precision ResNet-18 checkpoints
(4 strategies x 3 seeds) take 513 MB and do not compress, so they cannot all be shipped
inside the zip. Following the instructor's guidance, the checkpoint set is published in a
public GitHub release that stays available through the marking period, and the zip carries
the checkpoints that inference needs at the default settings.

## The public location

| | |
|---|---|
| Repository | https://github.com/Bnanaer740726/AIP201TC-CW2-2470669-pthFiles |
| Release | https://github.com/Bnanaer740726/AIP201TC-CW2-2470669-pthFiles/releases/tag/v1.0-cw2 |
| Checksums | `models/CHECKSUMS.sha256`, also attached to the release |

## Included in this zip (no download needed)

| File | Method | Size |
|---|---|---|
| `models/frozen_seed42.pth` | frozen ImageNet ResNet-18 + trained linear head (inference default) | 42.8 MB |
| `models/frozen_random_seed42.pth` | frozen random ResNet-18 + trained linear head (control) | 42.8 MB |
| `models/scratch_seed42.pth` | ResNet-18 trained from random initialisation | 42.8 MB |
| `models/finetune_seed42.pth` | fully fine-tuned ImageNet ResNet-18 | 42.8 MB |

With these four, `ipython code/inference.ipynb` runs offline for **every** `CW_METHOD`
value (`scratch`, `frozen_random`, `frozen`, `finetune`) at the default `CW_SEED=42`,
exactly as `README.md` describes. No network access is required and no file needs editing.

## On GitHub (the other eight, plus a complete mirror)

`*_seed43.pth` and `*_seed44.pth` for all four methods. The release additionally carries
copies of the four seed-42 files, so it is a complete 12-file set (513 MB) on its own.
Each file is byte-identical to the one produced by training.

## Restoring the full set

From the submission root (the folder containing `code/` and `models/`):

```bash
python tools/fetch_models.py          # fetch whichever checkpoints are missing
python tools/fetch_models.py --all    # fetch all twelve explicitly
```

The script uses only the Python standard library, verifies every file against
`models/CHECKSUMS.sha256`, and writes into `models/`. After it finishes, `CW_SEED=43` and
`CW_SEED=44` work exactly like the shipped seed-42 files.

Manual download works too: open the release page, download the `.pth` file, and drop it
into `models/`. The file name must be kept unchanged.

## Why the zip does not simply contain everything

| Content | Raw size | In zip |
|---|---|---|
| Report, LaTeX source, code, results, sample, cover sheet | 14.5 MB | 9.3 MB |
| Twelve checkpoints | 513.4 MB | 475.8 MB |
| **Original submission** | | **485.0 MB** (over the 250 MB cap) |
| **This submission** | | **~170 MB** (four seed-42 checkpoints) |

The checkpoint bytes are effectively incompressible (float32 weights, ~11.2 M parameters per
model), so trimming the report, the figures or the `results/` files could not close the gap;
only moving checkpoints out of the zip could.
