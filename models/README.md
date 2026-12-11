# models/

ResNet-18 checkpoints for AIP201TC Coursework 2 (Weichu Zeng, 2470669).

## Present in this folder

`frozen_seed42.pth`, `frozen_random_seed42.pth`, `scratch_seed42.pth`,
`finetune_seed42.pth`. These cover all four `CW_METHOD` values at the default seed, so
`ipython code/inference.ipynb` runs offline with no editing and no downloads.

## Missing from this folder: seeds 43 and 44

Six files (`*_seed43.pth`, `*_seed44.pth`) are too large to fit under the 250 MB upload cap
of Learning Mall and are published in a public GitHub release instead:

- https://github.com/Bnanaer740726/AIP201TC-CW2-2470669-pthFiles/releases/tag/v1.0-cw2

Restore them from the submission root with one command:

```bash
python tools/fetch_models.py --all
```

`CHECKSUMS.sha256` in this folder lists the SHA-256 of all twelve files, so downloaded
copies can be checked. See `../MODELS.md` for the full explanation.
