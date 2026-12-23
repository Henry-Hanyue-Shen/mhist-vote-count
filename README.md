# Rotation-Consistent Vote-Count Regression for MHIST

Training and ablation code for the paper

> Hanyue Shen\* and Xinling Liao\*. *Rotation-Consistent Vote-Count Regression is Effective for MHIST Classification.* VISAPP 2027. (\*equal contribution)

**The highest reported AUROC on the released MHIST partition, 0.9588 ± 0.0014 over five seeds, with a model of 22.59 million parameters.** The previous best model on this partition, ConvNeXt-L, has 196 million parameters and reaches 0.9539.

MHIST labels each colorectal polyp patch with the votes of seven pathologists. The usual target is the majority label, hyperplastic polyp (HP) or sessile serrated adenoma (SSA). Here the model predicts the vote count itself.

- A DeiT-S/16 feeds seven bounded sigmoid heads, and their sum is the predicted number of SSA votes, in (0, 7).
- Training fits the released vote count and keeps the prediction consistent across the four right-angle rotations of a patch.
- Inference averages the four views, and a count above 3.5 gives the class SSA.

## Results

Released partition, 2,175 training and 977 test patches, separated by whole slide. `results/five_seed_results.csv` holds the numbers below.

| Seed | AUROC, one view | AUROC, four views | Accuracy, one view (%) | Accuracy, four views (%) |
|---|---|---|---|---|
| 42 | 0.9540 | 0.9605 | 89.56 | 90.48 |
| 43 | 0.9565 | 0.9597 | 90.38 | 90.99 |
| 44 | 0.9544 | 0.9570 | 89.76 | 89.36 |
| 45 | 0.9550 | 0.9592 | 89.76 | 90.28 |
| 46 | 0.9522 | 0.9576 | 89.56 | 89.66 |
| Mean ± SD | 0.9544 ± 0.0016 | 0.9588 ± 0.0014 | 89.81 ± 0.34 | 90.15 ± 0.65 |

The controlled ablation retrains the full model and six variants with the same seeds, splits, batches and augmentation draws. The count target adds 2.2 percentage points of AUROC over the best model trained on the majority label, and lowers the number of misclassified test patches from 130 to 95 of 977. With the consistency term, one view of the full model matches four-view averaging of the model trained without it. `results/ablation_summary.json` and `results/ablation_agreement.json` hold every number, with all three learning rates of the majority-label variants.

| Variant | Arm | Learning rate | AUROC, one view | AUROC, four views | Accuracy, four views (%) | Full minus variant, points [95% interval] |
|---|---|---|---|---|---|---|
| Full model, retrained | `full` | 1e-4 | 0.9537 ± 0.0028 | 0.9595 ± 0.0028 | 90.26 ± 0.40 | – |
| No consistency term | `no_cons` | 1e-4 | 0.9465 ± 0.0038 | 0.9543 ± 0.0034 | 89.11 ± 0.49 | +0.53 [+0.06, +1.00] |
| Rotation augmentation | `rot_aug` | 1e-4 | 0.9510 ± 0.0075 | 0.9571 ± 0.0043 | 89.15 ± 0.80 | +0.24 [-0.26, +0.74] |
| One head | `one_head` | 1e-4 | 0.9541 ± 0.0019 | 0.9584 ± 0.0018 | 89.85 ± 0.34 | +0.11 [-0.31, +0.53] |
| Full model, target 7y | `majority` | 3e-5 | 0.9277 ± 0.0080 | 0.9378 ± 0.0061 | 86.65 ± 0.76 | +2.17 [+1.61, +2.73] |
| Bounded head, cross-entropy | `plain` | 3e-5 | 0.9249 ± 0.0072 | 0.9368 ± 0.0061 | 87.23 ± 1.18 | +2.27 [+1.39, +3.16] |
| Linear head, cross-entropy | `linear` | 1e-4 | 0.9178 ± 0.0086 | 0.9349 ± 0.0050 | 86.28 ± 0.44 | +2.46 [+1.74, +3.18] |

Points are percentage points of four-view AUROC, paired by seed. Each majority-label variant is shown at the learning rate with its highest four-view test AUROC.

## Setup

```bash
pip install -r requirements.txt
```

The code was run with Python 3.11, PyTorch 2.6 and timm 1.0.24. The ablation needs a CUDA device, and 6 GB of memory is enough.

MHIST is distributed by its authors to registered research users (Wei et al., 2021, [doi:10.1007/978-3-030-77211-6_2](https://doi.org/10.1007/978-3-030-77211-6_2)). After registration, place the files in one folder.

```
mhist/
  annotations.csv
  images/
```

## Train the model

```bash
python train.py --data-root mhist --output-dir runs/seed_42 --seed 42
```

One run takes 30 epochs, keeps the checkpoint with the lowest validation count error as `best_model.pt`, and writes one-view and four-view test AUROC and accuracy to `metrics.json`. The paper uses the seeds 42 to 46.

```bash
python export_predictions.py --data-root mhist --checkpoint runs/seed_42/best_model.pt --output predictions/seed_42.csv
python analysis/count_metrics.py predictions figure2.pdf results/ablation_agreement.json majority_lr3e-05
python analysis/model_size_figure.py analysis/model_size_data.csv results/five_seed_results.csv figure3.pdf
```

`count_metrics.py` prints the vote-count regression metrics of Table 2 and draws Figure 2. `model_size_figure.py` draws Figure 3.

## Run the ablation

```bash
python ablation/ablate.py --data-root mhist --out runs/ablation --arm full --seed 42
bash ablation/run_ablation.sh mhist runs/ablation
```

The first line is one run. The second line runs all 65 (13 settings, five seeds), skips finished runs, and writes the two summary files.

| Arm | Target | Heads | Training views |
|---|---|---|---|
| `full` | vote count | 7 | four, with the consistency term |
| `no_cons` | vote count | 7 | one |
| `rot_aug` | vote count | 7 | one, at a random right-angle rotation |
| `one_head` | vote count | 1 | four, with the consistency term |
| `majority` | 7 × majority label | 7 | four, with the consistency term |
| `plain` | majority label, cross-entropy | 1 bounded head | one |
| `linear` | majority label, cross-entropy | linear head of DeiT-S/16 | one |

## Test without MHIST

```bash
python tools/make_synthetic_data.py synthetic_data
python train.py --data-root synthetic_data --output-dir runs/smoke --epochs 1
python ablation/ablate.py --data-root synthetic_data --out runs/smoke_ablation --arm full --seed 42 --epochs 1 --smoke
```

The synthetic images are random noise in the MHIST folder layout, so these lines check the installation.

## Data terms

MHIST is released under a research-use agreement. This repository holds code and aggregate results. Images, annotations and per-image predictions stay with each registered user, and `.gitignore` keeps `runs/`, `predictions/` and the data folders out of version control.

## Citation

```bibtex
@inproceedings{shen2027votecount,
  title     = {Rotation-Consistent Vote-Count Regression is Effective for {MHIST} Classification},
  author    = {Shen, Hanyue and Liao, Xinling},
  booktitle = {Proceedings of the International Conference on Computer Vision Theory and Applications (VISAPP)},
  year      = {2027}
}
```

## License

MIT + NO CLAUDE License (MITNC-1.0), see `LICENSE`.
