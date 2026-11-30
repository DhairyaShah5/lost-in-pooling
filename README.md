# Lost in Pooling

Frozen vision models do see small objects. The usual way of summarising their output throws that information away.

CSCI 566, Deep Learning and its Applications, University of Southern California, Fall 2026.
Full write-up: [`report/final.pdf`](report/final.pdf).

## The idea

A vision transformer (ViT) cuts an image into a grid of patches and outputs one feature vector per patch. The common way to reuse a frozen ViT is to collapse those vectors into a single vector for the whole image (the CLS token or the mean of the patches) and train a linear classifier on it.

We asked whether that works for small objects, such as a nodule on a chest X-ray, that cover less than one patch. To find out, we compared three ways of reading **the same saved features**:

| Read-out | What it uses | Role |
|:---|:---|:---|
| Global probe | One vector for the whole image (CLS or mean of patches) | The standard recipe |
| Attention head | A small layer that learns which patches to weight, trained on image-level labels only | Our fix |
| Oracle | Only the patches inside the ground-truth box | Upper bound: it needs box labels, so it is not a usable method |

The backbone is frozen and the features are computed once, so any difference between read-outs comes from the read-out itself. Scores are AUROC, where 0.5 is chance and 1.0 is perfect.

## Main result

On small objects the information is in the patch features, but the single global vector loses much of it. The loss is about 0.1 AUROC on everyday photos and two to three times that on medical images.

| | COCO photos (4 backbones) | NIH chest X-ray | LUNA16 lung CT |
|:---|:---:|:---:|:---:|
| Global probe | 0.80 – 0.86 | 0.58 – 0.77 | 0.61 |
| Attention head | 0.82 – 0.91 | 0.73 – 0.80 | not reported |
| Oracle | 0.90 – 0.97 | 0.88 – 0.98 | 0.95 |
| **Lost to pooling** (oracle − probe) | **≈ 0.1** | **≈ 0.2 – 0.3** | **≈ 0.34** |

![AUROC against object size on COCO with DINOv2](report/figures/blindness_curve__dinov2_vitb14_reg__res224.png)

<sub>COCO, DINOv2, 224 px. Object size grows to the right; the dotted line is one patch. Black is the oracle, green and purple are the attention heads, and the other lines are pooling-based probes. On large objects the read-outs bunch together near the top; they separate on small ones.</sub>

## Findings

1. **The evidence survives the backbone.** On COCO objects smaller than 0.1 % of the image, the oracle scores 0.90–0.97 across DINOv2, CLIP, SigLIP and DINO. The best global probe on the same features scores 0.80–0.86. The ranking (probe < head < oracle) is the same on every backbone.

2. **Medical images lose more.** On chest X-rays (DINOv2) the global probe scores 0.58 where the oracle scores 0.88–0.94. On LUNA16 CT slices the probe scores 0.61 at every nodule size, against 0.95 for the oracle. A radiology-specific backbone (RAD-DINO) raises both numbers but leaves the gap. Our explanation: a photo's surroundings hint at what is in it, but every chest X-ray looks like a chest. A control that reads only the patches *outside* the box scores the same as the global probe, so on small targets the global vector is reading the scene, not the object.

3. **Higher resolution helps the oracle, not the global probe.** Going from 224 to 448 px lifts the COCO oracle from 0.973 to 0.994 and the chest X-ray oracle to 0.96–0.98. The global probe barely moves (0.862 both times on COCO; at most +0.02 on X-rays). A small object covers more patches at higher resolution, but it is still the same fraction of the image, and the fraction is what an average sees.

4. **The attention head recovers part of the loss without box labels.** On COCO it reaches 0.90 against 0.86 for the probe, about a third of the gap. On chest X-rays at 448 px it reaches 0.77 (DINOv2) and 0.80 (RAD-DINO), still short of the oracle's 0.96–0.98. Trained on NIH labels and tested on a separate set of radiologist boxes (ChestX-Det10), it still beats the probe: 0.77 vs 0.70 and 0.83 vs 0.80.

5. **There is no shortcut around resolution.** Distilling a 448 px model into a 224 px one gains at most 0.01. Running the unchanged 224 px head on 448 px features gains 0.04 of the 0.05 a full 448 px head gets. The extra information comes from the higher-resolution input, not from a better read-out of the low-resolution features.

### COCO by backbone

Objects smaller than 0.1 % of the image, 224 px, attention heads averaged over three seeds.

| Backbone | CLS probe | Mean probe | Attention head | Oracle | Lost to pooling |
|:---|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14-reg | 0.832 | 0.862 | 0.899 (multi-scale 0.908) | 0.973 | 0.111 |
| CLIP ViT-B/16 | 0.832 | 0.838 | 0.910 (multi-scale 0.913) | 0.935 | 0.097 |
| SigLIP ViT-B/16 | 0.824 | 0.847 | 0.872 (multi-scale 0.878) | 0.934 | 0.087 |
| DINO ViT-B/16 | 0.804 | 0.798 | 0.824 (multi-scale 0.822) | 0.900 | 0.096 |

## Limitations

- On X-rays the attention head is still well below the oracle (0.80 vs 0.96–0.98 at 448 px).
- LUNA16 uses 2D slices from two of its ten subsets, not full 3D scans.
- Saving high-resolution features takes about 255 GB of disk and two days of GPU time on one laptop.
- We only tested plain ViT-B backbones.

## Future work

- Close the gap between the attention head and the oracle, for example by encouraging sparser attention or adding a few point labels.
- Zoom selectively: use a cheap 224 px pass to find likely regions, then compute 448 px features only there.
- Test other architectures (Swin, ConvNeXt, EVA-02, vision-language models) to see whether they lose small objects in the same way.
- Extend LUNA16 from 2D slices to 3D volumes.
- Fine-tune the last few backbone layers cheaply (e.g. LoRA) to see whether that raises the oracle's ceiling.

## Repository layout

```
src/lip/        library code (data, features, read-outs, models, evaluation)
scripts/        numbered pipeline steps (run in order), run_*.sh runners, demo.py
results*/       committed JSON results, per-image test scores and figures, one folder per dataset
report/         midterm and final reports (LaTeX + PDF)
slides/ poster/ presentation slides and poster
docs/           plan, data sources and layout, file formats, exact image lists (docs/data/)
checkpoints*/   trained heads and probe weights (local except checkpoints_luna/; the demo uses checkpoints/)
data/ features*/ raw data and cached features: local only, gitignored, rebuilt by the scripts
```

More detail: data sources and disk budget in [`docs/DATA.md`](docs/DATA.md), file formats and result schema in [`docs/CONTRACTS.md`](docs/CONTRACTS.md), plan and decisions in [`docs/PLAN.md`](docs/PLAN.md), progress in [`TODO.md`](TODO.md).

## Reproduce

Tested on an Apple M4 laptop (16 GB, MPS). The core COCO experiment takes under 40 minutes and about 2.4 GB of data:

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python scripts/00_download.py          # COCO val2017 + a 10k training subset
.venv/bin/python scripts/01_build_manifest.py    # image list, labels, boxes
.venv/bin/python scripts/02_extract.py           # DINOv2 features at 224 px (~7 min)
.venv/bin/python scripts/03_probes.py            # global probes
.venv/bin/python scripts/04_oracle.py            # oracle
.venv/bin/python scripts/05_train_head.py --lam 0  # attention head
.venv/bin/python scripts/07_plots.py --fig-readouts cls,mean,max,maxmil,attn,oracle
```

Tests run on synthetic data, with no download: `.venv/bin/python -m pytest -q` (59 tests).

After the core run has written `checkpoints/`, try the trained head on any image (no feature cache needed):

```bash
.venv/bin/python scripts/demo.py --image path/to/image.jpg --out demo.png
```

<details>
<summary>Full pipeline: every dataset, backbone and resolution (about two days of GPU time, 255 GB of disk)</summary>

```bash
# COCO: per-size counts and attention figure
.venv/bin/python scripts/01b_dataset_stats.py
.venv/bin/python scripts/08_attention_figure.py
# COCO at 336 and 448 px (higher-resolution training caches hold the first 5,000 training images)
.venv/bin/python scripts/02_extract.py --res 336 --limit 5000
.venv/bin/python scripts/03_probes.py --res 336 --kinds cls,mean,max && .venv/bin/python scripts/04_oracle.py --res 336
.venv/bin/python scripts/02_extract.py --res 448 --limit 5000 --batch-size 32
.venv/bin/python scripts/03_probes.py --res 448 --kinds cls,mean,max && .venv/bin/python scripts/04_oracle.py --res 448
# COCO: more backbones
.venv/bin/python scripts/02_extract.py --backbone clip_vitb16 && scripts/run_backbone.sh clip_vitb16
.venv/bin/python scripts/02_extract.py --backbone siglip_vitb16 && scripts/run_backbone.sh siglip_vitb16
.venv/bin/python scripts/12_cross_backbone.py --backbones dinov2_vitb14_reg,clip_vitb16,siglip_vitb16
# NIH chest X-rays at 224 px: labels + 40,880 images (~15 min), then both backbones
scripts/00c_download_nih_cxr.sh && .venv/bin/python scripts/13_build_cxr_manifest.py
.venv/bin/python scripts/02_extract.py --manifest data/nih_cxr/manifest.parquet --features-root features_cxr
scripts/run_cxr_backbone.sh dinov2_vitb14_reg
.venv/bin/python scripts/02_extract.py --backbone rad_dino --manifest data/nih_cxr/manifest.parquet --features-root features_cxr
scripts/run_cxr_backbone.sh rad_dino
scripts/run_cxr_seeds.sh dinov2_vitb14_reg rad_dino
.venv/bin/python scripts/09_perclass.py && .venv/bin/python scripts/10_compare.py --pairs attn:mean,oracle:mean
.venv/bin/python scripts/11_seeds.py --readouts attn --suffixes ",_s1,_s2"
.venv/bin/python scripts/15_patch_units.py
# NIH chest X-rays at 448 px (the full 20,721-image training cache is ~30 GB per backbone)
.venv/bin/python scripts/02_extract.py --manifest data/nih_cxr/manifest.parquet --features-root features_cxr --res 448 --limit 5000 --batch-size 32
scripts/run_cxr_backbone_448.sh dinov2_vitb14_reg
scripts/run_cxr_448_full.sh && scripts/run_cxr_448_full_probes.sh && scripts/run_cxr_448_full_seeds.sh 1 && scripts/run_cxr_448_full_seeds.sh 2
.venv/bin/python scripts/02_extract.py --backbone rad_dino --manifest data/nih_cxr/manifest.parquet --features-root features_cxr --res 448 --limit 5000 --batch-size 32
scripts/run_cxr_backbone_448.sh rad_dino && scripts/run_cxr_448_full_rad.sh
# context-only control (oracle protocol on the patches outside the box)
scripts/run_context.sh
# fourth backbone (DINO ViT-B/16), then extra seeds for single-seed read-outs
scripts/run_dino16.sh
.venv/bin/python scripts/12_cross_backbone.py --backbones dinov2_vitb14_reg,clip_vitb16,siglip_vitb16,dino_vitb16
scripts/run_seed_repeats.sh && scripts/run_probe_seeds.sh
# ChestX-Det10 and LUNA16 data (1.4 GB and ~13 GB)
scripts/00b_download_extras.sh
.venv/bin/python scripts/18_build_det10_manifest.py && scripts/run_det10.sh
# distillation (COCO and X-rays)
scripts/run_distill.sh coco && scripts/run_distill.sh chest
.venv/bin/python scripts/23_distill_table.py --dataset coco && .venv/bin/python scripts/23_distill_table.py --dataset chest
# LUNA16 CT slices
.venv/bin/python scripts/21_build_luna16.py --subsets subset0,subset1 && scripts/run_luna.sh && .venv/bin/python scripts/24_luna_table.py
# pre-deployment check: predicts the loss from token grid size and target size
.venv/bin/python scripts/17_deploy_check.py
.venv/bin/python -m lip.eval.deploy_check --grid 16 --target-frac 0.002
# report, slides, poster (needs tectonic)
report/build.sh && (cd slides && tectonic clinic.tex) && (cd poster && tectonic poster.tex)
```

`scripts/run_laneA.sh` and `scripts/run_laneB.sh` run the last phase as two sequential GPU jobs and skip any step whose output already exists.

</details>
