# Lost in Pooling

Frozen vision models do see small objects. The usual way of summarising their output throws that information away.

CSCI 566, Deep Learning and its Applications, University of Southern California, Fall 2026.
Full write-up: [`report/final.pdf`](report/final.pdf).

## The idea

A vision transformer (ViT) cuts an image into a grid of patches and outputs one feature vector per patch. The common way to reuse a frozen ViT is to collapse those vectors into a single vector for the whole image (the CLS token or the mean of the patches) and train a linear classifier on it.

We asked whether that works for small objects, such as a nodule on a chest X-ray, that cover less than one patch. To find out, we ran each backbone once, saved its patch features, and compared three ways of reading **the same saved features**:

```mermaid
flowchart LR
    A["Image"] --> B["Frozen ViT<br/>(run once)"]
    B --> C[("Saved patch<br/>features")]
    C --> D["<b>Global probe</b><br/>one vector for the whole image<br/><i>the standard recipe</i>"]
    C --> E["<b>Attention head</b><br/>learns which patches matter<br/><i>trained on image labels only</i>"]
    C --> F["<b>Oracle</b><br/>only the patches in the true box<br/><i>upper bound: needs box labels</i>"]
    D & E & F --> G{{"AUROC, split by object size"}}
```

Because the features are identical, any difference between read-outs comes from the read-out, not the backbone. The oracle is not a usable method, since it is told where the object is. It measures how much evidence the features contain. Scores are AUROC: 0.5 is chance and 1.0 is perfect.

## Main result

On small objects the information is in the patch features, but the single global vector loses much of it. The loss is about 0.1 AUROC on everyday photos and two to three times that on medical images.

| | COCO photos (4 backbones) | NIH chest X-ray | LUNA16 lung CT |
|:---|:---:|:---:|:---:|
| Global probe | 0.80 – 0.86 | 0.58 – 0.77 | 0.61 |
| Attention head | 0.82 – 0.91 | 0.73 – 0.80 | 0.59 |
| Oracle | 0.90 – 0.97 | 0.88 – 0.98 | 0.95 |
| **Lost to pooling** (oracle − probe) | **≈ 0.1** | **≈ 0.2 – 0.3** | **≈ 0.34** |

<sub>On LUNA16 the head had only 1,330 training slices and does no better than the probe.</sub>

```mermaid
%%{init: {"xyChart": {"height": 340}, "themeVariables": {"xyChart": {"plotColorPalette": "#7c5cdb, #10a37f, #f28c28, #3b82f6"}}}}%%
xychart-beta
    title "COCO, DINOv2, 224 px: AUROC by object size"
    x-axis "Object area as a share of the image" ["under 0.1%", "0.1-0.3%", "0.3-1%", "1-3%", "3-10%", "over 10%"]
    y-axis "AUROC" 0.8 --> 1.0
    line [0.973, 0.989, 0.992, 0.997, 0.998, 0.997]
    line [0.899, 0.933, 0.951, 0.966, 0.982, 0.986]
    line [0.862, 0.918, 0.928, 0.956, 0.978, 0.992]
    line [0.832, 0.892, 0.912, 0.934, 0.963, 0.978]
```

🟪 Oracle · 🟩 Attention head · 🟧 Mean probe · 🟦 CLS probe <sub>(y-axis starts at 0.8; one patch is about 0.4 % of the image)</sub>

**How to read it.** On large objects (right) every read-out scores 0.98–0.99, so a global vector is fine. As objects shrink below one patch (left), the oracle holds at 0.97 while the global probes fall to 0.83–0.86. The features did not lose the object. The averaging step did.

## Findings

### 1. The evidence survives every backbone we tried

```mermaid
%%{init: {"xyChart": {"height": 320}, "themeVariables": {"xyChart": {"plotColorPalette": "#7c5cdb, #10a37f, #f28c28"}}}}%%
xychart-beta
    title "COCO objects under 0.1% of the image, 224 px"
    x-axis ["DINOv2", "CLIP", "SigLIP", "DINO"]
    y-axis "AUROC" 0.75 --> 1.0
    bar [0.973, 0.935, 0.934, 0.900]
    bar [0.899, 0.910, 0.872, 0.824]
    bar [0.862, 0.838, 0.847, 0.804]
```

🟪 Oracle · 🟩 Attention head · 🟧 Best global probe <sub>(bars are layered, not stacked)</sub>

Read each bar from the bottom up. Orange is what the standard recipe gets, green is what the attention head adds, and purple is what is still left behind. The order is the same on all four backbones, whether trained on images alone (DINOv2, DINO) or with text (CLIP, SigLIP), so the loss comes from pooling, not from any one model. DINOv2 has the most evidence in its features and leaves the most unused.

<details>
<summary>Exact numbers</summary>

| Backbone | CLS probe | Mean probe | Attention head | Oracle | Lost to pooling |
|:---|---:|---:|---:|---:|---:|
| DINOv2 ViT-B/14-reg | 0.832 | 0.862 | 0.899 (multi-scale 0.908) | 0.973 | 0.111 |
| CLIP ViT-B/16 | 0.832 | 0.838 | 0.910 (multi-scale 0.913) | 0.935 | 0.097 |
| SigLIP ViT-B/16 | 0.824 | 0.847 | 0.872 (multi-scale 0.878) | 0.934 | 0.087 |
| DINO ViT-B/16 | 0.804 | 0.798 | 0.824 (multi-scale 0.822) | 0.900 | 0.096 |

Attention heads are seed 0. Over three seeds they average 0.893 (DINOv2), 0.892 (CLIP) and 0.875 (SigLIP). Every other column is in `results/`.

</details>

### 2. What the global vector keeps is the scene

<img src="report/figures/perclass__dinov2_vitb14_reg__res224.png" width="460" alt="Per-class AUROC on small COCO objects: mean probe against oracle">

Each dot is one of the 41 COCO classes with at least 10 small instances (under 0.3 % of the image). Every dot sits above the diagonal, so the oracle beats the global probe on every class. How far above depends on the scene. Objects that can turn up anywhere score poorly with the global probe (banana 0.46, motorcycle 0.61, suitcase 0.66). Objects whose surroundings give them away score near 1.0 (tennis racket, kite), because a tennis court already implies a racket. The attention head helps most where the probe is worst: it lifts banana from 0.46 to 0.90.

A control makes this direct. Train the oracle on the patches **outside** the box instead of inside. On COCO objects under 0.1 % this scores 0.862, exactly the mean probe's score. Without the object's own patches you get the same answer, so on small objects the global vector is mostly reading the background.

### 3. Medical images lose more, because there is no scene to lean on

Every chest X-ray shows a chest, so the background says nothing about the finding. The global probe has nothing to fall back on.

```mermaid
%%{init: {"xyChart": {"height": 320}, "themeVariables": {"xyChart": {"plotColorPalette": "#7c5cdb, #3b82f6, #f28c28, #9ca3af"}}}}%%
xychart-beta
    title "NIH chest X-ray, DINOv2, 224 px (5-fold CV, 880 boxed images)"
    x-axis "Lesion area as a share of the image" ["0.3-1%", "1-3%", "3-10%", "over 10%"]
    y-axis "AUROC" 0.4 --> 1.0
    line [0.911, 0.936, 0.927, 0.884]
    line [0.639, 0.650, 0.685, 0.673]
    line [0.612, 0.630, 0.680, 0.689]
    line [0.5, 0.5, 0.5, 0.5]
```

🟪 Oracle · 🟦 CLS probe · 🟧 Mean probe · ⬜ chance <sub>(the 0.1–0.3 % bin holds a single finding and is left out)</sub>

On COCO the read-outs come together for large objects. On X-rays they never do: the gap is 0.2–0.3 at **every** lesion size, including enlarged hearts and large effusions. The radiology-specific RAD-DINO backbone raises both lines (oracle 0.95–0.97) but leaves the gap.

```mermaid
%%{init: {"xyChart": {"height": 320}, "themeVariables": {"xyChart": {"plotColorPalette": "#7c5cdb, #3b82f6, #f28c28, #a0522d, #9ca3af"}}}}%%
xychart-beta
    title "LUNA16 CT slices, DINOv2, 224 px (5-fold CV, 2,507 slices)"
    x-axis "Nodule diameter" ["0-5 mm", "5-8 mm", "8-12 mm", "12-20 mm", "over 20 mm"]
    y-axis "AUROC" 0.4 --> 1.0
    line [0.935, 0.942, 0.969, 0.960, 0.967]
    line [0.607, 0.624, 0.613, 0.632, 0.459]
    line [0.614, 0.624, 0.585, 0.632, 0.501]
    line [0.616, 0.625, 0.579, 0.634, 0.490]
    line [0.5, 0.5, 0.5, 0.5, 0.5]
```

🟪 Oracle · 🟦 CLS probe · 🟧 Mean probe · 🟫 Outside-the-box control · ⬜ chance

Every lung nodule is smaller than one patch. The oracle scores 0.94–0.97 at every size. The global probes score about 0.61 at every size, and the outside-the-box control traces the same line, so whatever the global vector knows comes from the rest of the slice, not the nodule. (Above 20 mm the probes fall below chance. These are 80 slices of large masses, and the nodule-free slices they are compared with come from the same scans and share the same anatomy.)

### 4. More pixels help read-outs that pick patches, not global averages

```mermaid
%%{init: {"xyChart": {"height": 320, "width": 520}, "themeVariables": {"xyChart": {"plotColorPalette": "#7c5cdb, #10a37f, #f28c28, #3b82f6"}}}}%%
xychart-beta
    title "COCO objects under 0.1%, DINOv2"
    x-axis ["224 px input", "448 px input"]
    y-axis "AUROC" 0.8 --> 1.0
    line [0.973, 0.994]
    line [0.873, 0.921]
    line [0.853, 0.858]
    line [0.824, 0.828]
```

🟪 Oracle · 🟩 Attention head · 🟧 Mean probe · 🟦 CLS probe <sub>(all trained on the same 5,000 images)</sub>

Doubling the input size gives four times as many patches. The oracle (+0.02) and the attention head (+0.05) can use them. The global probes gain less than 0.01. A small object covers more patches at 448 px, but it is still the same share of the image, and an average only sees the share. Chest X-rays behave the same way. At 448 px the oracle improves most on the smallest lesions (0.90 → 0.98 with DINOv2), the head gains 0.04, and the global probes gain at most 0.02.

### 5. The attention head learns where to look from image labels alone

![Attention of the head on small COCO objects](report/figures/attention_examples.png)

Top row: COCO test images with the true box (each object under 0.3 % of the image). Bottom row: where the head puts its weight. It was never shown a box, yet it finds the traffic light, the baseball glove and the clock.

![Attention of the head on small chest X-ray findings](report/figures/attention_examples_cxr.png)

On X-rays it lands on both nodules and the mass and comes close on the effusion, but misses the pneumothorax and the atelectasis. That fits the numbers: at 448 px the head reaches 0.77 (DINOv2) and 0.80 (RAD-DINO), well short of the oracle (0.92–0.98).

What it learns carries over to new annotators. Trained on NIH labels and tested on ChestX-Det10, a separate set of 8,339 radiologist boxes, the head beats the global probe on both backbones (0.77 vs 0.70 on DINOv2, 0.83 vs 0.80 on RAD-DINO).

### 6. There is no shortcut around resolution

```mermaid
%%{init: {"xyChart": {"height": 320, "width": 760, "showDataLabel": true}, "themeVariables": {"xyChart": {"plotColorPalette": "#10a37f"}}}}%%
xychart-beta
    title "Attention head, COCO objects under 0.1%"
    x-axis ["224 px head", "distilled 224 px head", "224 px head on 448 px features", "448 px head"]
    y-axis "AUROC" 0.85 --> 0.93
    bar [0.873, 0.884, 0.909, 0.921]
```

Can a cheap 224 px head learn what a 448 px head knows? Distilling the bigger model into it recovers about a quarter of the gain (+0.01). Running the **unchanged** 224 px head on 448 px features, with no training at all, recovers three quarters (+0.04 of +0.05). The extra information is in the higher-resolution input, not in a cleverer reading of the low-resolution features. If small objects matter, spend the budget on resolution and a patch-level read-out, not on a better probe of the pooled vector. On X-rays, distillation gains nothing (0.72–0.74 against a 0.73 baseline).

## Will pooling hurt my task?

The repository includes a check that predicts the loss before you label anything, from the token grid and the typical object size:

```bash
.venv/bin/python -m lip.eval.deploy_check --grid 16 --target-frac 0.002
```

For an object covering 0.2 % of the image on a 16 × 16 grid (half a patch), it predicts 0.89 AUROC for a global probe on natural images and 0.97 for a patch-level read-out. To confirm the gap on your own data you need about 200 boxed test images for natural photos, or about 50 for radiographs, where the gap is larger.

## Limitations

- On X-rays the attention head is still well below the oracle (RAD-DINO at 448 px: 0.80 vs 0.96–0.98).
- LUNA16 uses 2D slices from two of its ten subsets, not full 3D scans, and the head had too little data to train well there.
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
