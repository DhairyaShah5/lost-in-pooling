# Lost in Pooling

**Measuring and recovering small-signal evidence discarded by frozen foundation models**

CSCI 566 · Deep Learning and its Applications · University of Southern California · Fall 2026

> [!IMPORTANT]
> **On objects smaller than one patch, frozen ViTs already contain the evidence. Global pooling throws it away.**
> An oracle that reads only the patches under the object scores **0.90–0.99 AUROC**. A global probe on the *same cached tokens* scores **0.58–0.86**.
> A small attention head trained on image-level labels only recovers part of that gap.

| | COCO (4 backbones) | NIH chest X-ray | LUNA16 CT |
|:---|:---:|:---:|:---:|
| **Global probe** | 0.80 – 0.86 | 0.58 – 0.77 | 0.61 |
| **Attention head** | 0.82 – 0.91 | 0.73 – 0.80 | — |
| **Oracle region** | **0.90 – 0.97** | **0.88 – 0.98** | **0.95** |
| **AUROC lost to pooling** | ≈ 0.09 – 0.11 | **≈ 0.19 – 0.33** | **≈ 0.34** |

---

## 1. Method

Every read-out is trained and evaluated on **the same frozen, cached tokens**. Any difference between read-outs is therefore caused by the read-out, not the features.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "fontSize": "15px", "primaryColor": "#f4f4f6", "primaryBorderColor": "#c9c9cf", "primaryTextColor": "#191919", "lineColor": "#9a9aa3"}}}%%
flowchart LR
    IMG["🖼️ Image<br/><small>224 or 448 px</small>"] --> VIT["❄️ Frozen ViT-B<br/><small>DINOv2 · CLIP · SigLIP<br/>DINO · RAD-DINO</small>"]
    VIT --> TOK[("Cached fp16<br/>CLS + patch tokens<br/><small>16×16 or 32×32 grid</small>")]
    TOK --> CLS["CLS token"] --> LP1["Linear probe"]
    TOK --> MEAN["Mean of all patches"] --> LP2["Linear probe"]
    TOK --> ATT["Gated attention head<br/><small>image-level labels only</small>"]
    TOK --> ORC["Patches under GT box<br/><small>negatives: matched random box</small>"] --> LP3["Linear probe"]
    LP1 --> G(["Global read-outs"])
    LP2 --> G
    ATT --> H(["Learned read-out"])
    LP3 --> O(["Oracle ceiling"])
    G & H & O --> EVAL{{"AUROC vs relative target size<br/>= blindness curve"}}

    classDef probe fill:#fde6da,stroke:#f47230,stroke-width:2px,color:#191919
    classDef head fill:#d6f4ec,stroke:#00b894,stroke-width:2px,color:#191919
    classDef oracle fill:#e5defb,stroke:#6a4ce2,stroke-width:2px,color:#191919
    classDef frozen fill:#e8f1fc,stroke:#257de0,stroke-width:2px,color:#191919
    class CLS,MEAN,LP1,LP2,G probe
    class ATT,H head
    class ORC,LP3,O oracle
    class VIT,TOK frozen
```

---

## 2. Where the evidence goes

Each point is one backbone/dataset pair. The x-axis is what the global probe can see. The y-axis is what is actually in the tokens.
Every point sits well above where the probe alone would put it. Natural images lose about 0.1 AUROC; the medical images on the left lose two to three times as much.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "quadrant1Fill": "#eef7f3", "quadrant2Fill": "#f1ecfd", "quadrant3Fill": "#f6f6f6", "quadrant4Fill": "#fbf3ee", "quadrant1TextFill": "#2e6b57", "quadrant2TextFill": "#4b33a8", "quadrant3TextFill": "#777777", "quadrant4TextFill": "#9a5530", "quadrantPointFill": "#6a4ce2", "quadrantPointTextFill": "#191919", "quadrantXAxisTextFill": "#555555", "quadrantYAxisTextFill": "#555555", "quadrantTitleFill": "#191919", "quadrantInternalBorderStrokeFill": "#d0d0d0", "quadrantExternalBorderStrokeFill": "#d0d0d0"}, "quadrantChart": {"chartWidth": 620, "chartHeight": 620, "pointRadius": 7, "pointLabelFontSize": 13, "quadrantLabelFontSize": 15}}}%%
quadrantChart
    title Evidence in the tokens vs evidence the global vector keeps
    x-axis "Global probe weak (AUROC 0.5)" --> "Global probe strong (1.0)"
    y-axis "Oracle weak (0.5)" --> "Oracle strong (1.0)"
    quadrant-1 Moderate loss, 0.1 to 0.2 AUROC
    quadrant-2 HEAVY LOSS, over 0.3 AUROC
    quadrant-3 Tokens lack evidence
    quadrant-4 Not observed
    COCO DINOv2: [0.724, 0.946]
    COCO CLIP: [0.676, 0.87]
    COCO DINO: [0.608, 0.8]
    CXR RAD-DINO: [0.54, 0.92]
    CXR DINOv2: [0.16, 0.82]
    LUNA16 CT: [0.22, 0.9]
```

<sub>Axes are rescaled from AUROC 0.5–1.0 to 0–1. The chest X-ray oracle is plotted at the midpoint of its lesion-size-bin range. The probe is the best global probe on that backbone.</sub>

---

## 3. COCO: four backbones, one pattern

*COCO val2017, 5,000 images, macro AUROC on sub-patch targets (< 0.1 % of the image), 224 px. Heads are the mean of three seeds.*

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#6a4ce2, #00b894, #f47230"}}, "xyChart": {"width": 860, "height": 420, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "COCO sub-patch targets: read-outs over identical tokens"
    x-axis ["DINOv2", "CLIP", "SigLIP", "DINO"]
    y-axis "Macro AUROC" 0.5 --> 1.0
    bar [0.973, 0.935, 0.934, 0.9]
    bar [0.908, 0.913, 0.878, 0.824]
    bar [0.862, 0.838, 0.847, 0.804]
```

🟪 **Oracle region** &nbsp;·&nbsp; 🟩 **Attention head** &nbsp;·&nbsp; 🟧 **Global probe** &nbsp;<sub>· bars overlap; the y-axis starts at chance (0.5)</sub>

| Backbone | CLS probe | Mean probe | Attn head | Attn (multi-scale) | Oracle | Oracle bar (0.5 → 1.0) | Lost to pooling |
|:---|---:|---:|---:|---:|---:|---|---:|
| **DINOv2 ViT-B/14-reg** | 0.832 | 0.862 | 0.899 | 0.908 | **0.973** | `██████████████████▉` | +0.111 |
| **CLIP ViT-B/16** | 0.832 | 0.838 | 0.910 | 0.913 | **0.935** | `█████████████████▍` | +0.097 |
| **SigLIP ViT-B/16** | 0.824 | 0.847 | 0.872 | 0.878 | **0.934** | `█████████████████▍` | +0.087 |
| **DINO ViT-B/16** | 0.804 | 0.798 | 0.824 | 0.822 | **0.900** | `████████████████` | +0.096 |

- The ordering is the same on every backbone: **global probe < attention head < oracle**.
- **CLIP's head comes closest to its ceiling** (0.913 vs 0.935). **DINOv2 has the highest ceiling** (0.973) and so leaves the most on the table.
- Large targets score about 0.99 for every read-out. **The failure is specific to small objects.**

---

## 4. The gap holds across domains, and widens in medicine

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#6a4ce2, #00b894, #f47230"}}, "xyChart": {"width": 860, "height": 420, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "Global probe vs attention head vs oracle, same tokens"
    x-axis ["COCO", "CXR DINOv2", "CXR RAD-DINO", "LUNA16 CT"]
    y-axis "AUROC, small targets" 0.5 --> 1.0
    bar [0.973, 0.97, 0.97, 0.95]
    bar [0.899, 0.77, 0.8, 0.5]
    bar [0.862, 0.58, 0.77, 0.61]
```

🟪 **Oracle region** &nbsp;·&nbsp; 🟩 **Attention head** &nbsp;·&nbsp; 🟧 **Global probe** &nbsp;<sub>· chest X-ray rows at 448 px · LUNA16 head not reported</sub>

| Setting | Probe | Probe bar | Head | Head bar | Oracle | Oracle bar |
|:---|---:|---|---:|---|---:|---|
| **COCO · DINOv2 · 224 px** | 0.86 | `██████████████▌` | 0.90 | `████████████████` | **0.97** | `██████████████████▉` |
| **NIH CXR · DINOv2 · 448 px** | 0.58 | `███▎` | 0.77 | `██████████▊` | **0.96–0.98** | `██████████████████▊` |
| **NIH CXR · RAD-DINO · 448 px** | 0.77 | `██████████▊` | 0.80 | `████████████` | **0.96–0.98** | `██████████████████▊` |
| **LUNA16 CT · DINOv2** | 0.61 | `████▍` | — | `` | **0.95** | `██████████████████` |

<sub>Bars are scaled from chance (0.5) to 1.0. The chest X-ray probe is cross-validated: 0.58 for DINOv2 (it rises to 0.70 when trained on 20k radiographs) and 0.77 for RAD-DINO. At 448 px the CV probes do not move.</sub>

- **Chest radiographs** (NIH ChestX-ray14, 880 boxed images). The domain-specific RAD-DINO backbone lifts every read-out but **does not close the gap**.
- **LUNA16 CT** (2,507 slices). Every nodule is a sub-patch target. The global probe scores **0.61 at every nodule diameter**, against **0.95** for the oracle.
- **Context-only control.** We run the oracle protocol on the tokens *outside* the box. It matches the global probes, so **on small targets the global vector reads the scene, not the lesion.**

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#6a4ce2"}}, "xyChart": {"width": 860, "height": 400, "showDataLabel": true, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "AUROC lost to pooling (oracle minus best global probe)"
    x-axis ["COCO DINOv2", "COCO CLIP", "COCO SigLIP", "COCO DINO", "CXR RAD-DINO", "CXR DINOv2", "LUNA16 CT"]
    y-axis "AUROC gap" 0 --> 0.4
    bar [0.111, 0.097, 0.087, 0.096, 0.19, 0.33, 0.34]
```

| Setting | Best global probe | Oracle | Gap | Gap bar (0 → 0.4) |
|:---|---:|---:|---:|---|
| **COCO · DINOv2** | 0.86 | 0.97 | **0.11** | `█████▌` |
| **COCO · CLIP** | 0.84 | 0.94 | **0.10** | `████▉` |
| **COCO · SigLIP** | 0.85 | 0.93 | **0.09** | `████▍` |
| **COCO · DINO** | 0.80 | 0.90 | **0.10** | `████▊` |
| **CXR · RAD-DINO** | 0.77 | 0.96 | **0.19** | `█████████▌` |
| **CXR · DINOv2** | 0.58 | 0.91 | **0.33** | `████████████████▌` |
| **LUNA16 CT** | 0.61 | 0.95 | **0.34** | `█████████████████` |

On natural images pooling loses about 0.1 AUROC. **On medical images it loses two to three times as much.**

---

## 5. Resolution: more pixels help the oracle, never the probe

Doubling the input quadruples the number of patches. A small object then covers more patches, but it still makes up the **same fraction of all tokens**.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#6a4ce2, #00b894, #f47230"}}, "xyChart": {"width": 560, "height": 380, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "NIH chest X-ray, DINOv2: 224 px to 448 px"
    x-axis ["224 px", "448 px"]
    y-axis "AUROC" 0.5 --> 1.0
    line [0.91, 0.97]
    line [0.73, 0.77]
    line [0.58, 0.58]
```

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#6a4ce2, #f47230"}}, "xyChart": {"width": 560, "height": 380, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "COCO, DINOv2: 224 px to 448 px"
    x-axis ["224 px", "448 px"]
    y-axis "AUROC" 0.5 --> 1.0
    line [0.973, 0.994]
    line [0.862, 0.862]
```

🟪 **Oracle region** &nbsp;·&nbsp; 🟩 **Attention head** &nbsp;·&nbsp; 🟧 **Global probe**

| Read-out | COCO 224 → 448 | Δ | CXR (DINOv2) 224 → 448 | Δ |
|:---|---:|---:|---:|---:|
| 🟪 **Oracle** | 0.973 → **0.994** | **+0.021** | 0.88–0.94 → **0.96–0.98** | **≈ +0.06** |
| 🟩 **Attention head** | — |  | 0.73 → 0.77 | +0.04 |
| 🟧 **Global probe** | 0.862 → 0.862 | 0.000 | 0.58 → 0.58 | 0.00 |

> [!NOTE]
> **Global pooling tracks the fraction of tokens an object occupies, not the patches it covers.** At 448 px the RAD-DINO head reaches 0.80 ± 0.01 and the DINOv2 head 0.77 ± 0.01 (full 20,721-image cache, three seeds).

---

## 6. Transfer to new annotators: ChestX-Det10

ChestX-Det10 re-annotates 3,543 NIH images with **8,339 boxes**, 5.4× as many as the NIH set, and shows the same small-target cliff. Models trained on NIH labels, tested on the new annotations, at 448 px:

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#00b894, #f47230"}}, "xyChart": {"width": 560, "height": 360, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "Trained on NIH ChestX-ray14, tested on ChestX-Det10"
    x-axis ["DINOv2", "RAD-DINO"]
    y-axis "AUROC" 0.5 --> 1.0
    bar [0.77, 0.83]
    bar [0.7, 0.8]
```

🟩 **Attention head** &nbsp;·&nbsp; 🟧 **Global probe**

| Backbone | Probe | Probe bar | Head | Head bar | Gain |
|:---|---:|---|---:|---|---:|
| **DINOv2** | 0.70 | `████████` | **0.77** | `██████████▊` | **+0.07** |
| **RAD-DINO** | 0.80 | `████████████` | **0.83** | `█████████████▎` | **+0.03** |

The head is not fitting NIH label noise. **What it learns to attend to carries over to a different annotation protocol.**

---

## 7. Is the 448 px evidence hiding in the 224 px tokens? No.

There are two ways to give a 224 px head the benefit of 448 px. One is to **distill** a tiled 448 px teacher into it. The other is to keep the head unchanged and **tile it over 448 px tokens** at test time.

```mermaid
%%{init: {"theme": "base", "themeVariables": {"fontFamily": "trebuchet ms, verdana, arial, sans-serif", "xyChart": {"backgroundColor": "#ffffff", "titleColor": "#191919", "xAxisLabelColor": "#444444", "yAxisLabelColor": "#444444", "xAxisTitleColor": "#666666", "yAxisTitleColor": "#666666", "xAxisLineColor": "#d0d0d0", "yAxisLineColor": "#d0d0d0", "xAxisTickColor": "#d0d0d0", "yAxisTickColor": "#d0d0d0", "plotColorPalette": "#00b894"}}, "xyChart": {"width": 820, "height": 380, "showDataLabel": false, "titleFontSize": 18, "xAxis": {"labelFontSize": 13}, "yAxis": {"labelFontSize": 12}}}}%%
xychart-beta
    title "AUROC gain over the 224 px attention head"
    x-axis ["COCO distilled +0.01", "COCO tiled +0.04", "COCO 448 px +0.05", "CXR distilled ±0", "CXR 448 px +0.04"]
    y-axis "Gain in AUROC" 0 --> 0.06
    bar [0.01, 0.04, 0.05, 0, 0.04]
```

| Method | COCO | Gain | Gain bar | NIH CXR | Gain | Gain bar |
|:---|---:|---:|---|---:|---:|---|
| 224 px head (baseline) | 0.87 | — |  | 0.73 | — |  |
| Tiled-teacher distillation → 224 px student | ≤ 0.88 | ≤ +0.01 | `██` | 0.72–0.74 | ≈ 0 |  |
| Same 224 px head, **tiled over 448 px tokens** | **0.91** | **+0.04** | `████████` | not reported |  |  |
| 448 px head (teacher) | 0.92 | +0.05 | `██████████` | 0.77 | +0.04 | `████████` |

Distillation barely moves the head. Tiling the *unchanged* head over higher-resolution tokens recovers **about three quarters of the 448 px gain**.
**The extra evidence is in the higher-resolution tokens, not in a better read-out of the 224 px ones.**

---

## 8. Summary of evidence

| # | Claim | Strongest evidence |
|:-:|:---|:---|
| 1 | Small-object evidence survives in patch tokens | Oracle 0.90–0.99 on every backbone and domain |
| 2 | Global pooling discards it | Probes 0.58–0.86 on the same tokens; LUNA16 0.61 vs 0.95 |
| 3 | Pooling reads token **fraction**, not coverage | 448 px lifts the oracle, leaves the probes flat on COCO and CXR |
| 4 | The global vector reads the scene | Context-only control ≈ global probe on sub-patch targets |
| 5 | Image-level supervision recovers part of it | Head > probe everywhere; +0.07 transfer gain on ChestX-Det10 |
| 6 | Resolution is the bottleneck for 224 px heads | Distillation ≈ 0 gain; test-time tiling recovers ~75 % |

## 9. Limitations

- The head still trails the oracle on radiographs (**0.80 vs 0.96–0.98** at 448 px).
- LUNA16 uses 2D slices from two subsets, not full 3D volumes.
- High-resolution token caching costs about **255 GB** of disk and about two days of GPU time on one laptop.
- Only plain ViT-B backbones were tested.

## 10. Future work

- **Closing the weak-to-oracle gap:** sparse attention regularisation, multi-instance top-*k* token selection, or minimal point-level supervision.
- **Adaptive foveated zoom:** use a coarse 224 px attention pass to propose regions, then extract 448 px tokens only around high-saliency patches.
- **Hierarchical and non-ViT encoders:** Swin, ConvNeXt, EVA-02 and multimodal VLMs. Do they show the same blindness curve, or lose small-object evidence earlier through downsampling?
- **Volumetric 3D pooling:** extend LUNA16 to CT sub-volumes with cross-slice attention.
- **Parameter-efficient adaptation:** LoRA or spatial adapters on the final blocks, where frozen features cap the oracle.

## 11. Reproduce

Tested on an Apple M4 laptop (16 GB, MPS). The core COCO arm runs in under 40 minutes.

```bash
python3 -m venv .venv && .venv/bin/pip install -e .
.venv/bin/python scripts/00_download.py
.venv/bin/python scripts/01_build_manifest.py
.venv/bin/python scripts/02_extract.py           # DINOv2 ViT-B/14-reg, 224 px
.venv/bin/python scripts/03_probes.py
.venv/bin/python scripts/04_oracle.py
.venv/bin/python scripts/05_train_head.py --lam 0
```

The full pipeline is in the repository README. Tests: `.venv/bin/python -m pytest -q` (59 tests). Full tables and intervals: `report/final.pdf`, `results*/`.

<sub>Charts are Mermaid. They render natively on GitHub, GitLab, Obsidian, Notion and VS Code (built-in preview or a Mermaid extension). Every chart has a table with the same numbers. This file is generated by `gen_md.py`.</sub>
