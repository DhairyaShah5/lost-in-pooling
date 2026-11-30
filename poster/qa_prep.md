# Lost in Pooling: poster Q&A prep

CSCI 566 poster session, Mon Nov 30, SGM 124. Staff ask questions **after** the walkthrough, and **each presenter is questioned individually**.
⭐ = most likely to be asked; know these cold. Every number below comes from `report/final.pdf`.

---

## 1. The 90-second walkthrough (do this first, then take questions)

> "Big pretrained vision models cut an image into 256 squares and describe each one with a token. The standard way to use them is to **average all 256 tokens** into one vector and train a simple classifier on it. We asked: what happens to **small objects**, which fill one square out of 256?
>
> [Blindness curve] Performance drops as objects get smaller. This black line is an **oracle** that reads only the squares inside the true box, using the **same saved tokens**, and it stays at **0.97** while averaging falls to **0.86**. So the information is in the model and gets **lost at averaging**.
>
> [Resolution chart] Doubling the resolution doesn't help averaging, because the object is still the same share of the squares.
>
> [Attention examples] A small attention head, trained **without any boxes**, recovers part of the gap and actually looks at the object.
>
> [Medical chart] On X-rays and CT there's no scene to give hints, so averaging drops close to chance: **0.61 vs 0.91–0.95**.
>
> Takeaway: for small targets, **where you look** matters more than resolution."

---

## 2. Numbers cheat-sheet

| What | Number |
|---|---|
| COCO, tiny objects (<0.1% of image): average vs oracle | **0.86 vs 0.97** (gap 0.11) |
| COCO, tiny objects: attention head | **0.90** (multi-scale version 0.91) |
| COCO, big objects (>10%): every read-out | ≈ **0.99** |
| mAP, average → attention head | **0.73 → 0.80** |
| Head attention inside the box on small objects | **12–24× chance** |
| Resolution 224 → 448 px, tiny objects: average | 0.85 → 0.86 (no change) |
| Resolution 224 → 448 px, tiny objects: oracle | 0.97 → 0.99 |
| Context-only control (squares *outside* the box) | **0.862**, same as average 0.862 |
| Chest X-ray (NIH), averaging vs oracle (cross-validated) | **0.58 overall vs 0.88–0.94 per size bin** |
| Lung CT nodules (LUNA16): average vs oracle | **0.61 vs 0.95** |
| ChestX-Det10 transfer at 448 px: head vs probe | **0.77 vs 0.70** |
| Backbones tested | DINOv2 (main), CLIP, SigLIP, DINO, RAD-DINO (X-rays) |
| Head size | ~476k trainable parameters |
| Hardware | One Apple M4 laptop, 16 GB |
| Test set | 5,000 COCO val2017 images; training 9,000 + 1,000 validation |

**AUROC** = probability that a random image *with* the object scores higher than a random image *without* it. 0.5 = coin flip, 1.0 = perfect.

---

## 3. Big picture

**⭐ Q: What is your project about, in one sentence?**
Frozen vision models keep information about small objects in their patch tokens, but the standard recipe of averaging those tokens into one vector throws it away. We showed this with a controlled experiment and recovered part of it with a learned attention head.

**⭐ Q: What motivated it?**
A 2026 study of chest X-ray foundation models found that global embeddings scored at chance (AUC 0.50–0.52) on small lesions, while patch tokens inside the lesion region were near perfect. We wanted to know whether that's general and what causes it.

**Q: Why does it matter in practice?**
Many people, hospitals included, use frozen models with a linear probe because it's cheap. If the target is small, this can fail silently: good overall accuracy, bad on exactly the small cases that matter, like early nodules.

**⭐ Q: What is the main takeaway?**
The loss happens at pooling, not inside the model. Same tokens, different read-out: 0.86 vs 0.97 on tiny objects. More resolution doesn't fix averaging; looking in the right place does.

---

## 4. Method

**⭐ Q: What is a "read-out"?**
The step that turns the model's patch tokens into an answer. CLS token, mean (average), max, max-MIL, the oracle and our attention head are all different read-outs over the **same** tokens.

**⭐ Q: How do you know the loss is at pooling and not inside the model?**
We ran the model once and saved the tokens, so every read-out sees identical data with the same images, splits and training rule. The oracle reads only the object's patches and scores 0.97. Averaging the same tokens scores 0.86. Only the read-out changed, so the read-out caused the drop.

**⭐ Q: Isn't the oracle cheating? It uses the ground-truth boxes.**
Yes, deliberately. It's an **upper bound**, not a method: it measures how much the tokens contain. To keep it honest, images *without* the object get a **random box of the same typical size**, so it can only win on content, not on box statistics. With lazy negatives (whole-image average) it inflates to 0.988; we report the fair 0.973. The fair competitor is the attention head, which never sees a box.

**⭐ Q: How does the attention head work?**
For each class it gives every patch a weight; the weights sum to 1 (softmax). It takes the weighted average of the tokens and classifies that. It's the gated attention pooling from multiple-instance learning (Ilse et al. 2018), class-specific as in CLAM, about 476k parameters, trained only on image-level labels ("is there a dog?"). If the weights were uniform it would be exactly mean pooling, so mean pooling is a special case and any gain comes from **where it looks**.

**Q: What is the multi-scale head?**
The same head, but it also attends over 2× and 4× downsampled versions of the patch grid, so it can choose its scale. It is the best read-out we trained: 0.91 on tiny objects, mAP 0.815.

**⭐ Q: What does "frozen" mean? What did you actually train?**
The backbone's weights never change. We trained only the read-outs: linear classifiers and the small attention head. That's why it ran on a laptop.

**⭐ Q: Which backbone, and why?**
DINOv2 ViT-B/14 with registers, frozen. It's self-supervised, so it never saw COCO labels. Its patch tokens are known to localize objects well. Registers remove artifact tokens that corrupt the patch map. And it fits on a laptop.

**Q: Why COCO?**
Every object has a bounding box, so we know each object's size. It has 80 classes, plenty of small objects (~40% are "small"), and it's public and reproducible.

**Q: How do you measure size?**
The area of the largest instance of the class divided by the image area, in 6 bins: <0.1%, 0.1–0.3%, 0.3–1%, 1–3%, 3–10%, >10%. One patch at 224 px is 0.39% of the image, so the first two bins are smaller than one patch.

**Q: Why AUROC per size bin?**
It's threshold-free and comparable across classes, and it matches the motivating paper. For each class and bin, positives are images whose object falls in that bin and negatives are all images without the class. We macro-average over classes with at least 10 positives and get 95% confidence intervals by bootstrap.

**Q: Why squash-resize instead of a center crop?**
A crop can cut off boxes near the edges. Squashing keeps every box inside the grid. The distortion affects every read-out equally.

---

## 5. Results

**⭐ Q: Why doesn't higher resolution fix the problem?**
At 448 px the grid is 32×32 = 1,024 patches. A tiny object now covers 4 patches instead of 1, but there are 4× as many patches, so it's **the same fraction** of the average. The oracle improves (0.97 → 0.99) because it gets more patches on the object; averaging doesn't move. Global pooling depends on the object's **share of the tokens**, not how many patches it covers.

**⭐ Q: Does the attention head really look at the object, or does it just use context?**
We checked directly. On small objects the attention weight inside the true box is 12–24× what uniform attention would give, and its top patch lands inside the box 13–38% of the time depending on size. It's not perfect: for a tennis racket it looks at the player, which is a context cue. That example is on the poster.

**⭐ Q: Why isn't averaging at chance on COCO, like on X-rays?**
Context. A COCO scene hints at its objects: tennis court → racket, sink → toothbrush. We tested this with a context-only control: averaging only the patches **outside** the object scores 0.862, exactly what normal averaging scores. So on tiny objects the average is reading the scene, not the object.

**Q: Which classes does averaging lose most?**
Objects in unpredictable scenes: banana (0.46 for averaging, 0.90 for the head), motorcycle, suitcase, orange, apple. Sports equipment, whose scene predicts it, is barely lost. Across classes, the oracle gap tracks how much the scene predicts the class (Spearman −0.98).

**Q: Does this happen on other models?**
Yes, on all four tested on COCO: DINOv2, CLIP, SigLIP and DINO ViT-B/16. Global read-outs score 0.80–0.86 on tiny objects, oracles 0.90–0.97, and the head lands in between on every one. SigLIP's global vector already comes from a learned attention pool inside the model, and it's still no better, so pooling learned during pretraining doesn't solve it.

**Q: Is it the patch size or the training method that matters?**
DINO v1 has the same 16 px patch as CLIP and SigLIP but keeps the *least* small-object information (oracle 0.90). DINOv2 with 14 px keeps the most (0.97). So the pretraining recipe matters more than patch size. The *loss at averaging* (~0.10) is the same on all of them.

**Q: Why doesn't max pooling or max-MIL work, if MIL theory says it should?**
With a linear scorer and 9k training images, picking the single best patch is harder to learn than averaging. Max-MIL is also unstable across seeds (0.80 ± 0.05) and collapses on CLIP and SigLIP, whose individual patches aren't linearly separable.

**Q: Are the results statistically solid?**
Three seeds for every read-out; the head is 0.893 ± 0.005 on tiny objects. A paired bootstrap shows the head beats averaging by +0.037 on tiny objects (95% CI +0.018 to +0.055) and in mAP by +0.066. Every interval excludes zero.

**Q: What is the entropy regularizer?**
A term that pushes the attention to be sharper (λ > 0) or flatter (λ < 0). Too sharp (λ = 0.1) collapses onto a few patches and hurts. Flatter scores slightly higher AUROC but barely looks at the object. We report λ = 0, which both improves on averaging and localizes.

---

## 6. Medical images

**⭐ Q: What did you find on chest X-rays?**
NIH ChestX-ray14, 880 images with radiologist boxes. Cross-validated averaging scores 0.58, near chance, while the oracle on the same tokens scores 0.88–0.94. Every X-ray is a chest, so there's no scene to fall back on: a cliff instead of a gradual drop. The attention head, trained on 20,721 X-rays without boxes, reaches 0.73 (0.77 at 448 px).

**Q: Maybe a general model just doesn't understand X-rays?**
We tried RAD-DINO, a DINOv2 trained further on chest X-rays. It raises both sides (oracle 0.95–0.97, probes 0.77) but the gap remains. The problem is averaging, not the model's domain.

**Q: What is ChestX-Det10 and why use it?**
The same kind of NIH images, re-annotated by three radiologists with 5.4× as many boxes. The NIH box set is small, so this is a check with more data and different annotators. The cliff is the same, and the head trained on NIH transfers better than the probes: 0.77 vs 0.70 at 448 px.

**Q: What about CT?**
LUNA16 lung nodules as 2D slices (178 scans, 2,507 slices). Every nodule is smaller than one patch. Averaging scores 0.61 at every nodule size; the oracle scores 0.95 (0.99 at 448 px). The head fails here (0.59) because it had only 1,330 training slices, too few to learn where to look.

---

## 7. Extensions

**Q: What was the distillation experiment?**
Can a 224 px head be taught by a 448 px teacher to see small things? No: students gain at most 0.01. The detail isn't present in the 224 px tokens, so a teacher can't transfer it. However, running the unchanged 224 px head over the four quadrants of the 448 px tokens (tiling) recovers ¾ of the gain on COCO without training. That means you have to pay for resolution at the input.

**Q: What is the pre-deployment check?**
We found that averaging's AUROC is a predictable function of the object's share of the image. Given your typical target size and token grid, a small tool predicts how much averaging will lose before you deploy. Around 200 boxed images are enough to confirm the gap on COCO, and 50 on X-rays.

---

## 8. Skeptical questions

**⭐ Q: Why not just fine-tune the backbone?**
The question is about the frozen recipe people actually deploy, because it's cheap and reusable. Fine-tuning would change the tokens and break the same-token comparison that makes our causal argument work. Fine-tuning is a reasonable next step, though.

**⭐ Q: Why not use an object detector instead?**
Detectors need box labels for training. Our head uses only image-level labels, which are much cheaper, especially in medicine. The oracle shows what boxes *would* buy you.

**Q: Isn't 0.86 already pretty good?**
On COCO, largely because of context, as the control shows. Where context doesn't help, like X-rays and CT, the same recipe drops to 0.58–0.61. Overall accuracy hides this, which is why we evaluate by size.

**Q: What are the limitations?**
- Chest X-ray size bins are thin (1–7 findings per bin), so those intervals are wide.
- LUNA16 uses 2D slices from 2 of 10 subsets.
- Distillation was tried with one student design and one loss weight.
- Squash-resize distorts aspect ratio.
- The head closes only part of the gap (about a third to 40% on tiny COCO objects).
- ViT-Base only; no larger models.

**Q: What would you do next?**
Larger backbones, fine-tuning comparisons, heads that use more context of the patch neighborhood, more CT data for the head, and other modalities such as short sound events in audio.

**Q: Does the head hurt on large objects?**
Slightly: 0.986 vs 0.992 for averaging on objects above 10% of the image, because class-specific attention no longer averages over the whole object. The multi-scale head removes this (0.990).

---

## 9. Personal questions

**⭐ Q: What was your contribution?**
*Answer honestly; staff check this individually.* Context: each team member built their own version of the project, and the team chose Dhairya's to present. Fill in your own part:
> "Each of us developed a version of the project and we chose this one to present. My part was ______ (e.g. preparing the presentation, simplifying the poster, working through the analysis to explain it)."

**Q: What was the hardest part / what surprised you?**
- Surprise: higher resolution didn't help averaging at all, while it made the oracle near perfect.
- Surprise: averaging only the context scored exactly the same as normal averaging.

**Q: What compute did you use?**
One Apple M4 laptop with 16 GB. Caching the tokens once made everything cheap: every probe trains in under a minute.

---

## 10. If you don't know an answer

- Say: *"Good question. I'm not certain. What I can say is…"* and connect it to a result you do know.
- Point to the full report: `report/final.pdf` or `github.com/DhairyaShah5/lost-in-pooling`.
- Never invent a number.
