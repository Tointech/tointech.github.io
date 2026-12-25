---
layout: post
title: Where computational pathology stands (end of 2026)
date: 2026-12-06
category: research
tags: [pathology, medical-imaging, state-of-the-field]
related_posts: false
description: "How today's computational pathology systems are built, from tile encoders to slide models and language, what each layer does well, and where the field is still weak."
og_image: /assets/img/blog/preview-computational-pathology.jpg
last_modified_at: 2026-12-25
_styles: |
  /* an enlarged figure covers the menu bar; on a phone, dense figures keep a readable size and slide sideways */
  .medium-zoom-overlay, .medium-zoom-image--opened { z-index: 1040; }
  @media (max-width: 768px) {
    .fig-scroll { overflow-x: auto; }
    .fig-scroll > * { min-width: 50rem; }
  }
# published: false # DRAFT: remove this line to publish
redirect_from: /journal/2026-12-06-computational-pathology-state/ # its address before the journal became the blog
---

Computational pathology is the use of machine learning on digitised tissue slides: the glass slides a pathologist looks at under a microscope, scanned into images. In five years it went from task-specific convolutional networks trained on a few hundred slides to **foundation models** trained on millions of slides and reused for almost everything. This note explains how today's systems are built, layer by layer, what each layer is good at, where the field is still weak, and ends with the common pipeline that nearly every current system follows.

<details markdown="1">
<summary>Contents</summary>

<!-- prettier-ignore -->
- TOC
{:toc}

</details>

## TL;DR

- A slide is a gigapixel image, so every system cuts it into thousands of small **tiles** and treats the slide as a bag of tiles.
- **Tile encoders** (foundation models such as UNI, Virchow, CONCH, H-optimus) turn each tile into a vector. They are now strong, widely available and close to each other in quality.
- A small **aggregator** (usually attention-based multiple instance learning) turns the bag of tile vectors into one slide prediction. **Slide foundation models** (TITAN, PRISM, Prov-GigaPath's slide encoder) try to pretrain this step too.
- **Vision-language models** connect slides to text: zero-shot classification, retrieval, question answering and draft reports. They are promising but not yet reliable at the slide level.
- The hard problems have moved from "a better encoder" to compute cost, evaluation that reflects real clinical use, and trustworthy language outputs.

## Why whole-slide images are a strange input

A whole-slide image (WSI) is a scan of a tissue section stained with hematoxylin and eosin (H&E): nuclei in purple, cytoplasm and stroma in pink. Three things make it unlike a normal photo.

**It is enormous.** At 40× magnification a pixel is about 0.25 µm, so a 2 × 1.5 cm piece of tissue becomes roughly 80,000 × 60,000 pixels: several gigapixels. The file is stored as a pyramid of resolutions (like map tiles), so software can read any region at any zoom without loading the whole image. No neural network can take this as one input.

**The label is for the whole slide, but the evidence is small.** A slide is labelled "lung adenocarcinoma" or "metastasis present" from the pathology report. The tissue that justifies the label may be a few hundred cells in one corner. Nobody draws boxes around it; annotating at pixel level is slow and expensive.

**Appearance varies by hospital.** Staining protocols, section thickness and scanner models change colours and textures. A model that learns "this shade of pink" instead of "this tissue architecture" breaks at the next hospital.

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-slide-to-tiles.jpg" alt="A real lymph-node whole-slide image, its tissue mask, a 20x tile grid over a region, and four example tiles: tumour cells, lymphocytes, fat and connective tissue" width="1279" height="559" loading="lazy" data-zoomable></div>
<figcaption>From glass slide to model input, on a real slide. The orange box in panel 1 is the region tiled in panel 3. Slide: CAMELYON16 <code>tumor_009</code>, a sentinel lymph node with breast cancer metastases (Radboud UMC, CC0).</figcaption>
</figure>

The standard answer is to **tile** the slide. A simple tissue detector (often a threshold on colour saturation) removes the background, then the tissue is cut into small squares, typically 224 or 256 pixels at 20× (about 0.5 µm per pixel). One slide gives anywhere from a few thousand to tens of thousands of tiles. Each tile is small enough for a standard vision model. The question then becomes: how do we go from many tile-level views back to one slide-level answer? That is the job of the layers below.

## The stack: three layers

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-stack.jpg" alt="The three layers on a real slide: tiles go through a frozen tile encoder into a feature matrix; an attention aggregator turns it into one slide vector and a map of where it looked; heads or a language model produce outputs" width="3000" height="1170" loading="lazy" data-zoomable></div>
<figcaption>The stack most current systems share, on the slide from above. Layer 1 is the expensive, reusable part; layers 2 and 3 are small and trained per task. The tiles and feature matrix are real Phikon features. No aggregator was trained here, so the map in layer 2 is a stand-in: the first unsupervised feature component, which follows the pathologists' tumour outline closely (AUROC 0.99). Slide: CAMELYON16 <code>tumor_009</code> (Radboud UMC, CC0).</figcaption>
</figure>

Almost every current system has the same three layers:

1. **Tile encoder.** A large vision model turns each tile into a vector of a few hundred to about 2,500 numbers. It is pretrained once on a huge unlabelled collection and then **frozen**: nobody retrains it for a new task.
2. **Slide aggregator.** A much smaller model takes the bag of N tile vectors and produces one slide vector. It is trained for each task, using only slide-level labels.
3. **Outputs.** A classification head, a survival or biomarker head, a retrieval index, or a language model that writes text.

This split exists because of cost. Encoding every tile of a slide with a large model takes minutes on a GPU; training a small aggregator on the stored vectors takes seconds per slide. So teams encode their slides once, save the vectors to disk, and run many experiments on top.

Background: [Vision Transformer](/notebooks/ml/vision-multimodal/vision-transformer/), [Multiple Instance Learning](/notebooks/ml/limited-labels/multiple-instance-learning/).

## Layer 1: tile foundation models

### How they are trained

A tile foundation model is a vision transformer trained with **self-supervised learning**: it learns from millions of unlabelled tiles by solving a task that needs no human labels. The recipe that won is **DINOv2** (and its predecessor iBOT): two augmented views of the same tile (different crops, colours, blur) should give similar representations, and masked parts of a tile should be predictable from the rest. No diagnosis labels are used. The model learns what tissue looks like at a general level: cells, glands, stroma, necrosis, inflammation.

A second family is trained with **image-text pairs** instead (contrastive learning, as in CLIP): images from papers, textbooks and educational videos paired with their captions. These models learn features that line up with how pathologists describe tissue, and they can classify without any training examples ("zero-shot"). More on this in layer 3.

Background: [Self-Supervised Learning](/notebooks/ml/limited-labels/self-supervised-learning/), [Contrastive Learning](/notebooks/ml/vision-multimodal/contrastive-learning/), [CLIP](/notebooks/ml/vision-multimodal/clip/).

### The main families

The vision-only families, as summarised in a 2026 benchmark:

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-models-table.png" alt="Table 1 of Kasireddy et al. 2026: summary of 11 histopathology foundation models with encoder type, dataset size, image type, self-supervised strategy, magnification, parameters and feature dimension" width="1980" height="937" loading="lazy" data-zoomable></div>
<figcaption>Table 1 from <a href="https://arxiv.org/abs/2603.15967">A Comprehensive Benchmark of Histopathology Foundation Models for Kidney Digital Pathology Images</a> (Kasireddy et al., 2026, CC BY 4.0). Dataset size: † = number of slides, †† = number of tiles. Feature dimension: * = per tile, ** = per slide, as printed in the paper.</figcaption>
</figure>

Three widely used families are not in that table: **CTransPath** (2022, a Swin transformer trained with contrastive learning on public slides, the first widely used pathology encoder), **Phikon** and **Phikon-v2** (Owkin, trained only on public slides: the first with iBOT on TCGA, the second with DINOv2 on a larger collection) and **CONCH** (a vision-language model trained on about 1.2 million image-caption pairs; see layer 3).

### What a tile encoder sees

To see what these features capture, the 8,052 tissue tiles of the slide above were passed through Phikon (Owkin's ViT-B, one of the models in the benchmark tables below) without any training. Each tile becomes 768 numbers. Two simple unsupervised views of those numbers:

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-features.jpg" alt="The slide, the first principal component of the tile features as a heatmap, tiles grouped into clusters by k-means, and the pathologists tumour outline" width="1254" height="443" loading="lazy" data-zoomable></div>
<figcaption>No labels were used for panels 2 and 3. Panel 2: the first principal component of the tile features; bright where it is high. Panel 3: k-means on the features (6 groups), named by looking at tiles from each group. Panel 4: the tumour outline drawn by pathologists. Slide: CAMELYON16 <code>tumor_009</code>, a sentinel lymph node with breast cancer metastases (Radboud UMC, CC0).</figcaption>
</figure>

The first feature component alone separates tumour tiles from the rest almost perfectly (AUROC 0.99 against the pathologists' outline), and the clusters fall along tissue types: tumour, lymphocytes, fat, connective tissue. The encoder has never seen a label for this slide. One slide with a large tumour is an illustration, not a benchmark, but it shows why a small aggregator trained on top of frozen features works so well: most of the hard work has already been done.

### What the benchmarks say

The largest openly licensed comparison is [Neidlinger et al.](https://arxiv.org/abs/2408.15823): 19 foundation models, each used as a frozen feature extractor with the same attention-MIL aggregator, on 31 slide-level tasks from 13 patient cohorts (lung, colorectal, stomach and breast cancer). Each number is a mean AUROC over five folds; models are sorted by their average.

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-perf-morphology.png" alt="AUROC of 15 foundation models on 5 morphology tasks" width="2212" height="881" loading="lazy" data-zoomable></div>
<figcaption>Morphology tasks: subtyping, Lauren classification, tumour side. CONCH, DinoSSLPath and Virchow 2 lead the average.</figcaption>
</figure>

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-perf-biomarker.png" alt="AUROC of 15 foundation models on 19 biomarker tasks" width="2178" height="1787" loading="lazy" data-zoomable></div>
<figcaption>Biomarker tasks: predicting molecular status (MSI, EBV, ESR1, KRAS, ...) from H&amp;E. Virchow 2 and CONCH share the top average (0.73).</figcaption>
</figure>

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-perf-prognosis.png" alt="AUROC of 15 foundation models on 7 prognosis tasks" width="2208" height="1011" loading="lazy" data-zoomable></div>
<figcaption>Prognosis tasks: lymph-node and distant metastasis status. All models are close to chance on several tasks. All three tables: Fig. 2C–E of <a href="https://arxiv.org/abs/2408.15823">Neidlinger et al.</a> (CC BY 4.0), redrawn from the published values at higher resolution; colour is normalised per task, as in the original.</figcaption>
</figure>

How to read these tables:

- **The top group is tight.** Averages differ by 0.01 to 0.03 AUROC between the best few models, less than the spread across tasks. Within one task, rankings often change.
- **Subtyping is easy, prognosis is hard.** Telling lung cancer subtypes apart reaches 0.95–0.99 with any model. The other morphology tasks (Lauren type, tumour side) range from 0.53 to 0.81. Predicting molecular status from H&amp;E works for some markers: the best models reach 0.86–0.92 for MSI in colorectal cancer, 0.90 for ESR1 and 0.88 for EBV. It is weaker for MSI in stomach cancer (about 0.80) and often close to chance for KRAS (at best 0.55–0.67, depending on the cohort). Prognosis stays around 0.55–0.65.
- **Vision-language training is competitive.** CONCH, trained on about 1.2 million image-caption pairs, matches Virchow 2, trained on 3.1 million slides.
- **Newer models.** This benchmark predates UNI 2 and H-optimus-1. Later comparisons, such as [PathBench](https://arxiv.org/abs/2505.20202), the [2026 kidney benchmark](https://arxiv.org/abs/2603.15967) and a [2026 breast cancer survival benchmark](https://arxiv.org/abs/2604.24679), put H-optimus-1, Virchow 2 and UNI 2 at or near the top, again with small and often overlapping differences.
- **More data helps, with diminishing returns**, and diversity (organs, stains, scanners, hospitals) matters as much as volume. Combining two encoders gives a small extra gain.

The practical conclusion: for most tasks, any of the top encoders is fine. The encoder is no longer the main bottleneck; the task, the labels and the evaluation are.

## Layer 2: from tiles to a slide

### Multiple instance learning

The slide is treated as a **bag** of tile vectors with one label for the bag. This is called multiple instance learning (MIL). The simplest aggregator averages all tile vectors, but that drowns a small tumour region in healthy tissue. The standard fix is **attention-based MIL** ([ABMIL](https://arxiv.org/abs/1802.04712)):

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-abmil.jpg" alt="Attention MIL on a real slide: five real tiles with their feature vectors and illustrative attention weights, the weighted sum and the classifier, and an unsupervised feature map painted on the slide against the pathologists tumour outline" width="3000" height="1380" loading="lazy" data-zoomable></div>
<figcaption>Attention-based MIL on real tiles and their real Phikon feature vectors. The attention weights are illustrative: a trained model gives high weight to tumour tiles and near zero to the rest. Right: what such a heatmap looks like on the slide, using the unsupervised first feature component as a stand-in, against the pathologists' outline in blue. Slide: CAMELYON16 <code>tumor_009</code> (Radboud UMC, CC0).</figcaption>
</figure>

1. A small network gives each tile a score: how relevant is this tile to the label?
2. A softmax over all tiles turns the scores into weights that sum to 1.
3. The slide vector is the weighted average of the tile vectors.
4. A classifier maps the slide vector to the label.

The whole thing is trained end to end with only the slide label. A useful side effect: the attention weights, painted back onto the slide, form a **heatmap** of where the model found its evidence. Pathologists can check whether it looked at the tumour or at a pen mark.

Popular variants add details on top: [CLAM](https://arxiv.org/abs/2004.09666) adds a loss that pushes the most and least attended tiles apart, [TransMIL](https://arxiv.org/abs/2106.00908) lets tiles attend to each other with a transformer, DSMIL combines the single most suspicious tile with the attention average. With today's strong tile encoders, a well-tuned ABMIL is still a very strong baseline; fancier aggregators help less than they used to.

### Slide foundation models

The next step is to pretrain the aggregator too, so that a slide gets a good general-purpose vector without task-specific training. Examples:

- **Prov-GigaPath** pairs its tile encoder with a LongNet slide encoder trained with masked autoencoding over the tile grid.
- **PRISM** (Paige) learns slide vectors by aligning them with the text of the pathology report.
- **[TITAN](https://arxiv.org/abs/2411.19666)** (Mahmood Lab) is trained on hundreds of thousands of slides in three stages: self-supervised over the grid of CONCH v1.5 tile features, then aligned with synthetic captions of regions, then with real pathology reports. It supports zero-shot classification, slide retrieval and report generation.

On benchmarks these models are strongest when labelled data is scarce: few-shot learning, linear probes, retrieval. With enough labels, a task-trained MIL head on good tile features is often as good. The field has not yet had its "pretrained slide encoder beats everything" moment.

## Layer 3: connecting slides to language

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-vlm.jpg" alt="Top: a real zero-shot run of PLIP on tiles of the slide, with a table of image-text scores for four tiles and a map of tumour scores over the slide. Bottom: a schematic of a generative slide-language model" width="3000" height="2070" loading="lazy" data-zoomable></div>
<figcaption>Two ways to connect slides and language. Top: a real zero-shot run with <a href="https://huggingface.co/vinid/plip">PLIP</a>, a CLIP model trained on pathology image–caption pairs; only the four text prompts were given, no labels and no training. Bottom: generative models, as a schematic; the answer text is an example of the kind of output, not a model output. Slide: CAMELYON16 <code>tumor_009</code> (Radboud UMC, CC0).</figcaption>
</figure>

### Contrastive models

Contrastive vision-language models (PLIP, QuiltNet, CONCH) train an image encoder and a text encoder so that matching image-caption pairs end up close together in a shared space. Two uses follow directly:

- **Zero-shot classification.** Write one text prompt per class ("an H&E image of lung adenocarcinoma", "... squamous cell carcinoma"), embed them, and assign each tile or slide to the closest prompt. No labelled training data needed. Accuracy is below supervised models but often surprisingly good. In the figure above, PLIP's tumour score ranks the tiles of the slide well (AUROC 0.95), but simply picking the best-matching prompt calls 60% of the non-tumour tiles "tumor": raw zero-shot scores are poorly calibrated, and in practice they need a threshold, better prompts or a few labelled examples.
- **Retrieval.** Search a slide archive with text, or find similar cases for a query image.

They also make good tile encoders for layer 1, which is why CONCH competes with vision-only models trained on much more data.

### Generative models

Generative models connect visual features to a large language model: a small **projector** maps tile or slide vectors into the language model's input space, and the language model writes text. [PathChat](https://arxiv.org/abs/2312.07814) does this for image regions and answers questions like a pathology assistant. Slide-level systems (SlideChat, PRISM's report generator, TITAN's report generation) try to describe or answer questions about a whole slide.

Known weak points:

- **Hallucination.** Fluent text about features that are not in the image.
- **Counting and measuring.** Mitotic counts, tumour percentages and margins need precise spatial reasoning that these models lack.
- **Grounding.** It is hard to check *which region* a statement is based on.
- **Context length.** Tens of thousands of tile tokens do not fit comfortably into a language model, so systems compress, sample or pool tiles first, and every choice loses some information.

Background: [Vision-Language Models](/notebooks/ml/vision-multimodal/vision-language-models/), [FLOPs and Memory of a Transformer](/notebooks/systems/scaling/transformer-flops-memory/).

## What these systems are used for

- **Diagnosis and subtyping:** cancer vs. benign, and which subtype (e.g. the five main ovarian carcinoma subtypes).
- **Grading:** Gleason grading in prostate cancer, the task behind the PANDA challenge.
- **Detection:** lymph-node metastases (the CAMELYON challenges), small foci a tired human might miss.
- **Biomarker prediction from H&E:** predicting molecular properties, such as microsatellite instability in colorectal cancer, from the morphology alone, as a cheaper pre-screen before molecular tests.
- **Prognosis:** survival risk from the slide, sometimes combined with genomics.
- **Search and quality control:** finding similar archived cases; flagging blurry scans, folds and pen marks.

In the clinic, deployed tools are still mostly narrow: detectors and triage aids for specific organs, such as prostate cancer detection, which received the first FDA authorisation for AI in pathology in 2021. General-purpose foundation models are mostly used in research and as the base on which such narrow tools are built.

## How to read the numbers

- **Data leakage.** Many encoders were pretrained on TCGA, and many benchmarks evaluate on TCGA. A test on data the encoder has seen during pretraining flatters it.
- **Site effects.** Slides from one hospital share colour and preparation quirks, and models can learn the hospital instead of the disease. Results should be reported on **external** cohorts from hospitals not seen in training.
- **Split by patient.** Several slides from the same patient in both training and test sets inflate results.
- **Small test sets.** Many tasks have a few hundred slides; differences of 1 to 2 points are often within noise. Look for confidence intervals.
- **The metric must match the use.** A screening tool needs high sensitivity at a fixed specificity; balanced accuracy or AUROC alone can hide that.

Background: [Evaluation Metrics](/notebooks/ml/foundations/evaluation-metrics/), [Train, Validation and Test Sets](/notebooks/ml/foundations/train-validation-test/).

## Open problems

1. **Compute.** Encoding every tile of every slide with a billion-parameter model is slow and expensive. Smarter ways to decide *which* tiles to look at, and at what magnification, are an active area.
2. **Evaluation that reflects clinical use.** Benchmarks are mostly retrospective, curated and balanced; real workloads are messy, imbalanced and prospective.
3. **Rare classes.** Rare tumours are where help is most valuable and where training data is thinnest.
4. **Trustworthy language outputs.** Slide-level answers and reports need grounding (pointing at the evidence) and calibrated uncertainty before they can be used safely.
5. **Multimodal patients.** Combining slides with radiology, genomics and clinical notes in one model is still early.

## The common pipeline of current systems

Putting the layers together, this is the shape almost every current system takes, from research prototypes to commercial products:

<figure class="nb-fig">
<div class="fig-scroll"><img src="/assets/img/blog/cpath-pipeline.jpg" alt="The eight-step pipeline run on a real lymph-node slide: scan, tissue mask and tiles, encoding with a foundation model, the cached feature matrix, aggregation, the slide-level answer, a tile-level evidence map and the pathologists outline for validation" width="3000" height="2100" loading="lazy" data-zoomable></div>
<figcaption>The common pipeline on one real slide; panels a–h are steps 1–8 below. Read the top row left to right, then the bottom row right to left. Panels a–d and h show real data: the slide, its tiles, real Phikon features and the pathologists' outline. In panel e the tiles are real but the attention weights are illustrative, and panel g uses the unsupervised first feature component as a stand-in for an attention heatmap. Slide: CAMELYON16 <code>tumor_009</code>, a sentinel lymph node with breast cancer metastases (Radboud UMC, CC0).</figcaption>
</figure>

1. **Scan.** The glass slide is digitised by a slide scanner into a multi-resolution pyramid file (formats such as SVS, NDPI or MRXS; read with libraries such as OpenSlide).
2. **Preprocess.** Detect tissue (a colour or saturation threshold, or a small segmentation network), remove background, pen marks and folds, and cut the tissue into tiles at a fixed physical resolution, typically 256 × 256 pixels at 20× (about 0.5 µm per pixel). Colour normalisation was once standard; with today's encoders it is often skipped.
3. **Encode tiles.** Run every tile through a frozen tile foundation model on a GPU. This is the most expensive step.
4. **Cache features.** Store the result: one N × d matrix per slide, plus each tile's coordinates. Open-source toolkits (CLAM and its successor TRIDENT, among others) handle steps 2 to 4.
5. **Aggregate.** Train an attention-based MIL model on the cached features with slide-level labels, usually with cross-validation over patients; or use a pretrained slide encoder and fit a small head.
6. **Predict.** Classification, grading, biomarker status, survival risk, similar-case retrieval, or text from a language model.
7. **Explain.** Show the attention heatmap and the top-scoring tiles, so a pathologist can see what the prediction is based on.
8. **Validate.** Test on slides from other hospitals and scanners, compare with pathologists, and for clinical use, run prospective studies and obtain regulatory clearance.

Steps 1 to 4 are done once per slide and shared by every task; the [guide to WSI data processing](/blog/2026-12-05-wsi-data-processing/) covers steps 2 to 4 in practice, with code. Steps 5 and 6 are cheap and repeated for each new question. Steps 7 and 8 are what separate a benchmark result from a tool a hospital can trust.

## Further reading

- Ilse et al., [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712) (2018): the ABMIL aggregator.
- Lu et al., [Data-efficient and weakly supervised computational pathology on whole-slide images](https://arxiv.org/abs/2004.09666) (CLAM, 2021).
- Chen et al., [Towards a General-Purpose Foundation Model for Computational Pathology](https://arxiv.org/abs/2308.15474) (UNI, 2024).
- Lu et al., [A Visual-Language Foundation Model for Computational Pathology](https://arxiv.org/abs/2307.12914) (CONCH, 2024).
- Vorontsov et al., [Virchow: A Million-Slide Digital Pathology Foundation Model](https://arxiv.org/abs/2309.07778) (2024).
- Ding et al., [Multimodal Whole Slide Foundation Model for Pathology](https://arxiv.org/abs/2411.19666) (TITAN).
- Lu et al., [A Multimodal Generative AI Copilot for Human Pathology](https://arxiv.org/abs/2312.07814) (PathChat).
- Benchmarks: [foundation models as feature extractors](https://arxiv.org/abs/2408.15823), [PathBench](https://arxiv.org/abs/2505.20202).
