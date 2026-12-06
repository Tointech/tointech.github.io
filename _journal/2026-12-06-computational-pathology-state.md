---
layout: post
title: Where computational pathology stands (end of 2026)
date: 2026-12-06
tags: [pathology, medical-imaging, state-of-the-field]
related_posts: false
published: false # DRAFT: remove this line to publish
---

<!--
DRAFT. Each section has a one-line goal and prompts to answer; delete the prompts as you write.
Check every model name, number and "current SOTA" claim against the papers before publishing.
Background the reader may need lives in the notebook; link it rather than re-explaining.
-->

_A snapshot of the field as I see it from inside a PhD on whole-slide images. I plan to revise it every 6 to 12 months._

## TL;DR

<!-- 3 to 5 bullets a busy reader can stop after. E.g.:
- Tile encoders are largely a solved, commoditised layer; the open problems moved up to the slide.
- Slide-level models exist but nobody agrees how to evaluate them.
- The real bottleneck is compute at encoding time, not model capacity.
-->

## Why pathology is a strange imaging problem

<!-- Goal: the reader understands why WSIs break normal vision pipelines.
- Size: a gigapixel slide becomes tens of thousands of 256x256 tiles at 20x.
- Labels are at the slide level (one diagnosis per slide), the evidence is in a few tiles.
- Stain, scanner and site variation.
Link: [Multiple Instance Learning](/notebooks/ml/vision-multimodal/multiple-instance-learning/) for the slide-label / tile-evidence setup.
-->

## Layer 1: tile encoders (foundation models)

<!-- Goal: the families, what changed, and why it stopped being the interesting part.
- Self-supervised vision encoders: UNI, Virchow, Prov-GigaPath, and successors (check current versions and sizes).
- Vision-language encoders: CONCH and successors, trained on image-caption pairs.
- What the benchmarks say, and how small the gaps between top encoders now are.
Links: [Vision Transformer](/notebooks/ml/vision-multimodal/vision-transformer/),
[Contrastive Learning](/notebooks/ml/vision-multimodal/contrastive-learning/),
[CLIP](/notebooks/ml/vision-multimodal/clip/).
-->

## Layer 2: from tiles to a slide

<!-- Goal: how a bag of tile embeddings becomes a slide prediction.
- MIL aggregators: attention-based MIL (ABMIL), CLAM, TransMIL and the like.
- Pretrained slide encoders (TITAN and similar): do they beat a well-tuned MIL head?
- Where FOCUS fits (my group's slide classifier).
Link: [Multiple Instance Learning](/notebooks/ml/vision-multimodal/multiple-instance-learning/).
-->

## Layer 3: slide-level vision-language models

<!-- Goal: what "chat with a slide" can and cannot do today.
- Pathology assistants and slide VLMs (check the current crop).
- Typical failures: counting, rare subtypes, grounding an answer in a region, hallucinated findings.
- Context length: why thousands of tile tokens hurt, and the token-compression line of work.
Links: [Vision-Language Models](/notebooks/ml/vision-multimodal/vision-language-models/),
[FLOPs and Memory of a Transformer](/notebooks/systems/scaling/transformer-flops-memory/).
-->

## The cost nobody reports: encoding

<!-- Goal: one clear argument from my own work.
- Encoding every 20x tile with a large encoder costs minutes per slide; the model on top is cheap.
- Most compression methods select tokens only after encoding everything, so they save the cheap part.
- Hint at the direction (select before you encode) without giving away unpublished results.
-->

## Labels and supervision

<!-- Goal: where the labels come from and why that matters.
- Slide labels from reports, weak and noisy.
- Pathologists are faster and more reliable at ruling classes out ("not HGSC") than naming one:
  complementary labels, and learning from them when some are wrong (my CLL work).
- Zero-shot with VLM encoders as a baseline that is surprisingly hard to beat.
Link: [Evaluation Metrics](/notebooks/ml/foundations/evaluation-metrics/).
-->

## Evaluation: what the benchmarks miss

<!-- Goal: an honest view of the numbers.
- Same public cohorts reused everywhere (TCGA, CAMELYON, ...); leakage through pretraining data.
- Balanced accuracy vs. what a pathologist needs (rare-class recall, calibration).
- External validation across sites and scanners.
-->

## Open problems I care about

<!-- 3 to 5 items, each one sentence + why it matters. -->

## What I'd read first

<!-- 5 to 8 links: one survey, one encoder paper, one MIL paper, one slide-VLM paper, one benchmark. -->
