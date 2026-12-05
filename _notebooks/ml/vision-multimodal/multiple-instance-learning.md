---
title: Multiple Instance Learning
status: seed
updated: 2026-12-05
order: 5
tags: [pathology, weak-supervision]
aliases: [MIL, Whole-Slide Images, Computational Pathology]
---
> **Why it matters.** A whole-slide image is a gigapixel scan of a tissue section, far too large for any network to see at once, and its label (tumour or not, subtype, outcome) belongs to the whole slide, not to any pixel. Multiple instance learning treats the slide as a *bag* of thousands of tile *instances* with one bag label, and learns which tiles matter: the standard way to train slide-level models in computational pathology without pixel annotations.

**Builds on:** [[Attention]] · [[Vision Transformer]] · [[Contrastive Learning]] · [[CLIP]] · [[Vision-Language Models]] · [[Evaluation Metrics]] · [[Train, Validation and Test Sets]]<br>**Leads to:** [[AI Systems]]
{: .nb-path}

*Not written yet — outline below.*

## To write
- **The setting.** A slide at 40× magnification (about 0.25 µm per pixel) is on the order of 100,000 × 100,000 pixels; after removing background it gives thousands to tens of thousands of 224×224 or 256×256 tiles. Only the slide has a label. Standard MIL assumption: a bag is positive if and only if at least one instance is positive (one tumour focus makes the slide positive).
- **The pipeline.** A frozen tile encoder (ImageNet CNN, or better a [[ViT]] pre-trained on pathology tiles with [[Contrastive Learning|self-supervised learning]]) turns each tile into an embedding $$h_k$$; features are computed once and cached; a small aggregator pools the bag into one vector $$z$$ and a classifier predicts the slide label. Pooling must be permutation-invariant, since tiles have no natural order.
- **Max and mean pooling.** Max matches the standard assumption but sends gradient through a single tile; mean uses every tile but dilutes a small lesion (1 tumour tile in 1,000 contributes 0.1%). Example idea: a bag of 5 tiles with one tumour tile, comparing the pooled score under max, mean and attention.
- **Attention-based MIL (Ilse et al. 2018).** Learn the pooling weights: $$a_k = \exp\big(w^\top \tanh(V h_k)\big) / \sum_j \exp\big(w^\top \tanh(V h_j)\big)$$ and $$z = \sum_k a_k h_k$$, a [[Softmax]] over tiles. The gated variant multiplies $$\tanh(V h_k)$$ elementwise by $$\mathrm{sigm}(U h_k)$$. The weights $$a_k$$ double as a heatmap of where the model looked. Later aggregators use [[Transformer]] layers over the tile embeddings to model interactions between tiles.
- **Why it matters in computational pathology.** Weak supervision from routine diagnoses or outcomes scales to thousands of slides with no pixel annotation; slide embeddings feed survival prediction, biomarker prediction and [[Vision-Language Models]] for report generation. Evaluate with AUC ([[Evaluation Metrics]]), and split train/validation/test **by patient**, never by tile or slide, or results leak.
- **Figure idea.** Slide → grid of tiles → bag of embeddings → attention weights drawn as a heatmap over the slide → slide-level prediction.

## Learn more
- [Ilse, Tomczak and Welling, Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712): the MIL formulation, permutation-invariant pooling, and the attention and gated-attention operators.
- [Chen et al., SimCLR](https://arxiv.org/abs/2002.05709): the kind of self-supervised recipe used to pre-train tile encoders on unlabelled slides.
- [Dive into Deep Learning](https://d2l.ai/): the attention-pooling sections of the Attention Mechanisms and Transformers chapter, for attention as a learned weighted average.
