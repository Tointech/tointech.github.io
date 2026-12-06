---
layout: post
title: Where computational pathology stands (end of 2026)
date: 2026-12-06
tags: [pathology, medical-imaging, state-of-the-field]
related_posts: false
published: false # DRAFT: remove this line to publish
---

Computational pathology is the use of machine learning on digitised tissue slides: the glass slides a pathologist looks at under a microscope, scanned into images. In five years it went from task-specific convolutional networks trained on a few hundred slides to **foundation models** trained on millions of slides and reused for almost everything. This note explains how today's systems are built, layer by layer, what each layer is good at, where the field is still weak, and ends with the common pipeline that nearly every current system follows.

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
<svg viewBox="0 0 680 225" width="680" role="img" aria-label="A whole-slide image is reduced to a tissue mask and then cut into small tiles">
<defs><marker id="cp1-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="cp1-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text class="tb tc" x="105" y="26">Whole-slide image</text>
<rect class="fb" x="20" y="38" width="170" height="120" rx="5"/>
<rect class="ax thin" x="20" y="38" width="170" height="120" rx="5"/>
<ellipse class="f2" fill-opacity="0.35" cx="90" cy="100" rx="48" ry="36"/>
<ellipse class="f2" fill-opacity="0.35" cx="138" cy="90" rx="30" ry="26"/>
<path class="c2" d="M40,143 q8,-10 16,0 t16,0" />
<text class="ts tc" x="105" y="178">~80,000 × 60,000 px at 40×</text>
<text class="ts tc" x="105" y="192">(about 0.25 µm per pixel)</text>
<line class="c1" x1="198" y1="98" x2="248" y2="98" marker-end="url(#cp1-a)"/>
<text class="tb tc" x="340" y="26">Tissue mask</text>
<rect class="fb" x="255" y="38" width="170" height="120" rx="5"/>
<rect class="ax thin" x="255" y="38" width="170" height="120" rx="5"/>
<ellipse class="f3" fill-opacity="0.55" cx="325" cy="100" rx="48" ry="36"/>
<ellipse class="f3" fill-opacity="0.55" cx="373" cy="90" rx="30" ry="26"/>
<text class="ts tc" x="340" y="178">background and pen marks</text>
<text class="ts tc" x="340" y="192">are thrown away</text>
<line class="c1" x1="433" y1="98" x2="483" y2="98" marker-end="url(#cp1-a)"/>
<text class="tb tc" x="575" y="26">Tiles at 20×</text>
<rect class="fb" x="490" y="38" width="170" height="120" rx="5"/>
<rect class="ax thin" x="490" y="38" width="170" height="120" rx="5"/>
<rect class="f3" fill-opacity="0.35" x="509" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="509" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="520" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="520" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="520" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="520" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="531" y="123" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="542" y="123" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="553" y="123" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="564" y="123" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="575" y="123" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="586" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="586" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="586" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="586" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="586" y="112" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="597" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="597" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="597" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="597" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="608" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="608" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="608" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="608" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="619" y="68" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="619" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="619" y="90" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="619" y="101" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="630" y="79" width="9.5" height="9.5"/>
<rect class="f3" fill-opacity="0.35" x="630" y="90" width="9.5" height="9.5"/>
<text class="ts tc" x="575" y="178">256 × 256 px each; thousands</text>
<text class="ts tc" x="575" y="192">to tens of thousands per slide</text>
<text class="ts tc" x="225" y="88">detect</text>
<text class="ts tc" x="460" y="88">cut</text>
</svg>
<figcaption>From glass slide to model input. The scanned image is far too large for any network, so systems keep only tissue and cut it into small tiles. Each tile is processed on its own.</figcaption>
</figure>

The standard answer is to **tile** the slide. A simple tissue detector (often a threshold on colour saturation) removes the background, then the tissue is cut into small squares, typically 224 or 256 pixels at 20× (about 0.5 µm per pixel). One slide gives anywhere from a few thousand to tens of thousands of tiles. Each tile is small enough for a standard vision model. The question then becomes: how do we go from many tile-level views back to one slide-level answer? That is the job of the layers below.

## The stack: three layers

<figure class="nb-fig">
<svg viewBox="0 0 710 250" width="710" role="img" aria-label="Three layers: a tile encoder turns tiles into vectors, an aggregator turns vectors into one slide vector, heads or a language model produce outputs">
<defs><marker id="cp2-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="cp2-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="f3" fill-opacity="0.3" x="18" y="92" width="40" height="40" rx="5"/>
<rect class="ax thin" x="18" y="92" width="40" height="40" rx="5"/>
<rect class="f3" fill-opacity="0.44999999999999996" x="23" y="97" width="40" height="40" rx="5"/>
<rect class="ax thin" x="23" y="97" width="40" height="40" rx="5"/>
<rect class="f3" fill-opacity="0.6" x="28" y="102" width="40" height="40" rx="5"/>
<rect class="ax thin" x="28" y="102" width="40" height="40" rx="5"/>
<text class="ts tc" x="42" y="160">N tiles</text>
<line class="c1" x1="68" y1="117" x2="98" y2="117" marker-end="url(#cp2-a)"/>
<rect class="f1" fill-opacity="0.28" x="100" y="82" width="125" height="70" rx="5"/>
<rect class="ax thin" x="100" y="82" width="125" height="70" rx="5"/>
<text class="tb tc" x="162.5" y="108">Tile encoder</text>
<text class="ts tc" x="162.5" y="123">foundation model,</text>
<text class="ts tc" x="162.5" y="136">usually frozen</text>
<line class="c1" x1="227" y1="117" x2="257" y2="117" marker-end="url(#cp2-a)"/>
<rect class="f1" fill-opacity="0.25" x="262" y="84" width="52" height="8" rx="1"/>
<rect class="f1" fill-opacity="0.35" x="262" y="95" width="52" height="8" rx="1"/>
<rect class="f1" fill-opacity="0.45" x="262" y="106" width="52" height="8" rx="1"/>
<rect class="f1" fill-opacity="0.55" x="262" y="117" width="52" height="8" rx="1"/>
<rect class="f1" fill-opacity="0.65" x="262" y="128" width="52" height="8" rx="1"/>
<rect class="f1" fill-opacity="0.75" x="262" y="139" width="52" height="8" rx="1"/>
<text class="ts tc" x="288" y="160">N × d</text>
<line class="c1" x1="320" y1="117" x2="350" y2="117" marker-end="url(#cp2-a)"/>
<rect class="f2" fill-opacity="0.28" x="352" y="82" width="125" height="70" rx="5"/>
<rect class="ax thin" x="352" y="82" width="125" height="70" rx="5"/>
<text class="tb tc" x="414.5" y="108">Slide aggregator</text>
<text class="ts tc" x="414.5" y="123">attention MIL or</text>
<text class="ts tc" x="414.5" y="136">slide encoder</text>
<line class="c1" x1="479" y1="117" x2="507" y2="117" marker-end="url(#cp2-a)"/>
<rect class="f2" fill-opacity="0.6" x="510" y="108" width="52" height="8" rx="1"/>
<text class="ts tc" x="536" y="134">1 × d</text>
<rect class="fm" x="582" y="24" width="122" height="48" rx="5"/>
<rect class="ax thin" x="582" y="24" width="122" height="48" rx="5"/>
<text class="tb tc" x="643" y="45.5">Task head</text>
<text class="ts tc" x="643" y="60.5">subtype, grade</text>
<line class="cm" x1="564" y1="112" x2="580" y2="48" marker-end="url(#cp2-m)"/>
<rect class="fm" x="582" y="86" width="122" height="48" rx="5"/>
<rect class="ax thin" x="582" y="86" width="122" height="48" rx="5"/>
<text class="tb tc" x="643" y="107.5">Risk / biomarker</text>
<text class="ts tc" x="643" y="122.5">survival, mutation</text>
<line class="cm" x1="564" y1="112" x2="580" y2="110" marker-end="url(#cp2-m)"/>
<rect class="fm" x="582" y="148" width="122" height="48" rx="5"/>
<rect class="ax thin" x="582" y="148" width="122" height="48" rx="5"/>
<text class="tb tc" x="643" y="169.5">Language model</text>
<text class="ts tc" x="643" y="184.5">report, Q&amp;A</text>
<line class="cm" x1="564" y1="112" x2="580" y2="172" marker-end="url(#cp2-m)"/>
<text class="ts tc" x="162" y="236">Layer 1: tiles → vectors</text>
<text class="ts tc" x="414" y="236">Layer 2: vectors → slide</text>
<text class="ts tc" x="643" y="236">Layer 3: outputs</text>
</svg>
<figcaption>The stack most current systems share. Layer 1 is the expensive, reusable part; layers 2 and 3 are small and trained per task.</figcaption>
</figure>

Almost every current system has the same three layers:

1. **Tile encoder.** A large vision model turns each tile into a vector of a few hundred to about 1,500 numbers. It is pretrained once on a huge unlabelled collection and then **frozen**: nobody retrains it for a new task.
2. **Slide aggregator.** A much smaller model takes the bag of N tile vectors and produces one slide vector. It is trained for each task, using only slide-level labels.
3. **Outputs.** A classification head, a survival or biomarker head, a retrieval index, or a language model that writes text.

This split exists because of cost. Encoding every tile of a slide with a large model takes minutes on a GPU; training a small aggregator on the stored vectors takes seconds per slide. So teams encode their slides once, save the vectors to disk, and run many experiments on top.

Background: [Vision Transformer](/notebooks/ml/vision-multimodal/vision-transformer/), [Multiple Instance Learning](/notebooks/ml/vision-multimodal/multiple-instance-learning/).

## Layer 1: tile foundation models

### How they are trained

A tile foundation model is a vision transformer trained with **self-supervised learning**: it learns from millions of unlabelled tiles by solving a task that needs no human labels. The recipe that won is **DINOv2** (and its predecessor iBOT): two augmented views of the same tile (different crops, colours, blur) should give similar representations, and masked parts of a tile should be predictable from the rest. No diagnosis labels are used. The model learns what tissue looks like at a general level: cells, glands, stroma, necrosis, inflammation.

A second family is trained with **image-text pairs** instead (contrastive learning, as in CLIP): images from papers, textbooks and educational videos paired with their captions. These models learn features that line up with how pathologists describe tissue, and they can classify without any training examples ("zero-shot"). More on this in layer 3.

Background: [Contrastive Learning](/notebooks/ml/vision-multimodal/contrastive-learning/), [CLIP](/notebooks/ml/vision-multimodal/clip/).

### The main families

| Model | From | Training | Data (approx.) |
| --- | --- | --- | --- |
| CTransPath (2022) | Sichuan Univ. et al. | Swin transformer, contrastive | ~15M tiles, public slides |
| UNI / UNI 2 (2024–25) | Mahmood Lab, Mass General Brigham | ViT-L / ViT-H, DINOv2 | ~100K slides / ~350K slides |
| Virchow / Virchow 2 (2024) | Paige, MSKCC | ViT-H, DINOv2 | ~1.5M slides / ~3.1M slides |
| Prov-GigaPath (2024) | Microsoft, Providence | ViT-g tiles + LongNet slide encoder | ~1.3B tiles from ~171K slides |
| H-optimus-0 / -1 (2024–25) | Bioptimus | ViT-g, DINOv2-style | hundreds of thousands to ~1M slides |
| Phikon / Phikon-v2 (2023–24) | Owkin | ViT, iBOT | public data (TCGA and others) |
| CONCH / CONCH v1.5 (2024) | Mahmood Lab | vision-language (CoCa) | ~1.2M image-caption pairs |

### What the benchmarks say

Independent benchmarks that run many encoders through the same tasks reach a consistent picture:

- The **top group is tight**. Virchow 2, H-optimus-1, UNI 2 and CONCH usually lead, and the gaps between them are small compared with the differences between tasks and datasets. A [benchmark of tile encoders as feature extractors](https://arxiv.org/abs/2408.15823) found the vision-language CONCH on par with Virchow 2, which was trained on far more slides. [PathBench](https://arxiv.org/abs/2505.20202), which compares 19 models, ranks Virchow 2 and H-optimus-1 highest overall.
- **More data helps, with diminishing returns.** Going from ~100K to millions of slides helps, but the curve is flattening. Diversity (organs, stains, scanners, hospitals) seems to matter as much as volume.
- **Combining encoders** (concatenating or distilling several) gives a small further gain, which suggests they learn partly different things.

The practical conclusion: for most tasks, picking any top encoder is fine. The encoder is no longer the main bottleneck.

## Layer 2: from tiles to a slide

### Multiple instance learning

The slide is treated as a **bag** of tile vectors with one label for the bag. This is called multiple instance learning (MIL). The simplest aggregator averages all tile vectors, but that drowns a small tumour region in healthy tissue. The standard fix is **attention-based MIL** ([ABMIL](https://arxiv.org/abs/1802.04712)):

<figure class="nb-fig">
<svg viewBox="0 0 720 250" width="720" role="img" aria-label="Attention-based multiple instance learning: score each tile, take a weighted average, classify">
<defs><marker id="cp3-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="cp3-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="f1" fill-opacity="0.3" x="20" y="34" width="70" height="22" rx="2"/>
<rect class="ax thin" x="20" y="34" width="70" height="22" rx="2"/>
<text class="t tc" x="55" y="49">h1</text>
<line class="cm" x1="92" y1="45" x2="128" y2="45" marker-end="url(#cp3-m)"/>
<rect class="f2" fill-opacity="0.6" x="312" y="37" width="11.1111" height="16" rx="2"/>
<text class="ts" x="329.111" y="49">a = 0.04</text>
<line class="cm" x1="292" y1="45" x2="308" y2="45" marker-end="url(#cp3-m)"/>
<rect class="f1" fill-opacity="0.3" x="20" y="72" width="70" height="22" rx="2"/>
<rect class="ax thin" x="20" y="72" width="70" height="22" rx="2"/>
<text class="t tc" x="55" y="87">h2</text>
<line class="cm" x1="92" y1="83" x2="128" y2="83" marker-end="url(#cp3-m)"/>
<rect class="f2" fill-opacity="0.6" x="312" y="75" width="86.1111" height="16" rx="2"/>
<text class="ts" x="404.111" y="87">a = 0.31</text>
<line class="cm" x1="292" y1="83" x2="308" y2="83" marker-end="url(#cp3-m)"/>
<rect class="f1" fill-opacity="0.3" x="20" y="110" width="70" height="22" rx="2"/>
<rect class="ax thin" x="20" y="110" width="70" height="22" rx="2"/>
<text class="t tc" x="55" y="125">h3</text>
<line class="cm" x1="92" y1="121" x2="128" y2="121" marker-end="url(#cp3-m)"/>
<rect class="f2" fill-opacity="0.6" x="312" y="113" width="16.6667" height="16" rx="2"/>
<text class="ts" x="334.667" y="125">a = 0.06</text>
<line class="cm" x1="292" y1="121" x2="308" y2="121" marker-end="url(#cp3-m)"/>
<rect class="f1" fill-opacity="0.3" x="20" y="148" width="70" height="22" rx="2"/>
<rect class="ax thin" x="20" y="148" width="70" height="22" rx="2"/>
<text class="t tc" x="55" y="163">h4</text>
<line class="cm" x1="92" y1="159" x2="128" y2="159" marker-end="url(#cp3-m)"/>
<rect class="f2" fill-opacity="0.6" x="312" y="151" width="125" height="16" rx="2"/>
<text class="ts" x="443" y="163">a = 0.45</text>
<line class="cm" x1="292" y1="159" x2="308" y2="159" marker-end="url(#cp3-m)"/>
<rect class="f1" fill-opacity="0.3" x="20" y="186" width="70" height="22" rx="2"/>
<rect class="ax thin" x="20" y="186" width="70" height="22" rx="2"/>
<text class="t tc" x="55" y="201">hN</text>
<line class="cm" x1="92" y1="197" x2="128" y2="197" marker-end="url(#cp3-m)"/>
<rect class="f2" fill-opacity="0.6" x="312" y="189" width="8.33333" height="16" rx="2"/>
<text class="ts" x="326.333" y="201">a = 0.03</text>
<line class="cm" x1="292" y1="197" x2="308" y2="197" marker-end="url(#cp3-m)"/>
<text class="ts tc" x="55" y="24">tile vectors</text>
<rect class="f2" fill-opacity="0.15" x="130" y="30" width="160" height="180" rx="5"/>
<rect class="ax thin" x="130" y="30" width="160" height="180" rx="5"/>
<text class="tb tc" x="210" y="91.5">Attention net</text>
<text class="ts tc" x="210" y="106.5">small MLP gives each</text>
<text class="ts tc" x="210" y="119.5">tile a score;</text>
<text class="ts tc" x="210" y="132.5">softmax over all tiles</text>
<text class="ts tc" x="210" y="145.5">turns scores into</text>
<text class="ts tc" x="210" y="158.5">weights that sum to 1</text>
<text class="ts tc" x="385" y="24">attention weights</text>
<circle class="fb" cx="560" cy="121" r="24"/><circle class="ax" cx="560" cy="121" r="24"/>
<text class="tb tc" x="560" y="126">Σ a·h</text>
<line class="c1" x1="505" y1="121" x2="534" y2="121" marker-end="url(#cp3-a)"/>
<line class="c1" x1="585" y1="121" x2="616" y2="121" marker-end="url(#cp3-a)"/>
<rect class="fm" x="618" y="96" width="92" height="50" rx="5"/>
<rect class="ax thin" x="618" y="96" width="92" height="50" rx="5"/>
<text class="tb tc" x="664" y="118.5">Classifier</text>
<text class="ts tc" x="664" y="133.5">→ class</text>
<text class="ts tc" x="560" y="162">slide vector</text>
<text class="ts tc" x="360" y="238">The weights double as a heatmap: high-weight tiles are where the model found its evidence.</text>
</svg>
<figcaption>Attention-based MIL. The slide label supervises the whole bag; the model learns which tiles matter on its own.</figcaption>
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
- **[TITAN](https://arxiv.org/abs/2411.19666)** (Mahmood Lab) is trained on hundreds of thousands of slides in two stages: self-supervised over the grid of CONCH v1.5 tile features, then aligned with synthetic region captions and real reports. It supports zero-shot classification, slide retrieval and report generation.

On benchmarks these models are strongest when labelled data is scarce: few-shot learning, linear probes, retrieval. With enough labels, a task-trained MIL head on good tile features is often as good. The field has not yet had its "pretrained slide encoder beats everything" moment.

## Layer 3: connecting slides to language

<figure class="nb-fig">
<svg viewBox="0 0 710 330" width="710" role="img" aria-label="Contrastive vision-language models align images and captions; generative ones feed slide features into a language model">
<defs><marker id="cp4-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="cp4-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<text class="tb" x="15" y="22">Contrastive (CLIP-style): match images to text</text>
<rect class="f3" fill-opacity="0.4" x="20" y="40" width="46" height="46" rx="5"/>
<rect class="ax thin" x="20" y="40" width="46" height="46" rx="5"/>
<text class="ts tc" x="43" y="102">tile</text>
<line class="c1" x1="70" y1="63" x2="98" y2="63" marker-end="url(#cp4-a)"/>
<rect class="f1" fill-opacity="0.28" x="100" y="38" width="120" height="50" rx="5"/>
<rect class="ax thin" x="100" y="38" width="120" height="50" rx="5"/>
<text class="tb tc" x="160" y="67">Image encoder</text>
<line class="c1" x1="222" y1="63" x2="268" y2="88" marker-end="url(#cp4-a)"/>
<rect class="fm" x="15" y="118" width="205" height="50" rx="5"/>
<rect class="ax thin" x="15" y="118" width="205" height="50" rx="5"/>
<text class="tb tc" x="117.5" y="140.5">“nests of atypical glands</text>
<text class="ts tc" x="117.5" y="155.5">with cribriform pattern”</text>
<line class="c1" x1="222" y1="143" x2="268" y2="118" marker-end="url(#cp4-a)"/>
<rect class="f3" fill-opacity="0.28" x="262" y="78" width="178" height="50" rx="5"/>
<rect class="ax thin" x="262" y="78" width="178" height="50" rx="5"/>
<text class="tb tc" x="351" y="100.5">Shared space</text>
<text class="ts tc" x="351" y="115.5">matching pairs end up close</text>
<text class="ts tc" x="345" y="140">zero-shot: compare a slide to</text>
<text class="ts tc" x="345" y="153">“an H&amp;E image of &lt;class&gt;”</text>
<line class="cm dash" x1="445" y1="20" x2="445" y2="180"/>
<text class="tb" x="460" y="40">Used for</text>
<text class="ts" x="460" y="60">zero-shot classification</text>
<text class="ts" x="460" y="76">image ↔ text retrieval</text>
<text class="ts" x="460" y="92">a strong tile encoder</text>
<text class="ts" x="460" y="108">for layer 1</text>
<text class="tb" x="15" y="208">Generative: let a language model read the slide</text>
<rect class="f1" fill-opacity="0.3" x="20" y="222" width="50" height="7" rx="1"/>
<rect class="f1" fill-opacity="0.4" x="20" y="232" width="50" height="7" rx="1"/>
<rect class="f1" fill-opacity="0.5" x="20" y="242" width="50" height="7" rx="1"/>
<rect class="f1" fill-opacity="0.6000000000000001" x="20" y="252" width="50" height="7" rx="1"/>
<rect class="f1" fill-opacity="0.7" x="20" y="262" width="50" height="7" rx="1"/>
<text class="ts tc" x="45" y="288">slide tokens</text>
<line class="c1" x1="75" y1="245" x2="103" y2="245" marker-end="url(#cp4-a)"/>
<rect class="f2" fill-opacity="0.28" x="105" y="222" width="110" height="46" rx="5"/>
<rect class="ax thin" x="105" y="222" width="110" height="46" rx="5"/>
<text class="tb tc" x="160" y="242.5">Projector</text>
<text class="ts tc" x="160" y="257.5">into LLM space</text>
<line class="c1" x1="217" y1="245" x2="263" y2="245" marker-end="url(#cp4-a)"/>
<rect class="fm" x="265" y="218" width="150" height="54" rx="5"/>
<rect class="ax thin" x="265" y="218" width="150" height="54" rx="5"/>
<text class="tb tc" x="340" y="242.5">Language model</text>
<text class="ts tc" x="340" y="257.5">(often frozen or LoRA)</text>
<rect class="fm" x="245" y="296" width="190" height="26" rx="5"/>
<rect class="ax thin" x="245" y="296" width="190" height="26" rx="5"/>
<text class="tb tc" x="340" y="313">question: “What grade?”</text>
<line class="cm" x1="340" y1="294" x2="340" y2="274" marker-end="url(#cp4-m)"/>
<line class="c1" x1="417" y1="245" x2="445" y2="245" marker-end="url(#cp4-a)"/>
<rect class="fm" x="447" y="222" width="255" height="46" rx="5"/>
<rect class="ax thin" x="447" y="222" width="255" height="46" rx="5"/>
<text class="tb tc" x="574.5" y="242.5">“Invasive carcinoma, grade 2 …”</text>
<text class="ts tc" x="574.5" y="257.5">report, answer, explanation</text>
</svg>
<figcaption>Two ways to connect slides and language. Contrastive models give strong encoders and zero-shot labels; generative models answer questions and write reports.</figcaption>
</figure>

### Contrastive models

Contrastive vision-language models (PLIP, QuiltNet, CONCH) train an image encoder and a text encoder so that matching image-caption pairs end up close together in a shared space. Two uses follow directly:

- **Zero-shot classification.** Write one text prompt per class ("an H&E image of lung adenocarcinoma", "... squamous cell carcinoma"), embed them, and assign each tile or slide to the closest prompt. No labelled training data needed. Accuracy is below supervised models but often surprisingly good.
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
<svg viewBox="0 0 710 340" width="710" role="img" aria-label="The common end-to-end pipeline of current computational pathology systems in eight steps">
<defs><marker id="cp5-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="f1" d="M0,0 L10,5 L0,10 z"/></marker><marker id="cp5-m" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path style="fill:currentColor;fill-opacity:0.55" d="M0,0 L10,5 L0,10 z"/></marker></defs>
<rect class="fm" x="18" y="50" width="150" height="66" rx="5"/>
<rect class="ax thin" x="18" y="50" width="150" height="66" rx="5"/>
<text class="tb tc" x="93" y="74">Scan</text>
<text class="ts tc" x="93" y="89">glass slide →</text>
<text class="ts tc" x="93" y="102">WSI pyramid</text>
<circle class="f1" cx="20" cy="52" r="9"/>
<text class="ts tc" x="20" y="56" style="fill:#fff;fill-opacity:1;font-weight:700">1</text>
<line class="c1" x1="170" y1="83" x2="191" y2="83" marker-end="url(#cp5-a)"/>
<rect class="fm" x="193" y="50" width="150" height="66" rx="5"/>
<rect class="ax thin" x="193" y="50" width="150" height="66" rx="5"/>
<text class="tb tc" x="268" y="74">Preprocess</text>
<text class="ts tc" x="268" y="89">tissue mask, tiling,</text>
<text class="ts tc" x="268" y="102">quality control</text>
<circle class="f1" cx="195" cy="52" r="9"/>
<text class="ts tc" x="195" y="56" style="fill:#fff;fill-opacity:1;font-weight:700">2</text>
<line class="c1" x1="345" y1="83" x2="366" y2="83" marker-end="url(#cp5-a)"/>
<rect class="f1" fill-opacity="0.28" x="368" y="50" width="150" height="66" rx="5"/>
<rect class="ax thin" x="368" y="50" width="150" height="66" rx="5"/>
<text class="tb tc" x="443" y="74">Encode tiles</text>
<text class="ts tc" x="443" y="89">frozen foundation</text>
<text class="ts tc" x="443" y="102">model, on GPU</text>
<circle class="f1" cx="370" cy="52" r="9"/>
<text class="ts tc" x="370" y="56" style="fill:#fff;fill-opacity:1;font-weight:700">3</text>
<line class="c1" x1="520" y1="83" x2="541" y2="83" marker-end="url(#cp5-a)"/>
<rect class="fm" x="543" y="50" width="150" height="66" rx="5"/>
<rect class="ax thin" x="543" y="50" width="150" height="66" rx="5"/>
<text class="tb tc" x="618" y="74">Cache features</text>
<text class="ts tc" x="618" y="89">N × d per slide,</text>
<text class="ts tc" x="618" y="102">stored and reused</text>
<circle class="f1" cx="545" cy="52" r="9"/>
<text class="ts tc" x="545" y="56" style="fill:#fff;fill-opacity:1;font-weight:700">4</text>
<rect class="f2" fill-opacity="0.28" x="18" y="200" width="150" height="66" rx="5"/>
<rect class="ax thin" x="18" y="200" width="150" height="66" rx="5"/>
<text class="tb tc" x="93" y="224">Aggregate</text>
<text class="ts tc" x="93" y="239">attention MIL or</text>
<text class="ts tc" x="93" y="252">slide encoder</text>
<circle class="f1" cx="20" cy="202" r="9"/>
<text class="ts tc" x="20" y="206" style="fill:#fff;fill-opacity:1;font-weight:700">5</text>
<line class="c1" x1="170" y1="233" x2="191" y2="233" marker-end="url(#cp5-a)"/>
<rect class="f2" fill-opacity="0.28" x="193" y="200" width="150" height="66" rx="5"/>
<rect class="ax thin" x="193" y="200" width="150" height="66" rx="5"/>
<text class="tb tc" x="268" y="224">Predict</text>
<text class="ts tc" x="268" y="239">class, biomarker,</text>
<text class="ts tc" x="268" y="252">risk, retrieval, text</text>
<circle class="f1" cx="195" cy="202" r="9"/>
<text class="ts tc" x="195" y="206" style="fill:#fff;fill-opacity:1;font-weight:700">6</text>
<line class="c1" x1="345" y1="233" x2="366" y2="233" marker-end="url(#cp5-a)"/>
<rect class="fm" x="368" y="200" width="150" height="66" rx="5"/>
<rect class="ax thin" x="368" y="200" width="150" height="66" rx="5"/>
<text class="tb tc" x="443" y="224">Explain</text>
<text class="ts tc" x="443" y="239">heatmaps, top tiles,</text>
<text class="ts tc" x="443" y="252">region evidence</text>
<circle class="f1" cx="370" cy="202" r="9"/>
<text class="ts tc" x="370" y="206" style="fill:#fff;fill-opacity:1;font-weight:700">7</text>
<line class="c1" x1="520" y1="233" x2="541" y2="233" marker-end="url(#cp5-a)"/>
<rect class="f3" fill-opacity="0.28" x="543" y="200" width="150" height="66" rx="5"/>
<rect class="ax thin" x="543" y="200" width="150" height="66" rx="5"/>
<text class="tb tc" x="618" y="224">Validate</text>
<text class="ts tc" x="618" y="239">external sites,</text>
<text class="ts tc" x="618" y="252">pathologist review</text>
<circle class="f1" cx="545" cy="202" r="9"/>
<text class="ts tc" x="545" y="206" style="fill:#fff;fill-opacity:1;font-weight:700">8</text>
<path class="c1" d="M618.0,118 L618.0,158 L93.0,158 L93.0,197" marker-end="url(#cp5-a)"/>
<text class="tb" x="18" y="32">Once per slide: slow, the same for every task</text>
<text class="tb" x="18" y="296">Per task: fast, trained on the cached features with slide-level labels</text>
<text class="ts" x="18" y="316">Steps 7 and 8 decide whether the system is trusted in a clinic, not just on a benchmark.</text>
</svg>
<figcaption>The common pipeline. Almost every published system and most products follow this shape; they differ in which encoder, which aggregator and which outputs.</figcaption>
</figure>

1. **Scan.** The glass slide is digitised by a slide scanner into a multi-resolution pyramid file (formats such as SVS, NDPI or MRXS; read with libraries such as OpenSlide).
2. **Preprocess.** Detect tissue (a colour or saturation threshold, or a small segmentation network), remove background, pen marks and folds, and cut the tissue into tiles at a fixed physical resolution, typically 256 × 256 pixels at 20× (about 0.5 µm per pixel). Colour normalisation was once standard; with today's encoders it is often skipped.
3. **Encode tiles.** Run every tile through a frozen tile foundation model on a GPU. This is the most expensive step.
4. **Cache features.** Store the result: one N × d matrix per slide, plus each tile's coordinates. Open-source toolkits (CLAM and its successor TRIDENT, among others) handle steps 2 to 4.
5. **Aggregate.** Train an attention-based MIL model on the cached features with slide-level labels, usually with cross-validation over patients; or use a pretrained slide encoder and fit a small head.
6. **Predict.** Classification, grading, biomarker status, survival risk, similar-case retrieval, or text from a language model.
7. **Explain.** Show the attention heatmap and the top-scoring tiles, so a pathologist can see what the prediction is based on.
8. **Validate.** Test on slides from other hospitals and scanners, compare with pathologists, and for clinical use, run prospective studies and obtain regulatory clearance.

Steps 1 to 4 are done once per slide and shared by every task. Steps 5 and 6 are cheap and repeated for each new question. Steps 7 and 8 are what separate a benchmark result from a tool a hospital can trust.

## Further reading

- Ilse et al., [Attention-based Deep Multiple Instance Learning](https://arxiv.org/abs/1802.04712) (2018): the ABMIL aggregator.
- Lu et al., [Data-efficient and weakly supervised computational pathology on whole-slide images](https://arxiv.org/abs/2004.09666) (CLAM, 2021).
- Chen et al., [Towards a General-Purpose Foundation Model for Computational Pathology](https://arxiv.org/abs/2308.15474) (UNI, 2024).
- Lu et al., [A Visual-Language Foundation Model for Computational Pathology](https://arxiv.org/abs/2307.12914) (CONCH, 2024).
- Vorontsov et al., [Virchow: A Million-Slide Digital Pathology Foundation Model](https://arxiv.org/abs/2309.07778) (2024).
- Ding et al., [Multimodal Whole Slide Foundation Model for Pathology](https://arxiv.org/abs/2411.19666) (TITAN).
- Lu et al., [A Multimodal Generative AI Copilot for Human Pathology](https://arxiv.org/abs/2312.07814) (PathChat).
- Benchmarks: [foundation models as feature extractors](https://arxiv.org/abs/2408.15823), [PathBench](https://arxiv.org/abs/2505.20202).
