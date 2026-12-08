---
title: Vision-Language Models
status: leaf
updated: 2026-12-07
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Why it matters.** A [[Language Models|language model]] can reason, explain and follow instructions, but it is blind. A vision-language model gives it eyes: it turns an image into a few hundred "visual tokens" that the LLM reads like words, so you can ask "what is unusual in this X-ray?" or "what does this chart show?" and get an answer in text. Surprisingly little new machinery is needed, which makes the token budget, not the architecture, the main design question.

**Builds on:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## A translator between two models
Think of the image encoder as someone who sees the picture but speaks a foreign language, and the LLM as someone who reasons well but only reads its own vocabulary of word [[Embeddings]]. The **projector** is a small translator between them: it maps each image patch feature into a vector that lives in the LLM's word-embedding space. The LLM never knows these vectors did not come from its tokenizer; they simply sit in the context before the question, and the model attends to them like any other tokens.

Training follows the same logic. First teach the translator alone to describe images (alignment); then teach the whole system to hold a conversation about images (instruction tuning).

## Encoder, projector, language model
In the LLaVA-style design, a pre-trained image encoder $$g$$, usually the ViT from [[CLIP]], turns an image $$X_v$$ into patch features; a projector $$W$$ (a linear layer, or a 2-layer MLP) maps them to the LLM width:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

LLaVA uses all patch outputs of the second-to-last ViT layer (not just the pooled [CLS] vector), so $$N_v$$ equals the number of patches. Why not the last layer: CLIP's final layer is shaped by the contrastive loss to produce one global summary, while the layer before it keeps more local detail per patch, which questions about specific regions need. The visual tokens $$H_v$$ are placed in front of the embedded text instruction $$H_q$$, and the LLM is trained with the usual next-token loss, counted only on the answer tokens $$X_a$$:

$$
p(X_a \mid X_v, X_q) = \prod_{i=1}^{L} p_\theta\big(x_i \mid X_v,\ X_q,\ X_{a, < i}\big) .
$$

<figure class="nb-fig">
<svg viewBox="0 0 640 270" width="640" role="img" aria-label="VLM architecture: image through a frozen CLIP ViT, an MLP projector maps 576 patch features to visual tokens, which are concatenated with text tokens and fed to the LLM">
<rect class="fm" x="20" y="40" width="70" height="60"/><text class="t tc" x="55" y="68">image</text><text class="ts tc" x="55" y="84">336×336</text>
<line class="ax" x1="90" y1="70" x2="120" y2="70"/><path class="ax" d="M113,66 L120,70 L113,74"/>
<rect class="cm dash" x="124" y="45" width="130" height="50"/><text class="t tc" x="189" y="66">image encoder</text><text class="ts tc" x="189" y="83">CLIP ViT-L/14, frozen</text>
<line class="ax" x1="254" y1="70" x2="284" y2="70"/><path class="ax" d="M277,66 L284,70 L277,74"/><text class="ts tc" x="269" y="36">576 × 1024</text>
<rect class="f2" x="288" y="45" width="100" height="50" fill-opacity="0.3"/><text class="t tc" x="338" y="66">projector</text><text class="ts tc" x="338" y="83">2-layer MLP</text>
<path class="ax" d="M338,95 V138"/><path class="ax" d="M334,131 L338,138 L342,131"/><text class="ts" x="344" y="122">576 × 4096</text>
<text class="t tc" x="470" y="58">“What is unusual here?”</text>
<path class="ax" d="M456,66 V138"/><path class="ax" d="M452,131 L456,138 L460,131"/><text class="ts" x="462" y="104">tokenize + embed</text>
<rect class="f2" x="290" y="144" width="14" height="14"/><rect class="f2" x="308" y="144" width="14" height="14"/><rect class="f2" x="326" y="144" width="14" height="14"/><rect class="f2" x="344" y="144" width="14" height="14"/><rect class="f2" x="362" y="144" width="14" height="14"/>
<text class="t" x="380" y="156">…</text>
<rect class="f1" x="404" y="144" width="14" height="14"/><rect class="f1" x="422" y="144" width="14" height="14"/><rect class="f1" x="440" y="144" width="14" height="14"/><rect class="f1" x="458" y="144" width="14" height="14"/><rect class="f1" x="476" y="144" width="14" height="14"/><rect class="f1" x="494" y="144" width="14" height="14"/>
<text class="ts tc" x="335" y="176">visual tokens</text><text class="ts tc" x="456" y="176">text tokens</text>
<line class="ax" x1="400" y1="182" x2="400" y2="202"/><path class="ax" d="M396,195 L400,202 L404,195"/>
<rect class="f1" x="270" y="206" width="260" height="40" fill-opacity="0.2"/>
<rect class="cm" x="270" y="206" width="260" height="40"/>
<text class="t tc" x="400" y="224">language model</text><text class="ts tc" x="400" y="239">decoder-only Transformer, e.g. 7B</text>
<line class="ax" x1="530" y1="226" x2="560" y2="226"/><path class="ax" d="M553,222 L560,226 L553,230"/><text class="t" x="566" y="231">answer</text>
<text class="tb" x="20" y="150">Training</text>
<text class="ts" x="20" y="170">Stage 1, alignment:</text>
<text class="ts" x="20" y="185">train projector only</text>
<text class="ts" x="20" y="207">Stage 2, instruction tuning:</text>
<text class="ts" x="20" y="222">train projector + LLM</text>
<text class="ts" x="20" y="244">Image encoder: frozen in both</text>
</svg>
<figcaption>Figure 1. A LLaVA-style VLM. The frozen CLIP ViT (dashed) turns a 336×336 image into 24 × 24 = 576 patch features; the projector (orange) maps each to the LLM's width; these visual tokens are prepended to the text tokens (blue), and the language model answers as usual.</figcaption>
</figure>

Figure 2 is the same design as drawn in the LLaVA paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-llava.png" alt="LLaVA architecture diagram. Bottom left, an image X_v enters a Vision Encoder, giving Z_v, which a Projection W turns into a row of visual tokens H_v. Next to them, a language instruction X_q becomes text tokens H_q. All tokens feed into a wide band labelled Language Model f_phi, whose lines lead to the green output tokens of the Language Response X_a at the top." loading="lazy">
<figcaption>Figure 2. The LLaVA architecture. The vision encoder (a CLIP ViT) maps the image X_v to features Z_v; the projection W turns them into visual tokens H_v in the language model's embedding space; these are placed in front of the tokens H_q of the text instruction X_q, and the language model f_φ generates the response X_a.
<span class="nb-credit">Source: Liu, Li, Wu and Lee (2023), <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

## How image tokens enter the LLM
Nothing inside the LLM changes. The change is in how its input sequence is built:

1. The prompt contains a placeholder where the image goes, e.g. `<image> What is unusual here?`.
2. The text is tokenized and each token ID is looked up in the LLM's embedding table, giving one $$d_{\text{LLM}}$$-dimensional vector per text token ([[Embeddings]]).
3. The single placeholder is replaced by the $$N_v$$ rows of $$H_v$$. The sequence is now $$N_v$$ visual vectors followed by the text vectors, all of the same width.
4. From here the LLM runs as usual. Position indices simply continue across the image: if the image comes first, the 576 visual tokens take positions 0 to 575 and the question starts at 576. Causal attention lets every text token attend to all visual tokens, since they come earlier.
5. The loss is computed only on answer tokens. Visual tokens have no prediction target: they are not in the vocabulary, so there is no "next visual token" to predict.

To the LLM, a visual token is a word it has never seen in its vocabulary but whose embedding happens to mean "a furry ear in the top-left". That is also why the gradient can reach the projector: it flows backward through the (frozen or not) LLM layers into $$H_v$$ and then into $$W$$.

## Two training stages
1. **Feature alignment.** Image–caption pairs (about 595K, filtered from CC3M, in LLaVA). Freeze the image encoder *and* the LLM; train only the projector to make the LLM produce the caption. This teaches $$W$$ to land in the right part of the embedding space.
2. **Visual instruction tuning.** Multimodal conversations (about 158K in LLaVA, generated by a text-only GPT-4 from captions and object boxes: Q&A, detailed descriptions, reasoning). Keep the image encoder frozen; train the projector and the LLM, fully or with [[LoRA]].

**Why freeze the LLM in stage 1?** At the start the projector is random, so its outputs are arbitrary vectors that mean nothing to the LLM, and the loss is large. If the LLM were trainable, those large gradients would also flow into its weights and degrade its language skills while chasing noise. With the LLM frozen, the only thing that can change is $$W$$, so the task becomes "find input vectors that this fixed LLM reads as the right caption": like learning a soft prompt per image. It is also cheap, since only the projector (4M to 21M parameters, counted below) is trained. Once the visual tokens carry meaning, stage 2 can unfreeze the LLM safely and teach it to *use* them: follow instructions, reason, answer in dialogue.

Later recipes keep this shape but scale it up: more and more varied data (documents, charts, OCR, interleaved image–text pages) and often a stage in which the vision encoder is unfrozen too, so it can adapt to what the LLM needs.

In [[Fine-Tuning and LoRA|fine-tuning]] terms, stage 2 is instruction tuning, often with LoRA to keep memory low; [[RLHF and DPO|preference optimisation]] is also used to reduce hallucinated answers.

## Budgeting visual tokens for a 7B model
Take a 7B LLM (width 4096, 32 layers, 32 heads of size 128, 16-bit values, 4,096-token context) with a CLIP ViT-L/14 encoder (width 1024).

1. **Visual tokens.** At 224 pixels: $$(224/14)^2 = 16^2 = 256$$. At 336 pixels: $$(336/14)^2 = 24^2 = 576$$.
2. **Projector size.** Linear 1024 → 4096: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ parameters. MLP 1024 → 4096 → 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, about 21M, i.e. 0.3% of the LLM. Stage 1 trains only these.
3. **Context.** One 336-pixel image already uses $$576/4096 = 14\%$$ of the context. Tiling it as 2×2 crops plus one downsized overview costs $$5 \cdot 576 = 2{,}880$$ tokens (70%). Eight video frames would cost $$8 \cdot 576 = 4{,}608$$ tokens and not fit at all, which is why video models pool or resample per frame.
4. **KV cache.** Each token stores a key and a value per layer: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ bytes = 0.5 MiB. The 576 visual tokens alone take $$288$$ MiB per sequence in the [[KV Cache]].
5. **Prefill compute.** About $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ FLOPs just to read the image tokens (ignoring attention), before a single answer token is generated.
6. **A gigapixel image.** A 100,000 × 100,000-pixel image (a large satellite scene or a microscopy scan) at 14-pixel patches would be $$(100{,}000/14)^2 \approx 51$$ million tokens. No context window holds that; reasoning over such images first aggregates tiles, for example with [[Multiple Instance Learning]].

The lesson: tiling, many images or video frames quickly exceed the context and multiply cost; budget visual tokens like any other resource.

For [[KV Cache|caching]] and [[Inference Serving|serving]], visual tokens dominate the prefill of short multimodal prompts and can be cached when the same image is asked about repeatedly.
[[Quantization]] makes 7B to 13B VLMs fit on a single GPU for inference.

## Fewer tokens or more: design alternatives
Instead of feeding every patch, a *resampler* can compress them into a fixed small set of learned query tokens (BLIP-2 uses 32), or the LLM can read image features through extra cross-attention layers (Flamingo). A simple middle ground merges each 2×2 group of neighbouring patch features into one token (concatenate the four vectors, then project), cutting 576 tokens to 144. Fewer tokens are cheaper but lose fine detail. In the other direction, high-resolution models cut the image into tiles and encode each one, multiplying the token count.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Architecture diagram. Two images, a dog and a cat, each go through a frozen vision encoder and a trained Perceiver Resampler. Their outputs feed trained GATED XATTN-DENSE layers interleaved with frozen LM blocks, from the first to the n-th. The processed text '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' enters at the bottom, built from interleaved images and text, and the output text is 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Figure 3. Flamingo, the cross-attention design. A frozen vision encoder embeds each image, a Perceiver Resampler compresses its features to a fixed small number of tokens, and new gated cross-attention layers (GATED XATTN-DENSE), inserted between the frozen language-model blocks, let the text read them. Images and text can be interleaved in one sequence. Blue parts are frozen, purple parts trained.
<span class="nb-credit">Source: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Resolution is the other side of the trade-off. At 336 pixels, small text and fine detail are gone. Scale matters too: a crop at the wrong zoom level hides the very features (small print in a document, small vehicles in an aerial photo) the question is about.

## Hallucination and answering without looking
- **Hallucination.** The language prior is strong: VLMs describe objects that "usually" appear in such scenes but are not in this image. Test by asking about absent objects.
- **Answering without looking.** Many benchmark questions can be answered from text alone; check with a blank or shuffled image.

## VLMs in agents and very large images
- [[LLM Agents and Tool Use]]: agents that read screenshots, charts and documents are VLMs; the visual tokens are part of their working context.
- [[Multiple Instance Learning]]: assistants for gigapixel images (satellite scenes, microscopy scans) encode tiles, aggregate them into one image representation, and only then hand a few tokens to the LLM.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A LLaVA-style model uses a ViT with 14-pixel patches on 448×448 images and feeds every patch to a 7B LLM with a 4,096-token context. How many visual tokens is that, and how many after merging each 2×2 group of patches?</summary>

$$(448/14)^2 = 32^2 = 1024$$ visual tokens, a quarter of the context, and at 0.5 MiB per token they take 512 MiB of [[KV Cache]] per sequence. Merging 2×2 groups gives $$1024/4 = 256$$ tokens, at the cost of fine detail.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the first training stage only the projector is trained. Why keep the LLM frozen then?</summary>

The projector starts random, so the visual tokens are meaningless and the loss is large. If the LLM were trainable, those large gradients would also change its weights and damage its language skills while it chases noise. With the LLM frozen, the only way to lower the loss is to make $$W$$ produce vectors the LLM already reads correctly; once they carry meaning, stage 2 can unfreeze the LLM safely (see [Two training stages](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is the VLM also trained to predict the visual tokens, as it predicts the next word?</summary>

No. The loss is computed only on the answer tokens. Visual tokens are not in the vocabulary, so there is no "next visual token" to predict; they only serve as context that the text tokens attend to.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your VLM scores 70% on a visual question-answering benchmark. How do you check that it actually looks at the images?</summary>

Run the same questions with a blank image, or with the images shuffled between questions. If the score stays near 70%, many questions can be answered from the text and the language prior alone, and the benchmark says little about vision (see [Hallucination and answering without looking](#hallucination-and-answering-without-looking)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Asked to describe a kitchen photo, a VLM mentions a toaster that is not in the picture. What causes this, and how would you test for it?</summary>

The language prior: toasters often appear in kitchen scenes, and the LLM fills in what is usual rather than what is visible. This is hallucination; probe it by asking directly about objects you know are absent and counting how often the model says yes.

</details>

## Learn more
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): the architecture figure, the two-stage training procedure, and how the instruction data was generated with a text-only model.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): where the image encoder comes from and why its features already align with language.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/): the post "Generalized Visual Language Models" surveys the design space (prefix tokens, cross-attention, resamplers).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): the KV-cache and FLOP arithmetic used in the worked example.
