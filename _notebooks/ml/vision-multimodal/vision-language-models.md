---
title: Vision-Language Models
updated: 2027-01-01
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Why it matters.** A [[Language Models|language model]] can reason, explain and follow instructions, but it cannot see images. A vision-language model adds this ability: it turns an image into a few hundred to a few thousand "visual tokens" that the LLM reads like words, so you can ask "what is unusual in this X-ray?" or "what does this chart show?" and get an answer in text. The architecture needs only small changes, so the main design question is how many tokens to spend on an image.

**Builds on:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Positional Encoding]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## A translator between two models
Think of the image encoder as someone who sees the picture but speaks a foreign language, and the LLM as someone who reasons well but only reads its own vocabulary of word [[Embeddings]]. The **projector** is a small translator between them: it maps each image patch feature into a vector that lives in the LLM's word-embedding space. The LLM never knows these vectors did not come from its tokenizer; they simply sit in the context before the question, and the model attends to them like any other tokens.

Training follows the same logic. First teach the translator alone to describe images (alignment); then teach the whole system to hold a conversation about images (instruction tuning).

## Encoder, projector, language model
In the LLaVA-style design (Figure 1), a pre-trained image encoder $$g$$, usually the ViT from [[CLIP]], turns an image $$X_v$$ into patch features; a projector $$W$$ (a linear layer, or a 2-layer MLP) maps them to the LLM width:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

**Which features.** LLaVA keeps all patch outputs, not just the pooled [CLS] vector, so $$N_v$$ equals the number of patches. It takes them from the second-to-last ViT layer, because the last layer scored about one point lower in the paper's test. The authors' guess is that CLIP's last layer focuses more on global and abstract properties of the image, while the layer before it keeps more of the local detail that questions about specific regions need.

**What the LLM sees.** The visual tokens $$H_v$$ and the embedded text instruction $$H_q$$ form one sequence. In training, the paper puts the image before or after the first question at random.

**What it learns from.** The LLM is trained with the usual next-token loss, counted only on the tokens of the answer $$X_a$$. Each answer token $$x_i$$ is predicted from the image, the question $$X_q$$ and the answer tokens before it:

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

### Which image encoder
The LLM can only use what the encoder keeps, and it often does not [use all of that](https://arxiv.org/abs/2506.08008). A [benchmark](https://arxiv.org/abs/2401.06209) of *CLIP-blind pairs* tests the first limit: two images that look different to people but have almost the same CLIP embedding, and a question whose answer differs between them. In late 2023, GPT-4V got both images right for 39% of the pairs, and guessing gives 25%. People answered 96% of the questions correctly.

Later encoders change the training. [[CLIP|SigLIP]] judges each image–text pair on its own, match or no match, which works better with small batches. SigLIP 2 adds goals for single regions, such as finding what a phrase describes, which improves the per-patch features a VLM reads. Self-supervised encoders such as DINOv2 ([[Self-Supervised Learning]]) never see text and keep differences that captions do not mention. Trained further together with the LLM, though, CLIP, SigLIP and DINOv2 ended within two points of each other in one open [recipe](https://arxiv.org/abs/2409.17146).

## How image tokens enter the LLM
In this design nothing inside the LLM changes. The change is in how its input sequence is built:

1. The prompt contains a placeholder where the image goes, e.g. `<image> What is unusual here?`.
2. The text is tokenized and each token ID is looked up in the LLM's embedding table, giving one $$d_{\text{LLM}}$$-dimensional vector per text token ([[Embeddings]]).
3. The single placeholder is replaced by the $$N_v$$ rows of $$H_v$$. The sequence is now $$N_v$$ visual vectors followed by the text vectors, all of the same width.
4. From here the LLM runs as usual. In LLaVA the position indices simply continue across the image: if the image comes first, the 576 visual tokens take positions 0 to 575 and the question starts at 576 (some newer models [number the image as a grid](#positions-on-a-grid)). Causal attention lets every text token attend to all visual tokens, since they come earlier.
5. The loss is computed only on answer tokens. Visual tokens have no prediction target: they are not in the vocabulary, so there is no "next visual token" to predict (unless the model is also [trained to produce images](#training-on-images-from-the-start)).

To the LLM, a visual token is a word it has never seen in its vocabulary but whose embedding happens to mean "a furry ear in the top-left". That is also why the gradient can reach the projector: it flows backward through the (frozen or not) LLM layers into $$H_v$$ and then into $$W$$.

### Positions on a grid
One index per token, counted row by row, hides the shape of the image: in a 24×24 grid the patch to the right is 1 step away, the patch below 24.

Qwen2-VL replaces this with a version of [[Positional Encoding|RoPE]] that has three indices per token: time, row and column (Figure 3). Each coordinate pair that RoPE rotates now follows one of the three, so attention sees row and column offsets separately. A still image has one time index; a video counts it up. A text token has the same number in all three, which is exactly the ordinary 1-D encoding, so the LLM reads text as before. Text after the image continues one above the largest index: at 24, not at 576.

<figure class="nb-fig">
<svg viewBox="0 0 640 246" width="640" role="img" aria-label="Two ways to number a grid of 3 by 4 image patches followed by three words. Left, one index per token: patches 0 to 11, words 12, 13, 14; from the marked patch 5 the right neighbour is 1 step away and the patch below 4 steps. Right, three indices per token, time, row and column: patches 0,0,0 to 0,2,3, words 4,4,4 to 6,6,6; each neighbour is one step away on its own axis">
<text class="tb tc" x="133" y="14">one index per token</text>
<rect class="f2" x="14" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="66">0</text><rect class="f2" x="78" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="66">1</text><rect class="f2" x="142" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="66">2</text><rect class="f2" x="206" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="66">3</text>
<rect class="f2" x="14" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="112">4</text><rect class="f2" x="78" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="112">5</text><rect class="f2" x="142" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="112">6</text><rect class="f2" x="206" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="112">7</text>
<rect class="f2" x="14" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="37" y="158">8</text><rect class="f2" x="78" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="101" y="158">9</text><rect class="f2" x="142" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="165" y="158">10</text><rect class="f2" x="206" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="229" y="158">11</text>
<rect class="c2 thick" x="78" y="94" width="46" height="26"/>
<path class="ax" d="M124,107 H140 M134,103 L141,107 L134,111"/><text class="tb tc" x="133" y="88">+1</text>
<path class="ax" d="M101,120 V138 M97,132 L101,139 L105,132"/><text class="tb" x="109" y="134.5">+4</text>
<rect class="f1" x="14" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="37" y="218">12</text><rect class="f1" x="78" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="101" y="218">13</text><rect class="f1" x="142" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="165" y="218">14</text>
<text class="ts tc" x="37" y="194">What</text><text class="ts tc" x="101" y="194">is</text><text class="ts tc" x="165" y="194">this</text>
<text class="ts" x="14" y="242">text starts at 12</text>
<text class="tb tc" x="503" y="14">(time, row, column)</text>
<text class="ts tc" x="407" y="40">column 0</text><text class="ts tc" x="471" y="40">column 1</text><text class="ts tc" x="535" y="40">column 2</text><text class="ts tc" x="599" y="40">column 3</text>
<text class="ts" x="342" y="65">row 0</text><text class="ts" x="342" y="111">row 1</text><text class="ts" x="342" y="157">row 2</text>
<rect class="f2" x="384" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="66">0,0,0</text><rect class="f2" x="448" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="66">0,0,1</text><rect class="f2" x="512" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="66">0,0,2</text><rect class="f2" x="576" y="48" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="66">0,0,3</text>
<rect class="f2" x="384" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="112">0,1,0</text><rect class="f2" x="448" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="112">0,1,1</text><rect class="f2" x="512" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="112">0,1,2</text><rect class="f2" x="576" y="94" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="112">0,1,3</text>
<rect class="f2" x="384" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="407" y="158">0,2,0</text><rect class="f2" x="448" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="471" y="158">0,2,1</text><rect class="f2" x="512" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="535" y="158">0,2,2</text><rect class="f2" x="576" y="140" width="46" height="26" fill-opacity="0.28"/><text class="t tc" x="599" y="158">0,2,3</text>
<rect class="c2 thick" x="448" y="94" width="46" height="26"/>
<path class="ax" d="M494,107 H510 M504,103 L511,107 L504,111"/><text class="tb tc" x="503" y="88">+1 column</text>
<path class="ax" d="M471,120 V138 M467,132 L471,139 L475,132"/><text class="tb" x="479" y="134.5">+1 row</text>
<rect class="f1" x="384" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="407" y="218">4,4,4</text><rect class="f1" x="448" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="471" y="218">5,5,5</text><rect class="f1" x="512" y="200" width="46" height="26" fill-opacity="0.25"/><text class="t tc" x="535" y="218">6,6,6</text>
<text class="ts tc" x="407" y="194">What</text><text class="ts tc" x="471" y="194">is</text><text class="ts tc" x="535" y="194">this</text>
<text class="ts" x="384" y="242">text starts at 4</text>
</svg>
<figcaption>Figure 3. Two ways to number a 3×4 grid of patches (orange) followed by text (blue). Left: one index per token; the patch below the marked one is 4 steps away, the patch to its right 1 step. Right: time, row and column; each neighbour is one step away on its own axis, and the text continues at 4, one above the largest index.</figcaption>
</figure>

Each index needs pairs that rotate fast, to separate neighbours, and pairs that rotate slowly, to cover long distances. The first version gave time only fast pairs and columns only slow ones; newer versions mix the three.

## Two training stages
1. **Feature alignment.** Image–caption pairs (about 595K, filtered from CC3M, in LLaVA). Freeze the image encoder *and* the LLM; train only the projector to make the LLM produce the caption. This teaches $$W$$ to land in the right part of the embedding space.
2. **Visual instruction tuning.** Multimodal conversations (about 158K in LLaVA, generated by a text-only GPT-4 from captions and object boxes: Q&A, detailed descriptions, reasoning). Keep the image encoder frozen; train the projector and the LLM, fully or with [[LoRA]].

**Why freeze the LLM in stage 1?** At the start the projector is random, so its outputs are arbitrary vectors that mean nothing to the LLM, and the loss is large. If the LLM were trainable, those large gradients would also flow into its weights and degrade its language skills while chasing noise. With the LLM frozen, the only thing that can change is $$W$$, so the task becomes "find input vectors that this fixed LLM reads as the right caption": like learning a soft prompt per image. It is also cheap, since only the projector (4M to 21M parameters, counted below) is trained. Once the visual tokens carry meaning, stage 2 can unfreeze the LLM safely and teach it to *use* them: follow instructions, reason, answer in dialogue.

Later recipes keep this shape but scale it up: more and more varied data (documents, charts, OCR, interleaved image–text pages) and often a stage in which the vision encoder is unfrozen too, so it can adapt to what the LLM needs.

In [[Fine-Tuning and LoRA|fine-tuning]] terms, stage 2 is instruction tuning, often with LoRA to keep memory low; [[RLHF and DPO|preference optimization]] is also used to reduce hallucinated answers.

### Training on images from the start
Gluing two finished models together is cheap. The alternative puts images into pre-training itself: plain text, captioned images, and pages where images and text alternate, usually with one next-token loss. The alternating pages are what teaches a model to learn from examples in the prompt ([ablation](https://arxiv.org/abs/2403.09611), [[In-Context Learning]]).

Images can enter as continuous vectors, as above, and only text is predicted. Some models also learn to produce such vectors, with a second loss ([Transfusion](https://arxiv.org/abs/2408.11039) uses diffusion). Or a learned [[Autoencoders and VAEs|codebook]] turns images into entries of the vocabulary: [Chameleon](https://arxiv.org/abs/2405.09818) writes a 512×512 image as 1,024 tokens from a codebook of 8,192. Then there *is* a next visual token, so the model can also generate images, but detail that the codebook rounds away is lost, small text first.

Training from scratch can catch up with starting from a trained LLM. In a [study](https://arxiv.org/abs/2504.07951) with 1B-parameter models, this took under 100 billion tokens on captions and up to a trillion on text and mixed pages; the trained LLM had already seen more than two trillion. At the end of 2026 both designs are in use.

## Budgeting visual tokens for a 7B model
Take a 7B LLM (width 4096, 32 layers, 32 heads of size 128, 16-bit values, 4,096-token context) with a CLIP ViT-L/14 encoder (width 1024).

1. **Visual tokens.** At 224 pixels: $$(224/14)^2 = 16^2 = 256$$. At 336 pixels: $$(336/14)^2 = 24^2 = 576$$.
2. **Projector size.** Linear 1024 → 4096: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ parameters. MLP 1024 → 4096 → 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, about 21M, i.e. 0.3% of the LLM. Stage 1 trains only these.
3. **Context.** One 336-pixel image already uses $$576/4096 = 14\%$$ of the context. Tiling it as 2×2 crops plus one downsized overview costs $$5 \cdot 576 = 2{,}880$$ tokens (70%). Eight video frames would cost $$8 \cdot 576 = 4{,}608$$ tokens and not fit at all, which is why video models pool or resample per frame.
4. **KV cache.** While it writes the answer, the LLM keeps the attention keys and values of all earlier tokens in memory, so that it does not compute them again. Each token stores a key and a value per layer: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ bytes = 0.5 MiB. The 576 visual tokens alone take $$288$$ MiB per sequence in the [[KV Cache]].
5. **Prefill compute.** Prefill is the first pass, in which the LLM reads the whole prompt. It takes about $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ FLOPs just to read the image tokens (ignoring attention), before a single answer token is generated.
6. **A gigapixel image.** A 100,000 × 100,000-pixel image (a large satellite scene or a microscopy scan) at 14-pixel patches would be $$(100{,}000/14)^2 \approx 51$$ million tokens. No context window holds that; reasoning over such images first aggregates tiles, for example with [[Multiple Instance Learning]].

The lesson: tiling, many images or video frames quickly exceed the context and multiply cost; budget visual tokens like any other resource. Longer contexts only move the limit: 128K tokens hold $$131{,}072/576 \approx 227$$ such images, under four minutes of video at one frame per second.

For [[KV Cache|caching]] and [[Inference Serving|serving]], visual tokens dominate the prefill of short multimodal prompts and can be cached when the same image is asked about repeatedly.
[[Quantization]] makes 7B to 13B VLMs fit on a single GPU for inference.

## Using fewer or more tokens
Instead of feeding every patch, a *resampler* can compress them into a fixed small set of learned query tokens (BLIP-2 uses 32), or the LLM can read image features through extra cross-attention layers (Flamingo, Figure 4). A simple middle ground merges each 2×2 group of neighbouring patch features into one token (concatenate the four vectors, then project), cutting 576 tokens to 144. Fewer tokens are cheaper but lose fine detail. In the other direction, high-resolution models cut the image into tiles and encode each one, multiplying the token count.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Architecture diagram. Two images, a dog and a cat, each go through a frozen vision encoder and a trained Perceiver Resampler. Their outputs feed trained GATED XATTN-DENSE layers interleaved with frozen LM blocks, from the first to the n-th. The processed text '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' enters at the bottom, built from interleaved images and text, and the output text is 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Figure 4. Flamingo, the cross-attention design. A frozen vision encoder embeds each image, a Perceiver Resampler compresses its features to a fixed small number of tokens, and new gated cross-attention layers (GATED XATTN-DENSE), inserted between the frozen language-model blocks, let the text read them. Images and text can be interleaved in one sequence. Blue parts are frozen, purple parts trained.
<span class="nb-credit">Source: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Resolution is the other side of the trade-off. At 336 pixels, small text and fine detail are gone. Scale matters too: a crop at the wrong zoom level hides the very features (small print in a document, small vehicles in an aerial photo) the question is about.

### Native resolution
Newer models such as Qwen2-VL drop the fixed square. The encoder computes each patch's position from its row and column instead of looking it up in a table of fixed size ([[Vision Transformer]]), so the image can keep its shape. Each side is rounded to a multiple of 28 pixels (14-pixel patches, merged 2×2), and an image of width $$w$$ and height $$h$$ costs $$(w/28) \cdot (h/28)$$ tokens. Take a 1344×756 screenshot with 12-pixel letters (Figure 5).

- Squeezed into a 336×336 square: 576 tokens, but the width shrinks 4× and the height 2.25×, which leaves about 3×5 pixels per letter.
- At native resolution: $$48 \cdot 27 = 1{,}296$$ tokens, and a letter keeps its 12×12 pixels.
- In 2×2 tiles of 336 pixels plus an overview: 2,880 tokens, and a letter still gets only 6×11 pixels.

<figure class="nb-fig">
<svg viewBox="0 0 640 246" width="640" role="img" aria-label="One screenshot read in three ways. Squeezed into a 336 by 336 square: 576 tokens, one token covers 56 by 31.5 pixels, about five letters wide. At native resolution: 1,296 tokens of 28 by 28 pixels, a little over two letters wide. Zoomed into one marked region: 1,296 more tokens of 7 by 7 pixels, about half a letter wide">
<text class="tb tc" x="104" y="14">squeezed to 336×336</text><text class="t tc" x="104" y="33">576 tokens</text>
<text class="tb tc" x="320" y="14">native resolution</text><text class="t tc" x="320" y="33">1,296 tokens</text>
<text class="tb tc" x="536" y="14">zoom into one region</text><text class="t tc" x="536" y="33">1,296 more tokens</text>
<rect class="fm" x="8" y="44" width="192" height="108"/>
<path class="cm" d="M12,52.57H39.14M12,60H33.43M12,67.43H42M12,74.86H36.29M12,82.29H30.57M12,89.71H40.57M12,97.14H34.86M55.14,52.57H122.29M55.14,65.43H129.43M55.14,72H123.71M55.14,78.57H132.29M55.14,85.14H116.57M55.14,91.71H126.57M55.14,98.29H122.29M55.14,104.86H130.86M55.14,111.43H113.71M55.14,118H125.14M55.14,124.57H119.43M55.14,131.14H109.43M150.86,65.43H186.57M150.86,72H180.86M150.86,78.57H188M150.86,85.14H176.57M150.86,91.71H183.71M150.29,117.71H158.86M160.57,117.71H169.14M150.29,125.43H158.86M160.57,125.43H169.14M150.29,133.14H158.86M160.57,133.14H169.14"/>
<path class="c2 thin" stroke-opacity="0.45" d="M16,44v108M24,44v108M32,44v108M40,44v108M48,44v108M56,44v108M64,44v108M72,44v108M80,44v108M88,44v108M96,44v108M104,44v108M112,44v108M120,44v108M128,44v108M136,44v108M144,44v108M152,44v108M160,44v108M168,44v108M176,44v108M184,44v108M192,44v108M8,48.5h192M8,53h192M8,57.5h192M8,62h192M8,66.5h192M8,71h192M8,75.5h192M8,80h192M8,84.5h192M8,89h192M8,93.5h192M8,98h192M8,102.5h192M8,107h192M8,111.5h192M8,116h192M8,120.5h192M8,125h192M8,129.5h192M8,134h192M8,138.5h192M8,143h192M8,147.5h192"/>
<rect class="fm" x="224" y="44" width="192" height="108"/>
<path class="cm" d="M228,52.57H255.14M228,60H249.43M228,67.43H258M228,74.86H252.29M228,82.29H246.57M228,89.71H256.57M228,97.14H250.86M271.14,52.57H338.29M271.14,65.43H345.43M271.14,72H339.71M271.14,78.57H348.29M271.14,85.14H332.57M271.14,91.71H342.57M271.14,98.29H338.29M271.14,104.86H346.86M271.14,111.43H329.71M271.14,118H341.14M271.14,124.57H335.43M271.14,131.14H325.43M366.86,65.43H402.57M366.86,72H396.86M366.86,78.57H404M366.86,85.14H392.57M366.86,91.71H399.71M366.29,117.71H374.86M376.57,117.71H385.14M366.29,125.43H374.86M376.57,125.43H385.14M366.29,133.14H374.86M376.57,133.14H385.14"/>
<path class="c2 thin" stroke-opacity="0.45" d="M228,44v108M232,44v108M236,44v108M240,44v108M244,44v108M248,44v108M252,44v108M256,44v108M260,44v108M264,44v108M268,44v108M272,44v108M276,44v108M280,44v108M284,44v108M288,44v108M292,44v108M296,44v108M300,44v108M304,44v108M308,44v108M312,44v108M316,44v108M320,44v108M324,44v108M328,44v108M332,44v108M336,44v108M340,44v108M344,44v108M348,44v108M352,44v108M356,44v108M360,44v108M364,44v108M368,44v108M372,44v108M376,44v108M380,44v108M384,44v108M388,44v108M392,44v108M396,44v108M400,44v108M404,44v108M408,44v108M412,44v108M224,48h192M224,52h192M224,56h192M224,60h192M224,64h192M224,68h192M224,72h192M224,76h192M224,80h192M224,84h192M224,88h192M224,92h192M224,96h192M224,100h192M224,104h192M224,108h192M224,112h192M224,116h192M224,120h192M224,124h192M224,128h192M224,132h192M224,136h192M224,140h192M224,144h192M224,148h192"/>
<rect class="fm" x="440" y="44" width="192" height="108"/>
<path class="c2 thin" stroke-opacity="0.45" d="M444,44v108M448,44v108M452,44v108M456,44v108M460,44v108M464,44v108M468,44v108M472,44v108M476,44v108M480,44v108M484,44v108M488,44v108M492,44v108M496,44v108M500,44v108M504,44v108M508,44v108M512,44v108M516,44v108M520,44v108M524,44v108M528,44v108M532,44v108M536,44v108M540,44v108M544,44v108M548,44v108M552,44v108M556,44v108M560,44v108M564,44v108M568,44v108M572,44v108M576,44v108M580,44v108M584,44v108M588,44v108M592,44v108M596,44v108M600,44v108M604,44v108M608,44v108M612,44v108M616,44v108M620,44v108M624,44v108M628,44v108M440,48h192M440,52h192M440,56h192M440,60h192M440,64h192M440,68h192M440,72h192M440,76h192M440,80h192M440,84h192M440,88h192M440,92h192M440,96h192M440,100h192M440,104h192M440,108h192M440,112h192M440,116h192M440,120h192M440,124h192M440,128h192M440,132h192M440,136h192M440,140h192M440,144h192M440,148h192"/>
<rect class="c1" x="356" y="112" width="48" height="27"/>
<path class="c1 thin dash" d="M404,112 L440,44 M404,139 L440,152"/>
<rect class="c1" x="440" y="44" width="192" height="108"/>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="70.29">Latte&#160;&#160;4.20</text>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="101.14">Pizza&#160;&#160;9.50</text>
<text fill="currentColor" style="font-family:monospace;font-size:11.43px" x="481.14" y="132">Total&#160;13.70</text>
<text class="ts tc" x="104" y="172">one token covers 56×31.5 pixels</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="11.6" y="226">Total&#160;13.70</text>
<rect class="f2" x="11.6" y="194.95" width="78.4" height="44.1" fill-opacity="0.22"/><rect class="c2 thick" x="11.6" y="194.95" width="78.4" height="44.1"/>
<text class="ts tc" x="320" y="172">one token covers 28×28 pixels</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="227.6" y="226">Total&#160;13.70</text>
<rect class="f2" x="227.6" y="197.4" width="39.2" height="39.2" fill-opacity="0.22"/><rect class="c2 thick" x="227.6" y="197.4" width="39.2" height="39.2"/>
<text class="ts tc" x="536" y="172">one token covers 7×7 pixels</text>
<text fill="currentColor" style="font-family:monospace;font-size:28px" x="443.6" y="226">Total&#160;13.70</text>
<rect class="f2" x="443.6" y="212.1" width="9.8" height="9.8" fill-opacity="0.22"/><rect class="c2 thick" x="443.6" y="212.1" width="9.8" height="9.8"/>
</svg>
<figcaption>Figure 5. One 1344×756 screenshot, three ways to spend visual tokens. Top: each small cell is one token. Bottom: how much of the 12-pixel letters one token has to describe (orange). The zoom reads the marked region (blue) again, enlarged 4×: the same pixels, but 16 times as many tokens for them.</figcaption>
</figure>

Such models cap the number of pixels and shrink larger images before reading them, so if one cannot read your document, first check what size it was given.

## Answers that point into the image
An answer can also say *where*; this is called **grounding**. No new output head is needed: the model writes coordinates as text, for example `[250, 400, 500, 800]` for the left, top, right and bottom of a box, or two numbers for a point. Agents that work from screenshots need this to click, and pointing at every object before giving a number [improves counting](https://arxiv.org/abs/2409.17146).

**Check the units.** Some models (Qwen3-VL) scale both sides to 0–1000, others (Qwen2.5-VL) use the pixels of the resized input. Say a model of the first kind gives the box above for a button in the 1344×756 screenshot. In pixels that is `[336, 302, 672, 605]` (x times 1.344, y times 0.756). The true box is `[350, 300, 690, 610]`, so the [[Object Detection|IoU]] is 0.89, a hit. Read the model's own four numbers as pixels and it is 0.18, a miss, although the model was right.

## Reasoning over images
[[Reasoning and Chain-of-Thought|Reasoning models]] learn long chains of thought by reinforcement learning on rewards that a program can check. Many visual tasks offer them: the number read from a chart is right, the box overlaps the true one (IoU as the reward). Loose rewards are exploited here too: a model [trained](https://arxiv.org/abs/2504.07615) on a detection score learned to output many redundant boxes. Two problems are special to images.

- **The chain drifts away from the image.** The image is read once, then every step adds only text. In a [study](https://arxiv.org/abs/2505.21523) of 3B and 7B reasoning models, all built on Qwen2.5-VL, longer chains gave less attention to the visual tokens and more hallucination. Questions that mainly need a good look did best with short to moderate chains.
- **The first look may be too coarse.** With a zoom tool ([[LLM Agents and Tool Use]]), the model writes a box and gets that region back enlarged, as new tokens in its context (right side of Figure 5). Often the extra tokens help, not new pixels: in one [study](https://arxiv.org/abs/2611.26904), enlarging only what the model had already seen repaired most of the failures that a zoom into the original image repaired.

If training with a zoom tool raises the score, test again with the tool off: in one [analysis](https://arxiv.org/abs/2602.01334) most of the gain was in the model itself.

## Hallucination and answering without looking
### A yes-or-no test for hallucination
The language prior is strong: VLMs describe objects that "usually" appear in such scenes but are not in this image. [POPE](https://arxiv.org/abs/2305.10355) asks "Is there a car in the image?", half the time about a present object and half about an absent one. Absent objects that usually appear in such scenes are the hardest. Count "yes" as the positive class and report precision, recall and F1 ([[Evaluation Metrics]]), plus the **yes ratio**, the share of "yes" answers, which should be near 50%. With 50 present and 50 absent objects:

| model | yes to present | yes to absent | accuracy | precision | recall | F1 | yes ratio |
|---|---|---|---|---|---|---|---|
| always "yes" | 50 | 50 | 50% | 50% | 100% | 0.67 | 100% |
| A | 48 | 36 | 62% | 57% | 96% | 0.72 | 84% |
| B | 35 | 3 | 82% | 92% | 70% | 0.80 | 38% |

For A, precision is $$48/(48 + 36) = 57\%$$: 36 of its 84 yes answers name things that are not there. F1 alone hides this, because a model that never looks already gets 0.67. On the hardest version, LLaVA was close to that model: it said yes to 99% of the questions. B hallucinates little but misses 15 of the 50 objects.

The labels must be right (a [second look](https://arxiv.org/abs/2504.15707) found 9% of POPE's "yes" labels wrong), and only the objects you ask about are tested. For free descriptions, count the share of mentioned objects that are not in the image (CHAIR). To flag a single doubtful answer, sample several and compare their meanings ([[Calibration and Uncertainty]]).

### Baselines without the image
Many [[Evaluating LLMs|benchmark]] questions can be answered from text alone, so run them again with a blank or shuffled image, or with none. Suppose a model scores 70% on four-choice questions with images and 55% without. Guessing gives 25%, so only 15 of its 45 points above chance come from seeing. That is realistic: in a [2026 preprint](https://arxiv.org/abs/2603.21687), four leading models kept on average 70–80% of their score on six benchmarks when the image was silently left out. Scores fell when a model was told that the image was missing, so say which baseline you ran.

**Paired images** build the control into the benchmark: one question, two similar images, two different answers, and a point only if both are right, as in the CLIP-blind pairs above. A model that ignores the image and always gives its most likely answer says the same thing twice: half of the questions right, but none of the pairs. (Random guessing gets a quarter of them.)

## VLMs in agents and very large images
- [[LLM Agents and Tool Use]]: agents that read screenshots, charts and documents are VLMs; the visual tokens are part of their working context.
- [[Multiple Instance Learning]]: assistants for gigapixel images (satellite scenes, microscopy scans) encode tiles, aggregate them into one image representation, and only then hand a few tokens to the LLM.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A LLaVA-style model uses a ViT with 14-pixel patches on 448×448 images and feeds every patch to a 7B LLM with a 4,096-token context. How many visual tokens is that, and how many after merging each 2×2 group of patches? If the merged image comes first, where does the question start with one position per token, and where with (time, row, column) positions?</summary>

$$(448/14)^2 = 32^2 = 1024$$ visual tokens, a quarter of the context, and at 0.5 MiB per token they take 512 MiB of [[KV Cache]] per sequence. Merging 2×2 groups gives $$1024/4 = 256$$ tokens, at the cost of fine detail. With one position per token the question starts at 256. The merged grid is 16×16, so rows and columns end at 15 and the question starts at 16 (see [Positions on a grid](#positions-on-a-grid)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the first training stage only the projector is trained. Why keep the LLM frozen then?</summary>

The projector starts random, so the visual tokens are meaningless and the loss is large. If the LLM were trainable, those large gradients would also change its weights and damage its language skills while it chases noise. With the LLM frozen, the only way to lower the loss is to make $$W$$ produce vectors the LLM already reads correctly; once they carry meaning, stage 2 can unfreeze the LLM safely (see [Two training stages](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is a LLaVA-style VLM also trained to predict the visual tokens, as it predicts the next word?</summary>

No. The loss is computed only on the answer tokens. Visual tokens are not in the vocabulary, so there is no "next visual token" to predict; they only serve as context that the text tokens attend to. A model that writes images as discrete tokens from a codebook does predict them, and can therefore generate images too (see [Training on images from the start](#training-on-images-from-the-start)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your VLM scores 70% on a visual question-answering benchmark. How do you check that it actually looks at the images?</summary>

Run the same questions without the image, or with the images shuffled between questions, and compare with guessing. If the score stays near 70%, many questions can be answered from the text and the language prior alone, and the benchmark says little about vision. Pairs of similar images with different answers are a stricter test: a model that does not look gets at most a quarter of the pairs, and none if it always gives the same answer (see [Baselines without the image](#baselines-without-the-image)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Asked to describe a kitchen photo, a VLM mentions a toaster that is not in the picture. What causes this? You then ask it yes-or-no questions about 50 present and 50 absent objects, and it says yes to 45 of the first and 40 of the second. What are its precision, recall and yes ratio, and what do they tell you?</summary>

The language prior: toasters often appear in kitchen scenes, and the LLM fills in what is usual rather than what is visible. Precision is $$45/(45 + 40) = 53\%$$, recall $$45/50 = 90\%$$ and the yes ratio $$85/100 = 85\%$$. The high recall means little, because the model says yes to almost everything: nearly half of its yes answers are hallucinated (see [A yes-or-no test for hallucination](#a-yes-or-no-test-for-hallucination)).

</details>

## Learn more
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): the architecture figure, the two-stage training procedure, and how the instruction data was generated with a text-only model.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): where the image encoder comes from and why its features already align with language.
- [Wang et al., Qwen2-VL](https://arxiv.org/abs/2409.12191): native resolution and three-axis positions, each with an ablation.
- [Li et al., Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355): the POPE test, and how the absent objects are chosen.
- [Zheng et al., DeepEyes](https://arxiv.org/abs/2505.14362): reinforcement learning for a model that decides itself when to zoom, including the design of the reward.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-06-09-vlm/): the post "Generalized Visual Language Models" surveys the design space (prefix tokens, cross-attention, resamplers).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): the KV-cache and FLOP arithmetic used in the worked example.
