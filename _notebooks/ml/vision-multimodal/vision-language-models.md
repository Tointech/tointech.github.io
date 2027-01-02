---
title: Vision-Language Models
updated: 2027-01-02
order: 4
tags: [multimodal, llm]
aliases: [VLM, VLMs, LLaVA]
---
> **Why it matters.** A [[Language Models|language model]] can reason, explain and follow instructions, but it cannot see images. A vision-language model (VLM) adds this ability to a large language model (LLM). It turns an image into a few hundred to a few thousand vectors, called "visual tokens", and puts them into the input of the LLM next to the words. You can then ask "what is unusual in this X-ray?" or "what does this chart show?" and get an answer in text. In the common design the LLM itself stays as it is. The main design question is how many tokens to spend on an image: more tokens show more detail, but they cost memory and time.

**Builds on:** [[CLIP]] · [[Vision Transformer]] · [[Language Models]] · [[Tokenization]] · [[Embeddings]] · [[Positional Encoding]] · [[Fine-Tuning and LoRA]]<br>**Leads to:** [[LLM Agents and Tool Use]] · [[Multiple Instance Learning]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## A translator between two models
Think of the image encoder as someone who sees the picture but speaks a foreign language, and the LLM as someone who reasons well but only reads its own vocabulary of word [[Embeddings]]. The **projector** is a small translator between them. The encoder gives one vector, a feature, for each patch (small square) of the image. The projector turns each of these into a vector of the kind the LLM uses for its words. These vectors are placed in the input, for example before the question, and the LLM attends to them as it does to words. Nothing marks them as coming from an image.

Training has two steps. First only the translator is trained, on images with captions, until the LLM can describe an image from its output. This is called **alignment**. Then the LLM is trained as well, on questions and answers about images. This is called **instruction tuning**.

## Encoder, projector, language model
LLaVA (2023) is an early open VLM with a simple design that many later models follow (Figure 1). Its image encoder $$g$$ is the ViT of [[CLIP]], a network trained on images with captions. It cuts the image $$X_v$$ into $$N_v$$ patches and gives one vector with $$d_v$$ entries for each. Stacked as rows, these form the matrix $$Z_v$$. The projector $$W$$ turns every row into a vector with $$d_{\text{LLM}}$$ entries, the size the LLM uses for its tokens. In the formula $$W$$ is a single matrix; many models use a small MLP with two layers instead:

$$
Z_v = g(X_v) \in \mathbb{R}^{N_v \times d_v}, \qquad H_v = Z_v W \in \mathbb{R}^{N_v \times d_{\text{LLM}}} .
$$

**Which features.** A ViT also has one extra output, the [CLS] vector, which summarizes the whole image. LLaVA uses the outputs of all patches instead, because one summary vector would not say where things are. It takes them from the second-to-last layer of the ViT. In the paper's test, a set of science questions, the last layer gave about one percentage point less accuracy. The authors' guess is that CLIP's last layer focuses more on global and abstract properties of the image, while the layer before it keeps more of the local detail that questions about specific regions need.

**What the LLM sees.** The rows of $$H_v$$ are the visual tokens. The question $$X_q$$ is turned into vectors in the usual way, by looking up each of its tokens in the LLM's embedding table; call these $$H_q$$. Both are joined into one sequence. In training, the paper puts the image before or after the first question at random.

**What it learns from.** The LLM learns to predict the next token, as in ordinary language-model training, but only the tokens of the answer $$X_a$$ count in the loss. Let the answer have $$L$$ tokens $$x_1, \dots, x_L$$, and let $$X_{a, < i}$$ be the ones before token $$i$$. The model, with parameters $$\theta$$, gives each answer token a probability based on the image, the question and the answer so far. The probability of the whole answer is the product of these:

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
<figcaption>Figure 1. A LLaVA-style VLM. The CLIP ViT (dashed) is frozen, which means its weights are not trained further. With 14-pixel patches, a 336×336 image has 24 × 24 = 576 of them, and the ViT gives a vector of 1024 numbers for each. The projector (orange) turns each into 4096 numbers, the width of this LLM. The visual tokens are put in front of the text tokens (blue), and the language model, here one with 7 billion parameters (7B), writes the answer.</figcaption>
</figure>

Figure 2 is the same design as drawn in the LLaVA paper.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-llava.png" alt="LLaVA architecture diagram. Bottom left, an image X_v enters a Vision Encoder, giving Z_v, which a Projection W turns into a row of visual tokens H_v. Next to them, a language instruction X_q becomes text tokens H_q. All tokens feed into a wide band labelled Language Model f_phi, whose lines lead to the green output tokens of the Language Response X_a at the top." loading="lazy">
<figcaption>Figure 2. The LLaVA architecture, with the same symbols as in the text. The vision encoder (a CLIP ViT) turns the image X_v into the features Z_v, and the projection W turns those into the visual tokens H_v. They are placed in front of the tokens H_q of the question or instruction X_q. The language model, called f_φ here, writes the response X_a.
<span class="nb-credit">Source: Liu, Li, Wu and Lee (2023), <a href="https://arxiv.org/abs/2304.08485">Visual Instruction Tuning</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

### Which image encoder
The LLM can only use what the encoder keeps, and it often does not [use all of that](https://arxiv.org/abs/2506.08008). A [benchmark](https://arxiv.org/abs/2401.06209) shows what the encoder can lose. It consists of *CLIP-blind pairs*: two images that look different to people but get almost the same vector from CLIP. Each pair comes with a question that has two possible answers, and the right one differs between the two images. A point is given only if both images are answered correctly, so a model that guesses gets $$\tfrac12 \cdot \tfrac12 = 25\%$$. In late 2023, GPT-4V, then OpenAI's leading VLM, got 39%. People answered 96% of the questions correctly.

Later encoders are trained differently. [[CLIP|SigLIP]] judges each image–text pair on its own, match or no match, while CLIP compares each image with all captions in the batch. SigLIP needs smaller batches for this reason. SigLIP 2 also learns tasks about single regions, such as finding the place that a phrase describes, which improves the vectors of the single patches that a VLM reads. Self-supervised encoders such as DINOv2 ([[Self-Supervised Learning]]) are trained on images only. They can therefore keep differences that captions do not mention. The choice matters less if the encoder is trained further together with the LLM: in one open [recipe](https://arxiv.org/abs/2409.17146), CLIP, SigLIP and DINOv2 then ended within two points of each other on the benchmarks.

## How image tokens enter the LLM
In this design nothing inside the LLM changes. The change is in how its input sequence is built:

1. The prompt contains a placeholder where the image goes, e.g. `<image> What is unusual here?`.
2. The text is cut into tokens, and each token is looked up in the LLM's embedding table. This gives one vector with $$d_{\text{LLM}}$$ entries per text token ([[Embeddings]]).
3. The placeholder is replaced by the $$N_v$$ rows of $$H_v$$. If the image comes first, the sequence is now $$N_v$$ visual vectors followed by the text vectors. All have the same number of entries.
4. From here the LLM runs as usual. Every token needs a position number. In LLaVA the visual tokens are counted like words: with a 336×336 image in front there are 576 of them, which take positions 0 to 575, and the question starts at 576 (some newer models [number the image as a grid](#positions-on-a-grid)). In an LLM each token can attend only to itself and earlier tokens, so every text token after the image can attend to all visual tokens.
5. The loss is computed only on answer tokens. Visual tokens have no prediction target: they are not in the vocabulary, so there is no "next visual token" to predict (unless the model is also [trained to produce images](#training-on-images-from-the-start)).

To the LLM, a visual token is like a word that is not in its vocabulary, but whose vector means something like "a furry ear in the top-left".

Although the loss is measured on the answer, training can still improve the projector. The answer depends on $$H_v$$, and $$H_v$$ depends on $$W$$, so backpropagation carries the gradient from the answer back through the LLM layers to $$H_v$$ and then to $$W$$. This also works when the LLM is frozen: its weights are not changed, but the gradient still passes through them.

### Positions on a grid
One index per token, counted row by row, hides the shape of the image: in a 24×24 grid the patch to the right is 1 step away, the patch below 24.

Qwen2-VL, a VLM from 2024, gives each token three indices instead: time, row and column (Figure 3). It uses them in [[Positional Encoding|RoPE]], the method by which most LLMs encode positions. RoPE rotates pairs of entries in each query and key by an angle that depends on the position. Here some pairs rotate with the time index, some with the row and some with the column, so attention can tell how far apart two patches are in each direction. In a still image all patches have the same time index; in a video it goes up from frame to frame. A text token gets the same number three times. All its pairs then rotate by one position, as in an ordinary LLM, so text is read as before. Text after the image continues one above the largest index used so far. In a 24×24 grid, rows and columns run from 0 to 23, so the text starts at 24 and not at 576.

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

In RoPE the pairs rotate at different speeds. A fast pair turns by a large angle from one position to the next, so it separates neighbours well, but after a few positions it has gone round the circle and repeats. A slow pair hardly changes between neighbours but still differs over long distances. Each of the three indices therefore needs both kinds. Qwen2-VL gave only fast pairs to time and only slow ones to columns. Newer versions give each index a mix.

## Two training stages
1. **Feature alignment.** The data are images with captions; LLaVA used about 595,000 pairs, selected from CC3M, a collection of captioned web images. The image encoder *and* the LLM are frozen. Only the projector is trained, so that the LLM writes the right caption for each image. In this way $$W$$ learns to produce vectors that the LLM can read.
2. **Visual instruction tuning.** The data are questions, instructions and answers about images; LLaVA used about 158,000. They were written by a GPT-4 that could not see the images. It was given captions and the positions of the objects as text, and made conversations, detailed descriptions and reasoning questions from them. The image encoder stays frozen. The projector and the LLM are trained, either all weights of the LLM or only small added matrices ([[LoRA]]).

**Why freeze the LLM in stage 1?** At the start the projector is random, so the LLM receives vectors that mean nothing to it, and the loss is large. If the LLM were trained too, this large loss would also change its weights, and it could lose language skills while it tries to make sense of random input. With the LLM frozen, only $$W$$ can change. The task is then to find input vectors that this fixed LLM reads as the right caption. It is also cheap, because only the projector is trained, with 4 to 21 million parameters ([counted below](#budgeting-visual-tokens-for-a-7b-model)) against 7 billion in the LLM. Once the visual tokens carry meaning, the LLM can be trained in stage 2. There it learns to *use* them: to follow instructions about an image, to reason and to answer in a conversation.

Later models keep these stages but use more data of more kinds, such as scanned documents, charts, photos of text, and web pages in which images and text alternate. Many also add a stage in which the vision encoder is trained too, so that it can adapt to what the LLM needs.

After stage 2, some models are also trained on pairs of a better and a worse answer ([[RLHF and DPO|preference optimization]]). This is used to reduce **hallucination**, answers that mention things which are not in the image.

### Training on images from the start
Joining two finished models, as above, is cheap. The alternative is to use images already when the language model is first trained (pre-training). The data are then a mix of plain text, captioned images, and pages where images and text alternate, and the model usually learns to predict the next token in all of them. An [experiment](https://arxiv.org/abs/2403.09611) that left out one kind of data at a time found that the pages with alternating images and text teach the model to learn from examples in the prompt ([[In-Context Learning]]).

There are three ways to handle the images in such a model:

- **Images only as input.** They enter as vectors, as above, and only text is predicted.
- **Images as vectors, also predicted.** The model also learns to produce image vectors, with a second loss. [Transfusion](https://arxiv.org/abs/2408.11039), for example, uses the loss of [[Diffusion Models]], which generate an image by removing noise step by step.
- **Images as entries of the vocabulary.** A learned [[Autoencoders and VAEs|codebook]] is a fixed list of vectors, each standing for a small piece of image. Every piece of the image is replaced by the number of the most similar entry. [Chameleon](https://arxiv.org/abs/2405.09818) writes a 512×512 image as 1,024 such numbers from a codebook with 8,192 entries. Now there *is* a next visual token to predict, so the model can also generate images. But differences between a piece and its codebook entry are lost, and small text suffers first.

Does such training from scratch reach the quality of a VLM built on a finished LLM? In a [study](https://arxiv.org/abs/2504.07951) with models of 1 billion parameters it did. It took under 100 billion training tokens to catch up on describing images, and up to a trillion to catch up on plain text and mixed pages. The finished LLM had itself been trained on more than two trillion tokens. At the end of 2026 both designs are in use.

## Budgeting visual tokens for a 7B model
How much does an image cost? Take an LLM with 7 billion parameters. Its tokens are vectors of 4096 numbers, and it has 32 layers with 32 attention heads each, where every head works with $$4096/32 = 128$$ numbers per token. Each number is stored in 16 bits, which is 2 bytes. Its input can hold 4,096 tokens (its **context**). The image encoder is CLIP's ViT-L/14, with 14-pixel patches and vectors of 1024 numbers.

1. **Visual tokens.** At 224 pixels: $$(224/14)^2 = 16^2 = 256$$. At 336 pixels: $$(336/14)^2 = 24^2 = 576$$.
2. **Projector size.** A single linear layer turns 1024 numbers into 4096. It has a matrix of weights and 4096 biases: $$1024 \cdot 4096 + 4096 = 4{,}198{,}400$$ parameters. An MLP adds a second layer from 4096 to 4096: $$4{,}198{,}400 + 4096 \cdot 4096 + 4096 = 20{,}979{,}712$$, about 21 million, or 0.3% of the LLM's 7 billion. Stage 1 trains only these.
3. **Context.** One 336-pixel image already uses $$576/4096 = 14\%$$ of the context. To see more detail, one can cut a large image into 2×2 tiles of 336 pixels and add a small version of the whole image. That is five images, so $$5 \cdot 576 = 2{,}880$$ tokens, or 70% of the context. Eight video frames would cost $$8 \cdot 576 = 4{,}608$$ tokens and would not fit at all. Video models therefore reduce the number of tokens per frame, for example by averaging neighbouring ones.
4. **KV cache.** While it writes the answer, the LLM keeps the attention keys and values of all earlier tokens in memory, so that it does not compute them again. For each token it stores 2 vectors (a key and a value) in each of 32 layers and 32 heads, with 128 numbers of 2 bytes: $$2 \cdot 32 \cdot 32 \cdot 128 \cdot 2 \text{ bytes} = 524{,}288$$ bytes, which is 0.5 MiB (1 MiB is $$1024 \cdot 1024$$ bytes). The 576 visual tokens alone take $$576 \cdot 0.5 = 288$$ MiB in the [[KV Cache]].
5. **Prefill compute.** Prefill is the first pass, in which the LLM reads the whole prompt. For each token, every one of the 7 billion weights is used in about one multiplication and one addition. Reading the image alone therefore takes about $$2 \times 7 \times 10^9 \times 576 \approx 8.1 \times 10^{12}$$ operations (FLOPs), before the first word of the answer. This leaves out the products of queries with keys in attention.
6. **A very large image.** An image of 100,000 × 100,000 pixels, such as a large satellite scene or a microscope scan, would give $$(100{,}000/14)^2 \approx 51$$ million patches. That is far more than an LLM can take as input. Such images are cut into tiles, and the tiles are first condensed into a few vectors, for example with [[Multiple Instance Learning]].

So tiles, several images or video frames fill the context quickly. LLMs with a longer context only move the limit: 128K tokens, that is $$128 \cdot 1024 = 131{,}072$$, hold $$131{,}072/576 \approx 227$$ such images, which is under four minutes of video at one frame per second.

In a short question about an image, most of the tokens to be read are visual tokens. If many questions are asked about the same image, its part of the [[KV Cache|cache]] can be stored and used again, so the image is read only once ([[Inference Serving]]). Storing the weights with fewer bits ([[Quantization]]) makes it possible to run VLMs of 7 to 13 billion parameters on a single GPU.

## Using fewer or more tokens
There are several ways to spend fewer tokens than one per patch:

- **Merge neighbours.** Join the four vectors of each 2×2 group of patches into one long vector, and let the projector turn it into one token. This cuts 576 tokens to 144.
- **Use a resampler.** A small network has a fixed number of learned query vectors. Each attends to all patches and collects information from them, and only the results go to the LLM. BLIP-2, a VLM from 2023, uses 32 queries, so every image costs 32 tokens.
- **Keep the image out of the sequence.** Extra cross-attention layers are added to the LLM, in which the text tokens attend to the image vectors. The image then takes no place in the input. Flamingo (Figure 4) works like this, together with a resampler.

Fewer tokens cost less memory and time, but fine detail is lost. In the other direction, one can cut a large image into tiles and encode each one, as counted above. That keeps more detail and multiplies the number of tokens.

<figure class="nb-fig">
<img src="/assets/img/notebook/vision-language-models-flamingo.png" alt="Architecture diagram. Two images, a dog and a cat, each go through a frozen vision encoder and a trained Perceiver Resampler. Their outputs feed trained GATED XATTN-DENSE layers interleaved with frozen LM blocks, from the first to the n-th. The processed text '&lt;image&gt; This is a very cute dog. &lt;image&gt; This is' enters at the bottom, built from interleaved images and text, and the output text is 'a very serious cat.'" width="680" loading="lazy">
<figcaption>Figure 4. Flamingo, the cross-attention design. Blue parts are frozen, purple parts are trained. A vision encoder turns each image into patch vectors, and a resampler (Perceiver Resampler) condenses them into a small fixed number of vectors. New cross-attention layers (GATED XATTN-DENSE) between the blocks of the language model let the text tokens read these vectors. "Gated" means that the output of each new layer is multiplied by a learned number that starts at 0, so at the beginning of training the language model works as before. Images and text can alternate in one input.
<span class="nb-credit">Source: Alayrac et al. (2022), <a href="https://arxiv.org/abs/2204.14198">Flamingo: a Visual Language Model for Few-Shot Learning</a>, Fig. 3.</span></figcaption>
</figure>

Detail is also lost before the encoder, when the image is made smaller. If a full page is shrunk to 336×336 pixels, its small print can no longer be read, and small cars in an aerial photo become a few pixels each. No number of tokens brings this back.

### Native resolution
Newer models such as Qwen2-VL do not force every image into a square of fixed size. The encoder computes each patch's position from its row and column instead of looking it up in a table of fixed size ([[Vision Transformer]]), so the image can keep its shape and size. The patches have 14 pixels, and each 2×2 group is merged into one token, so a token covers 28×28 pixels. Each side of the image is rounded to a multiple of 28, and an image of width $$w$$ and height $$h$$ costs $$(w/28) \cdot (h/28)$$ tokens.

Take a screenshot that is 1344 pixels wide and 756 high, with letters of 12×12 pixels (Figure 5), and compare three ways to read it:

- **Squeezed into a 336×336 square.** This costs 576 tokens with one token per 14-pixel patch. The width shrinks $$1344/336 = 4$$ times and the height $$756/336 = 2.25$$ times, so a letter has only about 3×5 pixels left.
- **At native resolution.** This costs $$(1344/28) \cdot (756/28) = 48 \cdot 27 = 1{,}296$$ tokens, and a letter keeps its 12×12 pixels.
- **In 2×2 tiles of 336 pixels plus an overview.** This costs 2,880 tokens, as counted above. The four tiles together have 672×672 pixels, so the width still shrinks 2 times and the height 1.125 times, and a letter gets only about 6×11 pixels.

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
<figcaption>Figure 5. One 1344×756 screenshot, three ways to spend visual tokens. Top: each small cell is one token. Bottom: how much of the 12-pixel letters one token has to describe (orange). On the right, the region marked in blue is cut out, enlarged 4 times in width and height, and read again. It contains the same pixels as before, but now has 4 · 4 = 16 times as many tokens.</figcaption>
</figure>

Even these models have a maximum number of pixels and shrink larger images to it. If a model cannot read your document, first check how large the image was when it reached the encoder.

## Answers that point into the image
An answer can also say *where*; this is called **grounding**. The model needs no extra parts for this, because it can write coordinates as text, for example `[250, 400, 500, 800]` for the left, top, right and bottom edge of a box, or two numbers for a point. Programs that operate a computer from screenshots need this to know where to click. It also [improves counting](https://arxiv.org/abs/2409.17146) if the model first points at every object and then gives the number.

**Check the units.** Some models (Qwen3-VL) give coordinates on a scale from 0 to 1000 for each side, whatever the size of the image. Others (Qwen2.5-VL) use the pixels of the resized input. Say a model of the first kind is asked for a button in the 1344×756 screenshot and answers `[250, 400, 500, 800]`. To get pixels, multiply the horizontal numbers by $$1344/1000$$ and the vertical ones by $$756/1000$$. This gives `[336, 302, 672, 605]`. Suppose the button really is at `[350, 300, 690, 610]`. How well two boxes match is measured by the [[Object Detection|IoU]] (intersection over union): the area they share, divided by the area they cover together, so 1 is a perfect match. Here it is 0.89, and 0.5 or more is usually counted as a hit. If you read the model's four numbers directly as pixels, the IoU is only 0.18. That looks like a miss, although the model was right.

## Reasoning over images
[[Reasoning and Chain-of-Thought|Reasoning models]] write out many intermediate steps, a chain of thought, before they answer. They learn this by reinforcement learning: they try, and a program gives a reward when the result is right. Many visual tasks can be checked by a program. The number read from a chart is right or wrong, and the overlap of a box with the true one (the IoU) can itself be the reward. A reward that does not measure exactly what you want gets exploited, as with text. A model [trained](https://arxiv.org/abs/2504.07615) on a score for finding objects learned to output many superfluous boxes. Two problems are special to images.

- **The chain drifts away from the image.** The image is read once, and then every step adds only text. In a [study](https://arxiv.org/abs/2505.21523) of reasoning models with 3 and 7 billion parameters, all built on the VLM Qwen2.5-VL, longer chains paid less attention to the visual tokens and described more things that were not there. Questions that mainly need a careful look were answered best with short to medium chains.
- **The first look may be too coarse.** Some models can call a zoom tool ([[LLM Agents and Tool Use]]). The model writes a box, and that region is cut out, enlarged and added to its input as new tokens (right side of Figure 5). The gain often comes from the extra tokens and not from new pixels. In one [study](https://arxiv.org/abs/2611.26904), enlarging only the version of the image that the model had already seen repaired most of the errors that a zoom into the original image repaired.

If training with a zoom tool raises the score, test the trained model again with the tool switched off. In one [analysis](https://arxiv.org/abs/2602.01334) most of the gain remained without it, so the training had improved the model itself and the zoom added little.

## Hallucination and answering without looking
### A yes-or-no test for hallucination
From its text training, an LLM has learned what usually goes together, for example that a street has cars. This knowledge is called its **language prior**. It can win over the image: the VLM then mentions objects that usually appear in such scenes but are not in this one.

[POPE](https://arxiv.org/abs/2305.10355) is a test for this. It asks questions such as "Is there a car in the image?", half of them about objects that are present and half about absent ones. The hardest version asks about absent objects that often appear together with those in the image. The result is reported with four numbers ([[Evaluation Metrics]]):

- **Precision:** of all "yes" answers, the share that is right.
- **Recall:** of all present objects, the share that gets a "yes".
- **F1:** one number that combines the two, $$2 \cdot \text{precision} \cdot \text{recall} / (\text{precision} + \text{recall})$$.
- **Yes ratio:** the share of "yes" among all answers. Half of the objects are present, so it should be near 50%.

Here are three made-up models, each asked about 50 present and 50 absent objects:

| model | yes to present | yes to absent | accuracy | precision | recall | F1 | yes ratio |
|---|---|---|---|---|---|---|---|
| always "yes" | 50 | 50 | 50% | 50% | 100% | 0.67 | 100% |
| A | 48 | 36 | 62% | 57% | 96% | 0.72 | 84% |
| B | 35 | 3 | 82% | 92% | 70% | 0.80 | 38% |

Model A says "yes" $$48 + 36 = 84$$ times, and 36 of these name things that are not there, so its precision is $$48/84 = 57\%$$. Its F1 of 0.72 looks decent until you see that always answering "yes", without looking at all, already gives 0.67. The yes ratio of 84% shows the problem. On the hardest version of POPE, LLaVA was close to the first row: it said "yes" to 99% of the questions. Model B hallucinates little, with 3 wrong "yes" answers, but misses 15 of the 50 present objects.

POPE has two limits. Its labels are not perfect: a [second look](https://arxiv.org/abs/2504.15707) found that 9% of its "yes" labels are wrong. And it tests only the objects you ask about. If the model writes a free description instead, one can count the share of mentioned objects that are not in the image; this measure is called CHAIR. To find out whether a single answer is doubtful, let the model answer several times and see whether the answers mean the same ([[Calibration and Uncertainty]]).

### Baselines without the image
Many [[Evaluating LLMs|benchmark]] questions can be answered from text alone, so run them again with a blank or shuffled image, or with none. Suppose a model scores 70% on questions with four choices when it sees the images, and 55% when it does not. Guessing gives 25%, so the model is $$70 - 25 = 45$$ points above guessing. Only $$70 - 55 = 15$$ of them come from seeing the image. That is realistic: in a [2026 preprint](https://arxiv.org/abs/2603.21687), four leading models kept on average 70–80% of their score on six benchmarks when the image was left out without telling them. When a model was told that the image was missing, its score fell. So when you report such a test, say how it was done.

**Paired images** build this check into the benchmark, as the CLIP-blind pairs above do: one question, two similar images, two different answers, and a point only if both are right. A model that ignores the image and always gives its most likely answer says the same thing twice. It gets half of the questions right, but none of the pairs. A model that picks one of two answers at random gets a quarter of the pairs.

## VLMs in agents and very large images
- **Agents.** An agent is an LLM that works in several steps and can use tools ([[LLM Agents and Tool Use]]). If it has to read screenshots, charts or documents, the LLM in it must be a VLM. Every screenshot it looks at then adds its visual tokens to the context.
- **Very large images.** Assistants for satellite scenes or microscope scans with billions of pixels first encode the image tile by tile. They combine the tiles into a few vectors, as in [[Multiple Instance Learning]], and only these go to the LLM as tokens.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A LLaVA-style model uses a ViT with 14-pixel patches on 448×448 images and feeds every patch to a 7B LLM with a 4,096-token context. How many visual tokens is that, and how many after merging each 2×2 group of patches? If the merged image comes first, where does the question start with one position per token, and where with (time, row, column) positions?</summary>

There are $$(448/14)^2 = 32^2 = 1024$$ visual tokens, a quarter of the 4,096-token context. For the 7B model counted in this note, each token takes 0.5 MiB of [[KV Cache]], so the image takes 512 MiB. Merging 2×2 groups gives $$1024/4 = 256$$ tokens, and some fine detail is lost. With one position per token, the image takes positions 0 to 255 and the question starts at 256. With (time, row, column), the merged grid is 16×16, so rows and columns run from 0 to 15 and the question starts at 16 (see [Positions on a grid](#positions-on-a-grid)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">In the first training stage only the projector is trained. Why keep the LLM frozen then?</summary>

The projector starts random, so the visual tokens are meaningless and the loss is large. If the LLM were trained too, this large loss would also change its weights, and it could lose language skills while it tries to make sense of random input. With the LLM frozen, the only way to lower the loss is to make the projector $$W$$ produce vectors that the LLM already reads correctly. Once the visual tokens carry meaning, the LLM can be trained in stage 2 (see [Two training stages](#two-training-stages)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Is a LLaVA-style VLM also trained to predict the visual tokens, as it predicts the next word?</summary>

No. The loss is computed only on the answer tokens. Visual tokens are not in the vocabulary, so there is no "next visual token" to predict; they only serve as context that the text tokens attend to. A model that writes images as discrete tokens from a codebook does predict them, and can therefore generate images too (see [Training on images from the start](#training-on-images-from-the-start)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your VLM scores 70% on a visual question-answering benchmark. How do you check that it actually looks at the images?</summary>

Run the same questions without the image, or with the images shuffled between questions, and compare with guessing. If the score stays near 70%, many questions can be answered from the text and the language prior alone, and the benchmark says little about vision. Pairs of similar images with different answers are a stricter test: with two possible answers, a model that does not look gets at most a quarter of the pairs, and none if it always gives the same answer (see [Baselines without the image](#baselines-without-the-image)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Asked to describe a kitchen photo, a VLM mentions a toaster that is not in the picture. What causes this? You then ask it yes-or-no questions about 50 present and 50 absent objects, and it says yes to 45 of the first and 40 of the second. What are its precision, recall and yes ratio, and what do they tell you?</summary>

The cause is the language prior, what the LLM learned from text about things that usually go together: toasters often appear in kitchens, so it mentions one without seeing it. In the test it says "yes" $$45 + 40 = 85$$ times out of 100, so the yes ratio is $$85/100 = 85\%$$. Precision is $$45/85 = 53\%$$, the share of "yes" answers that are right. Recall is $$45/50 = 90\%$$, the share of present objects it found. The high recall means little, because the model says "yes" to almost everything, and 40 of its 85 "yes" answers are wrong (see [A yes-or-no test for hallucination](#a-yes-or-no-test-for-hallucination)).

</details>

## Learn more
- [Liu et al., Visual Instruction Tuning (LLaVA)](https://arxiv.org/abs/2304.08485): the architecture figure, the two-stage training procedure, and how the instruction data was generated with a text-only model.
- [Radford et al., CLIP](https://arxiv.org/abs/2103.00020): where the image encoder comes from and why its features already align with language.
- [Wang et al., Qwen2-VL](https://arxiv.org/abs/2409.12191): native resolution and the (time, row, column) positions, each with an experiment that compares the model with and without it.
- [Li et al., Evaluating Object Hallucination in Large Vision-Language Models](https://arxiv.org/abs/2305.10355): the POPE test, and how the absent objects are chosen.
- [Zheng et al., DeepEyes](https://arxiv.org/abs/2505.14362): reinforcement learning for a model that decides itself when to zoom, including the design of the reward.
- [Lilian Weng, Lil'Log](https://lilianweng.github.io/posts/2022-06-09-vlm/): the post "Generalized Visual Language Models" surveys the design space (prefix tokens, cross-attention, resamplers).
- [kipply, Transformer Inference Arithmetic](https://kipp.ly/transformer-inference-arithmetic/): the KV-cache and FLOP arithmetic used in the worked example.
