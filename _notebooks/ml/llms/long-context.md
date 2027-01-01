---
title: Long Context
updated: 2027-01-01
order: 11
tags: [llms, attention]
aliases: [Context Length, RoPE Scaling, Context Extension]
---
> **Why it matters.** A model can only use what fits in its context window: a whole codebase, a long contract, a book, hours of an agent's tool calls. Going from 4K to 128K tokens or more causes several problems. Attention cost grows quadratically, the KV cache grows linearly, the position encoding has never seen the new distances, and even a model that accepts a million tokens may not actually use the middle of them.

**Builds on:** [[Positional Encoding]] · [[Attention]] · [[Transformer]] · [[Language Models]] · [[Pretraining and Scaling Laws]]<br>**Leads to:** [[FlashAttention]] · [[KV Cache]] · [[Retrieval-Augmented Generation]] · [[State-Space Models]] · [[Evaluating LLMs]]
{: .nb-path}

## Three walls between 4K and 128K tokens
Suppose a model was pretrained on 4,096-token sequences and we want it to read 131,072 tokens (128K), 32 times more. Three things break, and they need different fixes.

1. **Compute.** Every token attends to every earlier token, so attention work grows with the square of the length.
2. **Memory.** Every token's keys and values must be kept while generating, so the [[KV Cache]] grows linearly with the length.
3. **Positions.** The model has never seen a distance larger than 4,095. With [[Positional Encoding#Rotary position embedding (RoPE)|RoPE]], larger distances mean rotation angles it was never trained on, and quality collapses just past the trained length.

A fourth problem only shows up once the first three are solved: the model accepts the long input but does not use all of it well. We take them in turn.

## What a longer window costs
### Compute grows quadratically
For each token, a layer does two kinds of work. Let $$d$$ be the model width and $$n$$ the number of earlier tokens.

- **Multiplying by the weight matrices** costs the same at any length, about $$24 d^2$$ FLOPs.
- **Attending to the earlier tokens** costs more as the text grows. One score takes about $$2d$$ FLOPs ($$d$$ multiplications and $$d$$ additions), and adding one value to the weighted sum takes another $$2d$$. For $$n$$ tokens that is $$4nd$$.

([[FLOPs and Memory of a Transformer#Attention FLOPs|Counting FLOPs]] derives both numbers.) The ratio of attention to weights is

$$
\frac{4 n d}{24 d^2} = \frac{n}{6d} .
$$

This is for one token with $$n$$ tokens before it. When a whole text of length $$n$$ is read with a causal mask, the first tokens have almost nothing before them and the last ones have almost $$n$$, so the average is $$n/2$$. For the whole text the ratio is therefore half as large, about $$n / (12 d)$$. For a 7B-class model with $$d = 4096$$:

| context $$n$$ | attention / weight FLOPs, $$n/(12d)$$ |
|---|---|
| 4,096 | 0.08 |
| 32,768 | 0.67 |
| 131,072 | 2.7 |

At 4K, attention adds only 8% to the matmuls with the weights. At 128K, it costs almost three times as much as they do, and the cost of reading a document grows faster than its length: doubling $$n$$ doubles the weight FLOPs but quadruples the attention FLOPs. This is the cost of **prefill**, processing the prompt before the first output token appears.

[[FlashAttention]] does not change these FLOPs. It removes the memory of the $$n \times n$$ score matrix (which at 128K tokens would be $$1.7 \times 10^{10}$$ entries per head per layer), so long-context attention becomes possible at all, but the arithmetic stays quadratic.

### Memory for the KV cache
During generation, each layer keeps one key and one value per token for every KV head. The cache costs $$2 \cdot L \cdot n_{\text{kv}} \cdot d_{\text{head}} \cdot b$$ bytes per token, so its size is linear in $$n$$:

- a 7B model with full multi-head attention ($$L = 32$$, 32 KV heads of size 128, bf16): 0.5 MiB per token, **64 GiB** at 128K, for a single sequence;
- an 8B model with [[Attention#Sharing keys and values with MQA and GQA|grouped-query attention]] (8 KV heads): 128 KiB per token, **16 GiB** at 128K;
- a 70B model with GQA (80 layers, 8 KV heads): 320 KiB per token, **40 GiB** at 128K.

<figure class="nb-fig">
<div class="nb-widget" data-widget="kv-cache" data-config='{"layers":32,"kv_heads":8,"head_dim":128,"context":131072,"batch":1,"bytes":2,"gpu_gb":80}'></div>
<figcaption>Try it: an 8B model with grouped-query attention reading one 128K-token document needs 16 GiB of cache. Press the Llama-2-7B preset (32 KV heads) and it becomes 64 GiB for one request; raise the batch to 4 and no single 80 GB GPU can hold it.</figcaption>
</figure>

Long context therefore pushes architectures toward fewer KV heads, quantized caches and window layers, and pushes serving systems toward [[Inference Serving|paged memory and careful batching]]. When one sequence is too long for a single GPU even in training, **context parallelism** splits the sequence across GPUs: each holds a block of queries, and blocks of keys and values are passed around a ring so every query block eventually meets every key block (ring attention), with the same online-softmax bookkeeping that FlashAttention uses inside one GPU.

### Why models are pretrained short
Since attention cost per token grows with $$n$$, and long documents are a small fraction of web text, models are pretrained mostly at a few thousand tokens and given long context in a short final stage: continued pretraining on long documents (books, code repositories, long papers), often in several steps of increasing length, mixed with ordinary short data so short-context skills do not degrade. Llama 3.1, for example, was pretrained at 8K and extended to 128K late in pretraining. The extension stage is cheap compared with pretraining, but it only works if the position encoding can be stretched. That is the next problem.

## Why RoPE fails past the trained length
RoPE marks a position by rotation. It splits each query and key into pairs of coordinates, and each pair turns like a clock hand as the position grows. Some hands are fast and some are slow. Within 4,096 tokens a fast hand goes round many times, so the model has seen it point in every direction. A slow hand covers only a small part of the circle. Past the trained length, the slow hands point in directions that the model has never seen.

Here is the same in numbers. A query or key of size $$d$$ (here the head size) has $$d/2$$ pairs, and at position $$m$$ pair $$i$$ has turned by the angle $$m\,\omega_i$$, with
$$
\omega_i = b^{-2i/d}, \qquad i = 0, 1, \dots, d/2 - 1 ,
$$

and base $$b = 10000$$ in the original recipe. The score between a query at $$m$$ and a key at $$n$$ depends on the angles $$(n - m)\,\omega_i$$ only. Pair $$i$$ completes a full turn every

$$
\lambda_i = \frac{2\pi}{\omega_i} = 2\pi\, b^{2i/d}
$$

positions, its **wavelength**.

Take $$d = 128$$ and a training length $$L = 4096$$:

| Pair | Wavelength (positions) | Turns within 4,096 tokens |
|---|---|---|
| $$i = 0$$, the fastest | 6.3 | 652 |
| $$i = 32$$ | 628 | 6.5 |
| $$i = 63$$, the slowest | about 54,000 | 0.08 |

During training, pair 0 has seen every angle many times over, so a larger distance shows it nothing new. Pair 63 has only seen angles up to $$4095 \cdot \omega_{63} \approx 0.47$$ radians. At distance 32,768 its angle would be $$3.8$$ radians, far outside that range.

Which pairs are at risk? Those whose wavelength exceeds the training length:

$$
\lambda_i > L
$$

$$
\iff b^{2i/d} > \frac{L}{2\pi}
$$

$$
\iff i > \frac{d}{2} \cdot \frac{\ln (L / 2\pi)}{\ln b} = 64 \cdot \frac{\ln 651.9}{\ln 10000} = 45.0 .
$$

So pairs 46 to 63, 18 of the 64, never complete a turn in training. They are the slow pairs that let queries match keys by content over long distances, and they are the ones that go off-distribution when the context grows. Every context-extension method below is a way of pulling their angles back toward the trained range without ruining the fast pairs.

## Stretching the rotations
Let $$s = L'/L$$ be the extension factor, for example $$s = 8$$ to go from 4K to 32K.

### Position interpolation
The simplest idea (Chen et al., 2023): divide every position by $$s$$ before rotating,

$$
m\,\omega_i \;\longrightarrow\; \frac{m}{s}\,\omega_i ,
$$

so every position below $$L'$$ lands below $$L$$, inside the range seen in training. Angles are interpolated, never extrapolated. The price is that every pair is slowed down by the same factor, including the fast ones: two neighbouring tokens now differ by $$1/8$$ of a radian in pair 0 instead of 1 radian, so the model must learn to resolve local order more finely. Without training, quality is poor; after a short fine-tune at the new length (on the order of a thousand steps in the paper), LLaMA models worked at 32K.

Why squeezing is safer than extending is shown in Figure 1. An attention score, as a function of the relative distance, is a sum of sinusoids at the RoPE frequencies. Fitted only on distances seen in training, it can take almost any value just beyond them; between two trained integer distances it has no room to do so.

<figure class="nb-fig">
<img src="/assets/img/notebook/long-context-interpolation-vs-extrapolation.png" alt="Three panels against positional difference s. Left: random target points between -3 and 3 for s from 0 to 2048, with a red fitted attention-score curve staying roughly between -1 and 1. Middle, Effect of Extrapolation: the same fitted curve is flat near 0 up to s = 2048 and then swings to about 9000 between 3000 and 4000. Right, Effect of Interpolation: the curve between s = 25 and 75 with vertical lines at every integer, staying between -0.2 and 0.3 and smooth between the lines." width="680" loading="lazy">
<figcaption>Figure 1. An attention score written as a sum of RoPE sinusoids (head size 128) and fitted to random values at distances 0 to 2048 (left). Beyond the trained range the fitted function explodes to thousands (middle), which is what happens to a model asked to attend over unseen distances. At fractional positions between trained integers, which is all that position interpolation asks for, it stays small and smooth (right).
<span class="nb-credit">Source: Chen et al. (2023), <a href="https://arxiv.org/abs/2306.15595">Extending Context Window of Large Language Models via Positional Interpolation</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

### Raising the base (NTK-aware scaling)
The fast pairs never needed help: they already see every angle at short range. A better plan slows down only the slow pairs.

Raising the base $$b$$ does exactly this. The speed of pair $$i$$ is $$\omega_i = b^{-2i/d}$$. For pair 0 the exponent is 0, so its speed is 1 whatever the base. For pair 63, with $$d = 128$$, the exponent is $$-126/128$$, almost $$-1$$, so a base 8 times larger makes it almost 8 times slower ($$8^{126/128} = 7.7$$). The pairs in between are slowed by something in between.

To slow the slowest pair, $$i = d/2 - 1$$, by the full factor $$s$$, the new base $$b'$$ must be a little larger than $$s$$ times the old one:

$$
b'^{-(d-2)/d} = \frac{1}{s}\, b^{-(d-2)/d}
$$

$$
\iff \left(\frac{b'}{b}\right)^{(d-2)/d} = s
$$

$$
\iff b' = b \cdot s^{d/(d-2)} .
$$

Then for every pair

$$
\frac{\omega_i'}{\omega_i} = \left(\frac{b'}{b}\right)^{-2i/d} = s^{-2i/(d-2)} ,
$$

which is 1 for the fastest pair, $$1/s$$ for the slowest, and geometric in between. For $$d = 128$$ and $$s = 8$$, the base goes from 10,000 to about 82,700. This trick, proposed informally in 2023 under the name "NTK-aware" scaling, already works reasonably without fine-tuning and better with it. Raising the base is now common practice even without a specific extension target: Code Llama used a base of 1,000,000 for its long-context fine-tune, and Llama 3 trains with 500,000 from the start.

NTK-aware scaling has a weak spot: only the slowest pair gets the full slowdown $$s$$, while every pair that never completed a turn needs it. Pair 50 made 0.49 of a turn in training. At $$s = 8$$ it is slowed by $$8^{50/63} \approx 5.2$$ instead of 8, so at 32K it reaches 0.75 of a turn, and the angles past 0.49 are new.

### YaRN
YaRN (Peng et al., 2023) makes the decision explicit. For each pair, count how many turns it makes within the training length, $$r_i = L/\lambda_i$$:

- $$r_i$$ large (many turns, $$r_i > \beta$$): the pair has seen every angle; leave it alone.
- $$r_i$$ small (less than one turn, $$r_i < \alpha$$): interpolate it fully, $$\omega_i \to \omega_i/s$$.
- in between: blend linearly between the two.

With the paper's values for Llama, $$\alpha = 1$$ and $$\beta = 32$$, at $$L = 4096$$ the 18 pairs that make less than one turn are fully interpolated, the 21 fastest pairs are untouched and the 25 in between are blended. Llama 3.1's RoPE scaling is a frequency-dependent scheme of the same kind.

YaRN also corrects a side effect of length. A longer context spreads the softmax over more keys and flattens it. To restore its sharpness, the paper multiplies both queries and keys by $$0.1 \ln s + 1$$. At $$s = 8$$ this is $$1.21$$, so the logits, which are products of a query and a key, grow by $$1.21^2 \approx 1.46$$.

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Per-pair frequency scale factor for position interpolation, NTK-aware scaling and YaRN when extending a 4K RoPE model eight times">
<line class="grid" x1="60" y1="40.0" x2="470" y2="40.0"/>
<text class="ts" text-anchor="end" x="52" y="44.0">1</text>
<line class="grid" x1="60" y1="100.0" x2="470" y2="100.0"/>
<text class="ts" text-anchor="end" x="52" y="104.0">1/2</text>
<line class="grid" x1="60" y1="160.0" x2="470" y2="160.0"/>
<text class="ts" text-anchor="end" x="52" y="164.0">1/4</text>
<line class="grid" x1="60" y1="220.0" x2="470" y2="220.0"/>
<text class="ts" text-anchor="end" x="52" y="224.0">1/8</text>
<line class="ax" x1="60" y1="220" x2="470" y2="220"/>
<line class="ax" x1="60" y1="30" x2="60" y2="220"/>
<text class="ts tc" x="60.0" y="236">0</text>
<text class="ts tc" x="164.1" y="236">16</text>
<text class="ts tc" x="268.3" y="236">32</text>
<text class="ts tc" x="359.4" y="236">46</text>
<text class="ts tc" x="470.0" y="236">63</text>
<text class="ts tc" x="265" y="254">pair index i (fast, short wavelength → slow, long wavelength)</text>
<text class="ts" x="8" y="22">new ω / old ω</text>
<rect class="fm" x="353.1" y="30" width="116.9" height="190"/>
<text class="ts tc" x="411.5" y="56">less than one turn in 4K</text>
<path class="c2 thick" d="M60.0,220.0 L66.5,220.0 L73.0,220.0 L79.5,220.0 L86.0,220.0 L92.5,220.0 L99.0,220.0 L105.6,220.0 L112.1,220.0 L118.6,220.0 L125.1,220.0 L131.6,220.0 L138.1,220.0 L144.6,220.0 L151.1,220.0 L157.6,220.0 L164.1,220.0 L170.6,220.0 L177.1,220.0 L183.7,220.0 L190.2,220.0 L196.7,220.0 L203.2,220.0 L209.7,220.0 L216.2,220.0 L222.7,220.0 L229.2,220.0 L235.7,220.0 L242.2,220.0 L248.7,220.0 L255.2,220.0 L261.7,220.0 L268.3,220.0 L274.8,220.0 L281.3,220.0 L287.8,220.0 L294.3,220.0 L300.8,220.0 L307.3,220.0 L313.8,220.0 L320.3,220.0 L326.8,220.0 L333.3,220.0 L339.8,220.0 L346.3,220.0 L352.9,220.0 L359.4,220.0 L365.9,220.0 L372.4,220.0 L378.9,220.0 L385.4,220.0 L391.9,220.0 L398.4,220.0 L404.9,220.0 L411.4,220.0 L417.9,220.0 L424.4,220.0 L431.0,220.0 L437.5,220.0 L444.0,220.0 L450.5,220.0 L457.0,220.0 L463.5,220.0 L470.0,220.0"/>
<path class="c1 thick" d="M60.0,40.0 L66.5,42.9 L73.0,45.7 L79.5,48.6 L86.0,51.4 L92.5,54.3 L99.0,57.1 L105.6,60.0 L112.1,62.9 L118.6,65.7 L125.1,68.6 L131.6,71.4 L138.1,74.3 L144.6,77.1 L151.1,80.0 L157.6,82.9 L164.1,85.7 L170.6,88.6 L177.1,91.4 L183.7,94.3 L190.2,97.1 L196.7,100.0 L203.2,102.9 L209.7,105.7 L216.2,108.6 L222.7,111.4 L229.2,114.3 L235.7,117.1 L242.2,120.0 L248.7,122.9 L255.2,125.7 L261.7,128.6 L268.3,131.4 L274.8,134.3 L281.3,137.1 L287.8,140.0 L294.3,142.9 L300.8,145.7 L307.3,148.6 L313.8,151.4 L320.3,154.3 L326.8,157.1 L333.3,160.0 L339.8,162.9 L346.3,165.7 L352.9,168.6 L359.4,171.4 L365.9,174.3 L372.4,177.1 L378.9,180.0 L385.4,182.9 L391.9,185.7 L398.4,188.6 L404.9,191.4 L411.4,194.3 L417.9,197.1 L424.4,200.0 L431.0,202.9 L437.5,205.7 L444.0,208.6 L450.5,211.4 L457.0,214.3 L463.5,217.1 L470.0,220.0"/>
<path class="c3 thick" d="M60.0,40.0 L66.5,40.0 L73.0,40.0 L79.5,40.0 L86.0,40.0 L92.5,40.0 L99.0,40.0 L105.6,40.0 L112.1,40.0 L118.6,40.0 L125.1,40.0 L131.6,40.0 L138.1,40.0 L144.6,40.0 L151.1,40.0 L157.6,40.0 L164.1,40.0 L170.6,40.0 L177.1,40.0 L183.7,40.0 L190.2,40.0 L196.7,40.6 L203.2,51.8 L209.7,62.8 L216.2,73.6 L222.7,84.1 L229.2,94.4 L235.7,104.5 L242.2,114.3 L248.7,123.7 L255.2,132.8 L261.7,141.6 L268.3,149.9 L274.8,157.9 L281.3,165.4 L287.8,172.5 L294.3,179.2 L300.8,185.4 L307.3,191.2 L313.8,196.5 L320.3,201.4 L326.8,205.9 L333.3,209.9 L339.8,213.6 L346.3,216.9 L352.9,219.9 L359.4,220.0 L365.9,220.0 L372.4,220.0 L378.9,220.0 L385.4,220.0 L391.9,220.0 L398.4,220.0 L404.9,220.0 L411.4,220.0 L417.9,220.0 L424.4,220.0 L431.0,220.0 L437.5,220.0 L444.0,220.0 L450.5,220.0 L457.0,220.0 L463.5,220.0 L470.0,220.0"/>
<line class="c2 thick" x1="80" y1="164" x2="102" y2="164"/>
<text class="ts" x="108" y="168">position interpolation</text>
<line class="c1 thick" x1="80" y1="181" x2="102" y2="181"/>
<text class="ts" x="108" y="185">NTK-aware (base raised)</text>
<line class="c3 thick" x1="80" y1="198" x2="102" y2="198"/>
<text class="ts" x="108" y="202">YaRN (by parts)</text>
</svg>
<figcaption>Figure 2. How much each RoPE pair is slowed down when a model trained at 4K (head size 128, base 10,000) is extended 8× to 32K. Position interpolation (orange) slows every pair by 8. NTK-aware scaling (blue) leaves the fastest pair alone and slows the slowest by 8, geometrically in between. YaRN (green) leaves every pair with more than 32 turns in 4K alone, fully interpolates the 18 pairs with less than one turn (shaded) and blends the rest.</figcaption>
</figure>

**What fine-tuning still does.** All three methods change the angles the model sees, and attention heads were tuned to the old ones, so a short continued-training phase on long documents remains standard. The methods differ in how much they disturb the model before that phase and how little data they need after it. ALiBi, which replaces position vectors with a distance penalty on the scores ([[Positional Encoding#Long contexts|see Positional Encoding]]), was designed to extrapolate without any of this, but most large open models use RoPE with one of the scalings above.

## Attending to fewer tokens
The other route attacks the quadratic cost directly: let each query look at only some of the keys.

### Sliding windows
In **sliding-window attention**, the query at position $$t$$ attends only to the last $$W$$ positions, $$t - W + 1, \dots, t$$. Cost per token is $$O(W d)$$ instead of $$O(n d)$$, so total cost is linear in $$n$$, and the KV cache stops growing at $$W$$ tokens per layer.

Information still travels further than $$W$$, through depth. Layer 1 lets position $$t$$ see $$t - W + 1$$; layer 2 lets it see what *that* position saw in layer 1, so up to $$2(W - 1)$$ back; after $$\ell$$ layers the receptive field is about $$\ell\, W$$ tokens, exactly as stacked convolutions grow theirs ([[Convolutional Neural Networks]]). Mistral 7B used $$W = 4096$$ with 32 layers, a theoretical span of about $$32 \times 4096 = 131{,}072$$ tokens. "Theoretical" matters: information that must hop through many layers is squeezed into the residual stream at each hop, and in practice precise retrieval from far beyond the window is weak.

Two refinements are common. **Interleaving**: some models mix sliding-window layers with full-attention layers (one to one in Gemma 2, five to one in Gemma 3), so many layers are cheap but some can still look anywhere. **Attention sinks**: models put a lot of attention mass on the very first tokens, whatever they are, as a place to "park" attention when nothing is relevant (the softmax must sum to 1). Xiao et al. (2023, StreamingLLM) found that a sliding window which drops these first tokens breaks the model, and keeping a few of them, plus the window, lets it run on streams far longer than its training length.

### Sparse patterns and global tokens
Longformer (Beltagy et al., 2020) combined a local window with a few **global** tokens that attend to, and are attended by, every position; BigBird added random connections on top. Any query can then reach any key in two hops through a global token. Figure 3 compares the masks.

<figure class="nb-fig">
<svg viewBox="0 0 624 258" width="624" role="img" aria-label="Attention masks: full causal, sliding window of 4, and window of 3 plus one global first token">
<rect class="fm" x="20" y="40" width="166" height="12"/>
<rect class="f1" x="20" y="40" width="12" height="12"/>
<rect class="fm" x="20" y="54" width="166" height="12"/>
<rect class="f1" x="20" y="54" width="26" height="12"/>
<rect class="fm" x="20" y="68" width="166" height="12"/>
<rect class="f1" x="20" y="68" width="40" height="12"/>
<rect class="fm" x="20" y="82" width="166" height="12"/>
<rect class="f1" x="20" y="82" width="54" height="12"/>
<rect class="fm" x="20" y="96" width="166" height="12"/>
<rect class="f1" x="20" y="96" width="68" height="12"/>
<rect class="fm" x="20" y="110" width="166" height="12"/>
<rect class="f1" x="20" y="110" width="82" height="12"/>
<rect class="fm" x="20" y="124" width="166" height="12"/>
<rect class="f1" x="20" y="124" width="96" height="12"/>
<rect class="fm" x="20" y="138" width="166" height="12"/>
<rect class="f1" x="20" y="138" width="110" height="12"/>
<rect class="fm" x="20" y="152" width="166" height="12"/>
<rect class="f1" x="20" y="152" width="124" height="12"/>
<rect class="fm" x="20" y="166" width="166" height="12"/>
<rect class="f1" x="20" y="166" width="138" height="12"/>
<rect class="fm" x="20" y="180" width="166" height="12"/>
<rect class="f1" x="20" y="180" width="152" height="12"/>
<rect class="fm" x="20" y="194" width="166" height="12"/>
<rect class="f1" x="20" y="194" width="166" height="12"/>
<text class="ts tc" x="104" y="30">full causal: 78 scores</text>
<text class="ts tc" x="104" y="222">key position →</text>
<rect class="fm" x="228" y="40" width="166" height="12"/>
<rect class="f1" x="228" y="40" width="12" height="12"/>
<rect class="fm" x="228" y="54" width="166" height="12"/>
<rect class="f1" x="228" y="54" width="26" height="12"/>
<rect class="fm" x="228" y="68" width="166" height="12"/>
<rect class="f1" x="228" y="68" width="40" height="12"/>
<rect class="fm" x="228" y="82" width="166" height="12"/>
<rect class="f1" x="228" y="82" width="54" height="12"/>
<rect class="fm" x="228" y="96" width="166" height="12"/>
<rect class="f1" x="242" y="96" width="54" height="12"/>
<rect class="fm" x="228" y="110" width="166" height="12"/>
<rect class="f1" x="256" y="110" width="54" height="12"/>
<rect class="fm" x="228" y="124" width="166" height="12"/>
<rect class="f1" x="270" y="124" width="54" height="12"/>
<rect class="fm" x="228" y="138" width="166" height="12"/>
<rect class="f1" x="284" y="138" width="54" height="12"/>
<rect class="fm" x="228" y="152" width="166" height="12"/>
<rect class="f1" x="298" y="152" width="54" height="12"/>
<rect class="fm" x="228" y="166" width="166" height="12"/>
<rect class="f1" x="312" y="166" width="54" height="12"/>
<rect class="fm" x="228" y="180" width="166" height="12"/>
<rect class="f1" x="326" y="180" width="54" height="12"/>
<rect class="fm" x="228" y="194" width="166" height="12"/>
<rect class="f1" x="340" y="194" width="54" height="12"/>
<text class="ts tc" x="312" y="30">sliding window W = 4: 42</text>
<text class="ts tc" x="312" y="222">key position →</text>
<rect class="fm" x="436" y="40" width="166" height="12"/>
<rect class="f1" x="436" y="40" width="12" height="12"/>
<rect class="fm" x="436" y="54" width="166" height="12"/>
<rect class="f1" x="436" y="54" width="26" height="12"/>
<rect class="fm" x="436" y="68" width="166" height="12"/>
<rect class="f1" x="436" y="68" width="40" height="12"/>
<rect class="fm" x="436" y="82" width="166" height="12"/>
<rect class="f1" x="436" y="82" width="54" height="12"/>
<rect class="fm" x="436" y="96" width="166" height="12"/>
<rect class="f1" x="436" y="96" width="12" height="12"/>
<rect class="f1" x="464" y="96" width="40" height="12"/>
<rect class="fm" x="436" y="110" width="166" height="12"/>
<rect class="f1" x="436" y="110" width="12" height="12"/>
<rect class="f1" x="478" y="110" width="40" height="12"/>
<rect class="fm" x="436" y="124" width="166" height="12"/>
<rect class="f1" x="436" y="124" width="12" height="12"/>
<rect class="f1" x="492" y="124" width="40" height="12"/>
<rect class="fm" x="436" y="138" width="166" height="12"/>
<rect class="f1" x="436" y="138" width="12" height="12"/>
<rect class="f1" x="506" y="138" width="40" height="12"/>
<rect class="fm" x="436" y="152" width="166" height="12"/>
<rect class="f1" x="436" y="152" width="12" height="12"/>
<rect class="f1" x="520" y="152" width="40" height="12"/>
<rect class="fm" x="436" y="166" width="166" height="12"/>
<rect class="f1" x="436" y="166" width="12" height="12"/>
<rect class="f1" x="534" y="166" width="40" height="12"/>
<rect class="fm" x="436" y="180" width="166" height="12"/>
<rect class="f1" x="436" y="180" width="12" height="12"/>
<rect class="f1" x="548" y="180" width="40" height="12"/>
<rect class="fm" x="436" y="194" width="166" height="12"/>
<rect class="f1" x="436" y="194" width="12" height="12"/>
<rect class="f1" x="562" y="194" width="40" height="12"/>
<text class="ts tc" x="520" y="30">window 3 + first token: 42</text>
<text class="ts tc" x="520" y="222">key position →</text>
<text class="ts" x="20" y="242">rows: query positions 1 to 12, top to bottom; blue = attended</text>
</svg>
<figcaption>Figure 3. Which keys (columns) each query (row) may attend to, for 12 tokens. Full causal attention computes 78 scores and grows as n²/2. A window of 4 computes at most 4 per row (42 here) and grows as nW. A window of 3 plus the first token, the attention-sink pattern, also computes 42, but every query keeps a direct line to the start of the sequence.</figcaption>
</figure>

**Choosing keys by content.** The patterns above pick keys by position, so a fact far outside the window can only be reached through a global token or many hops. A newer family of sparse attention, trained together with the model, picks them by content. In DeepSeek Sparse Attention (2025), a small scorer compares the query with every earlier token at a fraction of the normal cost and keeps the best 2,048; ordinary attention then runs only over those, at 128K tokens up to 64 times fewer keys per query. The scorer is still quadratic, only much cheaper per pair, and the KV cache does not shrink, because a later query may pick any token. [DeepSeek-V4](https://arxiv.org/abs/2606.19348) (2026) shrinks the cache too: it first merges the keys and values of neighbouring tokens, then selects among the merged entries. Its authors report a tenth of the earlier cache size at one million tokens.

Taking this further gives up softmax attention altogether: linear attention and [[State-Space Models]] keep a fixed-size state instead of a growing cache, so each new token costs the same no matter how long the context. Their weakness is the mirror image: a fixed state must compress the past, so exact recall of an arbitrary earlier token is hard. Hybrids that mix a few full-attention layers into a mostly recurrent or windowed stack are a common compromise.

## Does the model use its context?
A model that runs at 128K tokens without errors does not necessarily use 128K tokens of information. The advertised context is a property of the code; the **effective context** has to be measured.

### Needle in a haystack
The simplest probe hides one fact (the "needle", say "The secret code is 7341") at a chosen depth inside a long irrelevant text (the "haystack"), then asks for it. Varying the total length and the depth gives a grid of accuracies, usually drawn as a heatmap. Weak models fail in a band of depths or beyond some length. Strong models now score near 100% on the basic version, which shows that pure retrieval of one distinctive string is the easy case: the needle is unlike its surroundings, and one attention head can find it by content.

Harder tests (RULER, Hsieh et al., 2024, is a widely used suite) add several needles, distractors that look like the needle, variable tracking across the document (x = 5, then y = x, then ...), and aggregation (count or list the most frequent words). On these, accuracy usually falls well before the advertised length, so the useful context of many models is a fraction of the number on the model card. Evaluating such claims carefully is part of [[Evaluating LLMs]].

### Lost in the middle
Liu et al. (2023) gave models a question plus 20 retrieved documents, exactly one of which contained the answer, and moved that document from first to last. Accuracy was **U-shaped**: best when the relevant document came first or last, clearly worse in the middle, sometimes worse than giving the model no documents at all. Two plausible causes: training data puts important content at the start (titles, instructions) and the end (the text being continued), and RoPE's slow decay of attention with distance favours recent tokens.

<figure class="nb-fig">
<img src="/assets/img/notebook/long-context-lost-in-the-middle.svg" alt="Accuracy against the position of the document containing the answer, 1st to 20th, for gpt-3.5-turbo-0613 with 20 retrieved documents (about 4K tokens). Accuracy is about 76% at position 1, falls to about 54% around position 10, and rises to about 63% at position 20. A horizontal red line marks closed-book accuracy, about 56%." width="420" loading="lazy">
<figcaption>Figure 4. Lost in the middle: question-answering accuracy of one chat model given 20 retrieved documents, as the document that contains the answer moves from first to last place. The U shape is the primacy and recency effect. In the middle positions accuracy falls below the red line, the score with no documents at all.
<span class="nb-credit">Source: Liu et al. (2023), <a href="https://arxiv.org/abs/2307.03172">Lost in the Middle: How Language Models Use Long Contexts</a>, Fig. 1.</span></figcaption>
</figure>

The curve is from 2023, and how strong the effect is depends on the model and the task. A 2025 test of 18 newer models (Hong et al., Context Rot) hid one fact at 11 different depths and found no clear effect of depth. What it did find is that accuracy falls as the input grows, even when the question stays the same, and that it falls faster when the question is worded differently from the passage that answers it, or when other passages look like the answer.

Practical consequences follow directly:

- Put instructions and the question **after** a long document as well as, or instead of, before it.
- Do not assume that more context is better. A [[Retrieval-Augmented Generation|retriever]] that selects the 5 most relevant chunks often beats pasting 200 chunks, and costs far less prefill compute and cache.
- Measure on your own task at your own lengths: a long-context model that is fine at 16K may degrade at 100K.

### Long context or retrieval?
The two are complements more than rivals. Retrieval scales to corpora of any size and keeps prompts cheap, but can miss what it fails to retrieve. Long context lets the model see everything and reason across distant parts (a whole codebase, a whole contract), at quadratic prefill cost and a large cache, which [[KV Cache#Paged memory|prefix caching]] helps to amortize when the same long document is queried many times. Agents ([[LLM Agents and Tool Use]]) sit in between: they accumulate long transcripts of tool calls and must decide what to keep, summarize or drop.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model has 40 layers and 8 KV heads of size 128, and stores its cache in bf16. How large is its KV cache for one 64K-token (65,536) sequence?</summary>

Per token it stores $$2 \cdot 40 \cdot 8 \cdot 128 \cdot 2 = 163{,}840$$ bytes, which is 160 KiB. Times 65,536 tokens that is $$160 \times 64$$ MiB $$= 10{,}240$$ MiB, or 10 GiB, for a single sequence (see [Memory for the KV cache](#memory-for-the-kv-cache)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A prompt grows from 32K to 64K tokens. How do the weight FLOPs and the attention FLOPs of prefill change, and does FlashAttention change the answer?</summary>

The weight FLOPs double, because they are a fixed cost per token. The attention FLOPs quadruple, because each token attends to twice as many earlier tokens and there are twice as many tokens. FlashAttention does not change this: it avoids storing the $$n \times n$$ score matrix, but the arithmetic stays quadratic.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A model uses sliding-window attention with $$W = 1024$$ in each of its 24 layers. How far back can information reach in principle, and how much should you count on it?</summary>

About $$\ell\,W = 24 \times 1024 = 24{,}576$$ tokens, because each layer extends the receptive field by one window. In practice information that must hop through many layers is squeezed at each hop, so precise recall far beyond one window is weak (see [Sliding windows](#sliding-windows)).

</details>

## Learn more
- [Su et al., RoFormer](https://arxiv.org/abs/2104.09864): the RoPE paper, with the rotation derivation and the long-range decay argument.
- [Chen et al., Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595): position interpolation, and why extrapolating RoPE fails.
- [Peng et al., YaRN](https://arxiv.org/abs/2309.00071): the by-parts interpolation and attention temperature, with a clear review of NTK-aware scaling.
- [Liu et al., Lost in the Middle](https://arxiv.org/abs/2307.03172): the U-shaped accuracy curves for multi-document QA and key-value retrieval.
- [Hong et al., Context Rot](https://www.trychroma.com/research/context-rot): 18 models on the same simple tasks as the input grows, with and without distractors.
- [Beltagy et al., Longformer](https://arxiv.org/abs/2004.05150): sliding windows with dilation and global tokens.
- [DeepSeek-AI, DeepSeek-V3.2](https://arxiv.org/abs/2512.02556): Section 2.1 describes sparse attention that picks keys by content.
- [Hugging Face, The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook): the section on context parallelism and ring attention for training on very long sequences.
