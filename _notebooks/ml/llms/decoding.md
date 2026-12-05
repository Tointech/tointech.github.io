---
title: Decoding and Sampling
status: leaf
updated: 2026-12-05
order: 4
tags: [llms, inference]
aliases: [Temperature, Top-p, Top-k, Beam Search]
---
> **Why it matters.** A [[Language Model]] only gives you a probability distribution over the next token. How you turn that distribution into actual text, the decoding strategy, changes the output as much as the model does: the same weights can produce repetitive mush, sharp factual answers or creative prose. Temperature, top-k and top-p are the knobs on every LLM API.

**Builds on:** [[Language Models]] · [[Softmax]] · [[Entropy]] · [[Random Variables and Distributions]] · [[Tokenization]]<br>**Leads to:** [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Intuition
Two goals pull in opposite directions. **Likelihood**: we want text the model considers probable, so it is coherent and correct. **Diversity**: always taking the single most likely continuation gives bland, repetitive text (it loops: "I don't know. I don't know. ..."), and every answer to the same prompt is identical.

Search methods (greedy, beam) chase likelihood. Sampling methods draw at random from the distribution, and truncation tricks (top-k, top-p) cut off the long tail of very unlikely tokens, where most of the nonsense lives, while keeping randomness among the plausible ones.

## The idea
Let $$z \in \mathbb{R}^V$$ be the logits for the next token and $$p = \operatorname{softmax}(z)$$.

**Greedy decoding.** $$x_{t+1} = \arg\max_v p_v$$. Deterministic and cheap, but each locally best choice can lead to a worse sequence overall (Figure 1).

**Beam search.** Keep the $$B$$ best partial sequences by total log-probability $$\sum_t \log p(x_t \mid x_{<t})$$. At each step expand every beam by every token, then keep the top $$B$$. With $$B = 1$$ it is greedy. Good for tasks with one right answer (translation, speech recognition); for open-ended generation it amplifies blandness and repetition. Because every extra token adds a negative log-probability, beam search favours short outputs unless scores are normalized by length.

**Temperature.** Divide the logits by $$T > 0$$ before the softmax:

$$
p_v(T) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)} .
$$

$$T < 1$$ sharpens the distribution (as $$T \to 0$$ it becomes greedy), $$T > 1$$ flattens it toward uniform. Temperature never changes the *ranking* of tokens, only how much mass the top ones get.

**Top-k sampling.** Keep only the $$k$$ most probable tokens, set the rest to zero, renormalize, sample. Problem: a fixed $$k$$ is too many when the model is confident (it keeps junk) and too few when many continuations are fine.

**Top-p (nucleus) sampling.** Keep the *smallest* set $$S_p$$ of most-probable tokens whose cumulative probability reaches $$p$$, renormalize, sample:

$$
\sum_{v \in S_p} p_v \ge p, \qquad \tilde p_v = \frac{p_v}{\sum_{u \in S_p} p_u} \ \text{ for } v \in S_p, \qquad \tilde p_v = 0 \ \text{ otherwise}.
$$

The set adapts: one or two tokens when the model is sure, dozens when it is not. Common settings are $$T$$ between 0.7 and 1 with $$p$$ between 0.9 and 0.95. Libraries usually apply temperature first, then top-k, then top-p.

<figure class="nb-fig">
<svg viewBox="0 0 560 260" width="560" role="img" aria-label="Search tree after the word The: greedy picks nice then woman with probability 0.20, beam search with width 2 finds dog has with probability 0.36">
<line class="c2 thick" x1="74" y1="130" x2="196" y2="60"/>
<text class="ts tc" x="135.0" y="90.0">0.5</text>
<line class="c1 thick" x1="74" y1="130" x2="196" y2="150"/>
<text class="ts tc" x="135.0" y="135.0">0.4</text>
<line class="ax" x1="74" y1="130" x2="196" y2="220"/>
<text class="ts tc" x="135.0" y="170.0">0.1</text>
<line class="c2 thick" x1="222" y1="60" x2="356" y2="25"/>
<text class="ts tc" x="289.0" y="37.5">0.4</text>
<text class="t" x="420" y="29">0.20</text>
<line class="ax" x1="222" y1="60" x2="356" y2="60"/>
<text class="ts tc" x="289.0" y="55.0">0.3</text>
<text class="t" x="420" y="64">0.15</text>
<line class="ax" x1="222" y1="60" x2="356" y2="95"/>
<text class="ts tc" x="289.0" y="72.5">0.3</text>
<text class="t" x="420" y="99">0.15</text>
<line class="c1 thick" x1="222" y1="150" x2="356" y2="150"/>
<text class="ts tc" x="289.0" y="145.0">0.9</text>
<text class="t" x="420" y="154">0.36</text>
<line class="ax" x1="222" y1="150" x2="356" y2="182"/>
<text class="ts tc" x="289.0" y="161.0">0.05</text>
<text class="t" x="420" y="186">0.02</text>
<rect class="fb" x="28.0" y="117" width="44" height="22" rx="4"/><rect class="cm" x="28.0" y="117" width="44" height="22" rx="4"/><text class="t tc" x="50" y="133">The</text>
<rect class="fb" x="194.0" y="47" width="52" height="22" rx="4"/><rect class="c2" x="194.0" y="47" width="52" height="22" rx="4"/><text class="t tc" x="220" y="63">nice</text>
<rect class="fb" x="198.0" y="137" width="44" height="22" rx="4"/><rect class="c1" x="198.0" y="137" width="44" height="22" rx="4"/><text class="t tc" x="220" y="153">dog</text>
<rect class="fb" x="198.0" y="207" width="44" height="22" rx="4"/><rect class="cm" x="198.0" y="207" width="44" height="22" rx="4"/><text class="t tc" x="220" y="223">car</text>
<rect class="fb" x="350.0" y="12" width="60" height="22" rx="4"/><rect class="c2" x="350.0" y="12" width="60" height="22" rx="4"/><text class="t tc" x="380" y="28">woman</text>
<rect class="fb" x="350.0" y="47" width="60" height="22" rx="4"/><rect class="cm" x="350.0" y="47" width="60" height="22" rx="4"/><text class="t tc" x="380" y="63">house</text>
<rect class="fb" x="358.0" y="82" width="44" height="22" rx="4"/><rect class="cm" x="358.0" y="82" width="44" height="22" rx="4"/><text class="t tc" x="380" y="98">guy</text>
<rect class="fb" x="358.0" y="137" width="44" height="22" rx="4"/><rect class="c1" x="358.0" y="137" width="44" height="22" rx="4"/><text class="t tc" x="380" y="153">has</text>
<rect class="fb" x="354.0" y="169" width="52" height="22" rx="4"/><rect class="cm" x="354.0" y="169" width="52" height="22" rx="4"/><text class="t tc" x="380" y="185">runs</text>
<text class="ts" x="420" y="10">P(sequence)</text>
<text class="ts" x="196" y="244">…(not expanded)</text>
<rect class="f2" x="300" y="226" width="10" height="10"/><text class="ts" x="314" y="235">greedy: nice woman (0.20)</text>
<rect class="f1" x="300" y="242" width="10" height="10"/><text class="ts" x="314" y="251">beam, width 2: dog has (0.36)</text>
</svg>
<figcaption>Figure 1. Greedy decoding takes "nice" (0.5) and ends with a sequence of probability 0.5 × 0.4 = 0.20. Beam search with two beams also keeps "dog" (0.4), whose continuation "has" is almost certain, and finds 0.4 × 0.9 = 0.36. Only some branches are drawn.</figcaption>
</figure>

## Worked example
Prompt: "The cat sat on the". The model's logits for the 8 most likely next tokens (treat them as the whole vocabulary):

| token | mat | floor | couch | bed | roof | table | moon | piano |
|---|---|---|---|---|---|---|---|---|
| logit $$z$$ | 3.2 | 2.6 | 2.1 | 1.9 | 1.0 | 0.8 | −0.5 | −1.0 |
| $$p$$ at $$T = 1$$ | 0.417 | 0.229 | 0.139 | 0.114 | 0.046 | 0.038 | 0.010 | 0.006 |
| $$p$$ at $$T = 0.5$$ | 0.663 | 0.200 | 0.073 | 0.049 | 0.008 | 0.005 | 0.000 | 0.000 |
| $$p$$ at $$T = 2$$ | 0.266 | 0.197 | 0.154 | 0.139 | 0.089 | 0.080 | 0.042 | 0.033 |

1. **Softmax at T = 1.** $$e^{z} = (24.53, 13.46, 8.17, 6.69, 2.72, 2.23, 0.61, 0.37)$$ with sum $$58.77$$; dividing gives the second row. Greedy picks "mat".
2. **Temperature.** $$T = 0.5$$ doubles the logits: "mat" rises to 0.663 and the entropy falls from 1.57 to 1.01 nats. $$T = 2$$ halves them: "piano" rises from 0.6% to 3.3%, entropy 1.90 nats.
3. **Top-k with k = 3.** Keep mat, floor, couch, with mass $$0.417 + 0.229 + 0.139 = 0.786$$. Renormalize: $$(0.417, 0.229, 0.139) / 0.786 = (0.531, 0.292, 0.177)$$.
4. **Top-p with p = 0.8.** Cumulative sums: 0.417, 0.647, 0.786, 0.899, ... Three tokens reach only 0.786, short of 0.8, so the nucleus is the first four (mass 0.899). Renormalize: $$(0.417, 0.229, 0.139, 0.114) / 0.899 = (0.464, 0.255, 0.155, 0.127)$$. "roof" through "piano" can never be sampled.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sampling" data-config='{"tokens":["mat","floor","couch","bed","roof","table","moon","piano"],"logits":[3.2,2.6,2.1,1.9,1.0,0.8,-0.5,-1.0],"temperature":1,"top_k":0,"top_p":1}'></div>
<figcaption>Try it: the next-token distribution for "The cat sat on the". Reproduce steps 2 to 4 above (T = 0.5, then k = 3, then p = 0.8), then press Sample a few times at T = 2 with and without top-p to see how often the tail gets picked.</figcaption>
</figure>

## Where it shows up
- [[Reasoning and Chain-of-Thought]]: sampling several reasoning paths at $$T > 0$$ and taking a majority vote (self-consistency) beats a single greedy answer.
- [[RLHF and DPO]] sample several responses per prompt to compare; the diversity comes from the sampler.
- [[KV Cache]]: every decoding step reuses the keys and values of the prefix; beam search needs one cache per beam.
- [[Inference Serving]]: decoding is one sequential forward pass per token, which is why batching and speculative decoding matter.

## Pitfalls
- **T = 0 is not a real temperature.** APIs treat it as greedy; even then outputs may not be bit-for-bit reproducible on GPUs, because floating-point reductions and batching are not deterministic.
- **High temperature without truncation** samples from the tail; over a few hundred tokens a 1% junk token is almost sure to appear and derail the text.
- **Beam search for chat.** High-likelihood text is not human-like text; for open-ended generation, nucleus sampling is the usual default.

## Learn more
- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): why likelihood-maximizing decoding degenerates, and nucleus (top-p) sampling.
- [CS224n NLP with Deep Learning](https://web.stanford.edu/class/cs224n/): the lecture on natural language generation (decoding algorithms).
- [Dive into Deep Learning](https://d2l.ai/): the beam search section of the modern recurrent networks chapter.
- [Hugging Face NLP course](https://huggingface.co/learn/nlp-course): text generation with greedy, beam and sampling settings in code.
