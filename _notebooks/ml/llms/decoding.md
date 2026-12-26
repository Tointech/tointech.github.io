---
title: Decoding and Sampling
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 5
tags: [llms, inference]
aliases: [Temperature, Top-p, Top-k, Beam Search]
---
> **Why it matters.** A [[Language Model]] only gives you a probability distribution over the next token. How you turn that distribution into actual text, the decoding strategy, changes the output as much as the model does: the same weights can produce repetitive mush, sharp factual answers or creative prose. Temperature, top-k and top-p are the classic knobs: you set them whenever you run a model yourself, although many hosted reasoning models no longer let you change them.

**Builds on:** [[Language Models]] · [[Softmax]] · [[Entropy]] · [[Random Variables and Distributions]] · [[Tokenization]]<br>**Leads to:** [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Likelihood versus diversity
Two goals pull in opposite directions. **Likelihood**: we want text the model considers probable, so it is coherent and correct. **Diversity**: always taking the single most likely continuation gives bland, repetitive text (it loops: "I don't know. I don't know. ..."), and every answer to the same prompt is identical.

Search methods (greedy, beam) chase likelihood. Sampling methods draw at random from the distribution, and truncation tricks (top-k, top-p) cut off the long tail of very unlikely tokens, where most of the nonsense lives, while keeping randomness among the plausible ones.

## A running example: "The cat sat on the"
Throughout, $$z \in \mathbb{R}^V$$ are the logits for the next token and $$p = \operatorname{softmax}(z)$$.

Prompt: "The cat sat on the". The model's logits for the 8 most likely next tokens (treat them as the whole vocabulary):

| token | mat | floor | couch | bed | roof | table | moon | piano |
|---|---|---|---|---|---|---|---|---|
| logit $$z$$ | 3.2 | 2.6 | 2.1 | 1.9 | 1.0 | 0.8 | −0.5 | −1.0 |
| $$p$$ at $$T = 1$$ | 0.417 | 0.229 | 0.139 | 0.114 | 0.046 | 0.038 | 0.010 | 0.006 |
| $$p$$ at $$T = 0.5$$ | 0.663 | 0.200 | 0.073 | 0.049 | 0.008 | 0.005 | 0.000 | 0.000 |
| $$p$$ at $$T = 2$$ | 0.266 | 0.197 | 0.154 | 0.139 | 0.089 | 0.080 | 0.042 | 0.033 |

At $$T = 1$$: $$e^{z} = (24.53, 13.46, 8.17, 6.69, 2.72, 2.23, 0.61, 0.37)$$ with sum $$58.77$$; dividing gives the second row. Greedy picks "mat". The other rows are used in the temperature section below.

## Greedy and beam search
**Greedy decoding.** $$x_{t+1} = \arg\max_v p_v$$. Deterministic and cheap, but each locally best choice can lead to a worse sequence overall (Figure 1).

**Beam search.** Keep the $$B$$ best partial sequences by total log-probability $$\sum_t \log p(x_t \mid x_{<t})$$. At each step expand every beam by every token, then keep the top $$B$$. With $$B = 1$$ it is greedy. Good for tasks with one right answer (translation, speech recognition); for open-ended generation it amplifies blandness and repetition. Because every extra token adds a negative log-probability, beam search favours short outputs unless scores are normalized by length, e.g. by dividing the total log-probability by the number of tokens (or by a power of it).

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
<figcaption>Figure 1. Greedy decoding takes "nice" (0.5) and ends with a sequence of probability 0.5 × 0.4 = 0.20. Beam search with two beams also keeps "dog" (0.4), whose continuation "has" is almost certain, and finds 0.4 × 0.9 = 0.36. Only some branches are drawn.
<span class="nb-credit">Source: example from von Platen (2020), <a href="https://huggingface.co/blog/how-to-generate">How to generate text</a>, Hugging Face blog. Figure drawn for this notebook.</span></figcaption>
</figure>

## Why likelihood-maximizing decoding repeats itself
Repetition is not a bug in one model; it follows from what the model learned and from always picking the top token.

1. **Copying is a good bet in training data.** Real text repeats names, phrases and code identifiers, so the model learns that a token which already appeared in the context is more likely to appear again. Attention makes copying easy.
2. **The loop feeds itself.** Suppose greedy decoding emits a sentence once. Now that sentence is in the context, so repeating it gets a higher probability than the first time. Once it is repeated, the evidence is stronger still. Holtzman et al. measured this: the probability of a repeated phrase rises with every repetition, a positive feedback loop. Greedy and beam search always take the top choice, so once a loop is the most likely continuation they never leave it.
3. **Human text is not maximum-likelihood text.** People regularly choose words that are *not* the most probable next token; that is where information comes from. Holtzman et al. showed that the per-token probability of human text fluctuates and is often low, while beam-search text sits uniformly at high probability. Maximizing likelihood therefore produces text that is atypical in its own way: too safe, too generic, prone to loops (Figure 2).

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-beam-vs-human-probability.png" alt="Line plot titled Beam Search Text is Less Surprising: per-token probability over 100 timesteps. The beam-search line stays near 1 with a few small dips; the human-text line jumps between near 0 and near 1. Below, the beam-search continuation repeats the phrase 'to provide an overview of the current state-of-the-art in the field of computer vision and machine learning' four times, while the human continuation is a varied product review." width="440" loading="lazy">
<figcaption>Figure 2. Probability that a language model assigns to each token of two continuations of the same context. Beam search (blue) stays near probability 1 and falls into a loop, repeating one phrase; the human-written text (orange) regularly uses tokens the model rated unlikely.
<span class="nb-credit">Source: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 2.</span></figcaption>
</figure>

Sampling breaks the loop because even a 90% repetition is escaped 10% of the time per step. That is why chat models sample, and why search is kept for short outputs with one right answer, such as a translation. A long chain of reasoning is sampled as well, even when the problem has a single answer: the authors of DeepSeek-R1, for example, recommend $$T = 0.6$$ to prevent endless repetition.

**Repetition penalties.** A blunter fix for loops: before the softmax, lower the logits of tokens that already appear in the output (once, or more for each occurrence). APIs expose these as presence and frequency penalties. They fight loops directly but also punish legitimate repeats, such as a variable name in code.

## Temperature: rescaling the logits
Divide the logits by $$T > 0$$ before the softmax:

$$
p_v(T) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)} .
$$

Why dividing works: the softmax only cares about *differences* between logits. For any two tokens

$$
\frac{p_i(T)}{p_j(T)} = \exp\!\left(\frac{z_i - z_j}{T}\right) .
$$

A logit gap of 0.6 means odds of $$e^{0.6} = 1.82$$ at $$T = 1$$. At $$T = 0.5$$ the effective gap doubles to 1.2 and the odds become $$e^{1.2} = 3.32$$; at $$T = 2$$ the gap halves and the odds drop to $$e^{0.3} = 1.35$$. So $$T < 1$$ stretches every gap and sharpens the distribution (as $$T \to 0$$ all mass goes to the top token: greedy), and $$T > 1$$ shrinks every gap (as $$T \to \infty$$ all gaps vanish: uniform). Temperature never changes the *ranking* of tokens, only how much mass the top ones get. The name comes from physics: this is the Boltzmann distribution with energy $$-z_v$$, where a hot system visits many states and a cold one settles into the lowest.

Back to the cat: $$T = 0.5$$ doubles the logits: "mat" rises to 0.663 and the entropy falls from 1.57 to 1.01 nats. $$T = 2$$ halves them: "piano" rises from 0.6% to 3.3%, entropy 1.90 nats.

Note that $$T = 0$$ is not a real temperature (it would divide by zero). APIs that accept it treat it as greedy, and even then a server can return different texts for the same prompt. The main cause is batching. Floating-point sums depend slightly on the order of the additions ([[Reproducibility]]), that order depends on how many requests are processed together, and the number changes with the load. One flipped near-tie is enough, because every later token is conditioned on it. In one test, 1,000 greedy completions of a single prompt came out in 80 different versions; with GPU kernels whose result does not depend on the batch size, all 1,000 were identical (He and Thinking Machines Lab, 2025).

## Cutting the tail: top-k, top-p and min-p
Why cut the tail at all? A vocabulary has tens of thousands of tokens, and most of them are individually unlikely but together hold real mass. If the junk tail holds just 1% per step, the chance of sampling at least one junk token in 300 steps is $$1 - 0.99^{300} = 0.95$$. One bad token is enough to derail the rest, because the model then conditions on it. Truncation sets the tail to zero and keeps randomness only among plausible tokens.

**Top-k sampling.** Keep only the $$k$$ most probable tokens, set the rest to zero, renormalize, sample. Problem: a fixed $$k$$ is too many when the model is confident (it keeps junk) and too few when many continuations are fine.

For the cat with $$k = 3$$: keep mat, floor, couch, with mass $$0.417 + 0.229 + 0.139 = 0.786$$. Renormalize: $$(0.417, 0.229, 0.139) / 0.786 = (0.531, 0.292, 0.177)$$.

**Top-p (nucleus) sampling.** Keep the *smallest* set $$S_p$$ of most-probable tokens whose cumulative probability reaches $$p$$, renormalize, sample:

$$
\sum_{v \in S_p} p_v \ge p, \qquad \tilde p_v = \frac{p_v}{\sum_{u \in S_p} p_u} \ \text{ for } v \in S_p, \qquad \tilde p_v = 0 \ \text{ otherwise}.
$$

The set adapts: one or two tokens when the model is sure, dozens when it is not (Figure 3). Common settings are $$T$$ between 0.6 and 1 with $$p$$ between 0.8 and 0.95. Open models usually come with recommended values in a `generation_config.json` file; start from those. Libraries usually apply temperature first, then top-k, then top-p, but not always: llama.cpp applies temperature last by default, so the same settings can behave differently in two tools.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-flat-vs-peaked-distribution.png" alt="Two next-token distributions. Left, flat: after 'She said, I never' the candidates thought, knew, had, saw, did, said, wanted, told, liked and more all have probabilities below 0.08. Right, peaked: after 'I ate the pizza while it was still' the token hot has about 0.8 and cooling, warm, on, heating and others have tiny probabilities." width="680" loading="lazy">
<figcaption>Figure 3. Next-token distributions from a real model in two contexts. After "She said, 'I never" many verbs are plausible and each has under 8% probability, so a small k would cut good options; after "I ate the pizza while it was still" one token holds about 80%, so the same k would let in poor ones. A nucleus with p = 0.9 keeps many tokens on the left and a handful on the right.
<span class="nb-credit">Source: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 5.</span></figcaption>
</figure>

For the cat with $$p = 0.8$$: cumulative sums are 0.417, 0.647, 0.786, 0.899, ... Three tokens reach only 0.786, short of 0.8, so the nucleus is the first four (mass 0.899). Renormalize: $$(0.417, 0.229, 0.139, 0.114) / 0.899 = (0.464, 0.255, 0.155, 0.127)$$. "roof" through "piano" can never be sampled.

**Min-p sampling.** A newer, simpler rule: keep every token whose probability is at least a fraction $$p_{\min}$$ of the top token's probability,

$$
S = \{\, v : p_v \ge p_{\min} \cdot \max_u p_u \,\} .
$$

The threshold scales with the model's confidence. If the top token has 0.9, then with $$p_{\min} = 0.1$$ anything under 0.09 is cut and few tokens survive; if the top token has only 0.2, the bar drops to 0.02 and many survive. Top-p also adapts, but it can still let in a long flat tail when the distribution is spread out; min-p judges each token against the best one, and its proponents report that it keeps text coherent at higher temperatures than top-p does. A re-analysis of their experiments concluded that it does not beat the other samplers when each gets the same amount of tuning (Schaeffer et al., 2025).

For the cat with $$p_{\min} = 0.1$$ the bar is $$0.1 \times 0.417 = 0.042$$. "roof" (0.046) just clears it, "table" (0.038) does not, so five tokens survive with mass 0.946. At $$T = 0.5$$ the top token has 0.663, the bar rises to 0.066 and only three tokens survive: the rule tightens automatically as the model grows confident.

<figure class="nb-fig">
<div class="nb-widget" data-widget="sampling" data-config='{"tokens":["mat","floor","couch","bed","roof","table","moon","piano"],"logits":[3.2,2.6,2.1,1.9,1.0,0.8,-0.5,-1.0],"temperature":1,"top_k":0,"top_p":1}'></div>
<figcaption>Try it: the next-token distribution for "The cat sat on the". Reproduce the numbers above (T = 0.5; then, back at T = 1, k = 3 and p = 0.8, one at a time), then press Sample a few times at T = 2 with and without top-p to see how often the tail gets picked.</figcaption>
</figure>

**Constrained decoding.** The same step, setting some logits to $$-\infty$$ and renormalizing, can also enforce a format. When the output must be valid JSON or follow a grammar, a small parser tracks which tokens may legally come next, and all others are masked before sampling (Willard and Louf, 2023). If the cat may only be on the "bed" or the "table", their probabilities 0.114 and 0.038 become $$0.114 / 0.152 = 0.75$$ and $$0.038 / 0.152 = 0.25$$, and "mat" is out however likely it was. This is how APIs offer structured outputs that follow a schema. It guarantees the form, not the content: a well-formed field can still hold a wrong value.

## Where the sampler matters downstream
- [[Reasoning and Chain-of-Thought]]: sampling several reasoning paths at $$T > 0$$ and taking a majority vote (self-consistency) beats a single greedy answer.
- [[RLHF and DPO]] sample several responses per prompt to compare; the diversity comes from the sampler.
- [[KV Cache]]: every decoding step reuses the keys and values of the prefix; beam search needs one cache per beam.
- [[Inference Serving]]: decoding is one sequential forward pass per token, which is why batching and speculative decoding matter.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three tokens have probabilities $$(0.5, 0.3, 0.2)$$. Which tokens does top-p sampling with $$p = 0.75$$ keep, and with what probabilities?</summary>

The cumulative sums are 0.5 and 0.8. The first token alone does not reach 0.75, so the nucleus is the first two, with mass 0.8. Renormalized: $$(0.5, 0.3)/0.8 = (0.625, 0.375)$$, and the third token is never sampled.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two tokens' logits differ by 1. What are their odds at $$T = 1$$ and at $$T = 0.5$$, and can lowering the temperature change which token is most likely?</summary>

The odds are $$e^{1} \approx 2.72$$ at $$T = 1$$ and $$e^{2} \approx 7.39$$ at $$T = 0.5$$, because dividing by $$T$$ doubles the gap. Temperature only stretches or shrinks the gaps, so the ranking never changes; it changes how much mass the top tokens get (see [Temperature: rescaling the logits](#temperature-rescaling-the-logits)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does greedy decoding of open-ended text fall into loops, and why does sampling get out of them?</summary>

The model learned that text already in the context is likely to appear again, so each repetition makes the next one more probable. Greedy always takes the top token, so once the loop is the most likely continuation it never leaves. Sampling still picks something else with the remaining probability at every step, so a loop at 90% is escaped 10% of the time per step.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A colleague sets $$T = 0$$ and expects bit-for-bit identical outputs on every run. Is that right?</summary>

Not quite. $$T = 0$$ is not a real temperature; APIs treat it as greedy decoding. Greedy is deterministic in exact arithmetic, but on a server the last digits of the logits depend on how many requests are batched together, so a near-tie between two tokens can go either way and the outputs can differ.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You need one system to translate sentences and another to brainstorm product names. Which decoding would you use for each?</summary>

Translation has essentially one right answer, so search fits: beam search with length normalization, or greedy. Brainstorming needs diversity, so sample, for example with $$T$$ between 0.7 and 1 and top-p between 0.9 and 0.95, which keeps variety among plausible tokens and cuts the junk tail (see [Cutting the tail: top-k, top-p and min-p](#cutting-the-tail-top-k-top-p-and-min-p)).

</details>

## Learn more
- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): why likelihood-maximizing decoding degenerates, and nucleus (top-p) sampling.
- [CS224n NLP with Deep Learning, winter 2023](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234/): the lecture on natural language generation (decoding algorithms).
- [Dive into Deep Learning, Decoding and Generation](https://d2l.ai/chapter_recurrent-neural-networks/decoding.html): greedy decoding, beam search and sampling, with code.
- [von Platen, How to generate text](https://huggingface.co/blog/how-to-generate): greedy, beam search, top-k and top-p with the Transformers library; the example in Figure 1 comes from here.
- [Willard and Louf, Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702): constrained decoding with regular expressions and grammars.
- [He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): why $$T = 0$$ is not reproducible on a busy server, and how to fix it.
