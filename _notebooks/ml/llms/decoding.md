---
title: Decoding and Sampling
updated: 2027-01-02
order: 4
tags: [llms, inference]
aliases: [Temperature, Top-p, Top-k, Beam Search]
---
> **Why it matters.** A [[Language Model]] only gives you a probability distribution over the next token. Something still has to choose one token from it, again and again, until the text is finished. This choice is called **decoding**. It matters a lot: with one rule the same trained model repeats a sentence forever, with another it writes varied text. Temperature, top-k and top-p are the most common settings of this choice, and this note explains what each one does. You set them whenever you run a model yourself. Some online services no longer let you change them for their reasoning models (models that write out their thinking before they answer).

**Builds on:** [[Language Models]] · [[Softmax]] · [[Entropy]] · [[Random Variables and Distributions]] · [[Tokenization]]<br>**Leads to:** [[Reasoning and Chain-of-Thought]] · [[RLHF and DPO]] · [[KV Cache]] · [[Inference Serving]]
{: .nb-path}

## Likelihood versus diversity
We want two things that pull in opposite directions.

- **Likelihood** is the probability that the model gives to the text. Text with a very low likelihood is usually nonsense, so we want it to be high enough.
- **Diversity** means that the text is varied, and that a second answer to the same prompt (the text given to the model) can differ from the first. If we always take the most likely next token, every answer to the same prompt is the same, and long texts tend to loop: "I don't know. I don't know. ..."

There are two families of methods. **Search** methods (greedy, beam search) look for a text with high likelihood. **Sampling** methods draw the next token at random, so that a token with probability 0.2 is drawn 20% of the time. Top-k and top-p are forms of sampling that first remove the very unlikely tokens, called the **tail** of the distribution, because drawing one of them usually makes the text worse.

## A running example: "The cat sat on the"
A model reads the prompt "The cat sat on the" and gives every token in its vocabulary a score, the **logit**. We write $$z_v$$ for the logit of token $$v$$. The [[Softmax]] turns the logits into probabilities $$p_v$$. The table shows 8 tokens, with logits made up for this example; we pretend that they are the whole vocabulary. $$T$$ is the temperature, explained below; $$T = 1$$ is the ordinary softmax.

| token | mat | floor | couch | bed | roof | table | moon | piano |
|---|---|---|---|---|---|---|---|---|
| logit $$z$$ | 3.2 | 2.6 | 2.1 | 1.9 | 1.0 | 0.8 | −0.5 | −1.0 |
| $$p$$ at $$T = 1$$ | 0.417 | 0.229 | 0.139 | 0.114 | 0.046 | 0.038 | 0.010 | 0.006 |
| $$p$$ at $$T = 0.5$$ | 0.663 | 0.200 | 0.073 | 0.049 | 0.008 | 0.005 | 0.000 | 0.000 |
| $$p$$ at $$T = 2$$ | 0.266 | 0.197 | 0.154 | 0.139 | 0.089 | 0.080 | 0.042 | 0.033 |

To get the row for $$T = 1$$, take the exponential of each logit: $$e^{z} = (24.53, 13.46, 8.17, 6.69, 2.72, 2.23, 0.61, 0.37)$$. The sum is $$58.77$$. Divide each number by the sum, for example $$24.53 / 58.77 = 0.417$$ for "mat". All later calculations use the unrounded probabilities, so sums of the rounded ones can differ by 0.001.

## Greedy and beam search
**Greedy decoding** always takes the token with the highest probability, here "mat" (0.417). In symbols, $$x_{t+1} = \arg\max_v p_v$$: the next token $$x_{t+1}$$ is the $$v$$ for which $$p_v$$ is largest. There is no randomness, and it needs no extra work. But taking the best token at each step does not always give the most probable sequence. Figure 1 shows a case.

**Beam search.** Greedy commits to one token and cannot go back. Beam search keeps the $$B$$ best partial sequences instead, called beams:

1. Expand every beam by every possible next token.
2. Score each longer sequence by its total log-probability $$\sum_t \log p(x_t \mid x_{<t})$$: the sum, over its tokens, of the log of each token's probability given the tokens before it.
3. Keep the $$B$$ sequences with the highest scores and repeat.

In Figure 1 with $$B = 2$$, the first step keeps "nice" (0.5) and "dog" (0.4) and drops "car" (0.1). The second step compares all continuations of both: the best are "dog has" with $$0.4 \times 0.9 = 0.36$$ and "nice woman" with $$0.5 \times 0.4 = 0.20$$. Greedy had already given up "dog", so it could only find the second.

With $$B = 1$$ beam search is greedy decoding. It suits tasks with one right answer, such as translation and speech recognition. When many different answers are fine, such as a story, it tends to produce generic and repetitive text; the next section explains why.

It also favours short outputs, because every extra token adds a negative log-probability. In Figure 1, "dog has" scores $$\ln 0.36 = -1.02$$. Adding a third token with probability 0.8 lowers the score to $$\ln(0.36 \times 0.8) = -1.24$$, although that token is a good one. The usual fix is to normalize by length, for example to divide the total log-probability by the number of tokens (or by a power of it). The two scores become $$-1.02 / 2 = -0.51$$ and $$-1.24 / 3 = -0.41$$, and the longer text now wins.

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
<figcaption>Figure 1. Greedy decoding takes "nice" (0.5) and ends with a sequence of probability 0.5 × 0.4 = 0.20. Beam search with two beams also keeps "dog" (0.4), whose continuation "has" has probability 0.9, and finds 0.4 × 0.9 = 0.36. Only some branches are drawn.
<span class="nb-credit">Source: example from von Platen (2020), <a href="https://huggingface.co/blog/how-to-generate">How to generate text</a>, Hugging Face blog. Figure drawn for this notebook.</span></figcaption>
</figure>

## Why likelihood-maximizing decoding repeats itself
Repetition is not a bug in one model; it follows from what the model learned and from always picking the top token.

1. **Copying is a good bet in training data.** Real text repeats names, phrases and code identifiers, so the model learns that a token which already appeared in the context is more likely to appear again. [[Attention]] can look back at every earlier token, so the network can find what came next last time and predict it again.
2. **The loop feeds itself.** Suppose greedy decoding emits a sentence once. Now that sentence is in the context, so repeating it gets a higher probability than the first time. After the second time, the context contains it twice, and its probability rises again. Holtzman et al. (2020) measured this: the probability of a repeated phrase goes up with every repetition. Greedy and beam search always take the top choice, so once a loop is the most likely continuation they never leave it.
3. **Human text is not maximum-likelihood text.** People regularly choose words that are *not* the most probable next token. They must, because a text in which every word can be guessed tells the reader nothing new. Holtzman et al. showed that the model's probability for each token of human text jumps up and down and is often low, while for beam-search text it stays near 1 (Figure 2). So the text with the highest likelihood does not look like the text that people write.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-beam-vs-human-probability.png" alt="Line plot titled Beam Search Text is Less Surprising: per-token probability over 100 timesteps. The beam-search line stays near 1 with a few small dips; the human-text line jumps between near 0 and near 1. Below, the beam-search continuation repeats the phrase 'to provide an overview of the current state-of-the-art in the field of computer vision and machine learning' four times, while the human continuation is a varied product review." width="440" loading="lazy">
<figcaption>Figure 2. Probability that a language model assigns to each token of two continuations of the same context. Beam search (blue) stays near probability 1 and falls into a loop, repeating one phrase; the human-written text (orange) regularly uses tokens the model rated unlikely.
<span class="nb-credit">Source: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 2.</span></figcaption>
</figure>

Sampling breaks the loop. Suppose the repeating token has probability 0.9 at every step. Greedy takes it every time, but sampling takes a different one in 10% of the steps, so the chance of having left the loop after 10 steps is $$1 - 0.9^{10} = 0.65$$. That is why chat models sample, and why search is kept for short outputs with one right answer, such as a translation. Long step-by-step solutions are sampled too, even when the problem has a single answer. The authors of DeepSeek-R1, a model that reasons in writing before it answers, recommend a temperature of 0.6 to prevent endless repetition.

**Repetition penalties.** Another way to stop loops is to lower, before the softmax, the logits of tokens that already appear in the output. A *presence penalty* subtracts a fixed amount from every token that has appeared at all. A *frequency penalty* subtracts that amount once for each time the token has appeared. Both also punish repeats that are needed, such as a variable name in code.

## Temperature
Sampling from $$p$$ uses the model's probabilities as they are. Sometimes you want safer text, with more of the probability on the top tokens; sometimes more varied text, with the probability spread out. The **temperature** $$T$$ is one number that controls this.

It works on the gaps between logits. "mat" has logit 3.2 and "floor" 2.6, a gap of 0.6, so "mat" is $$e^{0.6} = 1.82$$ times as likely as "floor". If the gap were doubled to 1.2, it would be $$e^{1.2} = 3.32$$ times as likely. If the gap were halved to 0.3, only $$e^{0.3} = 1.35$$ times.

To change all the gaps at once, divide every logit by $$T > 0$$ before the softmax:

$$
p_v(T) = \frac{\exp(z_v / T)}{\sum_{u} \exp(z_u / T)} .
$$

The sum at the bottom runs over all tokens $$u$$ of the vocabulary.

For any two tokens, the sum at the bottom cancels, and the ratio of their probabilities depends only on the gap divided by $$T$$:

$$
\frac{p_i(T)}{p_j(T)} = \exp\!\left(\frac{z_i - z_j}{T}\right) .
$$

- $$T < 1$$ stretches every gap and sharpens the distribution ($$T = 0.5$$ doubles the gaps). As $$T \to 0$$ all the probability goes to the top token, which is greedy decoding.
- $$T > 1$$ shrinks every gap and flattens the distribution ($$T = 2$$ halves the gaps). As $$T \to \infty$$ all gaps vanish and every token is equally likely.

Temperature never changes the *ranking* of tokens, only how much probability the top ones get. The name comes from physics. The same formula, with $$-z_v$$ as the energy, gives the probability of each state of a physical system (the Boltzmann distribution): a hot system visits many states, and a cold one stays in the states of lowest energy.

Now look again at the table of the cat example. With $$T = 0.5$$, "mat" rises from 0.417 to 0.663. With $$T = 2$$, it falls to 0.266, and "piano" rises from 0.006 to 0.033. The [[Entropy|entropy]] $$-\sum_v p_v \ln p_v$$ measures how spread out a distribution is. It is 1.01 nats at $$T = 0.5$$, 1.57 at $$T = 1$$ and 1.90 at $$T = 2$$.

Note that $$T = 0$$ is not a real temperature (it would divide by zero). Services that accept it treat it as greedy. Even then a server can return different texts for the same prompt. The main cause is that a server processes several requests together, as a batch. Computers store decimals with limited precision, so a sum can change in its last digits when the numbers are added in another order: in Python, `(0.1 + 0.2) + 0.3` gives 0.6000000000000001, and `0.1 + (0.2 + 0.3)` gives 0.6 ([[Reproducibility]]). The order of the additions depends on the size of the batch, and that changes with the number of users. If two tokens have almost the same logit, such a tiny change can swap them. One swap is enough, because all later tokens depend on it. In one test, 1,000 greedy answers to a single prompt came out in 80 different versions. With GPU routines (kernels) rewritten so that the batch size does not change the result, all 1,000 were identical (He and Thinking Machines Lab, 2025).

## Top-k, top-p and min-p
Why cut the tail at all? A vocabulary has tens of thousands of tokens. At any step most of them do not fit at all. Each one has a tiny probability, but there are so many that the probabilities add up. Suppose the unfitting tokens together have a probability of 1% at each step. The chance of drawing none of them in 300 steps is $$0.99^{300} = 0.05$$, so the chance of drawing at least one is $$1 - 0.05 = 0.95$$. One bad token can spoil the rest of the text, because the model continues from it. Truncation sets the tail to zero and keeps randomness only among plausible tokens.

**Top-k sampling.** Keep only the $$k$$ most probable tokens and set the probabilities of the rest to zero. The kept ones now add up to less than 1, so divide each by their sum (this is called **renormalizing**). Then sample.

For the cat with $$k = 3$$: keep mat, floor and couch, with sum $$0.417 + 0.229 + 0.139 = 0.786$$. Renormalize: $$(0.417, 0.229, 0.139) / 0.786 = (0.531, 0.292, 0.177)$$.

The problem is that $$k$$ is the same at every step. When only one token fits, $$k = 3$$ keeps two bad ones. When twenty tokens would all be fine, it cuts seventeen of them.

**Top-p (nucleus) sampling.** Choose a number $$p$$ between 0 and 1. Go down the list from the most probable token and add up the probabilities until the sum reaches $$p$$. Keep the tokens counted so far; this set $$S_p$$ is called the nucleus. Renormalize and sample. In symbols, $$p_v$$ is the probability of token $$v$$, $$p$$ without an index is the chosen number, and $$\tilde p_v$$ is the new probability:

$$
\sum_{v \in S_p} p_v \ge p, \qquad \tilde p_v = \frac{p_v}{\sum_{u \in S_p} p_u} \ \text{ for } v \in S_p, \qquad \tilde p_v = 0 \ \text{ otherwise}.
$$

The size of the set changes from step to step: one or two tokens when the model is sure, dozens when it is not (Figure 3). Common settings are $$T$$ between 0.6 and 1 with $$p$$ between 0.8 and 0.95. Open models usually come with recommended values in a `generation_config.json` file; start from those. Libraries usually apply temperature first, then top-k, then top-p, but not always: llama.cpp, a popular program for running models on your own computer, applies temperature last by default. Then top-p sees the probabilities at $$T = 1$$ and may keep other tokens, so the same settings can behave differently in two tools.

<figure class="nb-fig">
<img src="/assets/img/notebook/decoding-flat-vs-peaked-distribution.png" alt="Two next-token distributions. Left, flat: after 'She said, I never' the candidates thought, knew, had, saw, did, said, wanted, told, liked and more all have probabilities below 0.08. Right, peaked: after 'I ate the pizza while it was still' the token hot has about 0.8 and cooling, warm, on, heating and others have tiny probabilities." width="680" loading="lazy">
<figcaption>Figure 3. Next-token distributions from a real model in two contexts. After "She said, 'I never" many verbs are plausible and each has under 8% probability, so a small k would cut good options; after "I ate the pizza while it was still" one token holds about 80%, so the same k would let in poor ones. A nucleus with p = 0.9 keeps many tokens on the left and a handful on the right.
<span class="nb-credit">Source: Holtzman et al. (2020), <a href="https://arxiv.org/abs/1904.09751">The Curious Case of Neural Text Degeneration</a>, Fig. 5.</span></figcaption>
</figure>

For the cat with $$p = 0.8$$: cumulative sums are 0.417, 0.647, 0.786, 0.899, ... Three tokens reach only 0.786, short of 0.8, so the nucleus is the first four: mat, floor, couch and bed (sum 0.899). Renormalize: $$(0.417, 0.229, 0.139, 0.114) / 0.899 = (0.464, 0.255, 0.155, 0.127)$$. "roof" through "piano" can never be sampled.

**Min-p sampling.** A newer, simpler rule: keep every token whose probability is at least a fraction $$p_{\min}$$ of the top token's probability,

$$
S = \{\, v : p_v \ge p_{\min} \cdot \max_u p_u \,\} .
$$

Here $$S$$ is the set of kept tokens and $$\max_u p_u$$ is the probability of the top token. Take $$p_{\min} = 0.1$$. If the top token has 0.9, the limit is $$0.1 \times 0.9 = 0.09$$ and few tokens survive. If the top token has only 0.2, the limit drops to 0.02 and many can survive. Top-p also adapts, but when the distribution is spread out it can need very many unlikely tokens to reach $$p$$; min-p compares each token with the best one and drops them. The authors of min-p report that text at high temperatures makes more sense with min-p than with top-p. A re-analysis of their experiments concluded that it does not beat the other samplers when each gets the same amount of tuning (Schaeffer et al., 2025).

For the cat with $$p_{\min} = 0.1$$ the limit is $$0.1 \times 0.417 = 0.042$$. "roof" (0.046) just clears it, "table" (0.038) does not, so five tokens survive, and their probabilities add up to 0.946. At $$T = 0.5$$ the top token has 0.663, the limit rises to 0.066 and only three tokens survive (0.663, 0.200 and 0.073).

<figure class="nb-fig">
<div class="nb-widget" data-widget="sampling" data-config='{"tokens":["mat","floor","couch","bed","roof","table","moon","piano"],"logits":[3.2,2.6,2.1,1.9,1.0,0.8,-0.5,-1.0],"temperature":1,"top_k":0,"top_p":1}'></div>
<figcaption>Try it: the next-token distribution for "The cat sat on the". Reproduce the numbers above (T = 0.5; then, back at T = 1, k = 3 and p = 0.8, one at a time), then press Sample a few times at T = 2 with and without top-p to see how often the tail gets picked.</figcaption>
</figure>

**Constrained decoding.** Removing tokens and renormalizing can also force the output into a format. In practice the logits of the forbidden tokens are set to $$-\infty$$; since $$e^{-\infty} = 0$$, the softmax then gives them probability 0. Suppose the output must be valid JSON, a text format for data with fixed rules for brackets and quotes. A small program follows these rules, knows at each step which tokens are allowed next, and removes all others before sampling (Willard and Louf, 2023). If the cat may only be on the "bed" or the "table", their probabilities 0.114 and 0.038 become $$0.114 / 0.152 = 0.75$$ and $$0.038 / 0.152 = 0.25$$, where 0.152 is the sum of the two, and "mat" is out however likely it was. Online model services offer this as "structured outputs": you give a schema, a description of the fields the answer must have. The method guarantees the form, not the content: a field of the right form can still hold a wrong value.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Three tokens have probabilities $$(0.5, 0.3, 0.2)$$. Which tokens does top-p sampling with $$p = 0.75$$ keep, and with what probabilities?</summary>

The cumulative sums are 0.5 and 0.8. The first token alone does not reach 0.75, so the nucleus is the first two, whose probabilities add up to 0.8. Renormalized: $$(0.5, 0.3)/0.8 = (0.625, 0.375)$$, and the third token is never sampled.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two tokens' logits differ by 1. What are their odds at $$T = 1$$ and at $$T = 0.5$$, and can lowering the temperature change which token is most likely?</summary>

The odds, the probability of the first token divided by that of the second, are $$e^{1} \approx 2.72$$ at $$T = 1$$ and $$e^{2} \approx 7.39$$ at $$T = 0.5$$, because dividing by $$T$$ doubles the gap. Temperature only stretches or shrinks the gaps, so the ranking never changes; it changes how much mass the top tokens get (see [Temperature](#temperature)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You need one system to translate sentences and another to brainstorm product names. Which decoding would you use for each?</summary>

Translation has essentially one right answer, so search fits: beam search with length normalization, or greedy. Brainstorming needs diversity, so sample, for example with $$T$$ between 0.7 and 1 and top-p between 0.9 and 0.95, which keeps variety among plausible tokens and cuts the junk tail (see [Top-k, top-p and min-p](#top-k-top-p-and-min-p)).

</details>

## Learn more
- [Holtzman et al., The Curious Case of Neural Text Degeneration](https://arxiv.org/abs/1904.09751): why likelihood-maximizing decoding degenerates, and nucleus (top-p) sampling.
- [CS224n NLP with Deep Learning, winter 2023](https://web.stanford.edu/class/archive/cs/cs224n/cs224n.1234/): the lecture on natural language generation (decoding algorithms).
- [Dive into Deep Learning, Decoding and Generation](https://d2l.ai/chapter_recurrent-neural-networks/decoding.html): greedy decoding, beam search and sampling, with code.
- [von Platen, How to generate text](https://huggingface.co/blog/how-to-generate): greedy, beam search, top-k and top-p with the Transformers library; the example in Figure 1 comes from here.
- [Willard and Louf, Efficient Guided Generation for Large Language Models](https://arxiv.org/abs/2307.09702): constrained decoding with regular expressions and grammars.
- [He and Thinking Machines Lab, Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): why $$T = 0$$ is not reproducible on a busy server, and how to fix it.
