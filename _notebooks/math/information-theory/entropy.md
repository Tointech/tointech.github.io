---
title: Entropy
updated: 2027-01-01
order: 1
tags: [information-theory]
---

> **Why it matters.** Entropy measures how uncertain a distribution is, that is, how surprised you are by the outcome on average. It is used in the cross-entropy loss used to train classifiers and language models, the information gain used to grow decision trees, and the entropy bonus that keeps reinforcement-learning policies exploring.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Decision Trees and Ensembles]] · [[Language Models]]
{: .nb-path}

## Measuring surprise in bits

**Surprise** can be measured. If an event was certain, seeing it tells you nothing (surprise 0). If it had probability 1/2, seeing it is like learning one yes/no answer, which is **1 bit**. Probability 1/4 is like two yes/no answers, or 2 bits. In general an outcome of probability $$p$$ carries $$-\log_2 p$$ bits of surprise.

**Entropy is the average surprise.** A fair coin is maximally unpredictable (1 bit per flip). A coin that lands heads 90% of the time is boring: you are rarely surprised, so its entropy is low (0.47 bits). A two-headed coin has entropy 0.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**Two coins.** One coin is fair. The other lands heads 90% of the time. The second coin can give you the bigger surprise: a rare tails. So why is its *average* surprise lower?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="entropy" data-config='{"p":0.5}'></div>
<figcaption>Each outcome is a box: as wide as its probability, as tall as its surprise. The dashed green line is the average surprise, the entropy, and the dot shows the same number on the curve. Press the button to bend the coin.</figcaption>
</figure>

What to notice:

- **Rare outcomes are tall but thin.** At heads 99%, tails would be a big surprise (6.64 bits), but it hardly ever happens.
- **Common outcomes are wide but flat.** Seeing heads again tells you almost nothing.
- **The average is highest for the fair coin**: 1 bit. For 90% heads it is 0.47 bits, and 10% heads gives the same, because only the probabilities matter.
- **At the ends it falls to 0.** A certain outcome never surprises you.

Another reading: entropy is the smallest average number of yes/no questions (bits) per outcome, if you may encode many outcomes together. A single flip of the 90% coin still takes one question, but a long run of flips can be coded in about 0.47 bits per flip (see [the length of the best code](#entropy-is-the-length-of-the-best-code)).

## Why surprise is a logarithm

Why $$-\log p$$ and not, say, $$1/p$$ or $$1 - p$$? Write down what a measure of surprise $$s(p)$$ should do:

1. A certain event is no surprise: $$s(1) = 0$$.
2. Rarer events are more surprising: $$s$$ decreases as $$p$$ grows.
3. **Surprises of independent events add.** Seeing a fair coin land heads *and* a fair die show 6 has probability $$\tfrac12 \cdot \tfrac16$$, and it should be exactly as surprising as seeing one and then the other: $$s(pq) = s(p) + s(q)$$.

Rule 3 turns products into sums, which is what logarithms do. In fact the only continuous functions with all three properties are $$s(p) = -c \log p$$ for some $$c > 0$$, and choosing $$c$$ is the same as choosing the base of the log, i.e. the unit. With base 2 the unit is the **bit**, and the "yes/no question" reading becomes exact: if there are 8 equally likely outcomes, each has $$p = 1/8$$ and surprise $$\log_2 8 = 3$$ bits, and indeed 3 yes/no questions (is it in the first half? then which quarter? then which one?) pin down the answer.

## Entropy is the average surprise

For a discrete random variable with distribution $$p$$, the entropy is the expected surprise:

$$
H(p) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim p}\big[ -\log p(x) \big].
$$

- With $$\log_2$$ the unit is **bits**; with the natural log it is **nats** ($$1 \text{ bit} = \ln 2 \approx 0.693$$ nats). ML code (PyTorch losses) uses nats; information-theory books often use bits. Divide nats by $$\ln 2$$ to get bits.

- Convention: $$0 \log 0 = 0$$ (impossible outcomes contribute nothing; $$p \log p \to 0$$ as $$p \to 0$$).
- $$H(p) \ge 0$$, with equality only when one outcome is certain. Reason: every $$p(x) \le 1$$, so every surprise $$-\log p(x) \ge 0$$, and the average of non-negative numbers is non-negative.
- For independent variables, entropies add: $$H(X, Y) = H(X) + H(Y)$$. Reason: $$-\log p(x)p(y) = -\log p(x) - \log p(y)$$; take expectations of both sides and use linearity.

Entropy only sees the probabilities, not what the outcomes are: relabeling the outcomes does not change it.

For a continuous variable the analogue is the *differential* entropy $$h(p) = -\int p \log p\, dx$$. It is not a number of bits: it can be negative and it changes if you rescale $$x$$. It is still useful for comparisons, e.g. the [[Gaussian Distribution]] has the largest differential entropy of all densities with a given variance.

### The entropy of a coin flip

For a coin with $$P(\text{heads}) = p$$, the **binary entropy** is

$$
H(p) = -p \log_2 p - (1 - p) \log_2 (1 - p).
$$

This is the curve on the right of the figure above.

- **Fair coin:** $$H = -\tfrac12 \log_2 \tfrac12 - \tfrac12 \log_2 \tfrac12 = \tfrac12 + \tfrac12 = 1$$ bit.
- **Biased coin, $$p = 0.9$$:** $$H = -0.9 \log_2 0.9 - 0.1 \log_2 0.1$$ $$\approx 0.9 \cdot 0.152 + 0.1 \cdot 3.322$$ $$\approx 0.137 + 0.332 = 0.469$$ bits.

### The uniform distribution is the most uncertain

For $$K$$ outcomes, $$H(p) \le \log K$$, with equality only for the uniform distribution $$u(x) = 1/K$$. If you know nothing that favours one outcome, you are as unsure as you can be.

- **Fair die:** $$H = \log_2 6 \approx 2.585$$ bits ($$= \ln 6 \approx 1.792$$ nats).
- **A classifier's output** $$(0.7, 0.2, 0.1)$$ has entropy $$\approx 0.80$$ nats ($$1.16$$ bits), against a maximum of $$\ln 3 \approx 1.10$$ nats for 3 classes: fairly confident, not certain.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["A","B","C"],"logits":[-0.357,-1.609,-2.303],"temperature":1}'></div>
<figcaption>Try it: the logits are the logs of the classifier output above, so at T = 1 the bars read (0.7, 0.2, 0.1) with entropy about 0.80 nats (1.16 bits). Raise the temperature and the entropy climbs toward its maximum ln 3 ≈ 1.10 nats (1.58 bits), the uniform distribution; lower it toward 0 and the entropy drops to 0 as one outcome becomes certain.</figcaption>
</figure>

**Why nothing beats the uniform distribution.** This part uses the KL divergence, which is taught in the next note, [[Cross-Entropy and KL Divergence]]. It measures how far one distribution is from another: it is 0 when they are equal and never negative. Measure how far $$p$$ is from the uniform distribution $$u$$, and split the log of the ratio:

$$
0 \le \mathrm{KL}(p \,\Vert\, u) = \sum_x p(x) \log \frac{p(x)}{1/K} = \log K - H(p) .
$$

So the entropy of any distribution falls short of $$\log K$$ by exactly its KL divergence from uniform. For the classifier above, the shortfall is $$1.10 - 0.80 = 0.30$$ nats.

## Entropy is the length of the best code

**Three letters, two symbols.** You must send a long list of A, B and C using only 0s and 1s. A comes up half the time, B and C a quarter each. Should all three get codewords of the same length?

With codewords of the same length you need two symbols per letter, for example `00`, `01`, `10`. That costs 2 bits per letter.

It is cheaper to give the common letter the short word: A → `0`, B → `10`, C → `11`. Half of the letters now cost 1 bit and the other half cost 2:

| Letter | Probability | Surprise (bits) | Codeword | Length |
| --- | --- | --- | --- | --- |
| A | 1/2 | 1 | `0` | 1 |
| B | 1/4 | 2 | `10` | 2 |
| C | 1/4 | 2 | `11` | 2 |

The average length is $$0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bits. Each codeword is exactly as long as the surprise of its letter, so the entropy is the same sum: $$H = 1.5$$ bits. No code can do better on average.

**Why not use even shorter words?** With B → `1` and C → `01`, the message `01` could mean C, or A followed by B. To avoid this, no codeword may be the beginning of another. A stream of codewords can then be decoded without separators.

For codes that obey this rule, Shannon's **source coding theorem** says:

- No such code has an average length below $$H(p)$$ bits.
- You can get within 1 bit of it (for example with a Huffman code), and arbitrarily close per symbol by coding long blocks of outcomes together.

So entropy is the average length of the best possible code. This is also what the "average number of yes/no questions" reading means: each 0 or 1 in a codeword answers one question.

The ideal codeword for $$x$$ has length $$-\log_2 p(x)$$: frequent outcomes get short codes, rare ones long codes.

**A code for the wrong distribution.** If you design the code for a *wrong* distribution $$q$$, outcome $$x$$ costs $$-\log_2 q(x)$$ bits instead. The average of that cost is the cross-entropy, and the extra cost is the KL divergence; both are the subject of [[Cross-Entropy and KL Divergence]]. This is also why a good language model is a good compressor: its loss in bits per token is the length of the code it would give the text.

## Joint and conditional entropy

**A small game.** Flip a fair coin and call the result $$X$$. If it is heads, flip a second fair coin and let $$Y$$ be its result. If it is tails, skip the second flip and set $$Y$$ to heads. You are told $$X$$. How uncertain are you still about $$Y$$?

- If $$X$$ is heads, $$Y$$ is a fair coin: 1 bit.
- If $$X$$ is tails, $$Y$$ is certain: 0 bits.

Each case happens half the time, so on average $$0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ bits are left. This average is the **conditional entropy**: the uncertainty left in $$Y$$ once you know $$X$$, averaged over the values of $$X$$:

$$
H(Y \mid X) = \sum_x p(x)\, H(Y \mid X = x) = \mathbb{E}\big[-\log p(Y \mid X)\big] .
$$

The **joint entropy** $$H(X, Y)$$ is just the entropy of the pair. In the game the pair has three possible outcomes, with probabilities $$(\tfrac14, \tfrac14, \tfrac12)$$, so $$H(X, Y) = 1.5$$ bits. That is the 1 bit of the first coin plus the 0.5 bits left in $$Y$$. This always holds, and it is called the **chain rule for entropy**:

$$
H(X, Y) = H(X) + H(Y \mid X) .
$$

"The uncertainty of both = the uncertainty of the first + what is left of the second." The reason is the product rule $$p(x, y) = p(x)\, p(y \mid x)$$ from [[Random Variables and Distributions]]. Under the log it turns into a sum, $$-\log p(x, y) = -\log p(x) - \log p(y \mid x)$$, and taking expectations of both sides gives the chain rule.

On average, knowing $$X$$ never increases the uncertainty about $$Y$$: $$H(Y \mid X) \le H(Y)$$, with equality only if they are independent. In the game, $$Y$$ is heads with probability $$0.75$$, so $$H(Y) \approx 0.811$$ bits before you know $$X$$, and $$0.5$$ after.

The gap $$H(Y) - H(Y \mid X)$$, here $$0.311$$ bits, is the **information gain**. [[Decision Trees and Ensembles|Decision trees]] maximize it when they choose a split, and [[Mutual Information]] studies it in its own right.

For example, seeing whether people carry umbrellas removes about 40% of the uncertainty about the weather.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: how do you get this 40%?</summary>

A worked example: take the joint table of weather $$W$$ and umbrella $$U$$ from [[Random Variables and Distributions]]: $$P(\text{rain}) = 0.30$$, $$P(\text{umbrella}) = 0.31$$, $$P(\text{rain} \mid \text{umbrella}) = 0.24/0.31 \approx 0.774$$, $$P(\text{rain} \mid \text{no umbrella}) = 0.06/0.69 \approx 0.087$$. In bits:

1. Before looking at umbrellas: $$H(W) = H_2(0.30) \approx 0.881$$ bits, where $$H_2$$ is the binary entropy above.
2. Seeing an umbrella: $$H_2(0.774) \approx 0.771$$ bits left. Seeing none: $$H_2(0.087) \approx 0.426$$ bits left.
3. Average: $$H(W \mid U) = 0.31 \cdot 0.771 + 0.69 \cdot 0.426 \approx 0.533$$ bits.
4. Information gain: $$0.881 - 0.533 \approx 0.348$$ bits. Umbrellas remove about 40% of the uncertainty about the weather.
5. Chain rule check: $$H(U) = H_2(0.31) \approx 0.893$$, and $$H(U) + H(W \mid U) \approx 1.426$$ bits, which is exactly the entropy of the four joint cells $$(0.24, 0.06, 0.07, 0.63)$$.

</details>

Figure 1 measures the ideas of this note on real text: the entropy of English letters, a code built for them, and how much of the uncertainty the preceding letters remove.

<figure class="nb-fig">
<img src="/assets/img/notebook/entropy-shakespeare-letters.png" alt="Three panels. a: bar chart of the probabilities of the 27 symbols (space and a to z) in Shakespeare's text, sorted: space about 0.20, e about 0.095, then t, o, a down to j, q, x, z near zero, with a dashed line at the uniform 1/27; text gives H = 4.08 bits against 4.75 for uniform. b: scatter of each symbol's Huffman codeword length against its surprise −log₂ p, close to the diagonal: space 2 bits, e 4 bits, j, q, x, z 10 bits; average length 4.13 bits against entropy 4.08. c: bits per character against the number of preceding characters k from 0 to 6; the in-sample conditional entropy falls steadily from 4.08 to 1.27, while the held-out cross-entropy falls to 2.20 at k = 4 and then rises again." loading="lazy">
<figcaption>Figure 1. Letters in 1.06 million characters of Shakespeare. (a) Some letters are far more common than others, so the entropy is 4.08 bits, below the 4.75 of 27 equally likely symbols. (b) A code built for these letters gives each one a codeword about as long as its surprise. (c) The more previous letters you know, the less uncertain the next one is; the orange line, the honest test on unseen text, stops improving after four letters. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Shakespeare's plays (public domain), as compiled in Karpathy's tiny-shakespeare (char-rnn, MIT licence). Figure drawn for this notebook.</span></figcaption>
</figure>

## Entropy across ML

- [[Cross-Entropy and KL Divergence]]: cross-entropy is the average surprise when you *expect* one distribution but data come from another; entropy is its lower bound.
- [[Decision Trees and Ensembles]]: a split is chosen to maximize information gain, the drop in label entropy after the split.
- [[Language Models]]: the loss per token is measured in nats (or bits); with the loss in nats, perplexity $$= e^{\text{loss}}$$ is the "effective number of choices" per token.
- [[Policy Gradients]] often add an entropy bonus so the policy does not become deterministic too early.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Compute the entropy in bits of $$(\tfrac12, \tfrac18, \tfrac18, \tfrac18, \tfrac18)$$, and give a prefix code that reaches it.</summary>

$$H = \tfrac12 \cdot 1 + 4 \cdot \tfrac18 \cdot 3 = 0.5 + 1.5 = 2$$ bits. Give each outcome a codeword as long as its surprise: `0` for the first, and `100`, `101`, `110`, `111` for the others. The average length is $$0.5 \cdot 1 + 0.5 \cdot 3 = 2$$ bits, so no code can do better.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is surprise measured by $$-\log p$$ rather than, say, $$1 - p$$?</summary>

Surprises of independent events should add: seeing two independent outcomes, of joint probability $$pq$$, should be as surprising as seeing one and then the other. Only the logarithm turns products into sums, $$-\log(pq) = -\log p - \log q$$; with $$1 - p$$ the surprises would not add up (see [Why surprise is a logarithm](#why-surprise-is-a-logarithm)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">What is the entropy of one flip of a fair coin together with one roll of a fair four-sided die, and how can you check it a second way?</summary>

They are independent, so entropies add: $$1 + 2 = 3$$ bits. Check: the pair has $$2 \times 4 = 8$$ equally likely outcomes, and $$\log_2 8 = 3$$ bits.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Knowing $$X$$ never increases the uncertainty about $$Y$$ on average. Can a particular observation $$X = x$$ leave you more uncertain about $$Y$$ than before?</summary>

Yes; only the average $$H(Y \mid X)$$ is guaranteed to be at most $$H(Y)$$. If it rains on 10% of days, $$H(Y) = H_2(0.1) \approx 0.47$$ bits, but if a dark sky raises the chance of rain to 50%, then $$H(Y \mid X = \text{dark}) = 1$$ bit. Other values of $$X$$ must make up for it.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A language model has a validation loss of 2.0 nats per token. How many equally likely choices per token is that equivalent to?</summary>

The perplexity is $$e^{2.0} \approx 7.4$$: on average the model is as uncertain as if it were choosing uniformly among about 7 tokens. In bits the same loss is $$2.0/\ln 2 \approx 2.9$$ bits per token.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory) — self-information, Shannon entropy, KL divergence.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), section on entropy.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chapter 2 (Probabilities), the section on information theory.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Letter statistics of 1.06 million characters of Shakespeare, lowercased, with every run of non-letters collapsed to a single space (27 symbols).

(a) Space (0.197) and e (0.095) dominate and z appears 5 times in 10,000 characters. The entropy is 4.08 bits, 0.67 bits below the uniform maximum log₂ 27 = 4.75.

(b) A Huffman code built from these frequencies gives each symbol a codeword about as long as its surprise: 2 bits for space, 4 for e, 10 for z. Its average length, 4.13 bits, is within 0.05 bits of the entropy, as the source coding theorem allows.

(c) Conditional entropy of the next character given the previous k. Counted on the whole text (blue) it falls from 4.08 bits to 1.27 at k = 6: knowing more never increases uncertainty. Part of that drop is memorization, because long contexts are seen only a few times. The honest version (orange) builds the model on the first 90% and measures cross-entropy on the last 10% (with add-0.05 smoothing). It is lowest at k = 4, 2.20 bits per character, and rises for longer contexts that were rarely or never seen.

</div>
