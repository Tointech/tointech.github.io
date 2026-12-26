---
title: Entropy
author: Claude (AI)
status: seed
updated: 2026-12-25
order: 1
tags: [information-theory]
---
> **Why it matters.** Entropy measures how uncertain a distribution is — how surprised you expect to be by the outcome. It is the yardstick behind the cross-entropy loss used to train classifiers and language models, the information gain used to grow decision trees, and the entropy bonus that keeps reinforcement-learning policies exploring.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Decision Trees and Ensembles]] · [[Language Models]]
{: .nb-path}

## Surprise, measured in bits
Think of **surprise**. If an event was certain, seeing it tells you nothing (surprise 0). If it had probability 1/2, seeing it is like learning one yes/no answer — **1 bit**. Probability 1/4 is like two yes/no answers — 2 bits. In general an outcome of probability $$p$$ carries $$-\log_2 p$$ bits of surprise.

**Entropy is the average surprise.** A fair coin is maximally unpredictable (1 bit per flip). A coin that lands heads 90% of the time is boring: you are rarely surprised, so its entropy is low (0.47 bits). A two-headed coin has entropy 0.

Another reading: entropy is the smallest average number of yes/no questions (bits) per outcome, if you may encode many outcomes together. A single flip of the 90% coin still takes one question, but a long run of flips can be coded in about 0.47 bits per flip (see [the length of the best code](#entropy-is-the-length-of-the-best-code)).

## Why surprise is a logarithm
Why $$-\log p$$ and not, say, $$1/p$$ or $$1 - p$$? Write down what a measure of surprise $$s(p)$$ should do:

1. A certain event is no surprise: $$s(1) = 0$$.
2. Rarer events are more surprising: $$s$$ decreases as $$p$$ grows.
3. **Surprises of independent events add.** Seeing a fair coin land heads *and* a fair die show 6 has probability $$\tfrac12 \cdot \tfrac16$$, and it should be exactly as surprising as seeing one and then the other: $$s(pq) = s(p) + s(q)$$.

Rule 3 turns products into sums, which is what logarithms do. In fact the only continuous functions with all three properties are $$s(p) = -c \log p$$ for some $$c > 0$$, and choosing $$c$$ is the same as choosing the base of the log, i.e. the unit. With base 2 the unit is the **bit**, and the "yes/no question" reading becomes exact: if there are 8 equally likely outcomes, each has $$p = 1/8$$ and surprise $$\log_2 8 = 3$$ bits, and indeed 3 yes/no questions (is it in the first half? then which quarter? then which one?) pin down the answer.

## Entropy: the average surprise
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

### A coin: binary entropy
For a coin with $$P(\text{heads}) = p$$, the **binary entropy** is

$$
H(p) = -p \log_2 p - (1 - p) \log_2 (1 - p).
$$

<figure class="nb-fig">
<svg viewBox="0 0 520 255" width="520" role="img" aria-label="Binary entropy H(p) of a coin, zero at p=0 and p=1, maximum 1 bit at p=0.5">
<line class="ax" x1="60" y1="210" x2="413.6" y2="210"/>
<line class="ax" x1="60" y1="210" x2="60" y2="19.6"/>
<text class="ts tc" x="60" y="226">0</text>
<text class="ts tc" x="230" y="226">0.5</text>
<text class="ts tc" x="366" y="226">0.9</text>
<text class="ts tc" x="400" y="226">1</text>
<line class="ax" x1="56" y1="125" x2="60" y2="125"/>
<text class="ts" x="52" y="129" text-anchor="end">0.5</text>
<line class="ax" x1="56" y1="40" x2="60" y2="40"/>
<text class="ts" x="52" y="44" text-anchor="end">1</text>
<line class="grid" x1="60" y1="40" x2="400" y2="40"/>
<path class="c1 thick" d="M60,210 L63.4,196.3 L66.8,186 L70.2,177 L73.6,168.8 L77,161.3 L80.4,154.3 L83.8,147.8 L87.2,141.6 L90.6,135.8 L94,130.3 L97.4,125 L100.8,120 L104.2,115.2 L107.6,110.7 L111,106.3 L114.4,102.2 L117.8,98.2 L121.2,94.4 L124.6,90.7 L128,87.3 L131.4,83.9 L134.8,80.8 L138.2,77.7 L141.6,74.8 L145,72.1 L148.4,69.5 L151.8,67 L155.2,64.6 L158.6,62.3 L162,60.2 L165.4,58.2 L168.8,56.3 L172.2,54.5 L175.6,52.8 L179,51.2 L182.4,49.7 L185.8,48.4 L189.2,47.1 L192.6,46 L196,44.9 L199.4,44 L202.8,43.2 L206.2,42.4 L209.6,41.8 L213,41.2 L216.4,40.8 L219.8,40.4 L223.2,40.2 L226.6,40 L230,40 L233.4,40 L236.8,40.2 L240.2,40.4 L243.6,40.8 L247,41.2 L250.4,41.8 L253.8,42.4 L257.2,43.2 L260.6,44 L264,44.9 L267.4,46 L270.8,47.1 L274.2,48.4 L277.6,49.7 L281,51.2 L284.4,52.8 L287.8,54.5 L291.2,56.3 L294.6,58.2 L298,60.2 L301.4,62.3 L304.8,64.6 L308.2,67 L311.6,69.5 L315,72.1 L318.4,74.8 L321.8,77.7 L325.2,80.8 L328.6,83.9 L332,87.3 L335.4,90.7 L338.8,94.4 L342.2,98.2 L345.6,102.2 L349,106.3 L352.4,110.7 L355.8,115.2 L359.2,120 L362.6,125 L366,130.3 L369.4,135.8 L372.8,141.6 L376.2,147.8 L379.6,154.3 L383,161.3 L386.4,168.8 L389.8,177 L393.2,186 L396.6,196.3 L400,210"/>
<circle class="f2" cx="230" cy="40" r="5"/>
<text class="f2" x="230" y="30" font-size="12" text-anchor="middle">fair coin: 1 bit</text>
<line class="cm dash" x1="366" y1="210" x2="366" y2="130.3"/>
<circle class="f3" cx="366" cy="130.3" r="5"/>
<text class="f3" x="376" y="122.3" font-size="12" text-anchor="start">p = 0.9: 0.47 bits</text>
<text class="ts" x="66" y="202">certain: 0</text>
<text class="ts tc" x="230" y="244">p = P(heads)</text>
<text class="ts" x="20" y="125" transform="rotate(-90 20 125)" text-anchor="middle">H(p) in bits</text>
</svg>
<figcaption>Figure 1. Binary entropy of a coin. It is 0 when the outcome is certain (p = 0 or 1), peaks at 1 bit for a fair coin, and is symmetric: p = 0.9 and p = 0.1 are equally predictable (0.47 bits).</figcaption>
</figure>

- **Fair coin:** $$H = -\tfrac12 \log_2 \tfrac12 - \tfrac12 \log_2 \tfrac12 = \tfrac12 + \tfrac12 = 1$$ bit.
- **Biased coin, $$p = 0.9$$:** $$H = -0.9 \log_2 0.9 - 0.1 \log_2 0.1$$ $$\approx 0.9 \cdot 0.152 + 0.1 \cdot 3.322$$ $$\approx 0.137 + 0.332 = 0.469$$ bits.

### The uniform distribution is the most uncertain
For $$K$$ outcomes, $$H(p) \le \log K$$, with equality only for the uniform distribution $$u(x) = 1/K$$. One line of proof uses the KL divergence from [[Cross-Entropy and KL Divergence]], which is never negative:

$$
0 \le \mathrm{KL}(p \,\Vert\, u) = \sum_x p(x) \log \frac{p(x)}{1/K} = \log K - H(p) .
$$

So the entropy of any distribution falls short of $$\log K$$ by exactly its KL divergence from uniform.

- **Fair die:** $$H = \log_2 6 \approx 2.585$$ bits ($$= \ln 6 \approx 1.792$$ nats).
- **A classifier's output** $$(0.7, 0.2, 0.1)$$ has entropy $$\approx 0.80$$ nats ($$1.16$$ bits), against a maximum of $$\ln 3 \approx 1.10$$ nats for 3 classes: fairly confident, not certain.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["A","B","C"],"logits":[-0.357,-1.609,-2.303],"temperature":1}'></div>
<figcaption>Try it: the logits are the logs of the classifier output above, so at T = 1 the bars read (0.7, 0.2, 0.1) with entropy about 0.80 nats (1.16 bits). Raise the temperature and the entropy climbs toward its maximum ln 3 ≈ 1.10 nats (1.58 bits), the uniform distribution; lower it toward 0 and the entropy drops to 0 as one outcome becomes certain.</figcaption>
</figure>

## Entropy is the length of the best code
The "average number of yes/no questions" reading is a theorem. Suppose you must send outcomes of $$X$$ as binary codewords, and no codeword may be the beginning of another (so a stream of them can be decoded without separators). Shannon's **source coding theorem** says:

- No such code has an average length below $$H(p)$$ bits.
- You can get within 1 bit of it (for example with a Huffman code), and arbitrarily close per symbol by coding long blocks of outcomes together.

The ideal codeword for $$x$$ has length $$-\log_2 p(x)$$: frequent outcomes get short codes, rare ones long codes (example below). So "surprise" and "code length" are the same number, and entropy is the average code length when the code is designed for the true distribution. Designing the code for the *wrong* distribution $$q$$ costs $$-\log_2 q(x)$$ bits per outcome instead; that average is the cross-entropy, and the extra cost is the KL divergence ([[Cross-Entropy and KL Divergence]]). This is also why a good language model is a good compressor: its loss in bits per token is the length of the code it would give the text.

**Example:** three outcomes with probabilities $$(\tfrac12, \tfrac14, \tfrac14)$$. $$H = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac14 \cdot 2 = 1.5$$ bits. A code that achieves this: A → `0`, B → `10`, C → `11`. Average length $$= 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bits — no code can do better on average.

## Joint and conditional entropy
For two variables, the **joint entropy** $$H(X, Y)$$ is just the entropy of the pair. The **conditional entropy** is the uncertainty left in $$Y$$ once you know $$X$$, averaged over the values of $$X$$:

$$
H(Y \mid X) = \sum_x p(x)\, H(Y \mid X = x) = \mathbb{E}\big[-\log p(Y \mid X)\big] .
$$

The product rule $$p(x, y) = p(x)\, p(y \mid x)$$ from [[Random Variables and Distributions]] turns into a sum under the log, $$-\log p(x, y) = -\log p(x) - \log p(y \mid x)$$. Taking expectations gives the **chain rule for entropy**:

$$
H(X, Y) = H(X) + H(Y \mid X) .
$$

"The uncertainty of both = the uncertainty of the first + what is left of the second." On average, knowing $$X$$ never increases the uncertainty about $$Y$$: $$H(Y \mid X) \le H(Y)$$, with equality only if they are independent. The gap $$H(Y) - H(Y \mid X)$$ is the **information gain**, which [[Decision Trees and Ensembles|decision trees]] maximize when they choose a split and which [[Mutual Information]] studies in its own right.

A worked example: take the joint table of weather $$W$$ and umbrella $$U$$ from [[Random Variables and Distributions]]: $$P(\text{rain}) = 0.30$$, $$P(\text{umbrella}) = 0.31$$, $$P(\text{rain} \mid \text{umbrella}) = 0.24/0.31 \approx 0.774$$, $$P(\text{rain} \mid \text{no umbrella}) = 0.06/0.69 \approx 0.087$$. In bits:

1. Before looking at umbrellas: $$H(W) = H_2(0.30) \approx 0.881$$ bits, where $$H_2$$ is the binary entropy above.
2. Seeing an umbrella: $$H_2(0.774) \approx 0.771$$ bits left. Seeing none: $$H_2(0.087) \approx 0.426$$ bits left.
3. Average: $$H(W \mid U) = 0.31 \cdot 0.771 + 0.69 \cdot 0.426 \approx 0.533$$ bits.
4. Information gain: $$0.881 - 0.533 \approx 0.348$$ bits. Umbrellas remove about 40% of the uncertainty about the weather.
5. Chain rule check: $$H(U) = H_2(0.31) \approx 0.893$$, and $$H(U) + H(W \mid U) \approx 1.426$$ bits, which is exactly the entropy of the four joint cells $$(0.24, 0.06, 0.07, 0.63)$$.

Figure 2 measures the ideas of this note on real text: the entropy of English letters, a code built for them, and how much of the uncertainty the preceding letters remove.

<figure class="nb-fig">
<img src="/assets/img/notebook/entropy-shakespeare-letters.png" alt="Three panels. a: bar chart of the probabilities of the 27 symbols (space and a to z) in Shakespeare's text, sorted: space about 0.20, e about 0.095, then t, o, a down to j, q, x, z near zero, with a dashed line at the uniform 1/27; text gives H = 4.08 bits against 4.75 for uniform. b: scatter of each symbol's Huffman codeword length against its surprise −log₂ p, close to the diagonal: space 2 bits, e 4 bits, j, q, x, z 10 bits; average length 4.13 bits against entropy 4.08. c: bits per character against the number of preceding characters k from 0 to 6; the in-sample conditional entropy falls steadily from 4.08 to 1.27, while the held-out cross-entropy falls to 2.20 at k = 4 and then rises again." loading="lazy">
<figcaption>Figure 2. Letter statistics of 1.06 million characters of Shakespeare, lowercased, with every run of non-letters collapsed to a single space (27 symbols). (a) Space (0.197) and e (0.095) dominate and z appears 5 times in 10,000 characters. The entropy is 4.08 bits, 0.67 bits below the uniform maximum log₂ 27 = 4.75. (b) A Huffman code built from these frequencies gives each symbol a codeword about as long as its surprise: 2 bits for space, 4 for e, 10 for z. Its average length, 4.13 bits, is within 0.05 bits of the entropy, as the source coding theorem allows. (c) Conditional entropy of the next character given the previous k. Counted on the whole text (blue) it falls from 4.08 bits to 1.27 at k = 6: knowing more never increases uncertainty. Part of that drop is memorization, because long contexts are seen only a few times. The honest version (orange) builds the model on the first 90% and measures cross-entropy on the last 10% (with add-0.05 smoothing). It is lowest at k = 4, 2.20 bits per character, and rises for longer contexts that were rarely or never seen.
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
