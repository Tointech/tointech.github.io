---
title: Entropy
updated: 2027-01-02
order: 1
tags: [information-theory]
---

> **Why it matters.** Entropy measures how uncertain a distribution is, that is, how surprised you are by the outcome on average. Several parts of machine learning are built on it: the loss that trains classifiers and language models, and the rule by which a decision tree chooses its next question.

**Builds on:** [[Random Variables and Distributions]] · [[Expectation and Variance]]<br>**Leads to:** [[Cross-Entropy and KL Divergence]] · [[Mutual Information]] · [[Decision Trees and Ensembles]] · [[Language Models]]
{: .nb-path}

## Measuring surprise in bits

**Surprise** can be measured. If an event was certain, seeing it tells you nothing (surprise 0). If it had probability 1/2, seeing it is like learning one yes/no answer, which is **1 bit**. Probability 1/4 is like two yes/no answers, or 2 bits, because $$1/4 = 1/2 \cdot 1/2$$. Each further halving of the probability adds one bit. So the surprise counts how many times you have to halve 1 to reach $$p$$, and that is a logarithm: an outcome of probability $$p$$ carries $$-\log_2 p$$ bits of surprise. For $$p = 1/4$$ this gives $$-\log_2 (1/4) = 2$$.

**Entropy is the average surprise.** No coin is harder to predict than a fair one: both sides have a surprise of 1 bit, so the average is 1 bit per flip. Take a coin that lands heads 90% of the time. Heads has a surprise of only 0.15 bits and tails one of 3.32 bits, but tails is rare. The average is $$0.9 \cdot 0.15 + 0.1 \cdot 3.32 \approx 0.47$$ bits. A coin with heads on both sides has entropy 0.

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

Entropy also has a second meaning: it is the smallest average number of yes/no questions per outcome that you need to find out what happened. For a single flip of the 90% coin you still need one question. But you can ask about several flips at once. Take two flips and ask first "were both heads?". In $$0.9 \cdot 0.9 = 81\%$$ of cases the answer is yes, and one question was enough for two flips. With longer and longer runs of flips, the average comes down to about 0.47 questions per flip (see [the length of the best code](#entropy-is-the-length-of-the-best-code)).

## Why surprise is a logarithm

Why $$-\log p$$ and not, say, $$1/p$$ or $$1 - p$$? Write down what a measure of surprise $$s(p)$$ should do:

1. A certain event is no surprise: $$s(1) = 0$$.
2. Rarer events are more surprising: $$s$$ decreases as $$p$$ grows.
3. **Surprises of independent events add.** Seeing a fair coin land heads *and* a fair die show 6 has probability $$\tfrac12 \cdot \tfrac16$$, and it should be exactly as surprising as seeing one and then the other: $$s(pq) = s(p) + s(q)$$.

With $$1 - p$$, the third rule fails: the coin gives $$1 - \tfrac12 = 0.5$$, the die $$1 - \tfrac16 \approx 0.83$$, together 1.33, but both at once give only $$1 - \tfrac1{12} \approx 0.92$$. Logarithms do satisfy it, because $$\log(pq) = \log p + \log q$$. One can prove that the only continuous functions with all three properties are $$s(p) = -c \log p$$ for some $$c > 0$$. Choosing $$c$$ is the same as choosing the base of the logarithm, because $$\log_2 p = \ln p / \ln 2$$: another base only multiplies the result by a constant. So the base sets the unit. With base 2 the unit is the **bit**, and bits count yes/no questions. For example, with 8 equally likely outcomes, each has $$p = 1/8$$ and surprise $$\log_2 8 = 3$$ bits. And you need 3 yes/no questions to find the right one: each question rules out half of the outcomes, from 8 to 4 to 2 to 1.

## Entropy is the average surprise

For a discrete random variable with distribution $$p$$, the entropy is the expected surprise:

$$
H(p) = -\sum_x p(x) \log p(x) = \mathbb{E}_{x \sim p}\big[ -\log p(x) \big].
$$

- With $$\log_2$$ the unit is **bits**; with the natural log it is **nats** ($$1 \text{ bit} = \ln 2 \approx 0.693$$ nats). The loss functions in ML libraries such as PyTorch use nats; information-theory books often use bits. In this note, $$\log$$ without a base means that either unit is possible. Divide nats by $$\ln 2$$ to get bits.

- An impossible outcome has $$p = 0$$, and $$\log 0$$ is not defined. We set $$0 \log 0 = 0$$, so that it contributes nothing. This fits, because $$p \log p \to 0$$ as $$p \to 0$$.
- $$H(p) \ge 0$$, with equality only when one outcome is certain. Reason: every $$p(x) \le 1$$, so every surprise $$-\log p(x) \ge 0$$, and the average of non-negative numbers is non-negative.
- For independent variables, entropies add: $$H(X, Y) = H(X) + H(Y)$$. Reason: $$-\log p(x)p(y) = -\log p(x) - \log p(y)$$; take expectations of both sides and use linearity.

Entropy uses only the probabilities, not what the outcomes are. A fair coin with the values 0 and 1 and one with the values 0 and 1,000 both have entropy 1 bit, although their variances are very different.

For a continuous variable, $$p(x)$$ is a density and the sum becomes an integral, called the *differential* entropy $$h(p) = -\int p \log p\, dx$$. It does not count yes/no questions. For example, the uniform density on an interval of length 1/2 is 2 everywhere, so $$h = -\log_2 2 = -1$$, a negative number. Measure the same quantity in other units, so that the interval has length 1, and $$h$$ becomes 0. It is still useful for comparing densities in the same units. For example, the [[Gaussian Distribution]] has the largest differential entropy of all densities with a given variance.

### The entropy of a coin flip

For a coin with $$P(\text{heads}) = p$$, the **binary entropy** is

$$
H(p) = -p \log_2 p - (1 - p) \log_2 (1 - p).
$$

This is the curve on the right of the figure above.

- **Fair coin:** $$H = -\tfrac12 \log_2 \tfrac12 - \tfrac12 \log_2 \tfrac12 = \tfrac12 + \tfrac12 = 1$$ bit.
- **Biased coin, $$p = 0.9$$:** $$H = -0.9 \log_2 0.9 - 0.1 \log_2 0.1$$ $$\approx 0.9 \cdot 0.152 + 0.1 \cdot 3.322$$ $$\approx 0.137 + 0.332 = 0.469$$ bits.

### The uniform distribution is the most uncertain

For $$K$$ outcomes, $$H(p) \le \log K$$, with equality only for the uniform distribution $$u(x) = 1/K$$, where all outcomes are equally likely. There every outcome has the same surprise $$\log K$$, so this is also the average.

- **Fair die:** $$H = \log_2 6 \approx 2.585$$ bits ($$= \ln 6 \approx 1.792$$ nats).
- **A classifier's output** $$(0.7, 0.2, 0.1)$$ for three classes has entropy $$0.7 \cdot 0.357 + 0.2 \cdot 1.609 + 0.1 \cdot 2.303 \approx 0.80$$ nats ($$1.16$$ bits), where $$0.357 = -\ln 0.7$$ and so on. The maximum for 3 classes is $$\ln 3 \approx 1.10$$ nats, and a classifier that is certain has 0.

<figure class="nb-fig">
<div class="nb-widget" data-widget="softmax" data-config='{"labels":["A","B","C"],"logits":[-0.357,-1.609,-2.303],"temperature":1}'></div>
<figcaption>Try it: a classifier first computes one score per class, called a logit, and a function called softmax turns the scores into probabilities. The temperature T divides the scores before that. At T = 1 the bars show the output above, (0.7, 0.2, 0.1), with entropy about 0.80 nats (1.16 bits). Raise the temperature and the entropy climbs toward its maximum ln 3 ≈ 1.10 nats (1.58 bits), the uniform distribution; lower it toward 0 and the entropy drops to 0 as one outcome becomes certain.</figcaption>
</figure>

**Why nothing beats the uniform distribution.** This part uses the KL divergence, which is taught in the next note, [[Cross-Entropy and KL Divergence]]. It measures how far one distribution is from another: it is 0 when they are equal and never negative. Measure how far $$p$$ is from the uniform distribution $$u$$. Dividing by $$1/K$$ is multiplying by $$K$$, so the log of the ratio is $$\log p(x) + \log K$$. The average of $$\log K$$ is $$\log K$$, and the average of $$\log p(x)$$ is $$-H(p)$$:

$$
0 \le \mathrm{KL}(p \,\Vert\, u) = \sum_x p(x) \log \frac{p(x)}{1/K} = \log K - H(p) .
$$

Since the left side is never negative, $$H(p)$$ cannot be larger than $$\log K$$. The difference between the two is exactly the KL divergence from the uniform distribution. For the classifier above, it is $$1.10 - 0.80 = 0.30$$ nats.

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

**Why not use even shorter words?** With B → `1` and C → `01`, the message `01` could mean C, or A followed by B. To avoid this, no codeword may be the beginning of another. Such a code is called a **prefix code**. With it, you can read a long row of 0s and 1s from left to right and always know where one codeword ends.

For codes that obey this rule, Shannon's **source coding theorem** says:

- No such code has an average length below $$H(p)$$ bits.
- There is always a code whose average length is less than $$H(p) + 1$$ bits. The **Huffman code**, a standard method to build the best prefix code, reaches this.
- If you give codewords to long blocks of outcomes instead of single ones, the average length per outcome comes as close to $$H(p)$$ as you like, because the extra bit is then shared by the whole block.

For example, take the 90% coin from above, with entropy 0.47 bits. Coding each flip alone costs 1 bit per flip. Now code two flips at once: both heads → `0` (probability 0.81), heads then tails → `10` (0.09), tails then heads → `110` (0.09), both tails → `111` (0.01). The average is $$0.81 \cdot 1 + 0.09 \cdot 2 + 0.09 \cdot 3 + 0.01 \cdot 3 = 1.29$$ bits for two flips, or about 0.65 bits per flip. Longer blocks come closer to 0.47.

So entropy is the average length of the best possible code. This is also what the "average number of yes/no questions" reading means: each 0 or 1 in a codeword answers one question.

The ideal codeword for $$x$$ has length $$-\log_2 p(x)$$: frequent outcomes get short codes, rare ones long codes.

**A code for the wrong distribution.** If you design the code for a *wrong* distribution $$q$$, outcome $$x$$ costs $$-\log_2 q(x)$$ bits instead. The average of that cost is the cross-entropy, and the extra cost is the KL divergence; both are the subject of [[Cross-Entropy and KL Divergence]]. A language model that predicts the next word piece (token) with probabilities $$q$$ can be used to compress text in this way. Its loss in bits per token is the average code length, so a model with a lower loss also compresses the text to a smaller size.

## Joint and conditional entropy

**A small game.** Flip a fair coin and call the result $$X$$. If it is heads, flip a second fair coin and let $$Y$$ be its result. If it is tails, skip the second flip and set $$Y$$ to heads. You are told $$X$$. How uncertain are you still about $$Y$$?

- If $$X$$ is heads, $$Y$$ is a fair coin: 1 bit.
- If $$X$$ is tails, $$Y$$ is certain: 0 bits.

Each case happens half the time, so on average $$0.5 \cdot 1 + 0.5 \cdot 0 = 0.5$$ bits are left. This average is the **conditional entropy**: the uncertainty left in $$Y$$ once you know $$X$$, averaged over the values of $$X$$. In the formula, $$H(Y \mid X = x)$$ is the entropy of $$Y$$ for one particular value $$x$$, here 1 or 0 bits, and $$p(x)$$ is how often this value occurs, here 0.5:

$$
H(Y \mid X) = \sum_x p(x)\, H(Y \mid X = x) = \mathbb{E}\big[-\log p(Y \mid X)\big] .
$$

The **joint entropy** $$H(X, Y)$$ is the entropy of the pair $$(X, Y)$$. In the game the pair has three possible outcomes: heads and heads ($$\tfrac14$$), heads and tails ($$\tfrac14$$), tails and heads ($$\tfrac12$$). These are the probabilities of the three letters above, so $$H(X, Y) = 1.5$$ bits. That is the 1 bit of the first coin plus the 0.5 bits left in $$Y$$. This always holds, and it is called the **chain rule for entropy**:

$$
H(X, Y) = H(X) + H(Y \mid X) .
$$

"The uncertainty of both = the uncertainty of the first + what is left of the second." The reason is the product rule $$p(x, y) = p(x)\, p(y \mid x)$$ from [[Random Variables and Distributions]]. Under the log it turns into a sum, $$-\log p(x, y) = -\log p(x) - \log p(y \mid x)$$, and taking expectations of both sides gives the chain rule.

On average, knowing $$X$$ never increases the uncertainty about $$Y$$: $$H(Y \mid X) \le H(Y)$$, with equality only if they are independent. In the game, $$Y$$ is heads with probability $$0.5 \cdot 0.5 + 0.5 \cdot 1 = 0.75$$. So before you know $$X$$, $$H(Y) = -0.75 \log_2 0.75 - 0.25 \log_2 0.25 \approx 0.811$$ bits, and $$0.5$$ bits after.

The gap $$H(Y) - H(Y \mid X)$$, here $$0.311$$ bits, is the **information gain**: how much you learn about $$Y$$, on average, from seeing $$X$$. A [[Decision Trees and Ensembles|decision tree]] sorts examples by asking one question after another, and it chooses the question with the largest information gain about the answer it wants to predict. [[Mutual Information]] is a whole note about this quantity.

For example, suppose it rains on 30% of days, and people mostly carry umbrellas when it rains. Then seeing whether people carry umbrellas removes about 40% of the uncertainty about the weather, measured in bits.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: how do you get this 40%?</summary>

A worked example: take the joint table of weather $$W$$ and umbrella $$U$$ from [[Random Variables and Distributions]]. Of all days, a share of 0.24 has rain and umbrellas, 0.06 rain and no umbrellas, 0.07 umbrellas without rain, and 0.63 neither. Adding up gives $$P(\text{rain}) = 0.30$$, $$P(\text{umbrella}) = 0.31$$, $$P(\text{rain} \mid \text{umbrella}) = 0.24/0.31 \approx 0.774$$, $$P(\text{rain} \mid \text{no umbrella}) = 0.06/0.69 \approx 0.087$$. In bits:

1. Before looking at umbrellas: $$H(W) = H_2(0.30) \approx 0.881$$ bits, where $$H_2$$ is the binary entropy above.
2. Seeing an umbrella: $$H_2(0.774) \approx 0.771$$ bits left. Seeing none: $$H_2(0.087) \approx 0.426$$ bits left.
3. Average: $$H(W \mid U) = 0.31 \cdot 0.771 + 0.69 \cdot 0.426 \approx 0.533$$ bits.
4. Information gain: $$0.881 - 0.533 \approx 0.348$$ bits. That is $$0.348/0.881 \approx 40\%$$ of the uncertainty about the weather.
5. Chain rule check: $$H(U) = H_2(0.31) \approx 0.893$$, and $$H(U) + H(W \mid U) \approx 1.426$$ bits, which is exactly the entropy of the four joint cells $$(0.24, 0.06, 0.07, 0.63)$$.

</details>

Figure 1 measures the ideas of this note on real text: the entropy of English letters, a code built for them, and how much of the uncertainty the preceding letters remove.

<figure class="nb-fig">
<img src="/assets/img/notebook/entropy-shakespeare-letters.png" alt="Three panels. a: bar chart of the probabilities of the 27 symbols (space and a to z) in Shakespeare's text, sorted: space about 0.20, e about 0.095, then t, o, a down to j, q, x, z near zero, with a dashed line at the uniform 1/27; text gives H = 4.08 bits against 4.75 for uniform. b: scatter of each symbol's Huffman codeword length against its surprise −log₂ p, close to the diagonal: space 2 bits, e 4 bits, j, q, x, z 10 bits; average length 4.13 bits against entropy 4.08. c: bits per character against the number of preceding characters k from 0 to 6; the in-sample conditional entropy falls steadily from 4.08 to 1.27, while the held-out cross-entropy falls to 2.20 at k = 4 and then rises again." loading="lazy">
<figcaption>Figure 1. Letters in 1.06 million characters of Shakespeare. (a) Some letters are far more common than others, so the entropy is 4.08 bits, below the log₂ 27 = 4.75 bits of 27 equally likely symbols (26 letters and the space). (b) A code built for these letters gives each one a codeword about as long as its surprise. (c) The more previous letters you know, the less uncertain the next one is (blue, counted on the whole text). The orange line uses these counts to predict text that was not counted, and it stops improving after four letters. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Shakespeare's plays (public domain), as compiled in Karpathy's tiny-shakespeare (char-rnn, MIT licence). Figure drawn for this notebook.</span></figcaption>
</figure>

## Entropy across ML

- [[Cross-Entropy and KL Divergence]]: cross-entropy is the average surprise when you *expect* one distribution but the data come from another. It is never smaller than the entropy of the data.
- [[Decision Trees and Ensembles]]: a tree chooses each split of the data so that the entropy of the labels drops as much as possible. This drop is the information gain.
- [[Language Models]]: the loss per token is measured in nats (or bits); with the loss in nats, the **perplexity** $$e^{\text{loss}}$$ says among how many equally likely tokens the model would be just as uncertain.
- [[Policy Gradients]] train a program that chooses its actions at random, with probabilities called a policy. Often the entropy of these probabilities is added to its reward (an entropy bonus), so that it does not settle on one action too early and keeps trying others.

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

Yes; only the average $$H(Y \mid X)$$ is guaranteed to be at most $$H(Y)$$. If it rains on 10% of days, $$H(Y) = H_2(0.1) \approx 0.47$$ bits, but if a dark sky raises the chance of rain to 50%, then $$H(Y \mid X = \text{dark}) = 1$$ bit. On the other days the uncertainty must be lower, so that the average does not exceed 0.47 bits.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A language model has a validation loss of 2.0 nats per token. How many equally likely choices per token is that equivalent to?</summary>

The perplexity is $$e^{2.0} \approx 7.4$$: on average the model is as uncertain as if it were choosing among about 7 equally likely tokens. (For $$K$$ equally likely tokens the loss is $$\ln K$$, and $$\ln 7.4 \approx 2.0$$.) In bits the same loss is $$2.0/\ln 2 \approx 2.9$$ bits per token.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory) — self-information, Shannon entropy, KL divergence.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), section on entropy.
- [Deep Learning: Foundations and Concepts (Bishop & Bishop)](https://www.bishopbook.com/): chapter 2 (Probabilities), the section on information theory.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Letter statistics of 1.06 million characters of Shakespeare, lowercased, with every run of non-letters collapsed to a single space (27 symbols).

(a) Space (0.197) and e (0.095) dominate and z appears 5 times in 10,000 characters. The entropy is 4.08 bits, 0.67 bits below the uniform maximum log₂ 27 = 4.75.

(b) A Huffman code built from these frequencies gives each symbol a codeword about as long as its surprise: 2 bits for space, 4 for e, 10 for z. Its average length, 4.13 bits, is within 0.05 bits of the entropy, as the source coding theorem allows.

(c) Conditional entropy of the next character given the previous k. Counted on the whole text (blue) it falls from 4.08 bits to 1.27 at k = 6: knowing more never increases uncertainty. Part of that drop is memorization, because long contexts are seen only a few times. A fairer measurement (orange) builds the model on the first 90% of the text and measures its average surprise (the cross-entropy) on the last 10%. It adds 0.05 to every count, so that a combination that was never seen does not get probability 0. It is lowest at k = 4, 2.20 bits per character, and rises for longer contexts that were rarely or never seen.

</div>
