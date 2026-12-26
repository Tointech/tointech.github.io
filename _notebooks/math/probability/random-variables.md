---
title: Random Variables and Distributions
status: seed
updated: 2026-12-25
order: 1
tags: [probability]
aliases: [Random Variable, Probability Distribution]
---
> **Why it matters.** Data are noisy, labels are uncertain, and many models (classifiers, language models, generative models) do not output one answer — they output a probability distribution over answers. Random variables and distributions are the language for all of that.

**Builds on:** [[Derivatives]] (a density is the derivative of the CDF) · [[Vectors]] (random vectors)<br>**Leads to:** [[Expectation and Variance]] · [[Bayes' Theorem]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]
{: .nb-path}

## A number decided by chance
A **random variable** is a number whose value depends on chance: the sum of two dice, tomorrow's temperature, the next token a language model emits (as an index into the vocabulary). Formally it is a function from outcomes to numbers: the sum of two dice maps the outcome (3, 4) to 7. Before the experiment you do not know the value, but you know how likely each value is. That "how likely" table or curve is the **distribution**.

There are two flavours:

- **Discrete** (countable values: dice, classes, tokens): each value has a probability, and the bars add up to 1.
- **Continuous** (real numbers: height, a weight in a network): any single exact value has probability 0; probability lives in **intervals**, as an area under a density curve.

## Discrete variables: probability mass
A probability mass function (PMF) $$p(x) = P(X = x)$$ with

$$
p(x) \ge 0, \qquad \sum_x p(x) = 1 .
$$

<figure class="nb-fig">
<svg viewBox="0 0 600 245" width="600" role="img" aria-label="Left: bar chart of the sum of two dice. Right: exponential density with shaded area between 0.5 and 1.5">
<line class="ax" x1="30" y1="200" x2="260" y2="200"/>
<rect class="f1" x="34" y="175" width="16" height="25"/>
<text class="ts tc" x="42" y="214">2</text>
<rect class="f1" x="54" y="150" width="16" height="50"/>
<text class="ts tc" x="62" y="214">3</text>
<rect class="f1" x="74" y="125" width="16" height="75"/>
<text class="ts tc" x="82" y="214">4</text>
<rect class="f1" x="94" y="100" width="16" height="100"/>
<text class="ts tc" x="102" y="214">5</text>
<rect class="f1" x="114" y="75" width="16" height="125"/>
<text class="ts tc" x="122" y="214">6</text>
<rect class="f2" x="134" y="50" width="16" height="150"/>
<text class="ts tc" x="142" y="214">7</text>
<rect class="f1" x="154" y="75" width="16" height="125"/>
<text class="ts tc" x="162" y="214">8</text>
<rect class="f1" x="174" y="100" width="16" height="100"/>
<text class="ts tc" x="182" y="214">9</text>
<rect class="f1" x="194" y="125" width="16" height="75"/>
<text class="ts tc" x="202" y="214">10</text>
<rect class="f1" x="214" y="150" width="16" height="50"/>
<text class="ts tc" x="222" y="214">11</text>
<rect class="f1" x="234" y="175" width="16" height="25"/>
<text class="ts tc" x="242" y="214">12</text>
<text class="ts tc" x="142" y="234">sum of two dice</text>
<text class="ts tc" x="142" y="42">6/36</text>
<text class="ts tc" x="34" y="169">1/36</text>
<text class="tb" x="30" y="22">PMF: probability per value</text>
<line class="ax" x1="320" y1="200" x2="592" y2="200"/>
<line class="ax" x1="320" y1="200" x2="320" y2="35"/>
<path class="fm cm thin" d="M360,200 L360,109 L362.8,112.1 L365.5,115.1 L368.3,118 L371,120.7 L373.8,123.4 L376.6,126 L379.3,128.5 L382.1,131 L384.8,133.3 L387.6,135.6 L390.3,137.7 L393.1,139.8 L395.9,141.9 L398.6,143.9 L401.4,145.8 L404.1,147.6 L406.9,149.4 L409.7,151.1 L412.4,152.7 L415.2,154.4 L417.9,155.9 L420.7,157.4 L423.4,158.8 L426.2,160.2 L429,161.6 L431.7,162.9 L434.5,164.1 L437.2,165.4 L440,166.5 L440,200 Z"/>
<path class="c1 thick" d="M320,50 L324.5,58.2 L328.9,65.9 L333.4,73.2 L337.9,80.1 L342.4,86.6 L346.8,92.8 L351.3,98.6 L355.8,104.1 L360.3,109.3 L364.7,114.3 L369.2,118.9 L373.7,123.3 L378.2,127.5 L382.6,131.4 L387.1,135.2 L391.6,138.7 L396.1,142 L400.5,145.2 L405,148.2 L409.5,151 L414,153.7 L418.4,156.2 L422.9,158.6 L427.4,160.8 L431.9,162.9 L436.3,165 L440.8,166.9 L445.3,168.7 L449.8,170.4 L454.2,172 L458.7,173.5 L463.2,175 L467.7,176.3 L472.1,177.6 L476.6,178.8 L481.1,180 L485.6,181.1 L490,182.1 L494.5,183.1 L499,184 L503.5,184.9 L507.9,185.7 L512.4,186.5 L516.9,187.2 L521.4,187.9 L525.8,188.6 L530.3,189.2 L534.8,189.8 L539.3,190.3 L543.7,190.8 L548.2,191.3 L552.7,191.8 L557.2,192.3 L561.6,192.7 L566.1,193.1 L570.6,193.5 L575.1,193.8 L579.5,194.1 L584,194.5"/>
<text class="ts tc" x="320" y="214">0</text>
<text class="ts tc" x="400" y="214">1</text>
<text class="ts tc" x="480" y="214">2</text>
<text class="ts tc" x="560" y="214">3</text>
<text class="ts tc" x="312" y="54">1</text>
<text class="tb tc" x="400" y="173">0.38</text>
<text class="f1" x="372" y="105" font-size="13" text-anchor="start">p(x) = e⁻ˣ</text>
<text class="tb" x="320" y="22">PDF: probability = area</text>
</svg>
<figcaption>Figure 1. Left: the PMF of the sum of two fair dice — 7 is most likely (6 of 36 outcomes). Right: the exponential density p(x) = e⁻ˣ; the probability that X lands between 0.5 and 1.5 is the shaded area, ≈ 0.38.</figcaption>
</figure>

**Two dice.** Let $$S$$ be the sum of two fair dice. There are $$36$$ equally likely outcomes.

1. $$P(S = 7)$$: the pairs (1,6), (2,5), (3,4), (4,3), (5,2), (6,1) — $$6/36 = 1/6$$.
2. Cumulative: $$P(S \le 4) = P(2) + P(3) + P(4) = (1 + 2 + 3)/36 = 6/36 = 1/6$$.

## Continuous variables: probability density
A probability density function (PDF) $$p(x) \ge 0$$ with $$\int p(x)\,dx = 1$$, and

$$
P(a \le X \le b) = \int_a^b p(x)\, dx .
$$

A density is probability *per unit* of $$x$$: for a tiny width $$\Delta x$$, $$P(x \le X \le x + \Delta x) \approx p(x)\,\Delta x$$. So a density can be larger than 1 (if the width is small enough, the product is still below 1), and a single point, with width 0, gets probability 0. Only areas are probabilities.

Figure 2 builds a density as the limit of a PMF. Chop a waiting time into 5-minute bins and each bin gets a probability mass; halve the bins and every bar roughly halves. Dividing each mass by its bin width keeps the heights stable, and in the limit they trace a smooth curve whose area over an interval is the probability of that interval.

<figure class="nb-fig">
<img src="/assets/img/notebook/random-variables-discrete-to-continuous.png" alt="Three panels about a bus arriving t minutes after 2:00 pm, t from 0 to 30. a: a bar chart of probability mass in 5-minute bins, 0.13, 0.32, 0.27, 0.15, 0.07 and 0.03, with the bin from 15 to 20 in orange. b: the same with 2.5-minute bins on the same scale, the bars about half as tall, with the two bins from 15 to 20 in orange, marked 0.09 + 0.06 = 0.15. c: each mass divided by its bin width, as grey steps for the 5-minute bins and blue steps for the 2.5-minute bins; both follow a smooth black density curve that peaks near t = 8 at about 0.068 per minute, and the area under the curve between 15 and 20 is orange and marked 0.15." loading="lazy">
<figcaption>Figure 2. From mass to density for the arrival time T of a bus, an invented distribution with density p(t) = t² e<sup>−t/4</sup>/128. (a, b) Probability mass in 5-minute and 2.5-minute bins, on the same scale. The orange bars cover the same interval, 15 to 20 minutes, and their total stays at 0.15 even though each bar shrinks. (The bars add up to 0.98; the other 0.02 lies beyond 30 minutes.) (c) The same masses divided by their bin width no longer shrink: each step of the 5-minute bins (grey) is the average of the two 2.5-minute steps (blue) over the same interval. As the width goes to zero they become the density (black), in probability per minute, and P(15 ≤ T ≤ 20) is the orange area under it, again 0.15.
<span class="nb-credit">Figure drawn for this notebook (computed), after the bus example in Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/continuous/">Probability for Computer Scientists</a>, "Continuous Distribution".</span></figcaption>
</figure>

**Example: the exponential.** With $$p(x) = e^{-x}$$ for $$x \ge 0$$:

$$
P(0.5 \le X \le 1.5) = \int_{0.5}^{1.5} e^{-x}\,dx = e^{-0.5} - e^{-1.5} \approx 0.6065 - 0.2231 = 0.3834 .
$$

And $$p(0) = 1$$ while $$P(X = 0) = 0$$: density is not probability. (A Gaussian with $$\sigma = 0.1$$ even has peak density about 4; that is fine.)

**CDF.** For both kinds, $$F(x) = P(X \le x)$$ rises from 0 to 1. For continuous variables $$p(x) = F'(x)$$ — the density is the slope of the CDF.

## Several variables: joint, marginal, conditional
A **joint distribution** $$p(x, y)$$ gives the probability of each *combination* of values. A small table makes everything concrete. Let $$W$$ be the weather and $$U$$ whether a person carries an umbrella:

|  | umbrella | no umbrella | row total |
|---|---|---|---|
| rain | 0.24 | 0.06 | 0.30 |
| sun | 0.07 | 0.63 | 0.70 |
| column total | 0.31 | 0.69 | 1.00 |

Three operations come out of this one table.

- **Marginal** (sum out what you don't care about): $$p(x) = \sum_y p(x, y)$$. The row totals are the distribution of the weather alone, $$P(\text{rain}) = 0.24 + 0.06 = 0.30$$. They sit in the *margins* of the table, hence the name.
- **Conditional** (zoom in, then renormalize): $$p(y \mid x) = p(x, y) / p(x)$$, and the other way round $$p(x \mid y) = p(x, y) / p(y)$$. To get $$P(\text{rain} \mid \text{umbrella})$$, keep only the umbrella column (total 0.31) and rescale it so it sums to 1: $$0.24 / 0.31 \approx 0.77$$. Dividing by $$p(y)$$, here $$P(\text{umbrella}) = 0.31$$, is exactly that rescaling; without it the column would sum to 0.31, not 1.
- **Independence:** $$p(x, y) = p(x)\,p(y)$$ for every cell, i.e. conditioning on $$x$$ does not change the distribution of $$y$$. Here $$P(\text{rain})\,P(\text{umbrella}) = 0.30 \cdot 0.31 = 0.093$$, far from the actual 0.24, so weather and umbrellas are dependent. Independence is a strong assumption: naive Bayes and i.i.d. training data rely on it, and real data (time series, duplicated examples) often violate it.

Note that $$P(\text{rain} \mid \text{umbrella}) \approx 0.77$$ is not $$P(\text{umbrella} \mid \text{rain}) = 0.24 / 0.30 = 0.80$$. Turning one conditional into the other is the job of [[Bayes' Theorem]].

**The dice again.** Conditioning and independence for the sum $$S$$ of two dice and the first die $$D_1$$:

1. Conditional: given the first die shows 3, $$S = 7$$ needs the second to be 4, so $$P(S = 7 \mid D_1 = 3) = 1/6$$ — the same as $$P(S = 7)$$. Knowing one die does not change the chance of a 7.
2. But $$P(S = 12 \mid D_1 = 3) = 0$$, while $$P(S = 12) = 1/36$$: $$S$$ and $$D_1$$ are **not** independent.

For continuous variables, replace sums by integrals: $$p(x) = \int p(x, y)\,dy$$.

## The product rule and the chain rule
Multiply the definition of the conditional by $$p(x)$$ and you get the **product rule**: a joint is a marginal times a conditional,

$$
p(x, y) = p(x)\, p(y \mid x) .
$$

Apply it again and again to a sequence $$x_1, \dots, x_T$$ (each time peel off the last variable) and you get the **chain rule of probability**:

$$
p(x_1, \dots, x_T) = p(x_1)\, p(x_2 \mid x_1)\, p(x_3 \mid x_1, x_2) \cdots = \prod_{t=1}^{T} p(x_t \mid x_1, \dots, x_{t-1}) .
$$

This is exact: no independence is assumed. It is the blueprint of every autoregressive [[Language Models|language model]]. A joint table over just 3 tokens from a 50,000-word vocabulary would need $$50{,}000^3 \approx 1.25 \times 10^{14}$$ entries. Instead, one network predicts "the next token given the previous ones", and the chain rule multiplies those predictions into a probability for the whole text. Independence assumptions are what you add on top when you want something simpler: if the tokens were independent, every factor would shrink to $$p(x_t)$$ and the model would ignore context entirely.

## Distributions as model outputs
Common named distributions: **Bernoulli** (one coin flip, parameter $$p$$), **categorical** (one roll of a $$K$$-sided die — a classifier's output), **uniform**, **exponential** ($$p(x) = \lambda e^{-\lambda x}$$), and the [[Gaussian Distribution|Gaussian]].

They are the building blocks of ML models:

- [[Logistic Regression]] outputs a Bernoulli distribution over two classes; [[Softmax]] outputs a categorical distribution over $$K$$ classes.
- [[Language Models]] are conditional distributions $$p(\text{next token} \mid \text{previous tokens})$$, and generating text is sampling from them.
- [[Bayes' Theorem]] is the conditional-probability rule above, turned around.
- [[Maximum Likelihood Estimation]] picks the parameters of a distribution that make the observed data most probable.
- [[Gaussian Mixture Models and EM]] and [[Diffusion Models]] describe data with mixtures and chains of simple distributions.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Two fair dice are rolled. What is the probability that their sum is at least 10?</summary>

Sum 10 has 3 outcomes, (4,6), (5,5), (6,4); sum 11 has 2; sum 12 has 1. So $$P(S \ge 10) = (3 + 2 + 1)/36 = 6/36 = 1/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ is uniform on $$[0, 0.25]$$. What is its density, is a density above 1 allowed, and what is $$P(X = 0.1)$$?</summary>

The density is $$1/0.25 = 4$$ on the interval, so that the area is $$4 \cdot 0.25 = 1$$. That is allowed: a density is probability per unit of $$x$$, and only areas must stay at most 1. $$P(X = 0.1) = 0$$, since a single point has width 0; $$P(0.1 \le X \le 0.2) = 4 \cdot 0.1 = 0.4$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Binary $$X, Y$$ have $$p(0, 0) = 0.1$$, $$p(0, 1) = 0.3$$, $$p(1, 0) = 0.2$$ and $$p(1, 1) = 0.4$$. Find $$P(Y = 1)$$ and $$P(Y = 1 \mid X = 0)$$. Are $$X$$ and $$Y$$ independent?</summary>

Marginal: $$P(Y = 1) = 0.3 + 0.4 = 0.7$$. Conditional: keep the $$X = 0$$ row (total 0.4) and renormalize, $$0.3/0.4 = 0.75$$. Since $$0.75 \ne 0.7$$ (equivalently $$P(X = 0)\,P(Y = 1) = 0.28 \ne 0.3$$), they are dependent, if only slightly.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same table. Someone says "$$P(Y = 1 \mid X = 0) = 0.75$$, so $$P(X = 0 \mid Y = 1) = 0.75$$ too." Right?</summary>

No. $$P(X = 0 \mid Y = 1) = p(0, 1)/P(Y = 1) = 0.3/0.7 \approx 0.43$$. The two conditionals share the joint probability on top but divide by different marginals; turning one into the other is the job of [[Bayes' Theorem]].

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A language model gives $$p(x_1) = 0.5$$, $$p(x_2 \mid x_1) = 0.2$$ and $$p(x_3 \mid x_1, x_2) = 0.1$$. What probability does it assign to the three-token text, and did that calculation assume the tokens are independent?</summary>

By the chain rule, $$0.5 \cdot 0.2 \cdot 0.1 = 0.01$$. No independence was assumed: each factor conditions on everything before it, and the product rule makes the factorization exact (see [The product rule and the chain rule](#the-product-rule-and-the-chain-rule)).

</details>

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on random variables, probability mass functions, continuous distributions and joint distributions.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6 (Probability and Distributions), sections on discrete and continuous probabilities and on sum rule, product rule and Bayes.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, sections 3.2–3.9 (random variables through common distributions).
- [CS229](https://cs229.stanford.edu/section/cs229-prob.pdf): the probability theory review handout that accompanies the lecture notes.
