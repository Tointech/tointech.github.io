---
title: Random Variables and Distributions
status: leaf
updated: 2026-12-05
order: 1
tags: [probability]
aliases: [Random Variable, Probability Distribution]
---
> **Why it matters.** Data are noisy, labels are uncertain, and many models (classifiers, language models, generative models) do not output one answer — they output a probability distribution over answers. Random variables and distributions are the language for all of that.

**Builds on:** [[Derivatives]] (a density is the derivative of the CDF) · [[Vectors]] (random vectors)<br>**Leads to:** [[Expectation and Variance]] · [[Bayes' Theorem]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]]
{: .nb-path}

## Intuition
A **random variable** is a number whose value depends on chance: the sum of two dice, tomorrow's temperature, the next token a language model emits (as an index into the vocabulary). Before the experiment you do not know the value, but you know how likely each value is. That "how likely" table or curve is the **distribution**.

There are two flavours:

- **Discrete** (countable values: dice, classes, tokens): each value has a probability, and the bars add up to 1.
- **Continuous** (real numbers: height, a weight in a network): any single exact value has probability 0; probability lives in **intervals**, as an area under a density curve.

## The idea
**Discrete.** A probability mass function (PMF) $$p(x) = P(X = x)$$ with

$$
p(x) \ge 0, \qquad \sum_x p(x) = 1 .
$$

**Continuous.** A probability density function (PDF) $$p(x) \ge 0$$ with $$\int p(x)\,dx = 1$$, and

$$
P(a \le X \le b) = \int_a^b p(x)\, dx .
$$

A density can be larger than 1 (it is probability *per unit* of $$x$$); only areas are probabilities.

**CDF.** For both kinds, $$F(x) = P(X \le x)$$ rises from 0 to 1. For continuous variables $$p(x) = F'(x)$$ — the density is the slope of the CDF.

**Several variables.** A joint distribution $$p(x, y)$$ describes two variables together. From it:

- **Marginal:** $$p(x) = \sum_y p(x, y)$$ (sum out what you don't care about).
- **Conditional:** $$p(y \mid x) = p(x, y) / p(x)$$ (zoom in on the cases where $$X = x$$).
- **Independence:** $$p(x, y) = p(x)\,p(y)$$, i.e. knowing $$x$$ tells you nothing about $$y$$.

Common named distributions: **Bernoulli** (one coin flip, parameter $$p$$), **categorical** (one roll of a $$K$$-sided die — a classifier's output), **uniform**, **exponential** ($$p(x) = \lambda e^{-\lambda x}$$), and the [[Gaussian Distribution|Gaussian]].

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

## Worked example
**Two dice.** Let $$S$$ be the sum of two fair dice. There are $$36$$ equally likely outcomes.

1. $$P(S = 7)$$: the pairs (1,6), (2,5), (3,4), (4,3), (5,2), (6,1) — $$6/36 = 1/6$$.
2. CDF: $$P(S \le 4) = P(2) + P(3) + P(4) = (1 + 2 + 3)/36 = 6/36 = 1/6$$.
3. Conditional: given the first die shows 3, $$S = 7$$ needs the second to be 4, so $$P(S = 7 \mid D_1 = 3) = 1/6$$ — the same as $$P(S = 7)$$. Knowing one die does not change the chance of a 7.
4. But $$P(S = 12 \mid D_1 = 3) = 0$$, while $$P(S = 12) = 1/36$$: $$S$$ and $$D_1$$ are **not** independent.

**Exponential.** With $$p(x) = e^{-x}$$ for $$x \ge 0$$:

$$
P(0.5 \le X \le 1.5) = \int_{0.5}^{1.5} e^{-x}\,dx = e^{-0.5} - e^{-1.5} \approx 0.6065 - 0.2231 = 0.3834 .
$$

And $$p(0) = 1$$ while $$P(X = 0) = 0$$: density is not probability.

## Where it shows up
- [[Logistic Regression]] outputs a Bernoulli distribution over two classes; [[Softmax]] outputs a categorical distribution over $$K$$ classes.
- [[Language Models]] are conditional distributions $$p(\text{next token} \mid \text{previous tokens})$$, and generating text is sampling from them.
- [[Bayes' Theorem]] is the conditional-probability rule above, turned around.
- [[Maximum Likelihood Estimation]] picks the parameters of a distribution that make the observed data most probable.
- [[Gaussian Mixture Models and EM]] and [[Diffusion Models]] describe data with mixtures and chains of simple distributions.

## Pitfalls
- **Density ≠ probability.** A Gaussian with $$\sigma = 0.1$$ has peak density about 4; that is fine.
- **Independence is a strong assumption.** Naive Bayes and i.i.d. training data assume it; real data (time series, duplicated examples) often violate it.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on random variables, probability mass functions, continuous distributions and joint distributions.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6 (Probability and Distributions), sections on discrete and continuous probabilities and on sum rule, product rule and Bayes.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, sections 3.2–3.9 (random variables through common distributions).
- [CS229](https://cs229.stanford.edu/): the probability theory review handout that accompanies the lecture notes.
