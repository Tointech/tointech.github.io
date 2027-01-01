---
title: Random Variables and Distributions
updated: 2027-01-01
order: 1
tags: [probability]
aliases: [Random Variable, Probability Distribution]
---

> **Why it matters.** Data are noisy, labels are uncertain, and many models (classifiers, language models, generative models) output a probability distribution over answers instead of a single answer. Random variables and distributions let us describe all of this precisely.

**Builds on:** [[Derivatives]] (a density is the derivative of the CDF) · [[Vectors]] (random vectors)<br>**Leads to:** [[Expectation and Variance]] · [[Bayes' Theorem]] · [[Gaussian Distribution]] · [[Maximum Likelihood and MAP Estimation]]
{: .nb-path}

## A number decided by chance

A **random variable** is a number whose value depends on chance: the sum of two dice, tomorrow's temperature, the next token a language model emits (as an index into the vocabulary). Formally it is a function from outcomes to numbers: the sum of two dice maps the outcome (3, 4) to 7. Before the experiment you do not know the value, but you know how likely each value is. That "how likely" table or curve is the **distribution**.

There are two flavours:

- **Discrete** (countable values: dice, classes, tokens): each value has a probability, and the bars add up to 1.
- **Continuous** (real numbers: height, a weight in a network): any single exact value has probability 0; probability lives in **intervals**, as an area under a density curve.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/random-variables.svg" alt="" width="120" height="84">
<div markdown="1">

**Two dice, many rolls.** You roll two dice and add them, again and again. Which total comes up most often? And could you tell after only 10 rolls?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":2,"choices":[1,2,3]}'></div>
<figcaption>Press Play and watch 5,000 rolls pile up. Blue bars: how often each total has come up so far. Orange marks: the exact probability of each total.</figcaption>
</figure>

What to notice:

- **A single roll is unpredictable.** After 10 rolls the bars say almost nothing.
- **The pile is predictable.** After thousands of rolls the bars sit on the orange marks.
- **7 wins, 2 and 12 are rare.** There are six ways to make 7 but only one way to make 2 or 12.

## Discrete variables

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

1. $$P(S = 7)$$: the pairs (1,6), (2,5), (3,4), (4,3), (5,2), (6,1), so the probability is $$6/36 = 1/6$$.
2. Cumulative: $$P(S \le 4) = P(2) + P(3) + P(4) = (1 + 2 + 3)/36 = 6/36 = 1/6$$.

## Continuous variables

A probability density function (PDF) $$p(x) \ge 0$$ with $$\int p(x)\,dx = 1$$, and

$$
P(a \le X \le b) = \int_a^b p(x)\, dx .
$$

A density is probability *per unit* of $$x$$: for a tiny width $$\Delta x$$, $$P(x \le X \le x + \Delta x) \approx p(x)\,\Delta x$$. So a density can be larger than 1 (if the width is small enough, the product is still below 1), and a single point, with width 0, gets probability 0. Only areas are probabilities.

Figure 2 builds a density as the limit of a PMF. Chop a waiting time into 5-minute bins and each bin gets a probability mass; halve the bins and every bar roughly halves. Dividing each mass by its bin width keeps the heights stable, and in the limit they trace a smooth curve whose area over an interval is the probability of that interval.

<figure class="nb-fig">
<img src="/assets/img/notebook/random-variables-discrete-to-continuous.png" alt="Three panels about a bus arriving t minutes after 2:00 pm, t from 0 to 30. a: a bar chart of probability mass in 5-minute bins, 0.13, 0.32, 0.27, 0.15, 0.07 and 0.03, with the bin from 15 to 20 in orange. b: the same with 2.5-minute bins on the same scale, the bars about half as tall, with the two bins from 15 to 20 in orange, marked 0.09 + 0.06 = 0.15. c: each mass divided by its bin width, as grey steps for the 5-minute bins and blue steps for the 2.5-minute bins; both follow a smooth black density curve that peaks near t = 8 at about 0.068 per minute, and the area under the curve between 15 and 20 is orange and marked 0.15." loading="lazy">
<figcaption>Figure 2. From bars to a curve: how long until the bus arrives? (a, b) Halve the width of the bins and every bar halves, but the orange total stays 0.15. (c) Divide each bar by its width and the heights stay put. With ever thinner bins they become the density curve, and the probability is the orange area. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Figure drawn for this notebook (computed), after the bus example in Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/continuous/">Probability for Computer Scientists</a>, "Continuous Distribution".</span></figcaption>
</figure>

**Example: the exponential.** With $$p(x) = e^{-x}$$ for $$x \ge 0$$:

$$
P(0.5 \le X \le 1.5) = \int_{0.5}^{1.5} e^{-x}\,dx = e^{-0.5} - e^{-1.5} \approx 0.6065 - 0.2231 = 0.3834 .
$$

And $$p(0) = 1$$ while $$P(X = 0) = 0$$: density is not probability. (A Gaussian with $$\sigma = 0.1$$ even has peak density about 4; that is fine.)

**CDF.** For both kinds, $$F(x) = P(X \le x)$$ rises from 0 to 1. For continuous variables $$p(x) = F'(x)$$, so the density is the slope of the CDF.

## Joint, marginal and conditional distributions

A **joint distribution** $$p(x, y)$$ gives the probability of each *combination* of values. Here is a small example. Let $$W$$ be the weather and $$U$$ whether a person carries an umbrella:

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

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: is the sum of two dice independent of the first die?</summary>

Conditioning and independence for the sum $$S$$ of two dice and the first die $$D_1$$:

1. Conditional: given the first die shows 3, $$S = 7$$ needs the second to be 4, so $$P(S = 7 \mid D_1 = 3) = 1/6$$, the same as $$P(S = 7)$$. Knowing one die does not change the chance of a 7.
2. But $$P(S = 12 \mid D_1 = 3) = 0$$, while $$P(S = 12) = 1/36$$: $$S$$ and $$D_1$$ are **not** independent.

</details>

For continuous variables, replace sums by integrals: $$p(x) = \int p(x, y)\,dy$$.

### Conditional independence

Two variables can be dependent only because they share a cause. Suppose it rains with probability 0.3 and is sunny with probability 0.7. Two strangers, $$A$$ and $$B$$, each look out of the window and decide alone. Each takes an umbrella with probability 0.8 if it rains and 0.1 if it is sunny.

**If you know the weather, they are independent.** On a rainy day both carry an umbrella with probability $$0.8 \cdot 0.8 = 0.64$$, and on a sunny day with probability $$0.1 \cdot 0.1 = 0.01$$. The two probabilities simply multiply, whatever the weather $$w$$ is:

$$
p(a, b \mid w) = p(a \mid w)\, p(b \mid w) .
$$

This is **conditional independence**: independence once $$w$$ is given.

**If you do not know the weather, they are dependent.** Average over rainy and sunny days:

1. $$B$$ has an umbrella: $$P(B) = 0.3 \cdot 0.8 + 0.7 \cdot 0.1 = 0.31$$.
2. Both have one: $$P(A, B) = 0.3 \cdot 0.64 + 0.7 \cdot 0.01 = 0.199$$.
3. $$B$$ has one, given that you saw $$A$$ with one: $$P(B \mid A) = 0.199/0.31 \approx 0.64$$.

Seeing one umbrella doubles the chance of the other, from 0.31 to 0.64, because it is evidence of rain. Once you know the weather, the first umbrella tells you nothing more.

Naive Bayes classifiers use this assumption: given the class, they treat the features as independent, so they can multiply the evidence of many features, one at a time.

Conditioning can also *create* dependence. Two dice are independent, but if you are told that their sum is 7, the first die determines the second. So neither kind of independence implies the other: always ask "given what?"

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

## Changing variables in a density

Pass a random variable through a function and its density changes, even where the function only relabels values. Take $$X$$ uniform on $$[0, 1]$$ and $$Y = X^2$$. Every probability is carried along with its values: the 0.2 of probability in $$0 \le x \le 0.2$$ now sits in $$0 \le y \le 0.04$$. The same mass in a fifth of the width means five times the density. At the other end, $$0.8 \le x \le 1$$ is stretched to $$0.64 \le y \le 1$$, so the density there drops (Figure 3).

<figure class="nb-fig">
<svg viewBox="0 0 600 260" width="600" role="img" aria-label="Left: the curve y = x squared maps five equal slices of the x-axis to unequal slices of the y-axis. Right: the density of Y, tall near 0 and low near 1, with five bars of equal area">
<text class="tb" x="40" y="22">y = x² stretches unevenly</text>
<line class="ax" x1="40" y1="215" x2="240" y2="215"/>
<line class="ax" x1="40" y1="215" x2="40" y2="40"/>
<path class="grid" d="M76.0,215 L76.0,208.4 L40,208.4"/>
<path class="grid" d="M112.0,215 L112.0,188.6 L40,188.6"/>
<path class="grid" d="M148.0,215 L148.0,155.6 L40,155.6"/>
<path class="grid" d="M184.0,215 L184.0,109.4 L40,109.4"/>
<path class="grid" d="M220.0,215 L220.0,50.0 L40,50.0"/>
<rect class="f2" x="40" y="211" width="36" height="8"/>
<rect class="f2" x="36" y="208.4" width="8" height="6.6"/>
<rect class="f3" x="184" y="211" width="36" height="8"/>
<rect class="f3" x="36" y="50.0" width="8" height="59.4"/>
<path class="c1 thick" d="M40.0,215.0 L44.5,214.9 L49.0,214.6 L53.5,214.1 L58.0,213.3 L62.5,212.4 L67.0,211.3 L71.5,209.9 L76.0,208.4 L80.5,206.6 L85.0,204.7 L89.5,202.5 L94.0,200.2 L98.5,197.6 L103.0,194.8 L107.5,191.8 L112.0,188.6 L116.5,185.2 L121.0,181.6 L125.5,177.8 L130.0,173.8 L134.5,169.5 L139.0,165.1 L143.5,160.4 L148.0,155.6 L152.5,150.5 L157.0,145.3 L161.5,139.8 L166.0,134.1 L170.5,128.3 L175.0,122.2 L179.5,115.9 L184.0,109.4 L188.5,102.7 L193.0,95.8 L197.5,88.7 L202.0,81.3 L206.5,73.8 L211.0,66.1 L215.5,58.1 L220.0,50.0"/>
<text class="ts tc" x="40" y="234">0</text>
<text class="ts tc" x="76" y="234">0.2</text>
<text class="ts tc" x="184" y="234">0.8</text>
<text class="ts tc" x="220" y="234">1</text>
<text class="ts" text-anchor="end" x="31" y="212">0.04</text>
<text class="ts" text-anchor="end" x="31" y="113">0.64</text>
<text class="ts" text-anchor="end" x="31" y="54">1</text>
<text class="t tc" x="130" y="254">x</text>
<text class="t tc" x="16" y="150">y</text>
<text class="tb" x="330" y="22">density of Y</text>
<rect class="f2" fill-opacity="0.45" x="330.0" y="55.0" width="9.6" height="160.0"/>
<rect class="fm" fill-opacity="0.1" x="339.6" y="161.7" width="28.8" height="53.3"/>
<rect class="fm" fill-opacity="0.1" x="368.4" y="183.0" width="48.0" height="32.0"/>
<rect class="fm" fill-opacity="0.1" x="416.4" y="192.1" width="67.2" height="22.9"/>
<rect class="f3" fill-opacity="0.45" x="483.6" y="197.2" width="86.4" height="17.8"/>
<line class="ax" x1="330" y1="215" x2="580" y2="215"/>
<line class="ax" x1="330" y1="215" x2="330" y2="40"/>
<path class="c1 thick" d="M332.2,49.1 L333.0,71.5 L333.7,86.7 L334.5,97.9 L335.2,106.7 L336.0,113.7 L336.7,119.5 L337.5,124.4 L338.2,128.6 L339.0,132.3 L339.7,135.6 L340.5,138.5 L341.2,141.1 L342.0,143.4 L342.7,145.6 L343.5,147.5 L344.2,149.3 L345.0,151.0 L345.7,152.5 L346.5,154.0 L347.2,155.3 L348.0,156.6 L348.7,157.8 L349.5,158.9 L350.2,159.9 L351.0,160.9 L351.7,161.8 L352.5,162.7 L353.2,163.6 L354.0,164.4 L356.4,166.8 L363.8,172.3 L371.1,176.4 L378.5,179.4 L385.9,181.8 L393.2,183.8 L400.6,185.5 L408.0,186.9 L415.3,188.2 L422.7,189.3 L430.1,190.2 L437.4,191.1 L444.8,191.9 L452.2,192.6 L459.5,193.2 L466.9,193.8 L474.2,194.4 L481.6,194.9 L489.0,195.3 L496.3,195.8 L503.7,196.2 L511.1,196.6 L518.4,196.9 L525.8,197.3 L533.2,197.6 L540.5,197.9 L547.9,198.2 L555.3,198.5 L562.6,198.7 L570.0,199.0"/>
<text class="ts tc" x="340" y="234">0.04</text>
<text class="ts tc" x="368" y="234">0.16</text>
<text class="ts tc" x="416" y="234">0.36</text>
<text class="ts tc" x="484" y="234">0.64</text>
<text class="ts tc" x="570" y="234">1</text>
<text class="ts" text-anchor="end" x="323" y="187">1</text>
<text class="ts" text-anchor="end" x="323" y="123">3</text>
<text class="ts" text-anchor="end" x="323" y="59">5</text>
<text class="t tc" x="450" y="254">y</text>
<text class="f1" font-size="13" x="385" y="125">p(y) = 1/(2√y)</text>
</svg>
<figcaption>Figure 3. Mass is kept, density is not. Left: y = x² squeezes the orange fifth of the x-axis and stretches the green fifth. Right: each of the five bars holds probability 0.2, so narrow bars are tall and wide bars are low; with ever thinner slices they become the density 1/(2√y) (computed).</figcaption>
</figure>

Probability cannot appear or disappear here. It can only be squeezed or stretched. Squeeze the same amount into a fifth of the width and it must stand five times as high.

For a one-to-one $$g$$ and $$y = g(x)$$, equal mass in matching tiny intervals means $$p_Y(y)\,\lvert dy \rvert = p_X(x)\,\lvert dx \rvert$$, so

$$
p_Y(y) = p_X(x)\, \left\lvert \frac{dx}{dy} \right\rvert, \qquad x = g^{-1}(y) .
$$

Here $$x = \sqrt{y}$$, so $$p_Y(y) = 1 \cdot \frac{1}{2\sqrt{y}}$$. Check: $$P(Y \le 0.04) = \int_0^{0.04} \frac{dy}{2\sqrt{y}} = \sqrt{0.04} = 0.2$$ ✓.

In several dimensions the local stretch is no longer one slope. Near a point, $$\mathbf{y} = g(\mathbf{x})$$ acts like the matrix of its partial derivatives, the [[Jacobian and Hessian|Jacobian]] $$J$$, and a matrix scales volumes by its [[Matrices|determinant]]. So $$p_Y(\mathbf{y}) = p_X(\mathbf{x}) / \lvert \det J \rvert$$: where $$g$$ expands volume, the density thins out. Normalizing flows are built on this formula. For discrete variables there is no such factor, because their probabilities are masses, not masses per unit length.

## Distributions as model outputs

Most named distributions come with a story. If the story fits your data, the formula follows.

| distribution | the story | formula | mean, variance |
|---|---|---|---|
| **Bernoulli**($$p$$) | one yes/no trial | $$P(1) = p$$ | $$p$$, $$p(1-p)$$ |
| **Categorical**($$p_1, \dots, p_K$$) | one roll of a $$K$$-sided die: a class, a token | $$P(k) = p_k$$ | (labels, not numbers) |
| **Binomial**($$n, p$$) | successes in $$n$$ independent trials with the same $$p$$ | $$\binom{n}{k} p^k (1-p)^{n-k}$$ | $$np$$, $$np(1-p)$$ |
| **Poisson**($$\lambda$$) | count of rare, independent events at a steady average rate | $$e^{-\lambda} \lambda^k / k!$$ | $$\lambda$$, $$\lambda$$ |
| **Uniform**($$a, b$$) | any value in $$[a, b]$$, none preferred | $$1/(b-a)$$ on the interval | $$(a+b)/2$$, $$(b-a)^2/12$$ |
| **Exponential**($$\lambda$$) | waiting time until the next such event | $$\lambda e^{-\lambda x}$$ | $$1/\lambda$$, $$1/\lambda^2$$ |

The [[Gaussian Distribution|Gaussian]], the story of a sum of many small effects, has its own note.

**The Poisson is a binomial with many trials and a tiny $$p$$.** Suppose an event happens $$\lambda$$ times per hour on average. Cut the hour into $$n$$ short slots, each with an event with probability $$\lambda/n$$. The number of events is then binomial. Now let $$n$$ grow. The chance of no event at all is $$(1 - \lambda/n)^n \to e^{-\lambda}$$, which is the Poisson formula at $$k = 0$$.

A classic data set counts Prussian cavalrymen killed by horse kicks. It has 200 observations, each one army corps during one year, and the mean is 0.61 deaths. A Poisson with $$\lambda = 0.61$$ predicts the counts well:

| Deaths in the year | 0 | 1 | 2 | 3 | 4 |
|---|---|---|---|---|---|
| Observed | 109 | 65 | 22 | 3 | 1 |
| Predicted by Poisson(0.61) | 108.7 | 66.3 | 20.2 | 4.1 | 0.6 |

The variance, 0.61, matches the mean, as the Poisson requires. Real counts with a variance well above their mean come in clusters, or at a changing rate.

**The exponential has no memory.** Waiting longer than $$t$$ means no event in time $$t$$, so $$P(X > t) = e^{-\lambda t}$$. Having already waited $$s$$, you still face $$P(X > s + t \mid X > s) = e^{-\lambda t}$$, as if you had just arrived. That suits radioactive decay, but not a machine that wears out.

Named distributions are the building blocks of ML models:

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
- [MIT RES.6-012, Lecture 11](https://ocw.mit.edu/courses/res-6-012-introduction-to-probability-spring-2018/resources/mitres_6_012s18_l11/) (Tsitsiklis): video and slides on derived distributions, the change of variables worked slowly. For its use in generative models, see the [Stanford CS236 notes on normalizing flows](https://deepgenerativemodels.github.io/notes/flow/).
- [Horse-kick data](https://vincentarelbundock.github.io/Rdatasets/doc/vcd/HorseKicks.html): the counts used above, from von Bortkiewicz (1898).

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** From mass to density for the arrival time T of a bus, an invented distribution with density p(t) = t² e<sup>−t/4</sup>/128. (a, b) Probability mass in 5-minute and 2.5-minute bins, on the same scale. The orange bars cover the same interval, 15 to 20 minutes, and their total stays at 0.15 even though each bar shrinks. (The bars add up to 0.98; the other 0.02 lies beyond 30 minutes.)

(c) The same masses divided by their bin width no longer shrink: each step of the 5-minute bins (grey) is the average of the two 2.5-minute steps (blue) over the same interval. As the width goes to zero they become the density (black), in probability per minute, and P(15 ≤ T ≤ 20) is the orange area under it, again 0.15.

</div>
