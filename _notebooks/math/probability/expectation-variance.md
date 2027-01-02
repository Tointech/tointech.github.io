---
title: Expectation and Variance
updated: 2027-01-02
order: 2
tags: [probability]
aliases: [Expectation, Variance]
---

> **Why it matters.** A model is trained to make its average error small, and an average over everything that can happen is called an expectation. In practice the average is taken over a small random group of examples (a mini-batch), so it is a little off each time. Variance measures how much it is off. It explains why larger mini-batches give steadier training, and how large the random starting weights of a neural network should be.

**Builds on:** [[Random Variables and Distributions]] · [[Dot Product and Norms]]<br>**Leads to:** [[Gaussian Distribution]] · [[Sampling and Monte Carlo]] · [[Entropy]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]
{: .nb-path}

## Balance point and spread

Two numbers summarize a random quantity: where its centre is, and how far from the centre its values typically lie.

- The **expectation**, also called the **mean**, is the long-run average: roll a die very many times, and the average of the results approaches 3.5. It is also the balance point of the distribution. Put a weight at each value on a ruler, as heavy as its probability, and the ruler balances at the mean.
- The **variance** measures spread. Take the distance from each value to the mean, square it, and average. Its square root, the **standard deviation** $$\sigma$$ (sigma), is in the same units as the data: if the data are in minutes, the variance is in squared minutes and $$\sigma$$ in minutes. You can read $$\sigma$$ as a typical distance from the mean.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/expectation-variance.svg" alt="" width="120" height="84">
<div markdown="1">

**The average of ten dice.** One die can show anything from 1 to 6. Now roll ten dice and take their **average**. Would you bet on an average of 6? Of 1? Or on something close to the middle?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="dice" data-config='{"n":1,"mode":"mean"}'></div>
<figcaption>Press Play for one die, then choose 2, 4 and 10 dice. The horizontal axis is always the average, from 1 to 6. The green triangle marks the mean, the green bar one standard deviation on each side.</figcaption>
</figure>

What to notice:

- **The balance point never moves.** It is 3.5 for 1, 2, 4 or 10 dice.
- **The spread shrinks.** The standard deviation σ goes from 1.71 with one die to 0.85 with four and 0.54 with ten, because in a group of dice high and low rolls partly cancel. (These numbers are calculated below.)
- **Four times as many dice, half the spread.** From one die to four, σ falls from 1.71 to 0.85. The section [Averaging shrinks noise](#averaging-shrinks-noise) shows why.

Two distributions can have the same mean and very different spreads (Figure 1).

## Defining mean and variance

For a discrete random variable, multiply each value by its probability and add. If a game pays 10 with probability 0.2 and 0 with probability 0.8, the expected payment is $$10 \cdot 0.2 + 0 \cdot 0.8 = 2$$. This is a [[Dot Product]] of the list of values and the list of probabilities. For a continuous variable the sum becomes an integral. The expectation of $$X$$ is written $$\mathbb{E}[X]$$:

$$
\mathbb{E}[X] = \sum_x x\, p(x) \qquad \text{or} \qquad \mathbb{E}[X] = \int x\, p(x)\, dx .
$$

The same works for a function $$g$$ of $$X$$: $$\mathbb{E}[g(X)] = \sum_x g(x)\, p(x)$$. In the game, $$\mathbb{E}[X^2] = 10^2 \cdot 0.2 + 0^2 \cdot 0.8 = 20$$. Now write $$\mu$$ (mu) for the mean. The **variance** is the expected squared distance from $$\mu = \mathbb{E}[X]$$, and the **standard deviation** is its square root:

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big], \qquad \sigma = \sqrt{\operatorname{Var}(X)} .
$$

In the game the mean is 2, so the variance is $$(10 - 2)^2 \cdot 0.2 + (0 - 2)^2 \cdot 0.8 = 12.8 + 3.2 = 16$$ and $$\sigma = 4$$.

Why squared distance and not absolute distance? With squares, the variances of independent variables can be added, as a later section shows. The average absolute distance does not have this property.

In practice you compute a variance with a shortcut, $$\operatorname{Var}(X) = \mathbb{E}[X^2] - \mu^2$$. In the game, $$20 - 2^2 = 16$$ again.

To see why the shortcut works, expand the square. Then take the expectation of each term separately and move the constants $$2\mu$$ and $$\mu^2$$ outside, which is allowed by linearity (proved below). The last step uses $$\mathbb{E}[X] = \mu$$:

$$
\mathbb{E}\big[(X - \mu)^2\big] = \mathbb{E}\big[X^2 - 2\mu X + \mu^2\big]
$$

$$
= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2
$$

$$
= \mathbb{E}[X^2] - \mu^2 .
$$

In words: the mean of the square minus the square of the mean. Since a variance cannot be negative, this also proves $$\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$$.

So the order matters: squaring first and then averaging (20 in the game) is not the same as averaging first and then squaring (4). In general $$\mathbb{E}[g(X)]$$ and $$g(\mathbb{E}[X])$$ differ when $$g$$ is not linear. If $$g$$ is **convex**, meaning that its graph curves upward like that of $$x^2$$, the first is never smaller: $$\mathbb{E}[g(X)] \ge g(\mathbb{E}[X])$$. This is Jensen's inequality ([[Convexity]]).

### Two dice with the same mean

<figure class="nb-fig">
<svg viewBox="0 0 560 245" width="560" role="img" aria-label="Two distributions with the same mean 3.5 but different spread">
<line class="ax" x1="20" y1="190" x2="244" y2="190"/>
<rect class="f1" x="26" y="140" width="26" height="50"/>
<text class="ts tc" x="39" y="136">1/6</text>
<text class="ts tc" x="39" y="204">1</text>
<rect class="f1" x="62" y="140" width="26" height="50"/>
<text class="ts tc" x="75" y="136">1/6</text>
<text class="ts tc" x="75" y="204">2</text>
<rect class="f1" x="98" y="140" width="26" height="50"/>
<text class="ts tc" x="111" y="136">1/6</text>
<text class="ts tc" x="111" y="204">3</text>
<rect class="f1" x="134" y="140" width="26" height="50"/>
<text class="ts tc" x="147" y="136">1/6</text>
<text class="ts tc" x="147" y="204">4</text>
<rect class="f1" x="170" y="140" width="26" height="50"/>
<text class="ts tc" x="183" y="136">1/6</text>
<text class="ts tc" x="183" y="204">5</text>
<rect class="f1" x="206" y="140" width="26" height="50"/>
<text class="ts tc" x="219" y="136">1/6</text>
<text class="ts tc" x="219" y="204">6</text>
<line class="c2 thick dash" x1="129" y1="50" x2="129" y2="190"/>
<text class="f2" x="129" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="67.5" y1="220" x2="190.5" y2="220"/>
<line class="c3 thick" x1="67.5" y1="215" x2="67.5" y2="225"/>
<line class="c3 thick" x1="190.5" y1="215" x2="190.5" y2="225"/>
<text class="f3" x="129" y="238" font-size="12" text-anchor="middle">±σ, σ = 1.71</text>
<text class="tb" x="20" y="20">Fair die: Var = 35/12 ≈ 2.92</text>
<line class="ax" x1="300" y1="190" x2="524" y2="190"/>
<text class="ts tc" x="319" y="204">1</text>
<rect class="f1" x="342" y="160" width="26" height="30"/>
<text class="ts tc" x="355" y="156">.1</text>
<text class="ts tc" x="355" y="204">2</text>
<rect class="f1" x="378" y="70" width="26" height="120"/>
<text class="ts tc" x="391" y="66">.4</text>
<text class="ts tc" x="391" y="204">3</text>
<rect class="f1" x="414" y="70" width="26" height="120"/>
<text class="ts tc" x="427" y="66">.4</text>
<text class="ts tc" x="427" y="204">4</text>
<rect class="f1" x="450" y="160" width="26" height="30"/>
<text class="ts tc" x="463" y="156">.1</text>
<text class="ts tc" x="463" y="204">5</text>
<text class="ts tc" x="499" y="204">6</text>
<line class="c2 thick dash" x1="409" y1="50" x2="409" y2="190"/>
<text class="f2" x="409" y="44" font-size="12" text-anchor="middle">E[X] = 3.5</text>
<line class="c3 thick" x1="380" y1="220" x2="438" y2="220"/>
<line class="c3 thick" x1="380" y1="215" x2="380" y2="225"/>
<line class="c3 thick" x1="438" y1="215" x2="438" y2="225"/>
<text class="f3" x="409" y="238" font-size="12" text-anchor="middle">±σ, σ = 0.81</text>
<text class="tb" x="300" y="20">Peaked die: Var = 0.65</text>
</svg>
<figcaption>Figure 1. Two dice with the same mean 3.5. The fair die spreads its mass evenly (σ ≈ 1.71); the "peaked" die never shows 1 or 6, shows 2 and 5 with probability 0.1 each, and 3 and 4 with probability 0.4 each (σ ≈ 0.81). The green bars show one standard deviation on each side of the mean.</figcaption>
</figure>

**Fair die.** Each value $$x = 1, \dots, 6$$ has probability $$p(x) = 1/6$$.

1. Mean: $$\mathbb{E}[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6 = 3.5$$, a value the die can never show.
2. Mean of the squares (the "second moment"): $$\mathbb{E}[X^2] = (1 + 4 + 9 + 16 + 25 + 36)/6 = 91/6 \approx 15.17$$.
3. Variance, with the shortcut: $$91/6 - 3.5^2 = 91/6 - 49/4 = 35/12 \approx 2.92$$, so $$\sigma \approx 1.71$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: what are the mean and variance of the peaked die?</summary>

From Figure 1, $$P(2) = P(5) = 0.1$$ and $$P(3) = P(4) = 0.4$$.

1. Mean: $$0.1 \cdot 2 + 0.4 \cdot 3 + 0.4 \cdot 4 + 0.1 \cdot 5 = 0.2 + 1.2 + 1.6 + 0.5 = 3.5$$.
2. $$\mathbb{E}[X^2] = 0.1 \cdot 4 + 0.4 \cdot 9 + 0.4 \cdot 16 + 0.1 \cdot 25 = 0.4 + 3.6 + 6.4 + 2.5 = 12.9$$, so $$\operatorname{Var} = 12.9 - 3.5^2 = 12.9 - 12.25 = 0.65$$ and $$\sigma \approx 0.81$$.

</details>

The mean and the variance answer different questions about a measurement: where it is centred, and how far a single draw strays. Figure 2 shows the difference with real data, grades that students gave to each other's work. When the true value is known, the gap between the mean and the truth is the **bias**, and the variance is the noise around the mean; a measurement can be good on one and bad on the other.

<figure class="nb-fig">
<img src="/assets/img/notebook/expectation-variance-peer-graders.png" alt="Three histograms of the grades G given by three peer graders, with grade from about 30 to 105 on the horizontal axis, probability on the vertical axis and a black vertical line at the correct grade of 70. Grader A: a wide histogram centred near 70, spread from about 35 to 100. Grader B: a narrow histogram centred on 70, almost all mass between 65 and 75. Grader C: an equally narrow histogram, but centred near 55, well left of the correct grade." width="680" loading="lazy">
<figcaption>Figure 2. Distributions of the grades three kinds of peer graders gave in a large online course, against the correct grade of 70 (black line). Grader A is right on average but has a large variance; grader B is right on average with a small variance; grader C has a small variance too, but its mean sits about 15 points too low. A small variance does not make C accurate: the more of C's grades you average, the closer you get to 55, not to 70.
<span class="nb-credit">Source: Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/variance/">Probability for Computer Scientists</a>, "Variance".</span></figcaption>
</figure>

## Linearity of expectation

**Claim:** $$\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c$$ for *any* $$X, Y$$, dependent or not.

Here $$a$$, $$b$$ and $$c$$ are fixed numbers. For example, if $$\mathbb{E}[X] = 2$$ and $$\mathbb{E}[Y] = 5$$, then $$\mathbb{E}[3X + Y + 1] = 3 \cdot 2 + 5 + 1 = 12$$.

Why does it always hold? To average $$x + y$$ over many draws, you can add up all the sums, or you can add all the x parts first and then all the y parts. The total is the same.

The proof for $$X + Y$$ uses the joint distribution $$p(x, y)$$, the probability of each pair of values. Split the sum into an $$x$$ part and a $$y$$ part. Adding $$p(x, y)$$ over all $$y$$ gives the marginal $$p(x)$$, and adding it over all $$x$$ gives $$p(y)$$ (from [[Random Variables and Distributions]]):

$$
\mathbb{E}[X + Y] = \sum_{x, y} (x + y)\, p(x, y)
$$

$$
= \sum_x x \sum_y p(x, y) \; + \; \sum_y y \sum_x p(x, y)
$$

$$
= \sum_x x\, p(x) \; + \; \sum_y y\, p(y) = \mathbb{E}[X] + \mathbb{E}[Y] .
$$

The simplest use: the expected sum of two dice is $$3.5 + 3.5 = 7$$, without listing the 36 outcomes.

A constant factor can be moved in front of the sum, which gives the rest of the claim. The proof never assumed that $$X$$ and $$Y$$ are independent, so the rule also holds when they are not.

**Example.** $$n$$ people hand in their hats, and the hats are shuffled and handed back at random. How many people get their own hat, on average? Let $$I_k = 1$$ if person $$k$$ gets their own hat, else 0. Such a 0-or-1 variable is called an **indicator**. Person $$k$$ gets each of the $$n$$ hats with the same probability, so $$\mathbb{E}[I_k] = 1 \cdot P(\text{own hat}) + 0 = 1/n$$. The $$I_k$$ are dependent: if everyone except one person has their own hat, the last person must have theirs too. Linearity holds anyway. The number of people with their own hat is the sum of all $$I_k$$:

$$
\mathbb{E}\Big[\sum_{k=1}^n I_k\Big] = \sum_{k=1}^n \frac1n = 1 ,
$$

because $$n$$ terms of $$1/n$$ add up to 1. So on average one person gets their own hat, whether there are 5 people or 5,000. Writing a count as a sum of indicators and adding their expectations is a standard method.

## Variance of a sum

Means always add. Variances do not. One fair die has variance $$35/12 \approx 2.92$$, and here are three ways to add two such numbers:

| What you add | Variance of the sum |
|---|---|
| Two separate rolls | 5.83 |
| One roll, counted twice | 11.67 |
| The top and bottom faces of one die, which always add up to 7 | 0 |

In the first row the variances add: $$2.92 + 2.92 \approx 5.83$$. In the second row the two numbers are high together and low together, so the sum spreads out more. In the third, one is high exactly when the other is low, so they cancel: the sum is always 7 and has no spread. To find the variance of a sum, you therefore need to know how the two numbers move together.

Write $$A = X - \mu_X$$ and $$B = Y - \mu_Y$$ for the distances from the means $$\mu_X$$ and $$\mu_Y$$, with a minus sign when the value is below its mean. The **covariance** is the average of their product:

$$
\operatorname{Cov}(X, Y) = \mathbb{E}[AB] = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mu_X \mu_Y .
$$

It is positive when $$X$$ and $$Y$$ tend to be above their means together and below them together, since then the product $$AB$$ is mostly positive. It is negative when one tends to be above while the other is below. The last form is a shortcut like the one for the variance.

The sum $$X + Y$$ minus its mean is $$A + B$$. Square it and take the average:

$$
\operatorname{Var}(X + Y) = \mathbb{E}\big[(A + B)^2\big] = \mathbb{E}[A^2] + \mathbb{E}[B^2] + 2\,\mathbb{E}[AB]
$$

$$
= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y).
$$

This explains the table, where each die has $$\operatorname{Var} \approx 2.917$$:

- Two separate rolls have covariance 0 (shown below), so the sum has variance $$2.917 + 2.917 \approx 5.83$$.
- For one roll counted twice, $$B = A$$, so the covariance is $$\mathbb{E}[A^2]$$, the variance itself: $$2.917 + 2.917 + 2 \cdot 2.917 \approx 11.67$$.
- For opposite faces, $$Y = 7 - X$$, so $$B = -A$$ and the covariance is $$-2.917$$: $$2.917 + 2.917 - 2 \cdot 2.917 = 0$$.

What happens if you multiply by $$a$$ and add $$c$$? The mean of $$aX + c$$ is $$a\mu + c$$, so the distance from the mean is $$a(X - \mu)$$. Squaring it gives the scaling rule $$\operatorname{Var}(aX + c) = a^2 \operatorname{Var}(X)$$. Adding $$c$$ does not change the spread, and multiplying by $$a$$ multiplies the standard deviation by $$\lvert a \rvert$$. Measure a length in centimetres instead of metres, for example, and $$\sigma$$ becomes 100 times larger and the variance 10,000 times.

When $$X$$ and $$Y$$ are independent, being above average in one says nothing about the other. Positive and negative products $$AB$$ then cancel out on average.

**Why independence removes the covariance term.** Independence means $$p(x, y) = p(x)\,p(y)$$. Then the sum over all pairs splits into a product of two sums:

$$
\mathbb{E}[XY] = \sum_{x, y} x y\, p(x)\, p(y) = \Big(\sum_x x\, p(x)\Big)\Big(\sum_y y\, p(y)\Big) = \mu_X \mu_Y .
$$

So $$\operatorname{Cov}(X, Y) = 0$$ and **the variances of independent variables add**: $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$. Standard deviations do not add. They combine like the sides of a right triangle, $$\sigma_{X+Y} = \sqrt{\sigma_X^2 + \sigma_Y^2}$$: standard deviations of 3 and 4 give $$\sqrt{9 + 16} = 5$$, not 7, because independent errors partly cancel.

The converse is false: zero covariance does not imply independence. Let $$X$$ be −1, 0 or 1 with probability 1/3 each, and $$Y = X^2$$. Then $$\mathbb{E}[X] = 0$$ and $$\mathbb{E}[XY] = \mathbb{E}[X^3] = (-1 + 0 + 1)/3 = 0$$, so the covariance is $$0 - 0 \cdot \mathbb{E}[Y] = 0$$. Yet $$Y$$ is completely determined by $$X$$. Covariance only sees *linear* association: whether $$Y$$ rises or falls along a straight line as $$X$$ grows. Here $$Y$$ falls and then rises, and the two cancel.

For $$n$$ variables $$X_1, \dots, X_n$$, the same expansion gives $$\operatorname{Var}\big(\sum_i X_i\big) = \sum_i \sum_j \operatorname{Cov}(X_i, X_j)$$, one term for every pair $$(i, j)$$. The $$n$$ terms with $$i = j$$ are the variances, since $$\operatorname{Cov}(X_i, X_i) = \operatorname{Var}(X_i)$$. The other $$n(n - 1)$$ terms are covariances, and they are all 0 if the variables are independent.

## Conditional expectation

Suppose 40% of deliveries go by bike, with mean 20 minutes and standard deviation 5. The other 60% go by car, with mean 35 and standard deviation 10. What are the mean and the variance over all deliveries?

Let $$X$$ be the delivery time and $$Y$$ the vehicle. The **conditional expectation** $$\mathbb{E}[X \mid Y = y]$$ is the ordinary mean of $$X$$ inside the group where $$Y = y$$: 20 for bikes and 35 for cars.

**The overall mean** is the average of the group means, weighted by group size: $$0.4 \cdot 20 + 0.6 \cdot 35 = 8 + 21 = 29$$ minutes.

**The overall variance** has two sources. Times vary within each group, and the two groups also have different means.

1. Within groups, average the two variances (the squares of 5 and 10), again weighted by group size: $$0.4 \cdot 5^2 + 0.6 \cdot 10^2 = 10 + 60 = 70$$.
2. Between groups, take the variance of the group means around 29: $$0.4\,(20 - 29)^2 + 0.6\,(35 - 29)^2 = 32.4 + 21.6 = 54$$.
3. Total: $$70 + 54 = 124$$, so $$\sigma = \sqrt{124} \approx 11.1$$ minutes.

If you know the vehicle, the part between the groups, 54 of the 124, is gone. The other 70 remains, because deliveries by the same vehicle also differ.

**The general rules.** Before you know the vehicle, the group mean is itself random: it is 20 with probability 0.4 and 35 with probability 0.6. It is then written $$\mathbb{E}[X \mid Y]$$, without a value for $$Y$$. Averaging it over the groups gives the overall mean, as in the calculation of 29 above. This is the **law of total expectation**. The middle step uses the product rule $$p(y)\,p(x \mid y) = p(x, y)$$:

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \sum_y p(y) \sum_x x\, p(x \mid y) = \sum_x x \sum_y p(x, y) = \mathbb{E}[X] .
$$

The split of the variance is the **law of total variance**:

$$
\operatorname{Var}(X) = \underbrace{\mathbb{E}\big[\operatorname{Var}(X \mid Y)\big]}_{\text{within groups}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[X \mid Y]\big)}_{\text{between groups}} .
$$

To see why, write $$m(Y) = \mathbb{E}[X \mid Y]$$ for the group mean. The shortcut for the variance, used inside one group and solved for the mean square, says $$\mathbb{E}[X^2 \mid Y] = \operatorname{Var}(X \mid Y) + m(Y)^2$$. Averaged over the groups, this gives $$\mathbb{E}[X^2] = \mathbb{E}[\operatorname{Var}(X \mid Y)] + \mathbb{E}[m(Y)^2]$$. Now subtract $$(\mathbb{E}[X])^2$$, which equals $$(\mathbb{E}[m(Y)])^2$$ by the law of total expectation. On the left stands $$\operatorname{Var}(X)$$. On the right, the last two terms are the mean square of $$m(Y)$$ minus its squared mean, which is the variance of $$m(Y)$$.

Conditional expectations also matter for prediction. Suppose you know the vehicle and must guess the delivery time, and your penalty is the squared error. The guess with the smallest average penalty is the group mean $$\mathbb{E}[X \mid Y]$$. So a regression model, one that predicts a number and is trained on squared error, is trying to learn this conditional mean.

## Averaging shrinks noise

Repeat the same measurement $$n$$ times independently, for example $$n$$ rolls of a die. Call the results $$X_1, \dots, X_n$$. Each has mean $$\mu$$ and variance $$\sigma^2$$. Their average is written $$\bar X = \frac1n \sum_i X_i$$ (read "X bar"). By linearity its mean is $$\mathbb{E}[\bar X] = \frac1n \cdot n\mu = \mu$$. For its variance, first use the scaling rule with $$a = 1/n$$, then add the $$n$$ variances, which is allowed because the results are independent:

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2} \operatorname{Var}\Big(\sum_i X_i\Big) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n} .
$$

The standard deviation of the average is the square root, $$\sigma / \sqrt{n}$$.

With dice: the average of 4 fair-die rolls still has mean 3.5, but its variance is $$(35/12)/4 = 35/48 \approx 0.73$$ and its standard deviation $$1.71/\sqrt{4} \approx 0.85$$. For 10 dice it is $$1.71/\sqrt{10} \approx 0.54$$. These are the values in the animation. For 100 rolls it is $$1.71/10 \approx 0.17$$.

So 100 samples give 10 times less noise than one, and to get another 10 times less you need 10,000 samples. The same $$1/\sqrt{n}$$ rule holds for every average of independent samples. The gradient of a mini-batch, the direction in which training changes the weights, is such an average: with 100 examples it is 10 times less noisy than with one. The error bars on test scores follow the same rule, and so do [[Sampling and Monte Carlo|Monte Carlo]] estimates, which average many random draws. If the samples are positively correlated (duplicated data, or neighbouring frames of a video), the covariances do not vanish but add to the variance, and averaging reduces the noise less.

### Why the sample variance divides by n − 1

Suppose you have only data and want to estimate $$\sigma^2$$. You do not know the true mean $$\mu$$, so you measure distances to the average of your own sample instead. These distances come out a little too small. Roll a die twice and get 1 and 3. The sample average is 2, and the squared distances to it add up to $$1 + 1 = 2$$. The squared distances to the true mean 3.5 add up to $$6.25 + 0.25 = 6.5$$. The sample average is the point with the smallest sum of squared distances, so this sum can never be larger than the one for $$\mu$$.

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation</summary>

How much too small is the sum on average? Split $$X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$$ and expand the square. In the middle term, use $$\sum_i (X_i - \mu) = n(\bar X - \mu)$$, which holds because $$\sum_i X_i = n \bar X$$:

$$
\sum_i (X_i - \bar X)^2 = \sum_i (X_i - \mu)^2 - 2(\bar X - \mu) \cdot n(\bar X - \mu) + n(\bar X - \mu)^2
$$

$$
= \sum_i (X_i - \mu)^2 - n(\bar X - \mu)^2 .
$$

Take expectations. The first sum has $$n$$ terms with expectation $$\sigma^2$$ each, so $$n\sigma^2$$. In the second term, $$\mathbb{E}[(\bar X - \mu)^2]$$ is the variance of the average, $$\sigma^2/n$$, so the term has expectation $$n \cdot \sigma^2/n = \sigma^2$$. Subtracting gives

$$
\mathbb{E}\Big[\sum_i (X_i - \bar X)^2\Big] = (n - 1)\,\sigma^2 .
$$

</details>

On average the sum of squared distances to $$\bar X$$ is $$(n - 1)\,\sigma^2$$ instead of $$n\sigma^2$$. Dividing it by $$n - 1$$ instead of $$n$$ therefore gives $$\sigma^2$$ on average. An estimate that is right on average is called **unbiased**. The maximum-likelihood variance in [[Maximum Likelihood and MAP Estimation]] divides by $$n$$, so on average it gives $$(n-1)/n$$ times the true variance: 90% of it for $$n = 10$$, 99% for $$n = 100$$.

In code: NumPy's `np.var` divides by $$n$$ by default, PyTorch's `torch.var` by $$n - 1$$.

### The law of large numbers, and how far off you can be

As $$n$$ grows, the average of $$n$$ independent samples gets closer and closer to $$\mu$$. This is the **law of large numbers**. The first two inequalities in the box below prove it.

The law does **not** say that luck evens out. After five heads in a row, the next flip of a fair coin is still 50/50. Later flips do not make up for the streak. They only outnumber it: five extra heads are a lot among 10 flips and very little among 10,000.

<details class="nb-more" markdown="1">
<summary markdown="span">Markov, Chebyshev and Hoeffding: how far off can an average be?</summary>

**Markov.** If $$X$$ is never negative, then $$P(X \ge a) \le \mathbb{E}[X]/a$$ for every $$a > 0$$. Take incomes with an average of 3,000. At most a tenth of the people can earn 30,000 or more, because $$3{,}000/30{,}000 = 1/10$$. If more did, their incomes alone would add up to more than everybody's total. **Chebyshev** applies this to the squared distance from the mean, whose expectation is the variance. Here $$t$$ is the distance you ask about:

$$
P\big(\lvert X - \mu \rvert \ge t\big) = P\big((X - \mu)^2 \ge t^2\big) \le \frac{\operatorname{Var}(X)}{t^2} .
$$

An average has variance $$\sigma^2/n$$, so $$P(\lvert \bar X - \mu \rvert \ge t) \le \sigma^2/(n t^2)$$. For every fixed $$t$$ this goes to 0 as $$n$$ grows, which proves the law of large numbers.

Chebyshev uses only the variance, so its bound is often far above the true probability. If you also know that the values lie between 0 and 1, **Hoeffding's inequality** gives a bound that shrinks exponentially in $$n$$ instead of like $$1/n$$. This is the case for test accuracy, the average of a 1 for each correct answer and a 0 for each wrong one:

$$
P\big(\lvert \bar X - \mu \rvert \ge t\big) \le 2 e^{-2 n t^2} .
$$

The idea of the proof is to apply Markov to $$e^{\lambda \sum_i X_i}$$, where $$\lambda$$ is a positive number chosen to make the bound as small as possible. Since $$e^{a + b} = e^a e^b$$ and the $$X_i$$ are independent, its expectation is a product of $$n$$ factors, and a product of $$n$$ factors shrinks exponentially in $$n$$.

**Comparing them.** How likely are 100 fair flips to give 60 or more heads, or 40 or fewer? Count heads as 1 and tails as 0. The mean is 0.5, the variance of one flip is $$0.5 \cdot 0.5 = 0.25$$, and 60 heads mean an average of 0.6, so $$t = 0.1$$. The exact answer is 0.057. Hoeffding gives $$2e^{-2 \cdot 100 \cdot 0.01} = 2e^{-2} \approx 0.27$$ and Chebyshev $$0.25/(100 \cdot 0.01) = 0.25$$, so here Hoeffding is no better. At $$n = 1000$$ and the same $$t$$, Chebyshev gives 0.025 and Hoeffding $$2e^{-20} \approx 4 \times 10^{-9}$$.

The same formulas say how many test cases you need to measure an accuracy to within 5 percentage points ($$t = 0.05$$) with probability at least 95%. The bound must be at most 0.05. Chebyshev, with the largest possible variance 0.25, needs $$0.25/(0.05 \cdot 0.05^2) = 2{,}000$$ cases. Hoeffding needs $$\ln(2/0.05)/(2 \cdot 0.05^2) \approx 738$$. Both hold for every $$n$$. The [[Gaussian Distribution#The central limit theorem|central limit theorem]] says that the error approximately follows a bell curve, which gives a smaller number (about 385 cases here), but the approximation is only good when $$n$$ is large.

</details>

## Why weight initialization divides by the fan-in

A neuron in a neural network multiplies each of its $$n$$ inputs by a weight and adds the results: $$z = \sum_{i=1}^{n} w_i x_i$$. The number of inputs $$n$$ is called the **fan-in**. Before training starts, the weights are drawn at random. How large should they be?

**The problem.** Take $$n = 512$$ inputs, each about 1 or −1 in size, and weights with mean 0 and variance 1. Each term $$w_i x_i$$ then also has mean 0 and variance 1. The neuron adds 512 independent terms of variance 1, so $$z$$ has variance 512. Its mean is 0, so its standard deviation $$\sqrt{512} \approx 22.6$$ tells us how far from 0 it typically is. Neurons are arranged in layers, and each layer takes the outputs of the previous one as its inputs. So the next layer, if it also has 512 inputs per neuron, makes the numbers 22.6 times larger again, $$22.6 \cdot 22.6 \approx 512$$, and so on:

| Layer | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Typical size of the outputs (standard deviation) | 22.6 | 512 | 11,585 | 262,144 |

Computers store such numbers in formats with a limited range. The largest float16 (16-bit) number is 65,504, which is passed at the 4th layer. The largest float32 number, about $$3.4 \times 10^{38}$$, is passed after about 28 layers. Beyond the limit the computer stores "infinity", and the network can no longer be trained.

**The fix.** Give each weight a variance of $$1/512$$ instead of 1, that is, a typical size of $$1/22.6 \approx 0.044$$. The sum of 512 terms then has variance $$512 \cdot 1/512 = 1$$, and the numbers keep their size from layer to layer.

**The general calculation.** Let the weights be independent of each other and of the inputs, with mean 0 and variance $$s^2$$. We use twice that the expectation of a product of independent variables is the product of their expectations.

1. Each term has mean $$\mathbb{E}[w_i]\,\mathbb{E}[x_i] = 0$$. With mean 0, its variance is its mean square, $$\mathbb{E}[w_i^2 x_i^2] = s^2\,\mathbb{E}[x_i^2]$$.
2. The terms are uncorrelated, meaning that their covariance is 0 (for $$i \ne j$$, $$\mathbb{E}[w_i x_i w_j x_j] = \mathbb{E}[w_i]\,\mathbb{E}[w_j]\,\mathbb{E}[x_i x_j] = 0$$), so their variances add. If all inputs have the same mean square $$\mathbb{E}[x^2]$$, then $$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$.
3. Choosing $$s^2 = 1/n$$ gives $$\operatorname{Var}(z) = \mathbb{E}[x^2]$$, which equals the variance of the inputs when they have mean 0.

**With a ReLU.** Many networks apply the function ReLU between layers, which replaces negative numbers by 0. If positive and negative inputs are equally likely and equally large, half of the squares become 0, and $$\mathbb{E}[x^2]$$ is halved. To make up for the factor 1/2, **He initialization** uses twice the variance, $$s^2 = 2/n$$ ([[Initialization and Normalization]]).

The same calculation explains a factor $$1/\sqrt{d_k}$$ that you will meet in [[Attention]], the part of a language model that compares words with each other. It compares them by a dot product of two vectors with $$d_k$$ entries. If the entries are independent, with mean 0 and variance 1, the dot product is a sum of $$d_k$$ terms of variance 1, so it has variance $$d_k$$. Dividing it by $$\sqrt{d_k}$$ brings the variance back to 1.

## Covariance matrices

A **random vector** is a list of $$d$$ random numbers, $$\mathbf{X} = (X_1, \dots, X_d)$$, for example the height and the weight of a random person. Its mean $$\boldsymbol\mu$$ is the list of the $$d$$ means. The **covariance matrix** $$\Sigma$$ (capital sigma, not a sum sign here) is a $$d \times d$$ table of all covariances: the entry in row $$i$$ and column $$j$$ is $$\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$$. The diagonal holds the variances. In one formula, $$\Sigma = \mathbb{E}\big[(\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top\big]$$: a column times a row gives the table of all products of two entries.

What is it for? It gives the variance in **every direction** at once, meaning the variance of any weighted sum of the variables. Take two variables that each have variance 2, with covariance 1:

$$
\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

The rule for the variance of a sum gives:

- with weights $$(1, 1)$$, the sum $$X_1 + X_2$$ has variance $$2 + 2 + 2 \cdot 1 = 6$$;
- with weights $$(1, -1)$$, the difference $$X_1 - X_2$$ has variance $$2 + 2 - 2 \cdot 1 = 2$$.

The two variables tend to move together. Plotted as points in the plane, the data therefore spread more along the direction $$(1, 1)$$, where both grow, than along $$(1, -1)$$, where one grows and the other falls.

For any vector $$\mathbf{w}$$, the weighted sum $$\mathbf{w}^\top \mathbf{X}$$ is an ordinary random number, and $$\Sigma$$ gives its variance in one formula:

$$
\operatorname{Var}(\mathbf{w}^\top \mathbf{X}) = \mathbb{E}\big[\big(\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)\big)^2\big] = \mathbb{E}\big[\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top \mathbf{w}\big] = \mathbf{w}^\top \Sigma\, \mathbf{w} .
$$

With $$\mathbf{w} = (1, 1)$$, $$\Sigma\,\mathbf{w} = (3, 3)$$ and $$\mathbf{w}^\top \Sigma\,\mathbf{w} = 3 + 3 = 6$$, the same 6 as above. With $$\mathbf{w} = (1, -1)$$ it gives the 2. A longer $$\mathbf{w}$$ gives a larger variance in the same direction, so to compare directions, use vectors of length 1. Both vectors here have length $$\sqrt{2}$$. Dividing them by $$\sqrt{2}$$ divides the variances by 2, which gives 3 and 1.

Two things follow. First, $$\mathbf{w}^\top \Sigma \mathbf{w}$$ is a variance, so it is never negative. A symmetric matrix with this property is called **positive semi-definite**. Second, the direction of length 1 with the largest variance is the [[Eigenvalues and Eigenvectors|eigenvector]] of $$\Sigma$$ with the largest eigenvalue, and that eigenvalue is the variance along it. In the example this is the direction $$(1, 1)$$ with eigenvalue 3, because $$\Sigma\,(1, 1) = 3 \cdot (1, 1)$$. [[Principal Component Analysis]] computes these directions to find where data vary most. They are also the axes of the ellipses in the [[Gaussian Distribution]] note.

## Expectations across ML

- [[Loss Functions]]: a loss $$\ell(f(x), y)$$ measures how wrong the model's prediction $$f(x)$$ is when the true answer is $$y$$. What we want to make small is its average over all possible examples, the expected loss $$\mathbb{E}_{(x, y)}[\ell(f(x), y)]$$. The training loss is the average over the examples we have.
- [[Stochastic Gradient Descent]]: the gradient of a mini-batch of $$B$$ examples is an unbiased estimate of the gradient over all training data, and its variance is proportional to $$1/B$$.
- [[Overfitting and Generalization|Bias-Variance Tradeoff]]: the expected error on new data is the sum of the squared bias, the variance and the noise in the data.
- [[Initialization and Normalization]]: starting weights are chosen so that the outputs of the layers, called activations, keep about the same variance from layer to layer. Batch norm and layer norm rescale them to mean 0 and variance 1 during training.
- [[Entropy]] is an expectation too. It is the average of $$-\log p(X)$$, which is large when an unlikely value occurs and is called the surprise: $$\mathbb{E}[-\log p(X)]$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ is 0 with probability 0.5, 2 with probability 0.3 and 10 with probability 0.2. Compute its mean, variance and standard deviation.</summary>

$$\mathbb{E}[X] = 0 + 0.3 \cdot 2 + 0.2 \cdot 10 = 0.6 + 2 = 2.6$$. $$\mathbb{E}[X^2] = 0 + 0.3 \cdot 4 + 0.2 \cdot 100 = 21.2$$, so $$\operatorname{Var}(X) = 21.2 - 2.6^2 = 21.2 - 6.76 = 14.44$$ and $$\sigma = \sqrt{14.44} = 3.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ and $$Y$$ are independent with $$\operatorname{Var}(X) = 1$$ and $$\operatorname{Var}(Y) = 2$$. What is $$\operatorname{Var}(2X - 3Y + 5)$$?</summary>

$$2^2 \cdot 1 + (-3)^2 \cdot 2 = 4 + 18 = 22$$. A factor multiplies the variance by its square, so the minus sign disappears and the variances are still added. Adding 5 changes nothing. There is no covariance term because $$X$$ and $$Y$$ are independent.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You roll a fair die 60 times. On average, how many times does a 6 come right after another 6?</summary>

There are 59 neighbouring pairs (rolls 1 and 2, rolls 2 and 3, up to rolls 59 and 60), and each is "6 then 6" with probability $$1/6 \cdot 1/6 = 1/36$$. Let $$I_k = 1$$ if pair $$k$$ is "6 then 6", else 0. Pairs that share a roll are dependent, but linearity holds anyway: $$\mathbb{E}\big[\sum_k I_k\big] = 59/36 \approx 1.64$$ (see [Linearity of expectation](#linearity-of-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You raise the batch size from 32 to 128 independent examples. By what factor does the standard deviation of the mini-batch gradient change, and why?</summary>

It halves. The variance of an average of $$B$$ independent terms is $$\sigma^2 / B$$, so the standard deviation is $$\sigma/\sqrt{B}$$. The batch is $$128/32 = 4$$ times larger, and $$\sqrt{4} = 2$$. Four times the computation removes only half of the noise.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A layer has fan-in 256, inputs with mean 0 and variance 1, and independent weights with mean 0. What is $$\operatorname{Var}(z)$$ if the weights have variance 1, and if they have variance $$1/256$$?</summary>

$$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$ with $$n = 256$$. The inputs have mean 0 and variance 1, so $$\mathbb{E}[x^2] = 1$$. With $$s^2 = 1$$ the variance is 256 (standard deviation 16), and it is multiplied by 256 again at every further layer of the same size. With $$s^2 = 1/256$$ it is $$256 \cdot 1/256 = 1$$ and stays there from layer to layer.

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on expectation and variance, and on the sum of random variables.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on summary statistics and independence (means, covariances, sums of random variables).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.8 (Expectation, Variance and Covariance).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chapter 2, section 2.2 (Assessing Model Accuracy), for the bias–variance trade-off.
- [MIT 6.041, Lecture 12](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/3d68defe35d6265a9b882ef0f655f230_MIT6_041F10_L12.pdf): one-page slides on conditional expectation and the law of total variance, with a stick-breaking example.
- [CS229 notes on Hoeffding's inequality (John Duchi)](https://cs229.stanford.edu/extra-notes/hoeffding.pdf): Markov, Chebyshev, Chernoff and Hoeffding, each proved from the one before.
