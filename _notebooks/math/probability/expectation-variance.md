---
title: Expectation and Variance
updated: 2027-01-01
order: 2
tags: [probability]
aliases: [Expectation, Variance]
---

> **Why it matters.** A training loss is an expectation (the average loss over the data distribution), and a mini-batch gradient is a noisy estimate of one. Variance tells you how noisy: it explains why bigger batches give smoother training, why we normalize activations, and the bias–variance tradeoff in generalization.

**Builds on:** [[Random Variables and Distributions]] · [[Dot Product and Norms]]<br>**Leads to:** [[Gaussian Distribution]] · [[Sampling and Monte Carlo]] · [[Entropy]] · [[Stochastic Gradient Descent]] · [[Overfitting and Generalization]]
{: .nb-path}

## Balance point and spread

Two numbers say most of what you want to know about a random quantity: where its centre is, and how far it usually strays from there.

- The **expectation** (mean) is the balance point of the distribution: if the PMF were weights on a ruler, it is where the ruler balances. It is also the long-run average of many independent draws.
- The **variance** measures spread: the average squared distance from the mean. Its square root, the **standard deviation** $$\sigma$$, is in the same units as the data. You can read it as a typical distance from the mean.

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
- **The spread shrinks.** σ goes from 1.71 with one die to 0.85 with four and 0.54 with ten: high and low rolls cancel out.
- **Four times as many dice, half the spread.** Remember this rule; it returns at the end of the note.

Two distributions can have the same mean and very different spreads (Figure 1).

## Defining mean and variance

For a discrete random variable, the expectation is a probability-weighted average (a [[Dot Product]] of values and probabilities); for a continuous one it is an integral:

$$
\mathbb{E}[X] = \sum_x x\, p(x) \qquad \text{or} \qquad \mathbb{E}[X] = \int x\, p(x)\, dx .
$$

More generally, $$\mathbb{E}[g(X)] = \sum_x g(x)\, p(x)$$: weight each value of $$g$$ by how likely its input is. The **variance** is the expected squared distance from the mean $$\mu = \mathbb{E}[X]$$, and the **standard deviation** is its square root:

$$
\operatorname{Var}(X) = \mathbb{E}\big[(X - \mu)^2\big], \qquad \sigma = \sqrt{\operatorname{Var}(X)} .
$$

Why squared distance and not absolute distance? Squares make the algebra clean: as the sections below show, the variances of independent variables simply add, and no other common measure of spread does that.

In practice you compute a variance with a shortcut, $$\operatorname{Var}(X) = \mathbb{E}[X^2] - \mu^2$$.

To compute a variance, expand the square and use linearity (proved below):

$$
\mathbb{E}\big[(X - \mu)^2\big] = \mathbb{E}\big[X^2 - 2\mu X + \mu^2\big]
$$

$$
= \mathbb{E}[X^2] - 2\mu\,\mathbb{E}[X] + \mu^2
$$

$$
= \mathbb{E}[X^2] - \mu^2 .
$$

"Mean of the square minus square of the mean." Since a variance cannot be negative, this also proves $$\mathbb{E}[X^2] \ge (\mathbb{E}[X])^2$$. In general $$\mathbb{E}[g(X)] \ne g(\mathbb{E}[X])$$ when $$g$$ is not linear, and for $$g(x) = x^2$$ the gap is exactly the variance. For a convex $$g$$, such as $$x^2$$, the gap always has the same sign, $$\mathbb{E}[g(X)] \ge g(\mathbb{E}[X])$$: this is Jensen's inequality ([[Convexity]]).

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
<figcaption>Figure 1. Two dice with the same mean 3.5. The fair die spreads its mass evenly (σ ≈ 1.71); the "peaked" die puts 80% of its mass on 3 and 4 (σ ≈ 0.81). The green bars show one standard deviation on each side of the mean.</figcaption>
</figure>

**Fair die.** $$p(x) = 1/6$$ for $$x = 1, \dots, 6$$.

1. Mean: $$\mathbb{E}[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 21/6 = 3.5$$, a value the die can never show.
2. Second moment: $$\mathbb{E}[X^2] = (1 + 4 + 9 + 16 + 25 + 36)/6 = 91/6 \approx 15.17$$.
3. Variance: $$91/6 - 3.5^2 = 91/6 - 49/4 = 35/12 \approx 2.92$$, so $$\sigma \approx 1.71$$.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: what are the mean and variance of the peaked die?</summary>

$$P(2) = P(5) = 0.1$$, $$P(3) = P(4) = 0.4$$.

1. Mean: $$0.1 \cdot 2 + 0.4 \cdot 3 + 0.4 \cdot 4 + 0.1 \cdot 5 = 0.2 + 1.2 + 1.6 + 0.5 = 3.5$$.
2. $$\mathbb{E}[X^2] = 0.4 + 3.6 + 6.4 + 2.5 = 12.9$$, so $$\operatorname{Var} = 12.9 - 12.25 = 0.65$$ and $$\sigma \approx 0.81$$.

</details>

The mean and the variance answer different questions about a measurement: where it is centred, and how far a single draw strays. Figure 2 separates them with real data. When the true value is known, the gap between the mean and the truth is the **bias**, and the variance is the noise around the mean; a measurement can be good on one and bad on the other.

<figure class="nb-fig">
<img src="/assets/img/notebook/expectation-variance-peer-graders.png" alt="Three histograms of the grades G given by three peer graders, with grade from about 30 to 105 on the horizontal axis, probability on the vertical axis and a black vertical line at the correct grade of 70. Grader A: a wide histogram centred near 70, spread from about 35 to 100. Grader B: a narrow histogram centred on 70, almost all mass between 65 and 75. Grader C: an equally narrow histogram, but centred near 55, well left of the correct grade." width="680" loading="lazy">
<figcaption>Figure 2. Distributions of the grades three kinds of peer graders gave in a large online course, against the correct grade of 70 (black line). Grader A is right on average but has a large variance; grader B is right on average with a small variance; grader C has a small variance too, but its mean sits about 15 points too low. A small variance does not make C accurate: averaging many of C's grades converges to the wrong value.
<span class="nb-credit">Source: Chris Piech, <a href="https://chrispiech.github.io/probabilityForComputerScientists/en/part2/variance/">Probability for Computer Scientists</a>, "Variance".</span></figcaption>
</figure>

## Linearity of expectation

**Claim:** $$\mathbb{E}[aX + bY + c] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y] + c$$ for *any* $$X, Y$$, dependent or not.

Why does it always hold? Adding up a whole table by rows of (x + y) gives the same total as adding all the x parts first and all the y parts afterwards.

The proof for a sum uses only the joint distribution $$p(x, y)$$ and marginalization (from [[Random Variables and Distributions]]):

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

Constants come out of the sum the same way. Independence was never used, and that is what makes linearity so powerful.

**Example.** Shuffle $$n$$ hats and hand them back at random. How many people get their own hat, on average? Let $$I_k = 1$$ if person $$k$$ gets their own hat, else 0. Each has $$\mathbb{E}[I_k] = P(\text{own hat}) = 1/n$$. The $$I_k$$ are dependent, but linearity does not care:

$$
\mathbb{E}\Big[\sum_{k=1}^n I_k\Big] = \sum_{k=1}^n \frac1n = 1 ,
$$

for every $$n$$. Writing a count as a sum of indicators and taking expectations term by term is a standard trick.

## Variance of a sum

Means always add. Variances do not. One fair die has variance $$35/12 \approx 2.92$$, and here are three ways to add two such numbers:

| What you add | Variance of the sum |
|---|---|
| Two separate rolls | 5.83 |
| One roll, counted twice | 11.67 |
| The top and bottom faces of one die, which always add up to 7 | 0 |

In the second row the two numbers are high together and low together, so the sum spreads out more. In the third, one is high exactly when the other is low, so they cancel. To find the variance of a sum, you therefore need to know how the two numbers move together.

Write $$A = X - \mu_X$$ and $$B = Y - \mu_Y$$ for the distances from the means. The **covariance** is the average of their product:

$$
\operatorname{Cov}(X, Y) = \mathbb{E}[AB] = \mathbb{E}[(X - \mu_X)(Y - \mu_Y)] = \mathbb{E}[XY] - \mu_X \mu_Y .
$$

It is positive when $$X$$ and $$Y$$ tend to be above their means together, and negative when one tends to be above while the other is below.

The sum $$X + Y$$ minus its mean is $$A + B$$. Square it and take the average:

$$
\operatorname{Var}(X + Y) = \mathbb{E}\big[(A + B)^2\big] = \mathbb{E}[A^2] + \mathbb{E}[B^2] + 2\,\mathbb{E}[AB]
$$

$$
= \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y).
$$

In the table, the covariances are 0, 2.92 and −2.92.

The same centring gives the scaling rule. $$aX + c$$ minus its mean is $$a(X - \mu)$$, so $$\operatorname{Var}(aX + c) = a^2 \operatorname{Var}(X)$$. Shifting does not change spread; scaling by $$a$$ scales the standard deviation by $$\lvert a \rvert$$.

When $$X$$ and $$Y$$ are independent, being above average in one says nothing about the other. The products of the two deviations cancel out on average.

**Why independence removes the cross term.** If $$p(x, y) = p(x)\,p(y)$$, the double sum factorizes:

$$
\mathbb{E}[XY] = \sum_{x, y} x y\, p(x)\, p(y) = \Big(\sum_x x\, p(x)\Big)\Big(\sum_y y\, p(y)\Big) = \mu_X \mu_Y .
$$

So $$\operatorname{Cov}(X, Y) = 0$$ and **the variances of independent variables add**: $$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$$. Standard deviations do not add. They combine like the sides of a right triangle, $$\sigma_{X+Y} = \sqrt{\sigma_X^2 + \sigma_Y^2}$$, because independent errors partly cancel.

The converse is false: zero covariance does not imply independence. Take $$X$$ uniform on $$\{-1, 0, 1\}$$ and $$Y = X^2$$. Then $$\mathbb{E}[XY] = \mathbb{E}[X^3] = 0 = \mathbb{E}[X]\,\mathbb{E}[Y]$$, so the covariance is 0, yet $$Y$$ is completely determined by $$X$$. Covariance only sees *linear* association.

For many variables, the same expansion gives $$\operatorname{Var}\big(\sum_i X_i\big) = \sum_i \sum_j \operatorname{Cov}(X_i, X_j)$$: $$n$$ variances on the diagonal and $$n(n - 1)$$ covariances off it, all of which vanish under independence.

## Conditional expectation

Suppose 40% of deliveries go by bike, with mean 20 minutes and standard deviation 5. The other 60% go by car, with mean 35 and standard deviation 10. What are the mean and the variance over all deliveries?

Let $$X$$ be the delivery time and $$Y$$ the vehicle. The **conditional expectation** $$\mathbb{E}[X \mid Y = y]$$ is the ordinary mean of $$X$$ inside the group where $$Y = y$$: 20 for bikes and 35 for cars.

**The overall mean** is the average of the group means, weighted by group size: $$0.4 \cdot 20 + 0.6 \cdot 35 = 29$$ minutes.

**The overall variance** has two sources. Times vary within each group, and the two groups also have different means.

1. Within groups, average the two variances: $$0.4 \cdot 5^2 + 0.6 \cdot 10^2 = 70$$.
2. Between groups, take the variance of the group means around 29: $$0.4\,(20 - 29)^2 + 0.6\,(35 - 29)^2 = 32.4 + 21.6 = 54$$.
3. Total: $$70 + 54 = 124$$, so $$\sigma \approx 11.1$$ minutes.

Knowing the vehicle would remove 54 of the 124; the other 70 is noise that the vehicle cannot explain.

**The general rules.** Before you know the group, the group mean is itself random, because it depends on $$Y$$. It is then written $$\mathbb{E}[X \mid Y]$$. Averaging it gives the **law of total expectation**:

$$
\mathbb{E}\big[\mathbb{E}[X \mid Y]\big] = \sum_y p(y) \sum_x x\, p(x \mid y) = \sum_x x \sum_y p(x, y) = \mathbb{E}[X] .
$$

The split of the variance is the **law of total variance**:

$$
\operatorname{Var}(X) = \underbrace{\mathbb{E}\big[\operatorname{Var}(X \mid Y)\big]}_{\text{within groups}} + \underbrace{\operatorname{Var}\big(\mathbb{E}[X \mid Y]\big)}_{\text{between groups}} .
$$

To see why, write $$m(Y) = \mathbb{E}[X \mid Y]$$. Inside a group, $$\mathbb{E}[X^2 \mid Y] = \operatorname{Var}(X \mid Y) + m(Y)^2$$. Average over groups and subtract $$(\mathbb{E}[X])^2 = (\mathbb{E}[m(Y)])^2$$: what remains is the average within-group variance plus the variance of $$m(Y)$$.

Conditional expectations also matter for prediction. $$\mathbb{E}[X \mid Y]$$ is the best guess of $$X$$ from $$Y$$ in squared error, and so it is what a regression model tries to learn.

## Averaging shrinks noise

Let $$X_1, \dots, X_n$$ be independent copies of $$X$$ (mean $$\mu$$, variance $$\sigma^2$$) and $$\bar X = \frac1n \sum_i X_i$$. By linearity, $$\mathbb{E}[\bar X] = \frac1n \cdot n\mu = \mu$$. By the scaling rule and then additivity,

$$
\operatorname{Var}(\bar X) = \frac{1}{n^2} \operatorname{Var}\Big(\sum_i X_i\Big) = \frac{1}{n^2} \cdot n\sigma^2 = \frac{\sigma^2}{n} .
$$

The standard deviation falls as $$\sigma / \sqrt{n}$$: 100 samples give 10 times less noise, and the next factor of 10 costs 10,000 samples. This $$1/\sqrt{n}$$ law governs mini-batch gradients, Monte Carlo estimates and the error bars on benchmark scores. With correlated samples (duplicated data, consecutive video frames) the covariance terms survive and averaging helps less.

With dice: the average of 4 fair-die rolls still has mean 3.5 but variance $$(35/12)/4 = 35/48 \approx 0.73$$. The average of 100 rolls has $$\sigma \approx 1.71/10 = 0.17$$. This is exactly why a mini-batch of 100 examples gives a gradient about 10 times less noisy than a single example.

### Why the sample variance divides by n − 1

You measure distances to the middle of your own sample, because you do not know the true mean. A sample always sits a little closer to its own middle than to the true one.

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation</summary>

From data you do not know $$\mu$$, so you measure spread around the sample mean $$\bar X$$ instead. Split $$X_i - \bar X = (X_i - \mu) - (\bar X - \mu)$$, expand the square, and use $$\sum_i (X_i - \mu) = n(\bar X - \mu)$$:

$$
\sum_i (X_i - \bar X)^2 = \sum_i (X_i - \mu)^2 - 2(\bar X - \mu) \cdot n(\bar X - \mu) + n(\bar X - \mu)^2
$$

$$
= \sum_i (X_i - \mu)^2 - n(\bar X - \mu)^2 .
$$

Take expectations. The first sum has expectation $$n\sigma^2$$; the second term has $$n \cdot \sigma^2/n = \sigma^2$$ (previous section). So

$$
\mathbb{E}\Big[\sum_i (X_i - \bar X)^2\Big] = (n - 1)\,\sigma^2 .
$$

</details>

$$\bar X$$ sits in the middle of the data by construction, so distances to it are slightly too small on average. Dividing by $$n - 1$$ instead of $$n$$ removes this bias. The maximum-likelihood variance in [[Maximum Likelihood and MAP Estimation]] divides by $$n$$, so on average it is too small by exactly the factor $$(n-1)/n$$.

In code: NumPy's `np.var` divides by $$n$$ by default, PyTorch's `torch.var` by $$n - 1$$.

### The law of large numbers, and how far off you can be

That the average settles on $$\mu$$ as $$n$$ grows is the **law of large numbers**. Two short inequalities prove it.

The law does **not** say that luck evens out. After five heads in a row, the next flip is still 50/50. The early streak is not repaid; it is diluted by the many flips that follow.

<details class="nb-more" markdown="1">
<summary markdown="span">Markov, Chebyshev and Hoeffding: how far off can an average be?</summary>

**Markov.** If $$X \ge 0$$, then $$P(X \ge a) \le \mathbb{E}[X]/a$$: if more than a tenth of people earned over 10 times the average, their incomes alone would exceed the total. **Chebyshev** applies this to the squared distance from the mean:

$$
P\big(\lvert X - \mu \rvert \ge t\big) = P\big((X - \mu)^2 \ge t^2\big) \le \frac{\operatorname{Var}(X)}{t^2} .
$$

For an average, $$P(\lvert \bar X - \mu \rvert \ge t) \le \sigma^2/(n t^2)$$, which goes to 0 for every fixed $$t$$.

Chebyshev knows only the variance, so it is cautious. If the values also lie in $$[0, 1]$$ (accuracies, bounded losses), **Hoeffding's inequality** is exponentially better:

$$
P\big(\lvert \bar X - \mu \rvert \ge t\big) \le 2 e^{-2 n t^2} .
$$

The idea is to apply Markov to $$e^{\lambda \sum_i X_i}$$, which, by independence, turns into a product of $$n$$ factors; many small factors make an exponential.

**Comparing them.** How likely are 100 fair flips to give 60 or more heads, or 40 or fewer? The exact answer is 0.057. Hoeffding ($$t = 0.1$$) gives $$2e^{-2} \approx 0.27$$ and Chebyshev $$0.25/(100 \cdot 0.01) = 0.25$$: no gain yet. At $$n = 1000$$ Chebyshev gives 0.025 and Hoeffding $$2e^{-20} \approx 4 \times 10^{-9}$$. To know an accuracy within 5 points with 95% confidence, Chebyshev asks for 2,000 test cases and Hoeffding for 738. Both hold for every $$n$$. The [[Gaussian Distribution#The central limit theorem|central limit theorem]] gives the approximate *shape* of the error, and so tighter answers (about 385 cases here), but only for $$n$$ large enough.

</details>

## Why weight initialization divides by the fan-in

A neuron in a neural network multiplies each of its $$n$$ inputs by a weight and adds the results: $$z = \sum_{i=1}^{n} w_i x_i$$. The number of inputs $$n$$ is called the **fan-in**. Before training starts, the weights are drawn at random. How large should they be?

**The problem.** Take $$n = 512$$ inputs of typical size 1, and weights with mean 0 and variance 1. The neuron adds 512 independent terms of variance 1, so $$z$$ has variance 512 and a typical size of $$\sqrt{512} \approx 22.6$$. The next layer takes these larger numbers as its inputs and makes them 22.6 times larger again:

| Layer | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| Typical size of the outputs | 22.6 | 512 | 11,585 | 262,144 |

Computers store such numbers in formats with a limited range. The largest float16 (16-bit) number is 65,504, which is passed at the 4th layer. The largest float32 number, about $$3.4 \times 10^{38}$$, is passed after about 28 layers.

**The fix.** Give each weight a variance of $$1/512$$ instead of 1. The sum of 512 terms then has variance $$512 \cdot 1/512 = 1$$, and the numbers keep their size from layer to layer.

**The general calculation.** Let the weights be independent of each other and of the inputs, with mean 0 and variance $$s^2$$.

1. Each term has mean $$\mathbb{E}[w_i]\,\mathbb{E}[x_i] = 0$$ and variance $$\mathbb{E}[w_i^2 x_i^2] = s^2\,\mathbb{E}[x_i^2]$$.
2. The terms are uncorrelated (for $$i \ne j$$, $$\mathbb{E}[w_i x_i w_j x_j] = \mathbb{E}[w_i]\,\mathbb{E}[w_j]\,\mathbb{E}[x_i x_j] = 0$$), so their variances add: $$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$.
3. Choosing $$s^2 = 1/n$$ gives $$\operatorname{Var}(z) = \mathbb{E}[x^2]$$, which equals the variance of the inputs when they have mean 0.

**With a ReLU.** Many networks apply the function ReLU between layers, which replaces negative numbers by 0. This zeroes half of a symmetric input and halves $$\mathbb{E}[x^2]$$, so He initialization uses $$s^2 = 2/n$$ to compensate ([[Initialization and Normalization]]).

The same count explains the $$1/\sqrt{d_k}$$ in [[Attention]]: a dot product of two random $$d_k$$-dimensional vectors whose entries are independent, with mean 0 and variance 1, has variance $$d_k$$, and dividing by $$\sqrt{d_k}$$ brings it back to 1.

## Covariance matrices

For a random vector $$\mathbf{X} \in \mathbb{R}^d$$ with mean $$\boldsymbol\mu$$, the **covariance matrix** collects all pairwise covariances, $$\Sigma_{ij} = \operatorname{Cov}(X_i, X_j)$$, or in one formula $$\Sigma = \mathbb{E}\big[(\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top\big]$$. The diagonal holds the variances of the coordinates.

What is it for? It gives the variance in **every direction** at once. Take two variables that each have variance 2, with covariance 1:

$$
\Sigma = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

The rule for the variance of a sum gives:

- along $$(1, 1)$$, the sum $$X_1 + X_2$$ has variance $$2 + 2 + 2 \cdot 1 = 6$$;
- along $$(1, -1)$$, the difference $$X_1 - X_2$$ has variance $$2 + 2 - 2 \cdot 1 = 2$$.

The two variables tend to move together, so the data spread more along $$(1, 1)$$ than along $$(1, -1)$$.

For any vector $$\mathbf{w}$$, the weighted sum $$\mathbf{w}^\top \mathbf{X}$$ is an ordinary random number, and $$\Sigma$$ gives its variance in one formula:

$$
\operatorname{Var}(\mathbf{w}^\top \mathbf{X}) = \mathbb{E}\big[\big(\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)\big)^2\big] = \mathbb{E}\big[\mathbf{w}^\top (\mathbf{X} - \boldsymbol\mu)(\mathbf{X} - \boldsymbol\mu)^\top \mathbf{w}\big] = \mathbf{w}^\top \Sigma\, \mathbf{w} .
$$

With $$\mathbf{w} = (1, 1)$$ it returns the 6 above, and with $$\mathbf{w} = (1, -1)$$ the 2. To compare directions fairly, use vectors of length 1. Both vectors here have squared length 2, so dividing by 2 gives variances 3 and 1.

Two consequences. First, $$\mathbf{w}^\top \Sigma \mathbf{w} \ge 0$$ for every $$\mathbf{w}$$ (it is a variance), so $$\Sigma$$ is symmetric positive semi-definite. Second, the unit direction with the most spread maximizes $$\mathbf{w}^\top \Sigma \mathbf{w}$$; that is the top [[Eigenvalues and Eigenvectors|eigenvector]] of $$\Sigma$$, and the spread along it is the top eigenvalue. This is what [[Principal Component Analysis]] computes, and it is the geometry behind the elliptical contours of the multivariate [[Gaussian Distribution]].

## Expectations across ML

- [[Loss Functions]]: the quantity we really want to minimize is the expected loss $$\mathbb{E}_{(x, y)}[\ell(f(x), y)]$$; the training loss is its sample average.
- [[Stochastic Gradient Descent]]: a mini-batch gradient is an unbiased estimate of the full gradient with variance $$\propto 1/B$$ for batch size $$B$$.
- [[Overfitting and Generalization|Bias-Variance Tradeoff]]: expected test error splits into bias², variance and noise.
- [[Initialization and Normalization]]: weight initializations are chosen so activations keep roughly constant variance from layer to layer; batch/layer norm rescale activations to mean 0, variance 1.
- [[Entropy]] is an expectation too: the average surprise $$\mathbb{E}[-\log p(X)]$$.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ is 0 with probability 0.5, 2 with probability 0.3 and 10 with probability 0.2. Compute its mean, variance and standard deviation.</summary>

$$\mathbb{E}[X] = 0 + 0.6 + 2 = 2.6$$. $$\mathbb{E}[X^2] = 0 + 0.3 \cdot 4 + 0.2 \cdot 100 = 21.2$$, so $$\operatorname{Var}(X) = 21.2 - 2.6^2 = 21.2 - 6.76 = 14.44$$ and $$\sigma = 3.8$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">$$X$$ and $$Y$$ are independent with $$\operatorname{Var}(X) = 1$$ and $$\operatorname{Var}(Y) = 2$$. What is $$\operatorname{Var}(2X - 3Y + 5)$$?</summary>

$$4 \cdot 1 + 9 \cdot 2 = 22$$. Constants scale the variance by their square, the shift by 5 changes nothing, and the minus sign does not make variances subtract: $$(-3)^2 = 9$$. Independence removes the covariance term.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You roll a fair die 60 times. On average, how many times does a 6 come right after another 6?</summary>

There are 59 neighbouring pairs, and each is "6 then 6" with probability $$1/36$$. Let $$I_k$$ indicate pair $$k$$; overlapping pairs are dependent, but linearity does not care: $$\mathbb{E}\big[\sum_k I_k\big] = 59/36 \approx 1.64$$ (see [Linearity of expectation](#linearity-of-expectation)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You raise the batch size from 32 to 128 independent examples. By what factor does the standard deviation of the mini-batch gradient change, and why?</summary>

It halves. The variance of an average of $$B$$ independent terms is $$\sigma^2 / B$$, so the standard deviation goes like $$1/\sqrt{B}$$, and $$\sqrt{128/32} = 2$$. Four times the compute buys only half the noise.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A layer has fan-in 256, inputs with mean 0 and variance 1, and independent weights with mean 0. What is $$\operatorname{Var}(z)$$ if the weights have variance 1, and if they have variance $$1/256$$?</summary>

$$\operatorname{Var}(z) = n\, s^2\, \mathbb{E}[x^2]$$. With $$s^2 = 1$$ that is 256 (standard deviation 16), and it grows by that factor at every layer. With $$s^2 = 1/256$$ it stays at 1, which is the point of scaling the initialization by the fan-in.

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the parts on expectation and variance, and on the sum of random variables.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on summary statistics and independence (means, covariances, sums of random variables).
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.8 (Expectation, Variance and Covariance).
- [An Introduction to Statistical Learning](https://www.statlearning.com/): chapter 2, section 2.2 (Assessing Model Accuracy), for the bias–variance trade-off.
- [MIT 6.041, Lecture 12](https://ocw.mit.edu/courses/6-041-probabilistic-systems-analysis-and-applied-probability-fall-2010/3d68defe35d6265a9b882ef0f655f230_MIT6_041F10_L12.pdf): one-page slides on conditional expectation and the law of total variance, with a stick-breaking example.
- [CS229 notes on Hoeffding's inequality (John Duchi)](https://cs229.stanford.edu/extra-notes/hoeffding.pdf): Markov, Chebyshev, Chernoff and Hoeffding, each proved from the one before.
