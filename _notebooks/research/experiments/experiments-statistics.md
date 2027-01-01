---
title: Experiments and Statistics
updated: 2027-01-01
order: 3
tags: [experiments, statistics]
aliases: [Statistical Significance, Ablations, Random Seeds]
---

> **Why it matters.** Train the same model twice with different random seeds and the test accuracy moves, often by more than the improvement a paper claims. Without a little statistics you cannot tell a real gain from a lucky seed, a lucky test set or a lucky choice among many tries. This note covers the few tools that settle most questions: standard errors over seeds, paired comparisons, the bootstrap, corrections for many comparisons, and how to design and report ablations.

**Builds on:** [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Leads to:** [[Data Quality]] · [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Git on the Command Line]] · [[Users, Permissions and Scripts]] · [[Reading Papers]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## One run is one sample

A training run is a random experiment. The random seed controls the weight initialization, the order of the mini-batches, the augmentations, the dropout masks; and some GPU kernels (atomic additions in reductions) are not deterministic even with a fixed seed. Change any of these and you get a different model with a different test score.

Suppose method A scores 85.1% and method B 85.6% on one seed each. If the seed-to-seed standard deviation of each method is 0.4 points, this 0.5-point gap says almost nothing: two runs of A alone often differ by that much. The score of one run is a single draw from a distribution. What you want to compare is the distributions, or at least their means, and for that you need several draws and a measure of their spread.

There are two sources of noise, and it helps to keep them apart:

- **Training noise** (seed variance): how much the score changes when you retrain on the same data. It answers "is this training *procedure* better?"
- **Test-set noise** (sampling variance): the test set is a finite sample from the population of future inputs. Even a fixed model's accuracy on 1,000 test cases has a standard error of $$\sqrt{p(1 - p)/n}$$, about 1.1 points at $$p = 0.85$$ ([[Train, Validation and Test Sets]] works this out). It answers "is this *model* better on the population?"

Both are real, and published comparisons often ignore both.

## The standard error of a mean over seeds

Run the method with $$n$$ seeds and get scores $$x_1, \dots, x_n$$. Treat them as independent draws with mean $$\mu$$ and variance $$\sigma^2$$. The natural estimate of $$\mu$$ is the sample mean $$\bar x = \frac{1}{n} \sum_i x_i$$. How precise is it? By the rules for [[Expectation and Variance|variance]], for independent draws

$$
\operatorname{Var}(\bar x) = \operatorname{Var}\Big(\frac{1}{n}\sum_{i=1}^n x_i\Big)
$$

$$
= \frac{1}{n^2} \sum_{i=1}^n \operatorname{Var}(x_i)
$$

$$
= \frac{1}{n^2} \cdot n \sigma^2 = \frac{\sigma^2}{n}.
$$

So the **standard error** of the mean is $$\sigma / \sqrt{n}$$: four times as many seeds halve it. We do not know $$\sigma$$, so we estimate it with the sample standard deviation

$$
s = \sqrt{\frac{1}{n - 1} \sum_{i=1}^n (x_i - \bar x)^2 }.
$$

The divisor is $$n - 1$$, not $$n$$, because the deviations are measured from $$\bar x$$, which was fitted to the same data and sits closer to them than $$\mu$$ does; dividing by $$n - 1$$ makes $$s^2$$ unbiased.

### Confidence intervals with few seeds

A **95% confidence interval** is a range around $$\bar x$$, built so that in 95% of repeated experiments it contains the true mean $$\mu$$. For Gaussian scores with a known $$\sigma$$, it is $$\bar x$$ plus or minus 1.96 standard errors, often rounded to "± 2 standard errors".

With few seeds this rule is too optimistic, because we do not know $$\sigma$$ and use the estimate $$s$$ instead. Three seeds can land close together by luck. Then $$s$$ is too small, and so is the interval. To still be right 95% of the time, the interval has to be wider, and the fewer the seeds, the wider:

| seeds $$n$$ | standard errors on each side |
|---|---|
| 3 | 4.303 |
| 5 | 2.776 |
| 10 | 2.262 |
| very many | 1.96 |

With only 3 seeds the interval is more than twice as wide as the "± 2 standard errors" rule suggests.

These numbers come from the **Student $$t$$ distribution**, which $$(\bar x - \mu) / (s / \sqrt{n})$$ follows when the scores are roughly Gaussian. It looks like the [[Gaussian Distribution|normal]] with heavier tails. Its shape depends on $$n - 1$$, called the **degrees of freedom**: how many independent deviations went into $$s$$. Writing $$t_{n-1,\,0.975}$$ for the number in the table (it leaves 2.5% above it, and by symmetry 2.5% below its negative), the interval is

$$
\bar x \pm t_{n-1,\,0.975} \cdot \frac{s}{\sqrt{n}} .
$$

**Five seeds by hand.** Method A gives accuracies 84.9, 85.4, 85.0, 85.8, 85.3.

1. Mean: $$\bar x = 426.4 / 5 = 85.28$$.
2. Deviations: $$-0.38, 0.12, -0.28, 0.52, 0.02$$; squares sum to $$0.508$$.
3. Standard deviation: $$s = \sqrt{0.508 / 4} = 0.356$$.
4. Standard error: $$0.356 / \sqrt 5 = 0.159$$.
5. 95% interval: $$85.28 \pm 2.776 \times 0.159 = 85.28 \pm 0.44$$, that is $$[84.84, 85.72]$$.

Note the difference between the numbers. The standard deviation, 0.36, describes how much *one run* varies: it tells a reader what to expect when they rerun your code. The standard error, 0.16, describes how precisely the *mean* is known. A table that says "85.28 ± 0.36" must say which one the ± is, and over how many seeds.

## Paired comparisons of two methods

Method B, run with the same five seeds, gives 85.4, 85.7, 85.6, 86.2, 85.5: mean 85.68, standard deviation 0.31. Is B better?

**Unpaired comparison.** Treat the two sets as independent samples. The difference of means is 0.40, and its standard error is

$$
\sqrt{\frac{s_A^2}{n} + \frac{s_B^2}{n}} = \sqrt{\frac{0.127}{5} + \frac{0.097}{5}} = 0.212 .
$$

So the gap is $$t = 0.40 / 0.212 = 1.89$$ standard errors wide. Is that a lot? A **p-value** answers this: it is the probability of a gap at least this large, in either direction, if the two methods were in truth equally good ([more on p-values](#p-values-power-and-how-many-seeds)). Here it is about 0.10 (Welch's $$t$$ test, about 7.9 degrees of freedom), so luck alone would produce such a gap in about one experiment in ten. Not convincing: the two clouds of points overlap (Figure 1, left).

**Paired comparison.** But the runs are not independent: seed $$i$$ of A and seed $$i$$ of B share the initialization and data order, and in Figure 1 the seeds that are good for A are good for B too. Look at the per-seed differences $$d_i = x_i^B - x_i^A$$: 0.5, 0.3, 0.6, 0.4, 0.2. Their mean is 0.40, their standard deviation $$s_d = 0.158$$, so

$$
t = \frac{\bar d}{s_d / \sqrt n} = \frac{0.40}{0.158 / \sqrt 5} = \frac{0.40}{0.0707} = 5.66,
$$

with 4 degrees of freedom: p ≈ 0.005, and a 95% interval for the improvement of $$0.40 \pm 2.776 \times 0.0707 = [0.20, 0.60]$$. B wins on every seed.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Five seeds of method A and method B: the clouds overlap, but every seed improves when paired">
<line class="grid" x1="60" y1="182.2" x2="290" y2="182.2"/>
<text class="ts" x="54" y="186.2" text-anchor="end">84.8</text>
<line class="grid" x1="60" y1="146.7" x2="290" y2="146.7"/>
<text class="ts" x="54" y="150.7" text-anchor="end">85.2</text>
<line class="grid" x1="60" y1="111.1" x2="290" y2="111.1"/>
<text class="ts" x="54" y="115.1" text-anchor="end">85.6</text>
<line class="grid" x1="60" y1="75.6" x2="290" y2="75.6"/>
<text class="ts" x="54" y="79.6" text-anchor="end">86.0</text>
<line class="grid" x1="60" y1="40.0" x2="290" y2="40.0"/>
<text class="ts" x="54" y="44.0" text-anchor="end">86.4</text>
<line class="ax" x1="60" y1="206" x2="60" y2="34"/>
<text class="tb tc" x="175" y="22">accuracy per seed (%)</text>
<line class="cm" x1="120" y1="173.3" x2="240" y2="128.9"/>
<circle class="f1" cx="120" cy="173.3" r="5"/>
<circle class="f2" cx="240" cy="128.9" r="5"/>
<text class="ts" x="110" y="177.3" text-anchor="end">s1</text>
<line class="cm" x1="120" y1="128.9" x2="240" y2="102.2"/>
<circle class="f1" cx="120" cy="128.9" r="5"/>
<circle class="f2" cx="240" cy="102.2" r="5"/>
<text class="ts" x="110" y="132.9" text-anchor="end">s2</text>
<line class="cm" x1="120" y1="164.4" x2="240" y2="111.1"/>
<circle class="f1" cx="120" cy="164.4" r="5"/>
<circle class="f2" cx="240" cy="111.1" r="5"/>
<text class="ts" x="110" y="168.4" text-anchor="end">s3</text>
<line class="cm" x1="120" y1="93.3" x2="240" y2="57.8"/>
<circle class="f1" cx="120" cy="93.3" r="5"/>
<circle class="f2" cx="240" cy="57.8" r="5"/>
<text class="ts" x="110" y="97.3" text-anchor="end">s4</text>
<line class="cm" x1="120" y1="137.8" x2="240" y2="120.0"/>
<circle class="f1" cx="120" cy="137.8" r="5"/>
<circle class="f2" cx="240" cy="120.0" r="5"/>
<text class="ts" x="110" y="141.8" text-anchor="end">s5</text>
<text class="t tc" x="120" y="222">method A</text><text class="ts tc" x="120" y="238">85.28 ± 0.36</text>
<text class="t tc" x="240" y="222">method B</text><text class="ts tc" x="240" y="238">85.68 ± 0.31</text>
<line class="grid" x1="370" y1="200.0" x2="530" y2="200.0"/>
<text class="ts" x="364" y="204.0" text-anchor="end">-0.2</text>
<line class="ax" x1="370" y1="168.0" x2="530" y2="168.0"/>
<text class="ts" x="364" y="172.0" text-anchor="end">0</text>
<line class="grid" x1="370" y1="136.0" x2="530" y2="136.0"/>
<text class="ts" x="364" y="140.0" text-anchor="end">+0.2</text>
<line class="grid" x1="370" y1="104.0" x2="530" y2="104.0"/>
<text class="ts" x="364" y="108.0" text-anchor="end">+0.4</text>
<line class="grid" x1="370" y1="72.0" x2="530" y2="72.0"/>
<text class="ts" x="364" y="76.0" text-anchor="end">+0.6</text>
<line class="grid" x1="370" y1="40.0" x2="530" y2="40.0"/>
<text class="ts" x="364" y="44.0" text-anchor="end">+0.8</text>
<text class="tb tc" x="450" y="22">paired difference B − A</text>
<circle class="f3" cx="400" cy="88.0" r="5"/>
<circle class="f3" cx="425" cy="120.0" r="5"/>
<circle class="f3" cx="450" cy="72.0" r="5"/>
<circle class="f3" cx="475" cy="104.0" r="5"/>
<circle class="f3" cx="500" cy="136.0" r="5"/>
<rect class="f3" x="378" y="72.6" width="144" height="62.7" fill-opacity="0.15"/>
<line class="c3 dash" x1="378" y1="104.0" x2="522" y2="104.0"/>
<text class="ts tc" x="450" y="222">mean 0.40, 95% CI [0.20, 0.60]</text>
<text class="ts tc" x="450" y="238">seeds s1 … s5, left to right</text>
</svg>
<figcaption>Figure 1. The same ten runs analysed two ways. Left: five seeds of A (blue) and of B (orange), mean ± standard deviation below. The two sets overlap, and an unpaired test gives p ≈ 0.10. Lines join runs that share a seed: every line goes up. Right: the per-seed differences B − A, with their mean (dashed) and 95% confidence interval (shaded). Pairing removes the seed-to-seed variation that both methods share, and the improvement is clear (p ≈ 0.005).</figcaption>
</figure>

### Why pairing helps

The variance of a difference is

$$
\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B).
$$

When the seed affects both methods the same way, the covariance is positive and subtracts. Here the correlation between A and B across seeds is 0.90: $$0.127 + 0.097 - 2 \times 0.90 \times 0.356 \times 0.311 = 0.025 = 0.158^2$$. The unpaired test ignores the covariance and so overstates the noise by a factor of $$\sqrt{0.224 / 0.025} \approx 3$$.

Pairing pays off only if the pairs share something that moves both scores: the same data splits, the same test examples, the same batch order and, where the architectures allow it, the same initialization. A shared seed number does not guarantee any of this.

The two networks behind Figure 2 (below) are an example. They have different widths, so one seed gives them different initial weights. It also gives them different batch orders, because scikit-learn draws the weights and the shuffling from one generator. Over 200 shared seeds the correlation between their accuracies is $$-0.08$$, with a 95% interval of $$[-0.21, 0.06]$$: no sign that a good seed for one is a good seed for the other.

Pairing such runs is still valid, but it removes no noise. It even costs something, because five differences leave only 4 degrees of freedom, fewer than the unpaired test has, and the test has to be more cautious. With 5 seeds drawn from these runs, the paired test finds the better network half of the time, the unpaired test nearly two thirds of the time. Estimate the correlation from earlier runs before you count on it.

### McNemar's test

The same idea works over the test set, for two fixed models. Both models are scored on the same 1,000 cases. Cases where both are right or both are wrong say nothing about which is better. Only the **discordant** cases count: say A is right and B wrong on $$n_{10} = 22$$ cases, B right and A wrong on $$n_{01} = 40$$. B's accuracy is higher by $$(40 - 22)/1000 = 1.8$$ points.

If the two models were equally good, each discordant case would be equally likely to go either way, so $$n_{01}$$ would be Binomial($$62$$, 0.5), with mean 31 and standard deviation $$\sqrt{62 \times 0.25} = 3.94$$. The observed 40 is

$$
z = \frac{n_{01} - n_{10}}{\sqrt{n_{01} + n_{10}}} = \frac{18}{\sqrt{62}} = 2.29
$$

standard deviations away (the same thing as $$(40 - 31)/3.94$$), a two-sided p of about 0.02 (the exact binomial test gives 0.03). An unpaired comparison of two accuracies near 0.85 on 1,000 cases each has a standard error of $$\sqrt{2 \times 0.85 \times 0.15 / 1000} = 0.016$$ for the difference, so $$z = 0.018/0.016 = 1.13$$ and p = 0.26. Same data, very different conclusions, because the unpaired test pretends the two models were scored on different cases.

## The bootstrap

Accuracy has a simple standard-error formula. AUC, F1, the [[Evaluation Metrics|expected calibration error]] or a median survival time do not. The **bootstrap** gets an error bar for any of them by simulation. The idea: we want to know how the metric would vary across many test sets drawn from the population; we have only one test set; so we use it as a stand-in for the population and draw new test sets from it.

1. From the $$n$$ test cases, draw $$n$$ cases **with replacement** (some appear twice, some not at all).
2. Compute the metric on this resample.
3. Repeat $$B$$ times ($$B$$ = 1,000 to 10,000).
4. The 2.5th and 97.5th percentiles of the $$B$$ values form a 95% **percentile interval**.

Each case is left out of a given resample with probability $$(1 - 1/n)^n \to e^{-1} \approx 0.368$$, so each resample contains about 63% of the distinct cases, some of them several times. The spread of the resampled metric approximates the spread across real test sets. It works well for metrics that are smooth averages; it is less reliable for very small test sets, or for metrics driven by a handful of cases (the extreme tail, a rare class with 5 positives).

To compare two models, use the **paired bootstrap**: draw the resample indices once and score *both* models on the same resample, then take percentiles of the difference. That keeps the pairing that made McNemar's test powerful.

### Resampling groups

The bootstrap assumes the resampled units are independent. Often they are not: 50 photos uploaded by one user share the user's camera, lighting and favourite subjects; 50 utterances from one speaker share the voice and the microphone; 50 image patches from one patient's scan share the patient. Call the shared source a **group**.

Items from one group repeat part of the same information. In the extreme case where a user's 50 photos are all identical, they count as one photo, not as 50. Real photos lie in between, and the correlation $$\rho$$ between two items of the same group says where: 0 means independent, 1 means identical.

The **design effect** turns this into a number. With $$m$$ items per group, it is $$1 + (m-1)\rho$$, and it says by what factor the variance of the mean is larger than for independent items. Take 100 users with 50 photos each and $$\rho = 0.3$$:

1. The design effect is $$1 + 49 \times 0.3 = 15.7$$.
2. The 5,000 photos carry about as much information as $$5000 / 15.7 \approx 318$$ independent photos.
3. A photo-level bootstrap, or a photo-level standard error, would make the interval about $$\sqrt{15.7} \approx 4$$ times too narrow.

The fix is to resample **groups** (a cluster bootstrap): draw users with replacement and keep all their photos. More generally, resample at the level at which the data are independent, the same level at which you split ([[Train, Validation and Test Sets]]).

**Where the formula comes from.** Let each item have variance $$\sigma^2$$. The sum over one group has $$m$$ variances $$\sigma^2$$ and $$m(m-1)$$ covariances $$\rho\sigma^2$$, one for each ordered pair of items. With $$k$$ independent groups, the mean over all $$km$$ items has variance

$$
\operatorname{Var}(\bar x) = \frac{k\big(m\sigma^2 + m(m-1)\rho\sigma^2\big)}{(km)^2} = \frac{\sigma^2}{km}\,\big(1 + (m - 1)\rho\big).
$$

The first factor is the variance for independent items, and the second is the design effect.

## p-values, power, and how many seeds

A **p-value** is the probability, if there were no real difference, of a result at least as extreme as the one observed. It is not the probability that the null hypothesis is true, and a large p-value does not show the methods are equal; it may only show that the experiment was too small to tell. Confidence intervals usually say more: the paired interval $$[0.20, 0.60]$$ above says both that B is better and by roughly how much.

Before running, ask how many seeds you need. The answer depends on two sizes: the true difference $$\delta$$ you want to detect, and the seed standard deviation $$\sigma$$ that hides it.

1. With $$n$$ seeds per method, the difference of the two means has standard error $$\sigma\sqrt{2/n}$$. More seeds make it smaller.
2. At the usual level $$\alpha = 0.05$$, a difference counts as significant when it is at least 1.96 standard errors from zero.
3. A true difference of exactly 1.96 standard errors would pass only half of the time, since the measured value falls below the true one as often as above it. For an 80% chance of passing, called a **power** of 80%, the true difference must lie another 0.84 standard errors higher.

So $$\delta$$ has to be $$1.96 + 0.84 = 2.8$$ standard errors, that is $$\delta = 2.8\,\sigma\sqrt{2/n}$$. Solving for $$n$$ gives the number of seeds per method:

$$
n \approx \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2} = \frac{2 \times (1.96 + 0.84)^2\, \sigma^2}{\delta^2} \approx \frac{15.7\, \sigma^2}{\delta^2}.
$$

Here $$z_{1-\alpha/2} = 1.96$$ and $$z_{1-\beta} = 0.84$$ are the two numbers above, read from the normal distribution, with $$1 - \beta = 0.8$$ the power. To detect a gain equal to one seed standard deviation ($$\delta = \sigma$$) takes about 16 seeds per method. Half a standard deviation takes about 63. That is why single-seed comparisons of small gains are mostly noise.

**Pairing can save seeds.** The formula becomes $$n \approx 7.8\, \sigma_d^2 / \delta^2$$, where the paired differences have variance $$\sigma_d^2 = 2\sigma^2(1 - \rho)$$ and $$\rho$$ is the correlation between the paired scores. By this formula $$\rho = 0.9$$ cuts the number of seeds to a tenth, and $$\rho = 0$$ saves nothing. With only a few pairs a t test needs more than the formula says: 4 seeds instead of 1.6 for $$\rho = 0.9$$ and $$\delta = \sigma$$. When runs are expensive, spend effort on making comparisons paired and the test set large before buying more seeds.

<figure class="nb-fig">
<div class="nb-widget" data-widget="seed-variance" data-config='{"gap":0.4,"sd":0.35,"seeds":3,"rho":0}'></div>
<figcaption>Try it: two methods whose true accuracies differ by δ = 0.4 points, with a seed-to-seed standard deviation σ = 0.35 (simulated, Gaussian scores). Left: one experiment, each seed a dot, with the mean and its 95% t interval. Right: the difference of the means over 2,000 repeated experiments; orange bars are experiments in which the worse method A came out ahead. With 3 seeds that happens about 8% of the time, and a t-test confirms the real gain only about once in seven. Drop to 1 seed (A ahead 21% of the time, and no error bar at all), add seeds until the histogram clears zero, or raise the same-seed correlation ρ to 0.9 and see how few seeds the paired test needs. Set the gap to 0 to count false positives.</figcaption>
</figure>

## Many comparisons

Test 20 ideas that do nothing, each at $$\alpha = 0.05$$. The chance that at least one looks significant is

$$
1 - (1 - 0.05)^{20} = 0.64 .
$$

With 100 comparisons it is 0.994. This is the multiple-comparisons problem, and research workflows produce it constantly: many ablations, many datasets, many metrics, many checkpoints, many subgroups ("it works on the subgroup of short documents").

The **Bonferroni** correction follows from the union bound. If each of $$m$$ tests is run at level $$\alpha / m$$, then

$$
P(\text{any false positive}) \le \sum_{j=1}^{m} P(\text{test } j \text{ false positive}) \le m \cdot \frac{\alpha}{m} = \alpha .
$$

It holds whatever the dependence between tests, and it is conservative. **Holm's** step-down version is uniformly more powerful with the same guarantee: sort the p-values $$p_{(1)} \le \dots \le p_{(m)}$$, compare $$p_{(j)}$$ with $$\alpha / (m - j + 1)$$, and reject until the first one that fails. When many hypotheses are screened and a few false discoveries are acceptable, control the **false discovery rate** with the Benjamini–Hochberg procedure instead.

The quieter version of the same problem is selection: picking the best of many hyperparameter settings, checkpoints or prompts and reporting its score. That number is biased upward (the winner's curse in [[Train, Validation and Test Sets]]). The remedy is to select on validation data and report the selected model, once, on data that played no part in the selection.

Adding seeds until the result turns significant is the same mistake in another form. Take two identical methods with 3 seeds each; while $$p \ge 0.05$$, add one seed to both and test again, up to 10 seeds. In 40,000 simulated experiments (Gaussian scores, Welch's $$t$$ test) this rule found a "difference" 14% of the time instead of 5%. Fix the number of seeds before you start. If the first runs look promising, confirm with new seeds and test only those.

Figure 2 checks three claims of this note (the two kinds of noise, the number of seeds, the false positives of many comparisons) on 400 real training runs: small neural networks classifying the scikit-learn digits.

<figure class="nb-fig">
<img src="/assets/img/notebook/experiments-statistics-seeds.png" alt="Three panels. a: histograms of the test accuracy of one small network, once across 200 random seeds (standard deviation 0.34 points) and once across 200 bootstrap resamples of the 719 test cases for a single trained model (standard deviation 0.62 points). b: the chance that an unpaired t-test finds a 0.53-point improvement at p below 0.05, against the number of seeds per method; measured values rise from 0.08 at 2 seeds to 0.65 at 5, 0.89 at 8 and 1.0 at 20, below the normal approximation at small n. c: histogram of 5,000 p-values from comparing two groups of 5 seeds of the same method; the histogram is flat, 4.0% of p-values fall below 0.05, and 60% of batches of 20 comparisons contain at least one." loading="lazy">
<figcaption>Figure 2. Three claims of this note, measured with 200 seeds of two small networks. (a) The two kinds of noise: here, drawing other test cases moves the accuracy more (0.62 points) than changing the seed (0.34). (b) The chance of detecting B's real advantage of 0.53 points: 5 seeds find it 65% of the time, 8 seeds 89%. (c) Comparing A with itself 5,000 times: 4% of the p-values still fall below 0.05, and most batches of 20 comparisons contain a false alarm. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook (models trained on a server CPU).</span></figcaption>
</figure>

## Test-set reuse

Every time you look at the test score and then change something, the test set leaks a little into your choices. How much can a fixed test set tolerate?

Start with models that were all fixed *in advance*, before anyone saw a test result. With $$n = 10{,}000$$ test cases, this is how far the measured error can be from the true one, for all models at once, with 95% probability:

| models tested | largest gap $$\varepsilon$$ |
|---|---|
| 1 | 0.014 |
| 20 | 0.018 |
| 1,000 | 0.023 |

A thousand models cost little more than one, which is why large shared test sets stay useful for a long time.

**Where the numbers come from.** For one fixed model, the measured error $$\widehat{\text{err}}$$ is an average over $$n$$ independent cases, each between 0 and 1. Hoeffding's inequality says that such an average is rarely far from the true error:

$$
P\big(\lvert \widehat{\text{err}} - \text{err} \rvert > \varepsilon\big) \le 2 e^{-2 n \varepsilon^2}.
$$

With $$k$$ models, the chance that at least one estimate is off by more than $$\varepsilon$$ is at most $$k$$ times as large. Setting this total to $$\delta$$, the failure probability you accept (here 0.05), gives $$2k\, e^{-2n\varepsilon^2} = \delta$$, and so

$$
\varepsilon = \sqrt{\frac{\ln(2k/\delta)}{2n}} .
$$

The number of models $$k$$ appears only inside the logarithm, so the gap grows very slowly.

**What breaks the guarantee.** Research rarely works with models fixed in advance. Each new model is designed after looking at the previous scores, which is called **adaptive** reuse. Then the guarantee no longer holds, and overfitting to the test set can be much faster.

Practical rules:

- Develop on validation data; touch the test set only for final numbers.
- When the model must work on new sources, keep an **external** test set, from a source (another site, device, organization or time period) that contributed nothing to development, locked until the end. It measures both the test-set noise and the [[Distribution Shift]] that matters at deployment.
- If you must report many test evaluations, say how many, and treat small differences between them as noise.

## Designing ablations

An **ablation** removes or changes one component of a method to measure its contribution. Good ablations answer a specific question, and the same statistics apply to them.

- **Change one thing per row, from the full method.** "Full method minus component X" isolates X in the presence of the others. "Baseline plus X" measures X alone. The two can disagree when components interact; when interactions are plausible, a small factorial design (all $$2^k$$ on/off combinations of $$k$$ components, feasible for $$k \le 3$$) measures them directly.
- **Retune what depends on the change.** Removing a normalization layer or a regularizer can change the best learning rate. If you tune only the full method, every ablation is run at someone else's optimum and looks worse than it is. Give each variant the same tuning budget, as [[Hyperparameter Tuning]] recommends for baselines.
- **Hold the compute fixed** when the component changes cost: a variant with 30% more FLOPs should be compared with a baseline trained 30% longer, or both should be plotted against compute.
- **Use the same seeds and splits across rows**, so rows can be compared pairwise, and run enough seeds for the differences you care about.
- **Report every ablation you ran**, including those that did not support the story.

## Reporting results

A results table that others can trust says:

- **the statistic and the count**: "mean ± standard deviation over 5 seeds" (or standard error, or 95% CI; say which);
- **how hyperparameters were chosen**, on which data, and with what budget for each method, including baselines;
- **the unit of evaluation and of resampling**: users, documents or individual items; the split (by user, by source, by time);
- **paired tests or paired bootstrap intervals** for the key comparisons, with the correction used if there are many;
- **every seed**, ideally, in an appendix or as dots on the plot, not only the mean: Figure 1 tells more than any summary.

Round to the precision the error bars support. "85.283 ± 0.356" claims a precision the experiment does not have; "85.3 ± 0.4 (5 seeds, s.d.)" is honest.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Four seeds give accuracies 90.1, 90.5, 89.9 and 90.3. Compute the mean, the standard deviation and the standard error of the mean.</summary>

Mean $$\bar x = 360.8 / 4 = 90.2$$. Deviations $$-0.1, 0.3, -0.3, 0.1$$, squares summing to $$0.20$$, so $$s = \sqrt{0.20 / 3} = 0.258$$ (divisor $$n - 1 = 3$$). Standard error $$0.258 / \sqrt 4 = 0.129$$. The first describes one run's spread, the second how precisely the mean is known ([The standard error of a mean over seeds](#the-standard-error-of-a-mean-over-seeds)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two fixed models are scored on the same 1,000 test cases: A is right and B wrong on 10 of them, B right and A wrong on 26. Which test do you use, and what does it give?</summary>

McNemar's test, which uses only the 36 discordant cases: $$z = (26 - 10)/\sqrt{26 + 10} = 16/6 = 2.67$$, a two-sided p of about 0.008. Cases where both models agree carry no information about which is better ([McNemar's test](#mcnemars-test)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your test set has 5,000 photos from 100 users, and a bootstrap over photos gives a suspiciously narrow interval for accuracy. What went wrong, and how do you fix it?</summary>

Photos from the same user are correlated, so they are not independent units, and resampling them individually understates the variance by the design effect $$1 + (m - 1)\rho$$. Use a cluster bootstrap: draw users with replacement and keep all of each user's photos ([Resampling groups](#resampling-groups)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You ran 20 ablations and one of them improves the score with $$p = 0.03$$. Can you report it as a significant gain?</summary>

Not on that alone. If all 20 did nothing, the chance that at least one reaches $$p < 0.05$$ is $$1 - 0.95^{20} = 0.64$$. Under Bonferroni each test must pass $$0.05 / 20 = 0.0025$$, which $$0.03$$ does not; report all 20 and treat this one as a lead to re-test with fresh seeds ([Many comparisons](#many-comparisons)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a paired comparison over shared seeds often detect a difference that an unpaired test misses on the same runs?</summary>

$$\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B)$$. When a seed that is good for A is also good for B, the covariance is positive and cancels much of the seed-to-seed noise; the unpaired test ignores it and overstates the noise ([Why pairing helps](#why-pairing-helps)).

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 5 "Resampling Methods" (section 5.2, the bootstrap) and ch. 13 "Multiple Testing" (family-wise error rate, Bonferroni and Holm, false discovery rate).
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the chapters on the bootstrap and p-values, and the central limit theorem behind standard errors.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.4 on estimators, bias, variance and the standard error of the mean.
- Dror et al., "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing" (ACL 2018): which test to use for which metric, paired tests and the bootstrap.
- Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (MLSys 2021): how data order, initialization and data sampling each contribute to benchmark variance, and how to compare methods under it.
- Henderson et al., "Deep Reinforcement Learning that Matters" (AAAI 2018): a cautionary study of how seeds and implementation details change reported results.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Seeds, test cases and p-values, measured. Method A is a one-hidden-layer network with 16 units, method B one with 32 (scikit-learn MLPs), each trained with 200 seeds on the same 1,078 digit images and tested on the same 719.

(a) The two kinds of noise for method A. Across seeds the test accuracy has a standard deviation of 0.34 points (mean 96.91%). Resampling the 719 test cases of one trained model gives 0.62 points, as √(p(1 − p)/n) predicts (0.64). Here the test set is the larger source of noise.

(b) How many seeds an unpaired Welch t-test needs to detect B's real advantage of 0.53 points (seed s.d. 0.31), from 2,000 simulated experiments per n drawn from the 200 runs. The normal approximation n ≈ 15.7σ²/δ² gives 5.3 seeds for 80% power. The measured power is lower at small n, because the t test pays for estimating σ: 0.65 at 5 seeds, 0.89 at 8, and 0.08 at 2.

(c) A/A tests: 5,000 comparisons of 5 seeds of A against 5 other seeds of A. The p-values are spread evenly, 4.0% fall below 0.05, and in 60% of batches of 20 such comparisons at least one is "significant" (the formula 1 − 0.95²⁰ gives 64%).

</div>
