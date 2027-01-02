---
title: Experiments and Statistics
updated: 2027-01-02
order: 3
tags: [experiments, statistics]
aliases: [Statistical Significance, Ablations, Random Seeds]
---

> **Why it matters.** A random seed is the number that fixes the random choices of a training run. Train the same model twice with different seeds and the test accuracy changes, and the change can be larger than the improvement a paper claims. Without a little statistics you cannot tell a real gain from a lucky seed, a lucky test set or a lucky choice among many tries. This note covers the few tools that settle most of these questions: the standard error of a mean over seeds, comparing two methods seed by seed, the bootstrap (an error bar by resampling the test set), corrections for making many comparisons, and how to design and report ablations, which are experiments that remove one part of a method to see what it contributes.

**Builds on:** [[Expectation and Variance]] · [[Gaussian Distribution]] · [[Train, Validation and Test Sets]] · [[Evaluation Metrics]] · [[Hyperparameter Tuning]]<br>**Leads to:** [[Data Quality]] · [[Distribution Shift]] · [[Calibration and Uncertainty]] · [[Git on the Command Line]] · [[Users, Permissions and Scripts]] · [[Reading Papers]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## One run is one sample

A training run is a random experiment. The random seed controls the starting values of the weights, the order of the mini-batches, the random changes made to the training examples (augmentation) and which units dropout switches off. Even with a fixed seed, some GPU operations can give slightly different results each time: they add up many numbers in parallel, in whatever order the numbers arrive, and the rounding depends on that order. Change any of these and you get a different model with a different test score.

Suppose method A scores 85.1% and method B 85.6% on one seed each. The gap is 0.5 points (percentage points). Suppose also that the scores of each method have a standard deviation of 0.4 points from seed to seed, and roughly a Gaussian distribution. Then the difference between two runs of A alone has a standard deviation of $$\sqrt{0.4^2 + 0.4^2} = 0.57$$ points, and it exceeds 0.5 points in about 38% of such pairs. So this gap says almost nothing about which method is better. The score of one run is a single draw from the distribution of scores the method can give. What you want to compare is the two distributions, or at least their means, and for that you need several draws and a measure of their spread.

There are two sources of noise, and they answer different questions:

- **Training noise** (seed variance): how much the score changes when you retrain on the same data. It answers "is this training *procedure* better?"
- **Test-set noise** (sampling variance): the test set is a finite sample from the population of future inputs. Another sample would give another accuracy, even for a fixed model. If the model's true accuracy is $$p$$ and the test set has $$n$$ cases, the measured accuracy has a standard deviation of $$\sqrt{p(1 - p)/n}$$, which is called its standard error ([[Train, Validation and Test Sets]] works this out). For $$p = 0.85$$ and $$n = 1{,}000$$ it is $$\sqrt{0.85 \times 0.15 / 1000} = 0.011$$, or 1.1 points. It answers "is this *model* better on the population?"

A comparison that reports one run on one test set, without error bars, shows neither.

## The standard error of a mean over seeds

Run the method with $$n$$ seeds and get scores $$x_1, \dots, x_n$$. Treat them as independent draws from one distribution with mean $$\mu$$ and variance $$\sigma^2$$. The mean $$\mu$$ is the score you would get by averaging over endlessly many seeds, and $$\sigma$$ is the standard deviation from seed to seed. We know neither. The natural estimate of $$\mu$$ is the average of the scores we have, the sample mean $$\bar x = \frac{1}{n} \sum_i x_i$$. How precise is it? With $$n$$ other seeds it would come out a little different, so we ask for its variance. Two rules for [[Expectation and Variance|variance]] are enough: a constant factor comes out squared, and the variances of independent draws add up. So

$$
\operatorname{Var}(\bar x) = \operatorname{Var}\Big(\frac{1}{n}\sum_{i=1}^n x_i\Big)
$$

$$
= \frac{1}{n^2} \sum_{i=1}^n \operatorname{Var}(x_i)
$$

$$
= \frac{1}{n^2} \cdot n \sigma^2 = \frac{\sigma^2}{n}.
$$

The standard deviation of $$\bar x$$ is the square root of this, $$\sigma / \sqrt{n}$$. It is called the **standard error** of the mean. Four times as many seeds halve it, because $$\sqrt{4n} = 2\sqrt{n}$$. We do not know $$\sigma$$, so we estimate it from the scores with the sample standard deviation

$$
s = \sqrt{\frac{1}{n - 1} \sum_{i=1}^n (x_i - \bar x)^2 }.
$$

The divisor is $$n - 1$$, not $$n$$. The deviations $$x_i - \bar x$$ are measured from the average of these same scores, and the sum of squares is smaller around that average than around any other value, including the true mean $$\mu$$. Dividing by $$n$$ would therefore give a variance that is too small on average. Dividing by $$n - 1$$ corrects this exactly: averaged over many repeated experiments, $$s^2$$ equals $$\sigma^2$$. Such an estimate is called **unbiased**.

### Confidence intervals with few seeds

A **95% confidence interval** is a range around $$\bar x$$, built so that in 95% of repeated experiments it contains the true mean $$\mu$$. A Gaussian variable falls within 1.96 standard deviations of its mean 95% of the time. So for Gaussian scores with a known $$\sigma$$, the interval is $$\bar x$$ plus or minus 1.96 standard errors, which people round to "± 2 standard errors".

With few seeds this rule gives an interval that is too narrow, because we do not know $$\sigma$$ and use the estimate $$s$$ instead. Three seeds can land close together by luck. Then $$s$$ is too small, and so is the interval. To still be right 95% of the time, the interval has to be wider, and the fewer the seeds, the wider:

| seeds $$n$$ | standard errors on each side |
|---|---|
| 3 | 4.303 |
| 5 | 2.776 |
| 10 | 2.262 |
| very many | 1.96 |

With only 3 seeds the interval has to reach 4.303 standard errors to each side, more than twice what the "± 2 standard errors" rule says.

These numbers come from the **Student $$t$$ distribution**, which $$(\bar x - \mu) / (s / \sqrt{n})$$ follows when the scores are roughly Gaussian. This is the distance between the sample mean and the true mean, counted in estimated standard errors. Its distribution looks like the [[Gaussian Distribution|normal]] distribution but has heavier tails: values far from 0 are more common, because $$s$$ is sometimes too small. The shape depends on $$n - 1$$, called the **degrees of freedom**. That is how many of the $$n$$ deviations in $$s$$ are free to vary: they always sum to 0, so the last one follows from the others. Write $$t_{n-1,\,0.975}$$ for the number in the table. The 0.975 means that 97.5% of the distribution lies below it and 2.5% above. By symmetry another 2.5% lies below its negative, which leaves 95% in between. The interval is

$$
\bar x \pm t_{n-1,\,0.975} \cdot \frac{s}{\sqrt{n}} .
$$

**Five seeds by hand.** Method A gives accuracies 84.9, 85.4, 85.0, 85.8, 85.3.

1. Mean: the five scores sum to 426.4, so $$\bar x = 426.4 / 5 = 85.28$$.
2. Deviations from the mean: $$-0.38, 0.12, -0.28, 0.52, 0.02$$ (the first is $$84.9 - 85.28$$). Their squares sum to $$0.508$$.
3. Standard deviation: divide by $$n - 1 = 4$$ and take the root, $$s = \sqrt{0.508 / 4} = 0.356$$.
4. Standard error: $$s / \sqrt{n} = 0.356 / \sqrt 5 = 0.159$$.
5. 95% interval, with 2.776 from the table row for 5 seeds: $$85.28 \pm 2.776 \times 0.159 = 85.28 \pm 0.44$$, that is $$[84.84, 85.72]$$.

The standard deviation and the standard error say different things. The standard deviation, 0.36, describes how much *one run* varies: it tells a reader what to expect when they rerun your code. The standard error, 0.16, describes how precisely the *mean* is known. A table that says "85.28 ± 0.36" must say which one the ± is, and over how many seeds.

## Paired comparisons of two methods

Method B, run with the same five seeds, gives 85.4, 85.7, 85.6, 86.2, 85.5. The same steps give a mean of 85.68 and a standard deviation of $$\sqrt{0.388 / 4} = 0.311$$. Is B better than A?

**Unpaired comparison.** Treat the two sets of five scores as independent samples. The difference of means is $$85.68 - 85.28 = 0.40$$. Each mean has variance $$s^2 / n$$, and for independent samples the variances add, also when we subtract. With $$s_A^2 = 0.508 / 4 = 0.127$$ and $$s_B^2 = 0.388 / 4 = 0.097$$, the standard error of the difference is

$$
\sqrt{\frac{s_A^2}{n} + \frac{s_B^2}{n}} = \sqrt{\frac{0.127}{5} + \frac{0.097}{5}} = 0.212 .
$$

So the gap is $$t = 0.40 / 0.212 = 1.89$$ standard errors wide. This ratio is called the $$t$$ statistic. Is 1.89 a lot? A **p-value** answers this: it is the probability of a gap at least this large, in either direction, if the two methods were in truth equally good ([more on p-values](#p-values-power-and-how-many-seeds)). We read it from the Student $$t$$ distribution, as the share of values beyond 1.89 or −1.89. The version for two samples is Welch's $$t$$ test, which allows the two methods to have different spreads and computes the degrees of freedom from them, here about 7.9. The p-value is about 0.10, so luck alone would produce such a gap in about one experiment in ten. That is weak evidence, and in Figure 1 (left) the two sets of points overlap.

**Paired comparison.** But the runs are not independent: seed $$i$$ of A and seed $$i$$ of B share the initialization and data order, and in Figure 1 the seeds that are good for A are good for B too. Look at the difference within each seed, $$d_i = x_i^B - x_i^A$$, where $$x_i^B$$ is B's score with seed $$i$$. For seed 1 it is $$85.4 - 84.9 = 0.5$$, and the five differences are 0.5, 0.3, 0.6, 0.4, 0.2. Now treat these five numbers as one sample. Their mean is $$\bar d = 0.40$$ and their standard deviation is $$s_d = \sqrt{0.10 / 4} = 0.158$$, so the mean is

$$
t = \frac{\bar d}{s_d / \sqrt n} = \frac{0.40}{0.158 / \sqrt 5} = \frac{0.40}{0.0707} = 5.66,
$$

standard errors away from 0. Five differences leave $$5 - 1 = 4$$ degrees of freedom, and the $$t$$ distribution then gives p ≈ 0.005. The 95% interval for the improvement again uses the 2.776 for five values: $$0.40 \pm 2.776 \times 0.0707 = [0.20, 0.60]$$. It does not contain 0, and B wins on every seed.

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

The **covariance** $$\operatorname{Cov}(x^A, x^B)$$ measures whether two scores move together: it is positive when a seed with a high score for A tends to give a high score for B. The variance of a difference is

$$
\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B).
$$

When the covariance is positive, it makes the difference less noisy. In our example the correlation between A and B over the five seeds is 0.90, and the covariance is the correlation times the two standard deviations, $$0.90 \times 0.356 \times 0.311$$. So the variance of the difference is $$0.127 + 0.097 - 2 \times 0.90 \times 0.356 \times 0.311 = 0.025$$, which is $$0.158^2$$, the $$s_d^2$$ found above. The unpaired test leaves the covariance out and works with $$0.127 + 0.097 = 0.224$$. In standard deviations, it overstates the noise by a factor of $$\sqrt{0.224 / 0.025} \approx 3$$.

Pairing pays off only if the pairs share something that moves both scores: the same data splits, the same test examples, the same batch order and, where the architectures allow it, the same initialization. Giving both runs the same seed number does not guarantee any of this.

The two networks behind Figure 2 (below) are an example. They are small classifiers of handwritten digits, trained with the Python library scikit-learn. They have different widths (numbers of hidden units), so one seed gives them different initial weights. It also gives them different batch orders, because scikit-learn draws the weights and the shuffling one after the other from the same stream of random numbers, and the wider network uses up more of them for its weights. Over 200 shared seeds the correlation between their accuracies is $$-0.08$$, with a 95% interval of $$[-0.21, 0.06]$$. This interval contains 0, so there is no sign that a good seed for one is a good seed for the other.

Pairing such runs is still valid, but it removes no noise. It even costs something, because five differences leave only 4 degrees of freedom, fewer than the roughly 8 of the unpaired test, and with fewer degrees of freedom the gap must be more standard errors wide to count. With 5 seeds drawn from these runs, the paired test finds the better network (p below 0.05) half of the time, the unpaired test nearly two thirds of the time. Estimate the correlation from earlier runs before you count on it.

### McNemar's test

Pairing also works over the test cases instead of the seeds, when you compare two trained models. Both models are scored on the same 1,000 cases. Cases where both are right or both are wrong say nothing about which is better. Only the **discordant** cases count: say A is right and B wrong on $$n_{10} = 22$$ cases, B right and A wrong on $$n_{01} = 40$$. In the subscripts the first digit is for A and the second for B, with 1 for right and 0 for wrong. B's accuracy is higher by $$(40 - 22)/1000 = 1.8$$ points.

If the two models were equally good, each discordant case would be equally likely to go either way, like a fair coin. There are $$22 + 40 = 62$$ of them, so $$n_{01}$$ would be the number of heads in 62 coin flips. This is the Binomial(62, 0.5) distribution, with mean $$62 \times 0.5 = 31$$ and standard deviation $$\sqrt{62 \times 0.5 \times 0.5} = 3.94$$. The observed 40 is $$(40 - 31)/3.94 = 2.29$$ standard deviations above that mean. Written with the two counts, the same number is

$$
z = \frac{n_{01} - n_{10}}{\sqrt{n_{01} + n_{10}}} = \frac{18}{\sqrt{62}} = 2.29 .
$$

A normal variable lies at least 2.29 standard deviations from its mean, on either side, with probability about 0.02, and that is the p-value (counting the coin flips exactly, without the normal approximation, gives 0.03).

Compare this with an unpaired test. Suppose both accuracies are near 0.85. Each has variance $$0.85 \times 0.15 / 1000$$, and the variances add, so the difference has a standard error of $$\sqrt{2 \times 0.85 \times 0.15 / 1000} = 0.016$$. The gap of 1.8 points is 0.018, so $$z = 0.018/0.016 = 1.13$$ and p = 0.26. The data are the same, but this test no longer finds a difference, because it treats the two models as if they had been scored on different cases.

## The bootstrap

Accuracy has a simple standard-error formula, the $$\sqrt{p(1-p)/n}$$ from above. Many other metrics do not. Examples from [[Evaluation Metrics]] are AUC (how well the scores rank positives above negatives), F1 (precision and recall combined in one number) and the expected calibration error (how far the stated confidence is from the actual accuracy). The **bootstrap** gets an error bar for any of them by simulation. The idea: we want to know how the metric would vary across many test sets drawn from the population; we have only one test set; so we use it as a stand-in for the population and draw new test sets from it.

1. From the $$n$$ test cases, draw $$n$$ cases **with replacement** (some appear twice, some not at all).
2. Compute the metric on this resample.
3. Repeat this many times, for example 1,000 to 10,000 times.
4. Sort the values you got. The value with 2.5% of them below it and the value with 2.5% of them above it (the 2.5th and 97.5th percentiles) form a 95% **percentile interval**.

How different is a resample from the original test set? One draw misses a given case with probability $$1 - 1/n$$, and all $$n$$ draws miss it with probability $$(1 - 1/n)^n$$. For large $$n$$ this is close to $$e^{-1} \approx 0.368$$. So each resample contains about 63% of the cases, some of them several times.

The spread of the metric over the resamples approximates its spread over real test sets. The approximation is good when many cases each contribute a little to the metric, as they do for accuracy. It is less reliable for very small test sets, or when a handful of cases decide the metric, such as the recall on a rare class with 5 positives: the resamples can only repeat those 5.

To compare two models, use the **paired bootstrap**: in each repetition, draw one resample of cases, score *both* models on it, and record the difference. Then take the percentiles of these differences. Both models always see the same cases, as in McNemar's test, so cases that are hard for both do not add noise to the difference.

### Resampling groups

The bootstrap assumes that the cases it draws are independent. In many datasets they are not: 50 photos uploaded by one user share the user's camera, lighting and favourite subjects; 50 utterances from one speaker share the voice and the microphone; 50 image patches from one patient's scan share the patient. Call the shared source a **group**.

Items from one group repeat part of the same information. In the extreme case where a user's 50 photos are all identical, they count as one photo, not as 50. Real photos lie in between, and the correlation $$\rho$$ between two items of the same group says where: 0 means independent, 1 means identical.

The **design effect** turns this into a number. With $$m$$ items per group, it is $$1 + (m-1)\rho$$, and it says by what factor the variance of the mean is larger than for independent items. Take 100 users with 50 photos each and $$\rho = 0.3$$:

1. The design effect is $$1 + 49 \times 0.3 = 15.7$$.
2. The 5,000 photos carry about as much information as $$5000 / 15.7 \approx 318$$ independent photos.
3. A photo-level bootstrap, or a photo-level standard error, would make the interval about $$\sqrt{15.7} \approx 4$$ times too narrow. The root is there because a standard error is the root of a variance.

The fix is to resample **groups** (a cluster bootstrap): draw users with replacement and keep all their photos. More generally, resample at the level at which the data are independent, the same level at which you split ([[Train, Validation and Test Sets]]).

**Where the formula comes from.** Let each item have variance $$\sigma^2$$, and let there be $$k$$ groups of $$m$$ items. The variance of a sum is the sum of all variances plus the covariances of all pairs. For one group that is $$m$$ variances $$\sigma^2$$ and $$m(m-1)$$ covariances, one for each ordered pair of items, and each covariance is correlation times variance, $$\rho\sigma^2$$. The groups are independent, so the variances of the $$k$$ group sums add. The mean divides the total by $$km$$, which divides the variance by $$(km)^2$$:

$$
\operatorname{Var}(\bar x) = \frac{k\big(m\sigma^2 + m(m-1)\rho\sigma^2\big)}{(km)^2} = \frac{\sigma^2}{km}\,\big(1 + (m - 1)\rho\big).
$$

The first factor is the variance for independent items, and the second is the design effect.

## p-values, power, and how many seeds

A **p-value** is the probability, if there were no real difference, of a result at least as extreme as the one observed. "No real difference" is called the **null hypothesis**. The p-value is not the probability that the null hypothesis is true: it is computed by assuming that it is. And a high p-value does not show that the methods are equal; the experiment may have been too small to tell. A confidence interval says more. The paired interval $$[0.20, 0.60]$$ above says that B is better, since it lies entirely above 0, and that the gain is between about 0.2 and 0.6 points.

Before running, ask how many seeds you need. The answer depends on two sizes: the true difference $$\delta$$ you want to detect, and the seed standard deviation $$\sigma$$ that hides it.

1. With $$n$$ seeds per method, the difference of the two means has standard error $$\sigma\sqrt{2/n}$$: each mean has variance $$\sigma^2/n$$, and the two add. More seeds make it smaller.
2. Decide which p-value is low enough to call a difference **significant**. This threshold is the **level** $$\alpha$$, and the usual choice is $$\alpha = 0.05$$: when there is no real difference, you accept a false alarm 5% of the time. With $$\alpha = 0.05$$, and for a normal distribution, a measured difference is significant when it is at least 1.96 standard errors from zero.
3. A true difference of exactly 1.96 standard errors would pass only half of the time, since the measured value falls below the true one as often as above it. For an 80% chance of passing, called a **power** of 80%, the true difference must lie another 0.84 standard errors higher, because a normal variable stays above "its mean minus 0.84 standard deviations" 80% of the time.

So $$\delta$$ has to be $$1.96 + 0.84 = 2.8$$ standard errors, that is $$\delta = 2.8\,\sigma\sqrt{2/n}$$. Square both sides, $$\delta^2 = 2.8^2\,\sigma^2 \cdot 2/n$$, and solve for $$n$$, the number of seeds per method:

$$
n \approx \frac{2\,(z_{1-\alpha/2} + z_{1-\beta})^2\,\sigma^2}{\delta^2} = \frac{2 \times (1.96 + 0.84)^2\, \sigma^2}{\delta^2} \approx \frac{15.7\, \sigma^2}{\delta^2}.
$$

Here $$z_{1-\alpha/2} = 1.96$$ and $$z_{1-\beta} = 0.84$$ are the two numbers above, read from the normal distribution: $$z_q$$ is the value that a standard normal variable stays below with probability $$q$$. The letter $$\beta$$ is the chance of missing the real difference, here 0.2, so $$1 - \beta = 0.8$$ is the power.

To detect a gain equal to one seed standard deviation ($$\delta = \sigma$$) takes about 16 seeds per method. For a gain of half a standard deviation, $$\delta^2$$ is four times smaller, and it takes about 63. With one seed each, a gain of this size is hidden by the seed noise.

**Pairing can save seeds.** Now the sample is the $$n$$ differences, and their mean has standard error $$\sigma_d / \sqrt{n}$$, where $$\sigma_d$$ is the standard deviation of one difference. Setting $$\delta = 2.8\,\sigma_d / \sqrt{n}$$ gives $$n \approx 7.8\, \sigma_d^2 / \delta^2$$, since $$2.8^2 \approx 7.8$$. If $$\rho$$ is the correlation between the two scores of a pair, then $$\sigma_d^2 = 2\sigma^2(1 - \rho)$$. With $$\rho = 0$$ this is $$2\sigma^2$$, and we are back at the 16 seeds for $$\delta = \sigma$$: pairing saves nothing. With $$\rho = 0.9$$ it is $$0.2\,\sigma^2$$, a tenth of that, and the formula gives 1.6 seeds. The formula uses the normal distribution, though, and with only a few pairs the $$t$$ test needs more: 4 seeds instead of 1.6. When runs are expensive, spend effort on making comparisons paired and the test set large before buying more seeds.

<figure class="nb-fig">
<div class="nb-widget" data-widget="seed-variance" data-config='{"gap":0.4,"sd":0.35,"seeds":3,"rho":0}'></div>
<figcaption>Try it: two methods whose true accuracies differ by δ = 0.4 points, with a seed-to-seed standard deviation σ = 0.35 (simulated, Gaussian scores). Left: one experiment, each seed a dot, with the mean and its 95% confidence interval from the t distribution. Right: the difference of the means over 2,000 repeated experiments; orange bars are experiments in which the worse method A came out ahead. With 3 seeds that happens about 8% of the time, and a t-test confirms the real gain only about once in seven. Drop to 1 seed (A ahead 21% of the time, and no error bar at all), add seeds until the histogram clears zero, or raise the same-seed correlation ρ to 0.9 and see how few seeds the paired test needs. Set the gap to 0 to count false positives, the experiments that report a difference where there is none.</figcaption>
</figure>

## Many comparisons

Test 20 ideas that do nothing, each at level $$\alpha = 0.05$$. Each test stays quiet with probability $$1 - 0.05 = 0.95$$, and if the tests are independent, all 20 stay quiet with probability $$0.95^{20} = 0.36$$. So the chance that at least one looks significant is

$$
1 - (1 - 0.05)^{20} = 0.64 .
$$

With 100 comparisons it is 0.994. This is the multiple-comparisons problem. It appears whenever you compare many ablations, datasets, metrics, checkpoints (copies of the model saved during training) or subgroups ("it works on the subgroup of short documents").

The **Bonferroni** correction divides the level by the number of tests. Here $$m$$ stands for that number. With $$m = 20$$, each test must reach $$p < 0.05 / 20 = 0.0025$$. It follows from the union bound: the probability that at least one of several events happens is at most the sum of their probabilities. If each of the $$m$$ tests is run at level $$\alpha / m$$, then

$$
P(\text{any false positive}) \le \sum_{j=1}^{m} P(\text{test } j \text{ false positive}) \le m \cdot \frac{\alpha}{m} = \alpha .
$$

This holds even when the tests depend on each other. The price is that the strict threshold also misses more of the real differences.

**Holm's** version gives the same guarantee and misses fewer. Sort the p-values from low to high, $$p_{(1)} \le \dots \le p_{(m)}$$. Compare the first with $$\alpha / m$$, the second with $$\alpha / (m - 1)$$, and in general $$p_{(j)}$$ with $$\alpha / (m - j + 1)$$. Call each one significant until the first that fails, and stop there. For example, take the three p-values 0.01, 0.02 and 0.04. Bonferroni compares all of them with $$0.05/3 = 0.017$$ and accepts only the first. Holm compares them with 0.017, $$0.05/2 = 0.025$$ and 0.05, and accepts all three.

Sometimes you test hundreds of ideas to find candidates for a closer look, and a few false ones among them do no harm. Then control the **false discovery rate** instead, the expected share of false positives among the results you call significant. The Benjamini–Hochberg procedure does this.

The same problem appears without any test when you pick the best of many hyperparameter settings, checkpoints or prompts and report its score. That number is too high on average, because the winner was partly chosen for its good luck (the winner's curse in [[Train, Validation and Test Sets]]). The remedy is to select on validation data and report the selected model, once, on data that played no part in the selection.

Adding seeds until the result turns significant is also a form of testing many times. Take two identical methods with 3 seeds each; while $$p \ge 0.05$$, add one seed to both and test again, up to 10 seeds. In 40,000 simulated experiments (Gaussian scores, Welch's $$t$$ test) this rule found a "difference" 14% of the time instead of 5%. Fix the number of seeds before you start. If the first runs look promising, confirm with new seeds and test only those.

Figure 2 checks three claims of this note (the two kinds of noise, the number of seeds, the false positives of many comparisons) on 400 real training runs, 200 each for two small neural networks that classify the handwritten digits that come with scikit-learn.

<figure class="nb-fig">
<img src="/assets/img/notebook/experiments-statistics-seeds.png" alt="Three panels. a: histograms of the test accuracy of one small network, once across 200 random seeds (standard deviation 0.34 points) and once across 200 bootstrap resamples of the 719 test cases for a single trained model (standard deviation 0.62 points). b: the chance that an unpaired t-test finds a 0.53-point improvement at p below 0.05, against the number of seeds per method; measured values rise from 0.08 at 2 seeds to 0.65 at 5, 0.89 at 8 and 1.0 at 20, below the normal approximation at small n. c: histogram of 5,000 p-values from comparing two groups of 5 seeds of the same method; the histogram is flat, 4.0% of p-values fall below 0.05, and 60% of batches of 20 comparisons contain at least one." loading="lazy">
<figcaption>Figure 2. Three claims of this note, measured with 200 seeds of two small networks: A with 16 hidden units and B with 32. (a) The two kinds of noise: here, drawing other test cases moves the accuracy more (0.62 points) than changing the seed (0.34). (b) The chance of detecting B's real advantage of 0.53 points: 5 seeds find it 65% of the time, 8 seeds 89%. (c) Comparing A with itself 5,000 times: 4% of the p-values still fall below 0.05, and most batches of 20 comparisons contain a false alarm. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI Machine Learning Repository, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook (models trained on a server CPU).</span></figcaption>
</figure>

## Test-set reuse

Every time you look at the test score and then change something, the test set leaks a little into your choices. How much can a fixed test set tolerate?

Start with models that were all fixed *in advance*, before anyone saw a test result. With $$n = 10{,}000$$ test cases, the table shows how far the measured error (the share of wrong answers) can be from the true one. With at least 95% probability, no model in the group is further off than this:

| models tested | largest gap $$\varepsilon$$ |
|---|---|
| 1 | 0.014 |
| 20 | 0.018 |
| 1,000 | 0.023 |

The gap is 1.4 points for one model and 2.3 points for a thousand. It grows so slowly that a large shared test set can serve many models.

**Where the numbers come from.** For one fixed model, the measured error $$\widehat{\text{err}}$$ is an average over $$n$$ independent cases, each 1 if the answer is wrong and 0 if it is right. Hoeffding's inequality, a standard result about averages of independent values between 0 and 1, limits the probability that the average is off by more than $$\varepsilon$$ from the true error $$\text{err}$$:

$$
P\big(\lvert \widehat{\text{err}} - \text{err} \rvert > \varepsilon\big) \le 2 e^{-2 n \varepsilon^2}.
$$

With $$k$$ models, the chance that at least one estimate is off by more than $$\varepsilon$$ is at most $$k$$ times this bound, by the union bound again. Set this total equal to the failure probability you accept, here 0.05. It is usually also called $$\delta$$, although it has nothing to do with the difference $$\delta$$ between two methods above. This gives $$2k\, e^{-2n\varepsilon^2} = \delta$$, and so

$$
\varepsilon = \sqrt{\frac{\ln(2k/\delta)}{2n}} .
$$

For $$k = 20$$: $$2k/\delta = 40/0.05 = 800$$ and $$\ln 800 = 6.68$$, so $$\varepsilon = \sqrt{6.68 / 20{,}000} = 0.018$$, the second row of the table. The number of models $$k$$ appears only inside the logarithm, and this is why the gap grows so slowly.

**What breaks the guarantee.** Research rarely works with models fixed in advance. Each new model is designed after looking at the previous scores, which is called **adaptive** reuse. A change that raised the test score by luck is kept, and the next model is built on top of it. The model and the test cases are then no longer independent, the guarantee does not hold, and the measured error can drift away from the true one much faster than the table says.

Practical rules:

- Develop on validation data; touch the test set only for final numbers.
- When the model must work on new sources, keep an **external** test set, from a source (another site, device, organization or time period) that contributed nothing to development, locked until the end. The score on it also shows the effect of [[Distribution Shift]], the change in the data between development and real use, which a test set from the same source cannot show.
- If you must report many test evaluations, say how many, and treat small differences between them as noise.

## Designing ablations

An **ablation** removes or changes one component of a method to measure its contribution. Each row of an ablation table is one such variant, and comparing two rows is comparing two methods, so everything above applies.

- **Change one thing per row, from the full method.** "Full method minus component X" measures what X adds when the other components are present. "Baseline plus X" measures what X adds to the simple method you started from. The two can disagree when components interact, for example when two components fix the same problem and either one is enough. If you expect this, run every on/off combination, called a factorial design. With $$k$$ components that is $$2^k$$ variants: 8 for $$k = 3$$, but already 32 for $$k = 5$$.
- **Retune what depends on the change.** Removing a normalization layer or a regularizer can change which learning rate is best. If you tune only the full method, every ablation runs with settings that were chosen for a different model, and it can look worse than it is. Give each variant the same tuning budget, as [[Hyperparameter Tuning]] recommends for baselines.
- **Hold the compute fixed** when the component changes cost: a variant that needs 30% more FLOPs (arithmetic operations) should be compared with a baseline trained 30% longer, or both should be plotted against compute.
- **Use the same seeds and splits across rows**, so rows can be compared pairwise, and run enough seeds for the differences you care about, using the formula for $$n$$ above.
- **Report every ablation you ran**, including those that did not support the story.

## Reporting results

A results table that others can trust says:

- **the statistic and the count**: "mean ± standard deviation over 5 seeds" (or standard error, or 95% CI; say which);
- **how hyperparameters were chosen**, on which data, and with what budget for each method, including baselines;
- **the unit of evaluation and of resampling**: users, documents or individual items; the split (by user, by source, by time);
- **paired tests or paired bootstrap intervals** for the key comparisons, with the correction used if there are many;
- **every seed**, ideally, in an appendix or as dots on the plot, not only the mean. In Figure 1 the dots show that B wins on every seed, which "85.28 ± 0.36 against 85.68 ± 0.31" does not.

Round to the precision the error bars support. "85.283 ± 0.356" shows thousandths of a point, although another five seeds would already change the tenths. Write "85.3 ± 0.4 (5 seeds, s.d.)" instead, where s.d. stands for standard deviation.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">Four seeds give accuracies 90.1, 90.5, 89.9 and 90.3. Compute the mean, the standard deviation and the standard error of the mean.</summary>

Mean $$\bar x = 360.8 / 4 = 90.2$$, where 360.8 is the sum of the scores. Deviations $$-0.1, 0.3, -0.3, 0.1$$, squares summing to $$0.20$$, so $$s = \sqrt{0.20 / 3} = 0.258$$ (divisor $$n - 1 = 3$$). Standard error $$0.258 / \sqrt 4 = 0.129$$. The standard deviation describes the spread of single runs, the standard error how precisely the mean is known ([The standard error of a mean over seeds](#the-standard-error-of-a-mean-over-seeds)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Two fixed models are scored on the same 1,000 test cases: A is right and B wrong on 10 of them, B right and A wrong on 26. Which test do you use, and what does it give?</summary>

McNemar's test, which uses only the $$10 + 26 = 36$$ cases where exactly one model is right: $$z = (26 - 10)/\sqrt{26 + 10} = 16/6 = 2.67$$. So the 26 lies 2.67 standard deviations above the 18 that two equally good models would give on average. That is a p-value of about 0.008, so B is very likely the better model. Cases where both models agree carry no information about which is better ([McNemar's test](#mcnemars-test)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your test set has 5,000 photos from 100 users, and a bootstrap over photos gives a suspiciously narrow interval for accuracy. What went wrong, and how do you fix it?</summary>

Photos from the same user are correlated, so they are not independent units, and resampling them individually understates the variance by a factor equal to the design effect $$1 + (m - 1)\rho$$. Here $$m = 5000/100 = 50$$ photos per user, and $$\rho$$ is the correlation between two photos of one user. Use a cluster bootstrap: draw users with replacement and keep all of each user's photos ([Resampling groups](#resampling-groups)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You ran 20 ablations and one of them improves the score with $$p = 0.03$$. Can you report it as a significant gain?</summary>

Not on that alone. If all 20 did nothing, the chance that at least one reaches $$p < 0.05$$ is $$1 - 0.95^{20} = 0.64$$. Under Bonferroni each test must pass $$0.05 / 20 = 0.0025$$, which $$0.03$$ does not; report all 20 and treat this one as a lead to re-test with fresh seeds ([Many comparisons](#many-comparisons)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why does a paired comparison over shared seeds often detect a difference that an unpaired test misses on the same runs?</summary>

Write $$x^A$$ and $$x^B$$ for the scores of A and B with the same seed. Then $$\operatorname{Var}(x^B - x^A) = \operatorname{Var}(x^A) + \operatorname{Var}(x^B) - 2\operatorname{Cov}(x^A, x^B)$$. When a seed that is good for A is also good for B, the covariance is positive and cancels much of the seed-to-seed noise; the unpaired test ignores it and overstates the noise ([Why pairing helps](#why-pairing-helps)).

</details>

## Learn more

- [An Introduction to Statistical Learning](https://www.statlearning.com/), ch. 5 "Resampling Methods" (section 5.2, the bootstrap) and ch. 13 "Multiple Testing" (family-wise error rate, which is the chance of at least one false positive, Bonferroni and Holm, false discovery rate).
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the chapters on the bootstrap and p-values, and the central limit theorem behind standard errors.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 5, section 5.4 on estimators, bias, variance and the standard error of the mean.
- Dror et al., "The Hitchhiker's Guide to Testing Statistical Significance in Natural Language Processing" (ACL 2018): which test to use for which metric, paired tests and the bootstrap.
- Bouthillier et al., "Accounting for Variance in Machine Learning Benchmarks" (MLSys 2021): how data order, initialization and data sampling each contribute to benchmark variance, and how to compare methods under it.
- Henderson et al., "Deep Reinforcement Learning that Matters" (AAAI 2018): a cautionary study of how seeds and implementation details change reported results.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Seeds, test cases and p-values, measured. Method A is a one-hidden-layer network with 16 units, method B one with 32 (the MLP, or multilayer perceptron, of scikit-learn), each trained with 200 seeds on the same 1,078 digit images and tested on the same 719.

(a) The two kinds of noise for method A. Across seeds the test accuracy has a standard deviation of 0.34 points (mean 96.91%). Resampling the 719 test cases of one trained model gives 0.62 points, close to the 0.64 that √(p(1 − p)/n) predicts. Here the test set is the larger source of noise.

(b) How many seeds an unpaired Welch t-test needs to detect B's real advantage of 0.53 points (seed s.d. 0.31), from 2,000 simulated experiments per n drawn from the 200 runs. The normal approximation n ≈ 15.7σ²/δ² gives 5.3 seeds for 80% power. The measured power is lower at small n, because the t test has to estimate σ and demands a wider gap for it: 0.65 at 5 seeds, 0.89 at 8, and 0.08 at 2.

(c) A/A tests, which compare a method with itself: 5,000 comparisons of 5 seeds of A against 5 other seeds of A. The p-values are spread evenly, 4.0% fall below 0.05, and in 60% of batches of 20 such comparisons at least one is "significant" (the formula 1 − 0.95²⁰ gives 64%).

</div>
