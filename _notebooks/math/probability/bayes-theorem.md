---
title: "Bayes' Theorem"
status: seed
updated: 2026-12-25
order: 3
tags: [probability]
aliases: [Bayes]
---
> **Why it matters.** We usually know how likely the evidence is under each hypothesis ("if the patient is sick, the test is positive 99% of the time"), but we want the reverse ("given a positive test, how likely is the patient sick?"). Bayes' theorem turns one into the other. It is the rule behind Bayesian inference, MAP estimation, naive Bayes classifiers and the E-step of EM.

**Builds on:** [[Random Variables and Distributions]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Gaussian Mixture Models and EM]]
{: .nb-path}

## Updating a belief with evidence
Start with a belief (the **prior**), see some evidence, and update. How much you update depends on how much more likely the evidence is under one hypothesis than under the other.

The classic surprise: a good test for a rare disease. Even with a positive result, you are probably healthy — because healthy people are so numerous that their few false positives outnumber the true positives from the rare sick people. Counting people instead of juggling percentages makes this obvious (see the widget below).

The running example: a disease affects 1% of people. The test catches 99% of sick people (sensitivity) and wrongly flags 5% of healthy people (false-positive rate). You test positive. Are you sick?

## Deriving the theorem
From the definition of conditional probability, $$P(A, B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$$. Divide by $$P(B)$$:

$$
P(A \mid B) = \frac{P(B \mid A)\; P(A)}{P(B)} .
$$

- $$P(A)$$ — **prior**: belief in hypothesis $$A$$ before seeing evidence.
- $$P(B \mid A)$$ — **likelihood**: how probable the evidence is if $$A$$ is true.
- $$P(A \mid B)$$ — **posterior**: updated belief after seeing $$B$$.
- $$P(B)$$ — **evidence** (normalizer), from the law of total probability: $$P(B) = P(B \mid A)P(A) + P(B \mid \neg A)P(\neg A)$$.

In words: **posterior ∝ likelihood × prior**. For model parameters $$\theta$$ and data $$\mathcal{D}$$:

$$
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} .
$$

## The rare-disease test by hand
1. Prior: $$P(D) = 0.01$$, $$P(\neg D) = 0.99$$.
2. Likelihoods: $$P(+ \mid D) = 0.99$$, $$P(+ \mid \neg D) = 0.05$$.
3. Evidence: $$P(+) = 0.99 \cdot 0.01 + 0.05 \cdot 0.99 = 0.0099 + 0.0495 = 0.0594$$.
4. Posterior: $$P(D \mid +) = 0.0099 / 0.0594 = 1/6 \approx 16.7\%$$.

The same with counts (the widget's readout): of 10,000 people, 100 are sick and 99 of them test positive; 9,900 are healthy and 495 of them test positive. So $$99 / (99 + 495) = 99/594 = 1/6$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="bayes" data-config='{"prior":0.01,"sens":0.99,"spec":0.95,"per":10000}'></div>
<figcaption>Try it: 1% prevalence, a test with 99% sensitivity and a 5% false-positive rate (95% specificity). Per 10,000 people, 99 sick and 495 healthy people test positive, so P(sick ∣ +) = 99/594 = 1/6. Raise the specificity to 99.9% or the prior to 20% and watch the posterior jump.</figcaption>
</figure>

Confusing $$P(+ \mid D) = 99\%$$ with $$P(D \mid +) = 17\%$$ is called **base-rate neglect**, and it is one of the most common probability mistakes (in medicine, courts and ML evaluation alike: precision is not recall).

### A second positive test
Suppose a second test also comes back positive, and that the two results are independent *given* whether you are sick. (A test that repeats the same mistake on the same person would add nothing new.) Yesterday's posterior is today's prior, $$P(D) = 1/6$$:

$$
P(D \mid +, +) = \frac{0.99 \cdot \tfrac16}{0.99 \cdot \tfrac16 + 0.05 \cdot \tfrac56} = \frac{0.165}{0.165 + 0.0417} \approx 0.80 .
$$

Two positives take you from 1% to about 80%. Evidence accumulates by repeated multiplication — which is why we work with log-probabilities, where it becomes addition.

## The odds form: how much to update
The first section said that the size of the update depends on *how much more likely* the evidence is under one hypothesis than under the other. The odds form of Bayes' theorem makes that exact. Write Bayes' theorem for $$A$$ and for $$\neg A$$ and divide; the awkward evidence $$P(B)$$ cancels:

$$
\frac{P(A \mid B)}{P(\neg A \mid B)} = \frac{P(B \mid A)}{P(B \mid \neg A)} \cdot \frac{P(A)}{P(\neg A)} .
$$

In words: **posterior odds = likelihood ratio × prior odds**. Odds of 1 : 4 mean a probability of 1/5. The likelihood ratio is the strength of the evidence: a ratio of 1 means the evidence is equally likely either way and changes nothing; a ratio of 20 multiplies your odds by 20, wherever you started.

Take logs and multiplication becomes addition:

$$
\log \text{posterior odds} = \log \text{prior odds} + \log \text{likelihood ratio} .
$$

Each piece of evidence that is independent of the others once you know whether the hypothesis is true adds its own log-likelihood ratio to a running score. This is exactly the form of [[Logistic Regression]]: the logit $$\mathbf{w}^\top \mathbf{x} + b$$ is a log-odds, the prior log-odds are part of the bias $$b$$, and each feature adds weighted evidence. Naive Bayes has the same shape, with the weights computed from counts instead of learned.

**The disease test in odds.** The test's likelihood ratio is $$0.99 / 0.05 = 19.8$$. The prior odds are $$1 : 99$$.

1. After one positive: $$19.8 : 99 = 1 : 5$$, so $$P(D \mid +) = 1/6$$, as above.
2. After two positives: $$19.8 \cdot (1 : 5) = 3.96 : 1$$, so $$P(D \mid +, +) = 3.96 / 4.96 \approx 0.80$$.

In natural-log units the prior log-odds are $$\ln(1/99) \approx -4.60$$ and each positive test adds $$\ln 19.8 \approx 2.99$$: after one test the score is $$-1.61$$ (still below 0, so "probably healthy"), after two it is $$+1.38$$ (above 0, "probably sick"). The odds form also shows why the rare disease fools intuition: a strong test (ratio 19.8) is not enough to overcome odds of 1 : 99.

The same steps work on real measurements. Figure 1 asks whether an Adelie penguin is male, given its body mass and then its bill depth.

<figure class="nb-fig">
<img src="/assets/img/notebook/bayes-theorem-penguin-sex.png" alt="Three panels. a: histograms of body mass for 73 female and 73 male Adelie penguins with a fitted Gaussian for each sex; at 3.9 kg the male curve is 5.0 times higher than the female curve. b: posterior probability of male against body mass, an S-shaped curve for a prior of 0.5 with observed fractions of males in eight mass bins on it, and the same curve shifted left for a prior of 0.9 and right for a prior of 0.1. c: scatter of each penguin's log likelihood ratio from bill depth against that from body mass, females lower left and males upper right, separated by the diagonal line where the two log ratios sum to zero; 84% are classified correctly by mass alone and 89% with both measurements." loading="lazy">
<figcaption>Figure 1. Bayes' rule on 146 Adelie penguins (73 female, 73 male): is this penguin male? (a) The likelihoods p(x ∣ male) and p(x ∣ female) of body mass x, each fitted with a Gaussian. A 3.9 kg penguin is 5.0 times more likely under "male". (b) The posterior P(male ∣ x). With the sample's prior of 0.5 (solid) it matches the observed fraction of males in each mass bin (dots, 95% intervals). The same 3.9 kg bird is male with probability 0.83, but only 0.36 in a colony where 10% are male and 0.98 where 90% are: the likelihoods stay put, the prior moves the curve. (c) Two measurements in the odds form. Each penguin's log likelihood ratio from bill depth is added to the one from body mass; the line is where the sum, the posterior log-odds with a prior of 0.5, is zero. Body mass alone classifies 84% correctly, adding bill depth 89%. Adding the two treats them as independent given sex, the naive Bayes assumption. That is only roughly true here: their correlation is 0.16 within males and 0.40 within females, so the sum counts some evidence twice. Modelling the correlation shrinks the log ratios by about a fifth on average, but the accuracy stays at 89%.
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Bayes' rule in machine learning
- [[Maximum Likelihood and MAP Estimation]]: MAP maximizes the posterior $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\,p(\theta)$$, and a Gaussian prior on the weights becomes L2 [[Regularization]]; maximum likelihood is the special case with a flat prior.
- [[Gaussian Mixture Models and EM]]: the E-step computes, with Bayes' rule, the probability that each point came from each cluster.
- [[Logistic Regression]] can be derived as the posterior $$P(y = 1 \mid \mathbf{x})$$ of a generative model with Gaussian class-conditionals and shared covariance.
- [[Autoencoders and VAEs]]: the encoder approximates the intractable posterior $$p(\mathbf{z} \mid \mathbf{x})$$.

In most of these models the evidence term is the hard part. $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\,p(\theta)\,d\theta$$ rarely has a closed form; that is why MAP, sampling and variational methods exist.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">20% of emails are spam. The word "prize" appears in 40% of spam and in 2% of other emails. What is $$P(\text{spam} \mid \text{prize})$$?</summary>

$$P(\text{prize}) = 0.4 \cdot 0.2 + 0.02 \cdot 0.8 = 0.08 + 0.016 = 0.096$$, so $$P(\text{spam} \mid \text{prize}) = 0.08 / 0.096 \approx 0.83$$. In counts: of 1000 emails, 80 spam and 16 normal ones contain the word, and $$80/96 = 5/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Same email. A second word, independent of the first given the class, is 3 times more likely in spam than in normal email. Use the odds form to update.</summary>

Prior odds $$1 : 4$$; "prize" has likelihood ratio $$0.4/0.02 = 20$$, giving $$5 : 1$$ (probability 5/6, as before). The second word multiplies by 3: $$15 : 1$$, i.e. $$P = 15/16 \approx 0.94$$. In log-odds, each piece of evidence adds its own log-likelihood ratio (see [The odds form: how much to update](#the-odds-form-how-much-to-update)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A fraud detector catches 95% of fraudulent transactions and flags 2% of honest ones. Fraud is 0.1% of all transactions. A transaction is flagged: is it 95% likely to be fraud?</summary>

No, that is base-rate neglect. $$P(\text{fraud} \mid \text{flag}) = \frac{0.95 \cdot 0.001}{0.95 \cdot 0.001 + 0.02 \cdot 0.999} = \frac{0.00095}{0.02093} \approx 4.5\%$$. Honest transactions are so numerous that their false alarms outnumber the frauds it catches about 21 to 1. In evaluation terms: recall is 95%, precision is only 4.5%.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can you compare two hypotheses, or find a MAP estimate, without ever computing the evidence $$P(B)$$?</summary>

$$P(B)$$ is the same number for every hypothesis: it only rescales the posterior so that it sums to 1. It cancels in the ratio of two posteriors (the odds form), and it does not change where the posterior is largest. That is lucky, because for models with parameters the evidence is an integral that rarely has a closed form.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A logistic-regression classifier was trained on balanced classes (50% positive) and is deployed where only 10% of cases are positive. How can you correct its outputs without retraining?</summary>

The logit is a posterior log-odds, and the prior enters only as an additive term. Changing the prior odds from $$1 : 1$$ to $$1 : 9$$ means adding $$\ln(1/9) \approx -2.20$$ to every logit (the bias), assuming the class-conditional distributions stay the same. Figure 1b shows this shift on the penguin data.

</details>

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on conditional probability and Bayes' theorem, with its worked examples.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on sum rule, product rule and Bayes' theorem.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.11 (Bayes' Rule).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 2 (Probability: univariate models), the section on Bayes' rule.
