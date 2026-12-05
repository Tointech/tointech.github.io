---
title: "Bayes' Theorem"
status: leaf
updated: 2026-12-05
order: 3
tags: [probability]
aliases: [Bayes]
---
> **Why it matters.** We usually know how likely the evidence is under each hypothesis ("if the patient is sick, the test is positive 99% of the time"), but we want the reverse ("given a positive test, how likely is the patient sick?"). Bayes' theorem turns one into the other. It is the rule behind Bayesian inference, MAP estimation, naive Bayes classifiers and the E-step of EM.

**Builds on:** [[Random Variables and Distributions]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Gaussian Mixture Models and EM]]
{: .nb-path}

## Intuition
Start with a belief (the **prior**), see some evidence, and update. How much you update depends on how much more likely the evidence is under one hypothesis than under the other.

The classic surprise: a good test for a rare disease. Even with a positive result, you are probably healthy — because healthy people are so numerous that their few false positives outnumber the true positives from the rare sick people. Counting people instead of juggling percentages makes this obvious (see the widget below).

## The idea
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

<figure class="nb-fig">
<div class="nb-widget" data-widget="bayes" data-config='{"prior":0.01,"sens":0.99,"spec":0.95,"per":10000}'></div>
<figcaption>Try it: 1% prevalence, a test with 99% sensitivity and a 5% false-positive rate (95% specificity). Per 10,000 people, 99 sick and 495 healthy people test positive, so P(sick ∣ +) = 99/594 = 1/6. Raise the specificity to 99.9% or the prior to 20% and watch the posterior jump.</figcaption>
</figure>

## Worked example
A disease affects 1% of people. The test catches 99% of sick people (sensitivity) and wrongly flags 5% of healthy people (false-positive rate). You test positive. Are you sick?

1. Prior: $$P(D) = 0.01$$, $$P(\neg D) = 0.99$$.
2. Likelihoods: $$P(+ \mid D) = 0.99$$, $$P(+ \mid \neg D) = 0.05$$.
3. Evidence: $$P(+) = 0.99 \cdot 0.01 + 0.05 \cdot 0.99 = 0.0099 + 0.0495 = 0.0594$$.
4. Posterior: $$P(D \mid +) = 0.0099 / 0.0594 = 1/6 \approx 16.7\%$$.

The same with counts (the widget's readout): of 10,000 people, 100 are sick and 99 of them test positive; 9,900 are healthy and 495 of them test positive. So $$99 / (99 + 495) = 99/594 = 1/6$$.

**A second, independent positive test.** Yesterday's posterior is today's prior, $$P(D) = 1/6$$:

$$
P(D \mid +, +) = \frac{0.99 \cdot \tfrac16}{0.99 \cdot \tfrac16 + 0.05 \cdot \tfrac56} = \frac{0.165}{0.165 + 0.0417} \approx 0.80 .
$$

Two positives take you from 1% to about 80%. Evidence accumulates by repeated multiplication — which is why we work with log-probabilities, where it becomes addition.

## Where it shows up
- [[Maximum Likelihood and MAP Estimation]]: MAP maximizes the posterior $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\,p(\theta)$$, and a Gaussian prior on the weights becomes L2 [[Regularization]]; maximum likelihood is the special case with a flat prior.
- [[Gaussian Mixture Models and EM]]: the E-step computes, with Bayes' rule, the probability that each point came from each cluster.
- [[Logistic Regression]] can be derived as the posterior $$P(y = 1 \mid \mathbf{x})$$ of a generative model with Gaussian class-conditionals and shared covariance.
- [[Autoencoders and VAEs]]: the encoder approximates the intractable posterior $$p(\mathbf{z} \mid \mathbf{x})$$.

## Pitfalls
- **Base-rate neglect.** Confusing $$P(+ \mid D) = 99\%$$ with $$P(D \mid +) = 17\%$$ is the most common probability mistake (in medicine, courts and ML evaluation alike: precision is not recall).
- **The evidence term is often intractable.** $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\,p(\theta)\,d\theta$$ rarely has a closed form; that is why MAP, sampling and variational methods exist.

## Learn more
- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on conditional probability and Bayes' theorem, with its worked examples.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on sum rule, product rule and Bayes' theorem.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.11 (Bayes' Rule).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 2 (Probability: univariate models), the section on Bayes' rule.
