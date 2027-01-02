---
title: "Bayes' Theorem"
updated: 2027-01-02
order: 3
tags: [probability]
aliases: [Bayes]
---

> **Why it matters.** We usually know how likely the evidence is under each hypothesis ("if the patient is sick, the test is positive 99% of the time"), but we want the reverse ("given a positive test, how likely is the patient sick?"). Bayes' theorem turns one into the other. Spam filters, medical tests and the training of many models use it.

**Builds on:** [[Random Variables and Distributions]]<br>**Leads to:** [[Maximum Likelihood and MAP Estimation]] · [[Gaussian Mixture Models and EM]]
{: .nb-path}

## Updating a belief with evidence

Start with a probability for your hypothesis, called the **prior**. "It rained last night", say, 30%. Then you see some evidence, a wet street, and you update the probability. How much it changes depends on a comparison: how likely is a wet street if it rained, and how likely is it if it did not?

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/bayes-theorem.svg" alt="" width="120" height="84">
<div markdown="1">

**A positive test.** This is the running example. A disease affects 1% of people. The test catches 99% of sick people (sensitivity) and wrongly flags 5% of healthy people (false-positive rate). So it is correct for 95% of healthy people, which is called its specificity. You test positive. Are you more likely to be sick or healthy?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="bayes" data-config='{"prior":0.01,"sens":0.99,"spec":0.95,"per":10000,"play":true}'></div>
<figcaption>Press Play. Each square is one of 1,000 people. The sick take the test first, then the healthy. At the end the panel gives the exact numbers per 10,000 people: 99 sick and 495 healthy people test positive. So P(sick ∣ +), the probability of being sick given a positive test, is 99/(99 + 495) = 99/594 = 1/6.</figcaption>
</figure>

What to notice:

- **The test misses almost nobody.** It finds 99 of every 100 sick people.
- **Still, most positives are healthy (blue).** There are 99 healthy people for every sick one, so even 5% of the healthy are more people than all the sick.
- **A positive test means: you are one of the coloured squares.** Only 1 in 6 of those is orange.
- **Now change the starting point.** Raise the prior to 20%, and a positive test means 83% instead of 17%. Or keep the prior at 1% and raise the specificity to 99.9%: then it means 91%.

## Deriving the theorem

Let $$A$$ be the hypothesis ("sick") and $$B$$ the evidence ("positive test"). The product rule from [[Random Variables and Distributions]] gives the probability that both hold, and it can be written in two ways: $$P(A, B) = P(A \mid B)\,P(B) = P(B \mid A)\,P(A)$$. Divide the last equation by $$P(B)$$:

$$
P(A \mid B) = \frac{P(B \mid A)\; P(A)}{P(B)} .
$$

- $$P(A)$$ — **prior**: belief in hypothesis $$A$$ before seeing evidence.
- $$P(B \mid A)$$ — **likelihood**: how probable the evidence is if $$A$$ is true.
- $$P(A \mid B)$$ — **posterior**: updated belief after seeing $$B$$.
- $$P(B)$$ — **evidence**: how probable the evidence is overall. Write $$\neg A$$ for "not $$A$$" (healthy). A positive test comes either from a sick or from a healthy person, so add the two cases: $$P(B) = P(B \mid A)P(A) + P(B \mid \neg A)P(\neg A)$$. This is the **law of total probability**.

$$P(B)$$ is the same number for "sick" and for "healthy". It only makes the two posteriors add up to 1. So the rule is often shortened to **posterior ∝ likelihood × prior**, where ∝ means "proportional to": equal up to a constant factor.

The same rule is used to learn a model from data. The hypothesis is then a value of the model's parameters $$\theta$$ (theta), the numbers to be learned, and the evidence is the data $$\mathcal{D}$$:

$$
p(\theta \mid \mathcal{D}) = \frac{p(\mathcal{D} \mid \theta)\, p(\theta)}{p(\mathcal{D})} .
$$

## The rare-disease test by hand

Write $$D$$ for "has the disease", $$\neg D$$ for "healthy" and $$+$$ for "tests positive".

1. Prior: $$P(D) = 0.01$$, $$P(\neg D) = 0.99$$.
2. Likelihoods: $$P(+ \mid D) = 0.99$$, $$P(+ \mid \neg D) = 0.05$$.
3. Evidence, sick and positive plus healthy and positive: $$P(+) = 0.99 \cdot 0.01 + 0.05 \cdot 0.99 = 0.0099 + 0.0495 = 0.0594$$.
4. Posterior, the sick part of all positives: $$P(D \mid +) = 0.0099 / 0.0594 = 1/6 \approx 16.7\%$$.

The same with counts (the widget's readout): of 10,000 people, 100 are sick and 99 of them test positive; 9,900 are healthy and 495 of them test positive. So $$99 / (99 + 495) = 99/594 = 1/6$$.

Confusing $$P(+ \mid D) = 99\%$$ with $$P(D \mid +) = 17\%$$ is called **base-rate neglect**, because it ignores how rare the disease is to begin with. The same two numbers appear when a classifier is evaluated. The share of true cases that it finds, here 99%, is called **recall**. The share of its alarms that are right, here 17%, is called **precision**. A high recall does not mean a high precision.

### A second positive test

Suppose a second test also comes back positive, and that the two results are independent *given* whether you are sick. (A test that repeats the same mistake on the same person would add nothing new.) The posterior after the first test is the prior for the second, $$P(D) = 1/6$$ and $$P(\neg D) = 5/6$$:

$$
P(D \mid +, +) = \frac{0.99 \cdot \tfrac16}{0.99 \cdot \tfrac16 + 0.05 \cdot \tfrac56} = \frac{0.165}{0.165 + 0.0417} \approx 0.80 .
$$

Two positives take you from 1% to about 80%.

## The odds form of Bayes' theorem

There is a shorter way to do these updates. It uses **odds**: the probability of "yes" compared with the probability of "no". Odds of 1 : 4 mean one "yes" for every four "no", so 1 case in 5, a probability of 1/5. As with fractions, both sides can be multiplied or divided by the same number: 2 : 8 is the same as 1 : 4.

**The disease test in odds.** Before the test, the odds of being sick are $$1 : 99$$, one sick person for 99 healthy ones. A positive result is $$0.99 / 0.05 = 19.8$$ times more likely for a sick person than for a healthy one. This number is the **likelihood ratio**. To update, multiply the left side of the odds by it:

1. After one positive: $$(19.8 \cdot 1) : 99 = 1 : 5$$, so $$P(D \mid +) = 1/(1 + 5) = 1/6$$, as above.
2. After two positives: $$(19.8 \cdot 1) : 5 = 3.96 : 1$$, so $$P(D \mid +, +) = 3.96 / 4.96 \approx 0.80$$.

This also shows why one positive test is not enough here. It would take a likelihood ratio above 99 to turn odds of 1 : 99 into "more likely sick than healthy", and the test has only 19.8.

**The general rule.** Write Bayes' theorem for $$A$$ and for $$\neg A$$ and divide. The evidence $$P(B)$$ is the same in both, so it cancels:

$$
\frac{P(A \mid B)}{P(\neg A \mid B)} = \frac{P(B \mid A)}{P(B \mid \neg A)} \cdot \frac{P(A)}{P(\neg A)} .
$$

In words: **posterior odds = likelihood ratio × prior odds**. The likelihood ratio is the strength of the evidence. A ratio of 1 means the evidence is equally likely either way and changes nothing. A ratio of 20 multiplies your odds by 20, whatever the prior odds were.

**With logs, evidence adds up.** Because $$\log(xy) = \log x + \log y$$, taking logs turns the multiplication into addition:

$$
\log \text{posterior odds} = \log \text{prior odds} + \log \text{likelihood ratio} .
$$

In the disease test, the natural log of the prior odds is $$\ln(1/99) \approx -4.60$$, and each positive test adds $$\ln 19.8 \approx 2.99$$. A sum of 0 would mean odds of 1 : 1, because $$\ln 1 = 0$$. After one test the sum is $$-4.60 + 2.99 = -1.61$$, still below 0, so "probably healthy". After two it is $$-1.61 + 2.99 = 1.38$$, above 0, so "probably sick". Each piece of evidence adds its own log-likelihood ratio in this way, as long as it is independent of the others once you know whether the hypothesis is true.

[[Logistic Regression]], a classifier taught later, has this form. It multiplies each input number (feature) $$x_i$$ by a learned weight $$w_i$$, adds the results and adds a constant $$b$$. This score, $$\mathbf{w}^\top \mathbf{x} + b$$, is read as the log of the odds, or **log-odds**. The prior log-odds are part of $$b$$, and each feature adds its evidence $$w_i x_i$$. A **naive Bayes** classifier also adds up one piece of evidence per feature, for example one per word of an e-mail. It gets each piece by counting: how often does this word appear in spam, and how often in other e-mails?

The same steps work on real measurements. Figure 1 asks whether an Adelie penguin is male, given its body mass and then also its bill depth, the height of its beak measured from top to bottom.

<figure class="nb-fig">
<img src="/assets/img/notebook/bayes-theorem-penguin-sex.png" alt="Three panels. a: histograms of body mass for 73 female and 73 male Adelie penguins with a fitted Gaussian for each sex; at 3.9 kg the male curve is 5.0 times higher than the female curve. b: posterior probability of male against body mass, an S-shaped curve for a prior of 0.5 with observed fractions of males in eight mass bins on it, and the same curve shifted left for a prior of 0.9 and right for a prior of 0.1. c: scatter of each penguin's log likelihood ratio from bill depth against that from body mass, females lower left and males upper right, separated by the diagonal line where the two log ratios sum to zero; 84% are classified correctly by mass alone and 89% with both measurements." loading="lazy">
<figcaption>Figure 1. Is this Adelie penguin male? (a) A body mass of 3.9 kg is 5 times more likely among males, so the likelihood ratio is 5. (b) The answer also depends on the colony. With as many males as females, the odds are 5 : 1, a probability of 5/6 ≈ 0.83. In a colony with 10% males they are only 5 · (1 : 9) = 5 : 9, a probability of 5/14 ≈ 0.36. (c) A second measurement adds its evidence to the first: 89% of the birds are classified correctly, up from 84%. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## The Beta-Bernoulli model

So far the hypothesis was yes or no. Often it is a number: what fraction $$\theta$$ of a shop's customers are satisfied? It can be any number between 0 and 1, so the prior is now a density, a curve over $$\theta$$ that is high where you think $$\theta$$ is likely to be. The posterior is such a curve too. The usual choice is the **Beta distribution**, $$\text{Beta}(a, b)$$. Its density is proportional to $$\theta^{a-1}(1-\theta)^{b-1}$$ and its mean is $$a/(a+b)$$. The two positive numbers $$a$$ and $$b$$ set its shape. $$\text{Beta}(1, 1)$$ is flat: every $$\theta$$ is equally likely. $$\text{Beta}(10, 10)$$ has a peak at 0.5. The larger $$a + b$$, the narrower the peak and the firmer the belief (left panel of Figure 2).

**Updating is adding counts.** Suppose 8 of 10 customers are satisfied. Add the 8 satisfied customers to $$a$$ and the 2 others to $$b$$:

| Prior | Prior mean | Posterior after 8 of 10 | Posterior mean |
|---|---|---|---|
| $$\text{Beta}(1, 1)$$ | 0.5 | $$\text{Beta}(9, 3)$$ | $$9/12 = 0.75$$ |
| $$\text{Beta}(10, 10)$$ | 0.5 | $$\text{Beta}(18, 12)$$ | $$18/30 = 0.60$$ |

Both priors start at 0.5, but the firmer one moves less: to 0.60 instead of 0.75.

To see why adding counts is right, suppose you observe $$k$$ satisfied customers out of $$n$$. One customer is satisfied with probability $$\theta$$ and not satisfied with probability $$1 - \theta$$. If the customers are independent, these probabilities multiply, and the likelihood is $$\theta^k (1-\theta)^{n-k}$$. Multiply it by the prior, and the exponents add:

$$
p(\theta \mid \mathcal{D}) \propto \theta^{k}(1-\theta)^{n-k} \cdot \theta^{a-1}(1-\theta)^{b-1} = \theta^{a+k-1}(1-\theta)^{b+n-k-1} .
$$

That is $$\text{Beta}(a + k,\ b + n - k)$$: a Beta distribution again, so you never have to compute the evidence $$p(\mathcal{D})$$, which would be an integral over $$\theta$$. A prior whose posterior stays in the same family is called **conjugate** to the likelihood. (For data with more than two categories, the Dirichlet distribution does the same.) Conjugacy makes the calculation easy. It does not make the prior true.

**How much does the prior matter?** The posterior mean is a weighted average of the prior mean and the observed fraction:

$$
\frac{a + k}{a + b + n} = \frac{a+b}{a+b+n} \cdot \frac{a}{a+b} + \frac{n}{a+b+n} \cdot \frac{k}{n} .
$$

So the prior acts like $$a + b$$ customers you had already seen. With $$\text{Beta}(10, 10)$$, that is 20 of them. The weight of the prior mean is $$20/(20 + n)$$: two thirds after $$n = 10$$ real customers, one sixth after 100, and 2% after 1000. With enough data, people with different priors come to agree (Figure 2). There is one exception. If a prior gives some values of $$\theta$$ probability exactly 0, the posterior there is 0 times the likelihood, which stays 0 however much data you collect.

<figure class="nb-fig">
<svg viewBox="0 0 600 240" width="600" role="img" aria-label="Three panels showing two Beta densities over theta: with no data, a flat one and a bell centred at 0.5; after 8 of 10 successes they peak near 0.8 and 0.6; after 80 of 100 both are narrow and close to 0.8">
<line class="ax" x1="20" y1="195" x2="185" y2="195"/>
<line class="cm thin dash" x1="152" y1="195" x2="152" y2="40"/>
<text class="tb" x="20" y="22">no data</text>
<text class="ts tc" x="20" y="210">0</text>
<text class="ts tc" x="102" y="210">0.5</text>
<text class="ts tc" x="152" y="210">0.8</text>
<text class="ts tc" x="185" y="210">1</text>
<path class="c1 thick" d="M20.2,180.5 L21.5,180.5 L22.9,180.5 L24.3,180.5 L25.7,180.5 L27.0,180.5 L28.4,180.5 L29.8,180.5 L31.1,180.5 L32.5,180.5 L33.9,180.5 L35.3,180.5 L36.6,180.5 L38.0,180.5 L39.4,180.5 L40.7,180.5 L42.1,180.5 L43.5,180.5 L44.9,180.5 L46.2,180.5 L47.6,180.5 L49.0,180.5 L50.4,180.5 L51.7,180.5 L53.1,180.5 L54.5,180.5 L55.8,180.5 L57.2,180.5 L58.6,180.5 L60.0,180.5 L61.3,180.5 L62.7,180.5 L64.1,180.5 L65.4,180.5 L66.8,180.5 L68.2,180.5 L69.6,180.5 L70.9,180.5 L72.3,180.5 L73.7,180.5 L75.1,180.5 L76.4,180.5 L77.8,180.5 L79.2,180.5 L80.5,180.5 L81.9,180.5 L83.3,180.5 L84.7,180.5 L86.0,180.5 L87.4,180.5 L88.8,180.5 L90.1,180.5 L91.5,180.5 L92.9,180.5 L94.3,180.5 L95.6,180.5 L97.0,180.5 L98.4,180.5 L99.8,180.5 L101.1,180.5 L102.5,180.5 L103.9,180.5 L105.2,180.5 L106.6,180.5 L108.0,180.5 L109.4,180.5 L110.7,180.5 L112.1,180.5 L113.5,180.5 L114.9,180.5 L116.2,180.5 L117.6,180.5 L119.0,180.5 L120.3,180.5 L121.7,180.5 L123.1,180.5 L124.5,180.5 L125.8,180.5 L127.2,180.5 L128.6,180.5 L129.9,180.5 L131.3,180.5 L132.7,180.5 L134.1,180.5 L135.4,180.5 L136.8,180.5 L138.2,180.5 L139.6,180.5 L140.9,180.5 L142.3,180.5 L143.7,180.5 L145.0,180.5 L146.4,180.5 L147.8,180.5 L149.2,180.5 L150.5,180.5 L151.9,180.5 L153.3,180.5 L154.6,180.5 L156.0,180.5 L157.4,180.5 L158.8,180.5 L160.1,180.5 L161.5,180.5 L162.9,180.5 L164.3,180.5 L165.6,180.5 L167.0,180.5 L168.4,180.5 L169.7,180.5 L171.1,180.5 L172.5,180.5 L173.9,180.5 L175.2,180.5 L176.6,180.5 L178.0,180.5 L179.3,180.5 L180.7,180.5 L182.1,180.5 L183.5,180.5 L184.8,180.5"/>
<path class="c2 thick" d="M20.2,195.0 L21.5,195.0 L22.9,195.0 L24.3,195.0 L25.7,195.0 L27.0,195.0 L28.4,195.0 L29.8,195.0 L31.1,195.0 L32.5,195.0 L33.9,195.0 L35.3,195.0 L36.6,195.0 L38.0,195.0 L39.4,195.0 L40.7,195.0 L42.1,194.9 L43.5,194.9 L44.9,194.9 L46.2,194.8 L47.6,194.7 L49.0,194.6 L50.4,194.5 L51.7,194.3 L53.1,194.1 L54.5,193.8 L55.8,193.4 L57.2,193.0 L58.6,192.5 L60.0,191.8 L61.3,191.1 L62.7,190.3 L64.1,189.3 L65.4,188.3 L66.8,187.1 L68.2,185.7 L69.6,184.3 L70.9,182.7 L72.3,181.0 L73.7,179.2 L75.1,177.2 L76.4,175.2 L77.8,173.1 L79.2,170.9 L80.5,168.6 L81.9,166.3 L83.3,164.1 L84.7,161.8 L86.0,159.6 L87.4,157.4 L88.8,155.3 L90.1,153.3 L91.5,151.5 L92.9,149.8 L94.3,148.3 L95.6,147.0 L97.0,145.9 L98.4,145.0 L99.8,144.4 L101.1,144.0 L102.5,143.9 L103.9,144.0 L105.2,144.4 L106.6,145.0 L108.0,145.9 L109.4,147.0 L110.7,148.3 L112.1,149.8 L113.5,151.5 L114.9,153.3 L116.2,155.3 L117.6,157.4 L119.0,159.6 L120.3,161.8 L121.7,164.1 L123.1,166.3 L124.5,168.6 L125.8,170.9 L127.2,173.1 L128.6,175.2 L129.9,177.2 L131.3,179.2 L132.7,181.0 L134.1,182.7 L135.4,184.3 L136.8,185.7 L138.2,187.1 L139.6,188.3 L140.9,189.3 L142.3,190.3 L143.7,191.1 L145.0,191.8 L146.4,192.5 L147.8,193.0 L149.2,193.4 L150.5,193.8 L151.9,194.1 L153.3,194.3 L154.6,194.5 L156.0,194.6 L157.4,194.7 L158.8,194.8 L160.1,194.9 L161.5,194.9 L162.9,194.9 L164.3,195.0 L165.6,195.0 L167.0,195.0 L168.4,195.0 L169.7,195.0 L171.1,195.0 L172.5,195.0 L173.9,195.0 L175.2,195.0 L176.6,195.0 L178.0,195.0 L179.3,195.0 L180.7,195.0 L182.1,195.0 L183.5,195.0 L184.8,195.0"/>
<line class="ax" x1="215" y1="195" x2="380" y2="195"/>
<line class="cm thin dash" x1="347" y1="195" x2="347" y2="40"/>
<text class="tb" x="215" y="22">8 of 10</text>
<text class="ts tc" x="215" y="210">0</text>
<text class="ts tc" x="298" y="210">0.5</text>
<text class="ts tc" x="347" y="210">0.8</text>
<text class="ts tc" x="380" y="210">1</text>
<path class="c1 thick" d="M215.2,195.0 L216.5,195.0 L217.9,195.0 L219.3,195.0 L220.7,195.0 L222.0,195.0 L223.4,195.0 L224.8,195.0 L226.1,195.0 L227.5,195.0 L228.9,195.0 L230.3,195.0 L231.6,195.0 L233.0,195.0 L234.4,195.0 L235.7,195.0 L237.1,195.0 L238.5,195.0 L239.9,195.0 L241.2,195.0 L242.6,195.0 L244.0,195.0 L245.4,195.0 L246.7,195.0 L248.1,195.0 L249.5,195.0 L250.8,195.0 L252.2,195.0 L253.6,195.0 L255.0,195.0 L256.3,194.9 L257.7,194.9 L259.1,194.9 L260.4,194.9 L261.8,194.8 L263.2,194.8 L264.6,194.8 L265.9,194.7 L267.3,194.7 L268.7,194.6 L270.1,194.5 L271.4,194.4 L272.8,194.3 L274.2,194.2 L275.5,194.1 L276.9,193.9 L278.3,193.7 L279.7,193.5 L281.0,193.3 L282.4,193.1 L283.8,192.8 L285.1,192.5 L286.5,192.1 L287.9,191.8 L289.3,191.3 L290.6,190.9 L292.0,190.4 L293.4,189.9 L294.8,189.3 L296.1,188.7 L297.5,188.0 L298.9,187.3 L300.2,186.5 L301.6,185.7 L303.0,184.8 L304.4,183.8 L305.7,182.8 L307.1,181.8 L308.5,180.7 L309.9,179.5 L311.2,178.3 L312.6,177.1 L314.0,175.7 L315.3,174.4 L316.7,173.0 L318.1,171.5 L319.5,170.1 L320.8,168.6 L322.2,167.0 L323.6,165.5 L324.9,163.9 L326.3,162.4 L327.7,160.9 L329.1,159.3 L330.4,157.8 L331.8,156.4 L333.2,155.0 L334.6,153.6 L335.9,152.4 L337.3,151.2 L338.7,150.2 L340.0,149.2 L341.4,148.4 L342.8,147.7 L344.2,147.3 L345.5,146.9 L346.9,146.8 L348.3,146.9 L349.6,147.2 L351.0,147.8 L352.4,148.6 L353.8,149.6 L355.1,150.9 L356.5,152.4 L357.9,154.2 L359.3,156.3 L360.6,158.6 L362.0,161.1 L363.4,163.8 L364.7,166.8 L366.1,169.8 L367.5,173.0 L368.9,176.3 L370.2,179.6 L371.6,182.8 L373.0,185.8 L374.3,188.6 L375.7,191.1 L377.1,193.1 L378.5,194.4 L379.8,195.0"/>
<path class="c2 thick" d="M215.2,195.0 L216.5,195.0 L217.9,195.0 L219.3,195.0 L220.7,195.0 L222.0,195.0 L223.4,195.0 L224.8,195.0 L226.1,195.0 L227.5,195.0 L228.9,195.0 L230.3,195.0 L231.6,195.0 L233.0,195.0 L234.4,195.0 L235.7,195.0 L237.1,195.0 L238.5,195.0 L239.9,195.0 L241.2,195.0 L242.6,195.0 L244.0,195.0 L245.4,195.0 L246.7,195.0 L248.1,195.0 L249.5,195.0 L250.8,195.0 L252.2,195.0 L253.6,195.0 L255.0,195.0 L256.3,195.0 L257.7,195.0 L259.1,194.9 L260.4,194.9 L261.8,194.9 L263.2,194.8 L264.6,194.8 L265.9,194.7 L267.3,194.6 L268.7,194.4 L270.1,194.2 L271.4,193.9 L272.8,193.6 L274.2,193.2 L275.5,192.7 L276.9,192.0 L278.3,191.3 L279.7,190.4 L281.0,189.3 L282.4,188.1 L283.8,186.7 L285.1,185.1 L286.5,183.3 L287.9,181.2 L289.3,179.0 L290.6,176.5 L292.0,173.8 L293.4,170.9 L294.8,167.9 L296.1,164.7 L297.5,161.4 L298.9,158.0 L300.2,154.6 L301.6,151.2 L303.0,147.8 L304.4,144.7 L305.7,141.7 L307.1,138.9 L308.5,136.5 L309.9,134.5 L311.2,132.8 L312.6,131.6 L314.0,130.9 L315.3,130.7 L316.7,131.0 L318.1,131.9 L319.5,133.2 L320.8,135.1 L322.2,137.4 L323.6,140.1 L324.9,143.1 L326.3,146.5 L327.7,150.1 L329.1,153.8 L330.4,157.6 L331.8,161.4 L333.2,165.2 L334.6,168.9 L335.9,172.3 L337.3,175.6 L338.7,178.6 L340.0,181.4 L341.4,183.8 L342.8,186.0 L344.2,187.9 L345.5,189.4 L346.9,190.8 L348.3,191.8 L349.6,192.7 L351.0,193.3 L352.4,193.8 L353.8,194.2 L355.1,194.5 L356.5,194.7 L357.9,194.8 L359.3,194.9 L360.6,194.9 L362.0,195.0 L363.4,195.0 L364.7,195.0 L366.1,195.0 L367.5,195.0 L368.9,195.0 L370.2,195.0 L371.6,195.0 L373.0,195.0 L374.3,195.0 L375.7,195.0 L377.1,195.0 L378.5,195.0 L379.8,195.0"/>
<line class="ax" x1="410" y1="195" x2="575" y2="195"/>
<line class="cm thin dash" x1="542" y1="195" x2="542" y2="40"/>
<text class="tb" x="410" y="22">80 of 100</text>
<text class="ts tc" x="410" y="210">0</text>
<text class="ts tc" x="492" y="210">0.5</text>
<text class="ts tc" x="542" y="210">0.8</text>
<text class="ts tc" x="575" y="210">1</text>
<path class="c1 thick" d="M410.2,195.0 L411.5,195.0 L412.9,195.0 L414.3,195.0 L415.7,195.0 L417.0,195.0 L418.4,195.0 L419.8,195.0 L421.1,195.0 L422.5,195.0 L423.9,195.0 L425.3,195.0 L426.6,195.0 L428.0,195.0 L429.4,195.0 L430.7,195.0 L432.1,195.0 L433.5,195.0 L434.9,195.0 L436.2,195.0 L437.6,195.0 L439.0,195.0 L440.4,195.0 L441.7,195.0 L443.1,195.0 L444.5,195.0 L445.8,195.0 L447.2,195.0 L448.6,195.0 L450.0,195.0 L451.3,195.0 L452.7,195.0 L454.1,195.0 L455.4,195.0 L456.8,195.0 L458.2,195.0 L459.6,195.0 L460.9,195.0 L462.3,195.0 L463.7,195.0 L465.1,195.0 L466.4,195.0 L467.8,195.0 L469.2,195.0 L470.5,195.0 L471.9,195.0 L473.3,195.0 L474.7,195.0 L476.0,195.0 L477.4,195.0 L478.8,195.0 L480.1,195.0 L481.5,195.0 L482.9,195.0 L484.3,195.0 L485.6,195.0 L487.0,195.0 L488.4,195.0 L489.8,195.0 L491.1,195.0 L492.5,195.0 L493.9,195.0 L495.2,195.0 L496.6,195.0 L498.0,195.0 L499.4,195.0 L500.7,195.0 L502.1,195.0 L503.5,195.0 L504.9,195.0 L506.2,195.0 L507.6,195.0 L509.0,195.0 L510.3,195.0 L511.7,194.9 L513.1,194.9 L514.5,194.8 L515.8,194.6 L517.2,194.4 L518.6,193.9 L519.9,193.2 L521.3,192.1 L522.7,190.3 L524.1,187.8 L525.4,184.1 L526.8,179.0 L528.2,172.2 L529.6,163.3 L530.9,152.2 L532.3,138.9 L533.7,123.8 L535.0,107.3 L536.4,90.6 L537.8,75.0 L539.2,62.0 L540.5,53.1 L541.9,49.6 L543.3,52.3 L544.6,61.3 L546.0,75.7 L547.4,94.0 L548.8,114.3 L550.1,134.5 L551.5,152.6 L552.9,167.5 L554.3,178.6 L555.6,186.1 L557.0,190.7 L558.4,193.1 L559.7,194.3 L561.1,194.8 L562.5,194.9 L563.9,195.0 L565.2,195.0 L566.6,195.0 L568.0,195.0 L569.3,195.0 L570.7,195.0 L572.1,195.0 L573.5,195.0 L574.8,195.0"/>
<path class="c2 thick" d="M410.2,195.0 L411.5,195.0 L412.9,195.0 L414.3,195.0 L415.7,195.0 L417.0,195.0 L418.4,195.0 L419.8,195.0 L421.1,195.0 L422.5,195.0 L423.9,195.0 L425.3,195.0 L426.6,195.0 L428.0,195.0 L429.4,195.0 L430.7,195.0 L432.1,195.0 L433.5,195.0 L434.9,195.0 L436.2,195.0 L437.6,195.0 L439.0,195.0 L440.4,195.0 L441.7,195.0 L443.1,195.0 L444.5,195.0 L445.8,195.0 L447.2,195.0 L448.6,195.0 L450.0,195.0 L451.3,195.0 L452.7,195.0 L454.1,195.0 L455.4,195.0 L456.8,195.0 L458.2,195.0 L459.6,195.0 L460.9,195.0 L462.3,195.0 L463.7,195.0 L465.1,195.0 L466.4,195.0 L467.8,195.0 L469.2,195.0 L470.5,195.0 L471.9,195.0 L473.3,195.0 L474.7,195.0 L476.0,195.0 L477.4,195.0 L478.8,195.0 L480.1,195.0 L481.5,195.0 L482.9,195.0 L484.3,195.0 L485.6,195.0 L487.0,195.0 L488.4,195.0 L489.8,195.0 L491.1,195.0 L492.5,195.0 L493.9,195.0 L495.2,195.0 L496.6,195.0 L498.0,195.0 L499.4,195.0 L500.7,195.0 L502.1,195.0 L503.5,195.0 L504.9,195.0 L506.2,194.9 L507.6,194.9 L509.0,194.7 L510.3,194.5 L511.7,194.1 L513.1,193.4 L514.5,192.2 L515.8,190.4 L517.2,187.7 L518.6,183.7 L519.9,178.1 L521.3,170.5 L522.7,160.6 L524.1,148.2 L525.4,133.6 L526.8,117.1 L528.2,99.7 L529.6,82.6 L530.9,67.4 L532.3,55.8 L533.7,49.3 L535.0,48.9 L536.4,54.9 L537.8,66.8 L539.2,83.4 L540.5,102.9 L541.9,123.1 L543.3,142.1 L544.6,158.5 L546.0,171.4 L547.4,180.9 L548.8,187.2 L550.1,191.1 L551.5,193.2 L552.9,194.3 L554.3,194.7 L555.6,194.9 L557.0,195.0 L558.4,195.0 L559.7,195.0 L561.1,195.0 L562.5,195.0 L563.9,195.0 L565.2,195.0 L566.6,195.0 L568.0,195.0 L569.3,195.0 L570.7,195.0 L572.1,195.0 L573.5,195.0 L574.8,195.0"/>
<text class="f1" font-size="12" x="190" y="234" text-anchor="middle">prior Beta(1, 1)</text>
<text class="f2" font-size="12" x="400" y="234" text-anchor="middle">prior Beta(10, 10)</text>
</svg>
<figcaption>Figure 2. Two people with different priors see the same data, 80% satisfied customers (dashed line). Posterior means are 0.75 and 0.60 after 10 customers, and 81/102 ≈ 0.79 and 90/120 = 0.75 after 100: the posteriors get narrower and closer together (computed; same vertical scale in all panels).</figcaption>
</figure>

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: after 10 satisfied customers out of 10, what would you predict for the next one?</summary>

If you knew $$\theta$$, you would predict "satisfied" with probability $$\theta$$. You only know its posterior density, so average $$\theta$$ over that density. The result is the posterior mean:

$$
P(\text{next} = 1 \mid \mathcal{D}) = \int_0^1 \theta\, p(\theta \mid \mathcal{D})\, d\theta = \frac{a + k}{a + b + n} .
$$

After 10 satisfied customers out of 10, the raw fraction says the next one is certain to be satisfied. With a flat prior, $$a = b = 1$$, the prediction is $$(1 + 10)/(1 + 1 + 10) = 11/12 \approx 0.92$$. It stays below 1, because 10 customers cannot rule out that some are dissatisfied. The same formula ranks a shop with 90 of 100 satisfied customers ($$91/102 \approx 0.89$$) above one with 5 of 5 ($$6/7 \approx 0.86$$).

</details>

## Bayes' rule in machine learning

- [[Maximum Likelihood and MAP Estimation]]: MAP ("maximum a posteriori") picks the parameters with the largest posterior $$p(\theta \mid \mathcal{D}) \propto p(\mathcal{D} \mid \theta)\,p(\theta)$$. Maximum likelihood is the special case with a flat prior. A bell-shaped (Gaussian) prior around 0 says that small weights are more likely, and it leads to the penalty on large weights known as L2 [[Regularization]].
- [[Gaussian Mixture Models and EM]]: this method groups points into clusters. One of its steps, the E-step, uses Bayes' rule to compute the probability that each point came from each cluster.
- [[Logistic Regression]] computes the probability $$P(y = 1 \mid \mathbf{x})$$ that an input $$\mathbf{x}$$ belongs to class 1. The same formula comes out of Bayes' rule if the inputs of each class follow a Gaussian and both Gaussians have the same covariance matrix.
- [[Autoencoders and VAEs]]: a VAE explains each input $$\mathbf{x}$$, such as an image, by a short hidden vector $$\mathbf{z}$$. The posterior $$p(\mathbf{z} \mid \mathbf{x})$$ cannot be computed exactly, so a neural network, the encoder, approximates it.

In most of these models the evidence term is the hard part. $$p(\mathcal{D}) = \int p(\mathcal{D} \mid \theta)\,p(\theta)\,d\theta$$ adds up over all possible parameter values, and there is rarely a formula for the result. There are three common ways around it. MAP needs only the largest posterior, not the evidence. Sampling methods draw random values from the posterior. Variational methods replace the posterior by a simpler distribution that is close to it.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">20% of emails are spam. The word "prize" appears in 40% of spam and in 2% of other emails. What is $$P(\text{spam} \mid \text{prize})$$?</summary>

$$P(\text{prize}) = 0.4 \cdot 0.2 + 0.02 \cdot 0.8 = 0.08 + 0.016 = 0.096$$, so $$P(\text{spam} \mid \text{prize}) = 0.08 / 0.096 \approx 0.83$$. In counts: of 1000 emails, 200 are spam and 800 are not. The word is in $$0.4 \cdot 200 = 80$$ spam emails and $$0.02 \cdot 800 = 16$$ others, and $$80/96 = 5/6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">The email from the previous question also contains a second word, which is 3 times more likely in spam than in other email. Once you know whether an email is spam, the two words are independent. Use the odds form to update.</summary>

The prior odds are $$20 : 80 = 1 : 4$$. "Prize" has likelihood ratio $$0.4/0.02 = 20$$, giving $$20 : 4 = 5 : 1$$ (probability 5/6, as before). The second word multiplies by 3: $$15 : 1$$, so $$P = 15/16 \approx 0.94$$. In log-odds, each piece of evidence adds its own log-likelihood ratio (see [The odds form of Bayes' theorem](#the-odds-form-of-bayes-theorem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A fraud detector catches 95% of fraudulent transactions and flags 2% of honest ones. Fraud is 0.1% of all transactions. A transaction is flagged: is it 95% likely to be fraud?</summary>

No, that is base-rate neglect. $$P(\text{fraud} \mid \text{flag}) = \frac{0.95 \cdot 0.001}{0.95 \cdot 0.001 + 0.02 \cdot 0.999} = \frac{0.00095}{0.02093} \approx 4.5\%$$. Honest transactions are so numerous that their false alarms outnumber the frauds it catches about 21 to 1 ($$0.01998/0.00095 \approx 21$$). The recall is 95% (the share of frauds caught), but the precision is only 4.5% (the share of flags that are right).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can you compare two hypotheses, or find a MAP estimate, without ever computing the evidence $$P(B)$$?</summary>

$$P(B)$$ is the same number for every hypothesis: it only rescales the posterior so that it sums to 1. It cancels in the ratio of two posteriors (the odds form), and it does not change where the posterior is largest. This saves a lot of work, because for models with parameters the evidence is an integral for which there is rarely a formula.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A logistic-regression classifier was trained on balanced classes (50% positive) and is deployed where only 10% of cases are positive. How can you correct its outputs without retraining?</summary>

The score of logistic regression (called the logit) is the posterior log-odds: the prior log-odds plus the evidence from the features. In training the prior odds were $$50 : 50 = 1 : 1$$, with log 0. In use they are $$10 : 90 = 1 : 9$$, with log $$\ln(1/9) \approx -2.20$$. So add $$-2.20$$ to every score, which means changing the constant $$b$$. This is correct as long as the positives and the negatives themselves look the same as in training and only their proportions have changed. Figure 1b shows such a shift on the penguin data.

</details>

## Learn more

- [CS109 course reader (Chris Piech)](https://chrispiech.github.io/probabilityForComputerScientists/en/): the part on conditional probability and Bayes' theorem, with its worked examples.
- [Mathematics for Machine Learning](https://mml-book.github.io/): chapter 6, section on sum rule, product rule and Bayes' theorem.
- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.11 (Bayes' Rule).
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 2 (Probability: univariate models), the section on Bayes' rule.
- [CS109 course reader, Beta Distribution](https://chrispiech.github.io/probabilityForComputerScientists/en/part4/beta/) and the [Stanford CS228 notes on Bayesian learning](https://ermongroup.github.io/cs228-notes/learning/bayesian/): the Beta-Bernoulli model step by step, then the Dirichlet and the limits of conjugate priors.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Bayes' rule on 146 Adelie penguins (73 female, 73 male): is this penguin male? (a) The likelihoods p(x ∣ male) and p(x ∣ female) of body mass x, each fitted with a Gaussian. A 3.9 kg penguin is 5.0 times more likely under "male".

(b) The posterior P(male ∣ x). With the sample's prior of 0.5 (solid) it matches the observed fraction of males in each mass bin (dots, 95% intervals). The same 3.9 kg bird is male with probability 0.83, but only 0.36 in a colony where 10% are male and 0.98 where 90% are: the likelihoods stay put, the prior moves the curve.

(c) Two measurements in the odds form. Each penguin's log likelihood ratio from bill depth is added to the one from body mass; the line is where the sum, the posterior log-odds with a prior of 0.5, is zero. Body mass alone classifies 84% correctly, adding bill depth 89%. Adding the two treats them as independent given sex, the naive Bayes assumption. That is only roughly true here. Their correlation (a covariance rescaled to lie between −1 and 1, where 0 means no linear relation) is 0.16 within males and 0.40 within females, so the sum counts some evidence twice. Modelling the correlation shrinks the log ratios by about a fifth on average, but the accuracy stays at 89%.

</div>
