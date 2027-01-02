---
title: Cross-Entropy and KL Divergence
updated: 2027-01-02
order: 2
tags: [information-theory]
aliases: [Cross-Entropy, KL Divergence]
parents: [Loss Functions]
---

> **Why it matters.** Cross-entropy is the standard loss for classification and language modelling. It scores how well predicted probabilities match what really happens. KL divergence is the part of it that measures how far apart the two distributions are. It is also used on its own, for example to keep a language model close to an earlier version of itself during training.

**Builds on:** [[Entropy]] · [[Maximum Likelihood and MAP Estimation]]<br>**Leads to:** [[Mutual Information]] · [[Logistic Regression]] · [[Softmax]] · [[Language Models]] · [[Autoencoders and VAEs]] · [[Loss Functions]] · [[Knowledge Distillation]]
{: .nb-path}

## Surprise under the wrong belief

Take a coin that lands heads 90% of the time. Someone who knows this is surprised by 0.47 bits per flip on average, the entropy of the coin. You believe the coin is fair, so for you both sides have probability 1/2, and every flip surprises you by $$-\log_2 \tfrac12 = 1$$ bit, whatever it shows. Your wrong belief costs you about $$1 - 0.47 = 0.53$$ extra bits per flip.

In general, suppose outcomes really come from a distribution $$p$$, but you *believe* they come from $$q$$. When $$x$$ happens, your surprise is $$-\log q(x)$$, and $$x$$ happens with probability $$p(x)$$. Your average surprise is called the **cross-entropy** $$H(p, q)$$. It can never be lower than the entropy $$H(p)$$, the average surprise of someone who knows the true probabilities. The proof is [further down](#why-kl-is-never-negative).

That extra cost is the **KL divergence**: $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$. It is zero only when $$q = p$$.

When you train a classifier, $$p$$ is the correct answer and $$q$$ is the model's prediction. For a photo of a cat and the classes (cat, dog, bird), $$p = (1, 0, 0)$$. This is called a **one-hot** label: 1 for the true class and 0 for all others. The prediction might be $$q = (0.7, 0.2, 0.1)$$. Training changes the model so that the cross-entropy gets smaller, and this moves $$q$$ closer to $$p$$.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cross-entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**The price of a wrong belief.** The blue bars are what really happens, $$p$$. The orange bars are what you believe, $$q$$. How does the extra cost change while the belief moves toward the truth? And is the cost the same if you swap the two?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.5,0.25,0.25],"q":[0.25,0.25,0.5],"play":true}'></div>
<figcaption>Press Play: the belief q moves toward the truth p, and KL(p ‖ q) falls from 0.25 bits to 0. Below each outcome is its term p·log₂(p/q), and KL is the sum of the three. At the start q gives A too little (+0.50) and C too much (−0.25). Then drag the bars yourself.</figcaption>
</figure>

What to notice:

- **The cost is never negative.** However you drag the bars, KL does not go below 0.
- **It is 0 only when the two sets of bars are equal.**
- **A belief of exactly 0 is the worst case.** Drag an orange bar to 0 while its blue bar is positive, and the cost becomes infinite. You are then infinitely surprised each time this outcome happens.
- **Swapping the two gives another cost.** KL(p ‖ q) and KL(q ‖ p) happen to be equal at the start. Drag a bar and they become different.

## Cross-entropy = entropy + KL

For distributions $$p$$ (true) and $$q$$ (model) over the same outcomes:

$$
H(p, q) = -\sum_x p(x) \log q(x), \qquad
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

To see the last equality, split the log of the ratio into a difference of two surprises, $$\log \frac{p(x)}{q(x)} = -\log q(x) - \big(-\log p(x)\big)$$. Then average both with the weights $$p(x)$$: the first gives $$H(p, q)$$ and the second $$H(p)$$. [[Entropy]] showed that the surprise is also the length of the best codeword for an outcome. In these terms, $$H(p)$$ is the average length with the best code for $$p$$, $$H(p, q)$$ is the average length with a code built for $$q$$, and KL is the number of bits wasted per outcome.

- $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, with equality only if $$p = q$$ (Gibbs' inequality, proved below).
- **Not symmetric:** $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$ in general. So it is not a distance like the one between two cities, which is the same both ways.
- If $$q(x) = 0$$ where $$p(x) > 0$$, the KL is infinite, because $$-\log q(x)$$ is. So a model should never give probability 0 to something that can happen.
- The model can change $$q$$ but not $$p$$, so $$H(p)$$ is a constant. That is why **the $$q$$ with the smallest cross-entropy is also the $$q$$ with the smallest KL**.

### Three outcomes by hand

**The widget's starting point, in bits.** $$p = (0.5, 0.25, 0.25)$$, $$q = (0.25, 0.25, 0.5)$$.

1. Entropy: $$H(p) = 0.5 \cdot 1 + 0.25 \cdot 2 + 0.25 \cdot 2 = 1.5$$ bits.
2. Cross-entropy, in bits:

   $$
   \begin{aligned}
   H(p, q) &= -[0.5 \log_2 0.25 + 0.25 \log_2 0.25 + 0.25 \log_2 0.5] \\
   &= 0.5 \cdot 2 + 0.25 \cdot 2 + 0.25 \cdot 1 = 1.75.
   \end{aligned}
   $$

3. KL: $$1.75 - 1.5 = 0.25$$ bits. Directly, with the ratios $$p/q$$ equal to 2, 1 and 0.5: $$0.5 \log_2 2 + 0.25 \log_2 1 + 0.25 \log_2 0.5 = 0.5 + 0 - 0.25 = 0.25$$. ✓

Individual terms can be negative (outcome C above), but the total never is. Why not?

### Why KL is never negative

Both $$p$$ and $$q$$ add up to 1. So if $$q$$ gives too much to one outcome, it has to give too little to another. In the example, $$q$$ gives C 0.25 too much and A 0.25 too little. C then surprises you less than it should, which saves 0.25 bits on average. A surprises you more, which costs 0.5 bits. The loss is always larger than the saving, because of the shape of the logarithm: its curve bends downwards and never rises above its tangent line.

<details class="nb-more" markdown="1">
<summary markdown="span">The proof</summary>

The proof needs one fact about the natural log: $$\ln t \le t - 1$$ for all $$t > 0$$, with equality only at $$t = 1$$ (the line $$t - 1$$ is tangent to $$\ln t$$ at $$t = 1$$, and $$\ln$$ is concave, so it stays below its tangent). Apply it with $$t = q(x)/p(x)$$, summing over the outcomes where $$p(x) > 0$$:

$$
-\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \ln \frac{q(x)}{p(x)}
\;\le\; \sum_x p(x) \left( \frac{q(x)}{p(x)} - 1 \right)
$$

$$
= \sum_{x:\, p(x) > 0} q(x) \; - \; \sum_x p(x) \;\le\; 1 - 1 = 0 .
$$

So $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$. Equality needs $$t = 1$$ in every term, i.e. $$q(x) = p(x)$$ wherever $$p(x) > 0$$, which (since both sum to 1) means $$q = p$$. Two things follow from this: $$H(p, q) \ge H(p)$$, and the uniform distribution has the largest entropy (shown in [[Entropy]]).

</details>

## Cross-entropy as a training loss

### Classification with one-hot labels

With a one-hot label, $$p$$ is 1 for the true class $$y$$ and 0 for all others. All terms of the sum with $$p(x) = 0$$ disappear, and one is left:

$$
H(p, q) = -\log q(y),
$$

the negative log of the probability that the model gave to the right answer. This is the negative log-likelihood (NLL) of [[Maximum Likelihood Estimation]]. For two classes, 1 and 0, write $$\hat y = q(1)$$ for the predicted probability of class 1. Then the loss is $$-\log \hat y$$ if $$y = 1$$ and $$-\log(1 - \hat y)$$ if $$y = 0$$. Both cases together are written as the **binary cross-entropy** $$-\big[y \log \hat y + (1 - y)\log(1 - \hat y)\big]$$, where the factor $$y$$ or $$1 - y$$ switches one of the two terms off. A one-hot label is certain, so $$H(p) = 0$$, and here cross-entropy and KL are the same number.

In nats, when the true class is "cat":

- Model gives cat probability 0.7: loss $$= -\ln 0.7 \approx 0.357$$.
- Model gives cat probability 0.1: loss $$= -\ln 0.1 \approx 2.303$$.
- Model gives cat probability 0.001: loss $$= -\ln 0.001 \approx 6.91$$. So a model that is almost sure of a wrong answer gets a loss about 19 times as large as in the first case.

A model that gives each of 10 classes the probability 0.1 has the loss $$-\ln 0.1 = \ln 10 \approx 2.30$$. This is a useful check: before training, a 10-class model knows nothing, so its loss should be close to 2.30.

The loss is not the accuracy, the share of correct answers. If the probability of the right answer goes from 0.7 to 0.9, the answer was correct before and after, so the accuracy stays the same, but the loss falls from 0.357 to 0.105. And if a wrong answer becomes more confident, the loss rises although the accuracy stays the same.

Figure 1 shows this for a real classifier in (a) and (b). Panel (c) belongs to the section [Forward and reverse KL](#forward-and-reverse-kl) below.

<figure class="nb-fig">
<img src="/assets/img/notebook/cross-entropy-digits-iris.png" alt="Three panels. a: histogram, on a log axis, of the cross-entropy loss of each of 1497 held-out handwritten digits; most correct digits have losses between 0.0001 and 0.1 nats, while the 83 misclassified digits, in red, sit at the right end between about 0.7 and 11 nats, a third of them beyond the dashed line at ln 10. b: against gradient-descent steps on a log axis, training cross-entropy falls to almost zero, test cross-entropy falls to a minimum near 0.19 (marked) and then rises slightly, and the test error rate flattens near 0.06. c: histogram of 150 iris petal lengths with two separate clumps near 1.5 cm and 4 to 6 cm; a wide blue Gaussian fitted by forward KL spans both clumps and the empty gap, while a narrow orange Gaussian fitted by reverse KL sits on the larger clump only." loading="lazy">
<figcaption>Figure 1. Cross-entropy on real data. (a) The loss of each of 1,497 handwritten digits that were not used for training: the few mistakes (5.5%, red) carry 73% of the total loss. (b) After too many training steps, the loss on these digits slowly rises although the error rate stays almost the same: the model becomes too confident in its mistakes. (c) One Gaussian fitted to the petal lengths of 150 flowers, which form two groups: forward KL (blue) covers both groups, reverse KL (orange) picks one. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak) and Fisher's Iris data, UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

### Minimizing cross-entropy is maximum likelihood

Suppose a coin lands heads 7 times in 10 flips, and your model says heads has probability $$\theta$$. The average of $$-\ln q(x)$$ over the ten flips is $$-0.7 \ln \theta - 0.3 \ln(1 - \theta)$$. This is the cross-entropy between the observed shares $$(0.7, 0.3)$$ and the model $$(\theta, 1 - \theta)$$. Maximum likelihood makes this average as small as possible. So "make the data most probable" and "get as close as possible to the data in KL" are the same goal, and this holds for any data and any model.

<details class="nb-more" markdown="1">
<summary markdown="span">The calculation</summary>

The link to MLE holds for any data, not just one-hot labels. Take samples $$x_1, \dots, x_n$$ and their **empirical distribution** $$\hat p(x) = (\text{number of times } x \text{ appears}) / n$$. Group the average NLL of a model $$q$$ by distinct values of $$x$$:

$$
-\frac1n \sum_{i=1}^n \log q(x_i) = -\sum_x \frac{\text{count}(x)}{n} \log q(x) = -\sum_x \hat p(x) \log q(x) = H(\hat p, q) .
$$

The average NLL *is* the cross-entropy from the data to the model. Since $$H(\hat p)$$ does not depend on $$q$$,

$$
\arg\max_q \prod_i q(x_i) = \arg\min_q H(\hat p, q) = \arg\min_q \mathrm{KL}(\hat p \,\Vert\, q) .
$$

In words: maximum likelihood finds the model closest in KL to the observed shares, and as $$n$$ grows these shares $$\hat p$$ approach the true distribution. Check with the coin of [[Maximum Likelihood and MAP Estimation]]: 7 heads in 10 gives $$\hat p = (0.7, 0.3)$$, so $$H(\hat p, q_\theta) = -0.7 \ln \theta - 0.3 \ln(1 - \theta)$$, which is the log-likelihood divided by $$-10$$. It is smallest at $$\theta = 0.7$$, where $$q_\theta = \hat p$$ and the KL is 0. A classifier gives a separate distribution $$q(\cdot \mid \mathbf{x})$$ over the classes for each input $$\mathbf{x}$$, where the dot stands for any class. The same argument then applies to each input, and the loss is the average of $$H\big(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x})\big)$$ over the training inputs.

</details>

### Soft targets in label smoothing and distillation

The target $$p$$ can be any distribution. It does not have to be one-hot.

**The problem with one-hot targets.** The loss $$-\log q(y)$$ keeps falling as $$q(y)$$ gets closer to 1, and it reaches 0 only at exactly 1. A classifier computes its probabilities from raw scores called logits, using a function called [[Softmax|softmax]]. To get a probability of 1, the logit of the true class would have to be infinitely far above the others. So training keeps pushing the logits apart, and the model becomes too confident: it gives probabilities such as 0.999 even when it is wrong more often than once in 1,000 cases.

**Label smoothing** takes a small share $$\varepsilon$$ of the probability away from the one-hot target and spreads it evenly over all $$K$$ classes. With $$\varepsilon = 0.1$$ and $$K = 10$$, the true class keeps 0.9 and gets back a tenth of 0.1, so its target is $$0.91$$. Each other class gets $$0.01$$.

The table compares the two losses in nats for a model that gives the true class $$q(y)$$ and shares the rest equally among the other nine. For example, at $$q(y) = 0.99$$ each other class gets $$0.01/9 \approx 0.0011$$. The one-hot loss is $$-\ln 0.99 = 0.010$$. The smoothed loss is $$-0.91 \ln 0.99 - 9 \cdot 0.01 \ln 0.0011 \approx 0.009 + 0.612 = 0.621$$.

| $$q(y)$$ | Loss with the one-hot target | Loss with the smoothed target |
| --- | --- | --- |
| 0.5 | 0.693 | 0.891 |
| 0.91 | 0.094 | 0.500 |
| 0.99 | 0.010 | 0.621 |
| 0.999 | 0.001 | 0.820 |

The one-hot loss keeps falling as $$q(y)$$ grows. The smoothed loss is smallest at 0.91 and rises again after that, so training no longer pushes $$q(y)$$ beyond 0.91.

**In general.** Write $$e_y$$ for the one-hot target and $$u$$ for the uniform distribution. The smoothed target is $$p_\varepsilon = (1 - \varepsilon)\, e_y + \varepsilon\, u$$. Cross-entropy is a sum weighted by the target, so it splits into two parts in the same proportions:

$$
H(p_\varepsilon, q) = (1 - \varepsilon)\big(-\log q(y)\big) + \varepsilon\, H(u, q) .
$$

The first part is the usual loss. The second grows when $$q$$ gives some class a probability close to 0, and this stops the model from pushing the correct probability all the way to 1. The loss is smallest at $$q = p_\varepsilon$$, because there the KL between target and prediction is 0. The [[Transformer]], the network design behind today's language models, was first trained with $$\varepsilon = 0.1$$.

**Knowledge distillation** trains a small model (the student) to copy a large one (the teacher). The target is the teacher's predicted distribution, and the student minimizes $$H(p_{\text{teacher}}, q_{\text{student}})$$. For a photo of a cat, the teacher might say 0.9 cat, 0.09 dog and 0.01 car. So the student also learns that a cat looks more like a dog than like a car. A one-hot label does not say this.

## Forward and reverse KL

KL is not symmetric. So when you look for the $$q$$ closest to a given $$p$$, you have to choose: minimize $$\mathrm{KL}(p \,\Vert\, q)$$, called **forward KL**, or $$\mathrm{KL}(q \,\Vert\, p)$$, called **reverse KL**. The two can give very different answers.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: for the coins $$(0.5, 0.5)$$ and $$(0.9, 0.1)$$, how different are the two directions?</summary>

For $$p = (0.5, 0.5)$$ and $$q = (0.9, 0.1)$$:
$$\mathrm{KL}(p \,\Vert\, q) = 0.5\log_2\frac{0.5}{0.9} + 0.5\log_2\frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737$$ bits, but
$$\mathrm{KL}(q \,\Vert\, p) = 0.9\log_2 1.8 + 0.1\log_2 0.2 \approx 0.763 - 0.232 = 0.531$$ bits.

</details>

The two directions differ because each takes its average with different weights. Forward KL weights each outcome by $$p$$, so it looks where $$p$$ is large. Reverse KL weights it by $$q$$, so it looks where $$q$$ is large.

**A two-mode example, in nats.** A mode is a place where a distribution has a peak. Let $$p = (0.49, 0.02, 0.49)$$: two modes A and C with a gap at B. Suppose no $$q$$ you can choose fits $$p$$ exactly, and you have to pick one of these two:

| $$q$$ | Forward KL, $$\mathrm{KL}(p \,\Vert\, q)$$ | Reverse KL, $$\mathrm{KL}(q \,\Vert\, p)$$ |
| --- | --- | --- |
| locks onto A: $$(0.96, 0.02, 0.02)$$ | 1.24 | 0.58 |
| spreads out: $$(0.3, 0.4, 0.3)$$ | 0.42 | 0.90 |

Smaller is better. So forward KL prefers the spread-out $$q$$ (0.42 against 1.24), and reverse KL prefers the one that locks onto A (0.58 against 0.90). Each KL is a sum of three terms, for A, B and C. The terms for B and C explain most of the difference:

- **Forward KL punishes missing a mode.** The $$q$$ that locks onto A gives C only 0.02, but C happens 49% of the time. That term alone is $$0.49 \ln \frac{0.49}{0.02} \approx 1.57$$.
- **Reverse KL hardly notices a missed mode.** It weights C by $$q$$, which is only 0.02 there, so the term is $$0.02 \ln \frac{0.02}{0.49} \approx -0.06$$.
- **Reverse KL punishes mass in the gap.** The spread-out $$q$$ puts 0.4 on B, where $$p$$ has only 0.02. That term is $$0.4 \ln \frac{0.4}{0.02} \approx 1.20$$.
- **Forward KL hardly notices mass in the gap.** ("Mass" is another word for probability.) It weights B by $$p$$, so the term is $$0.02 \ln \frac{0.02}{0.4} \approx -0.06$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.49,0.02,0.49],"q":[0.96,0.02,0.02],"unit":"nats"}'></div>
<figcaption>Try it: p has two modes (A and C). The q shown locks onto A: KL(p ‖ q) ≈ 1.24 nats but KL(q ‖ p) ≈ 0.58. Drag q to (0.3, 0.4, 0.3) and the order flips: forward KL ≈ 0.42, reverse ≈ 0.90.</figcaption>
</figure>

**In general:**

- **Forward KL, $$\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{p}[\log p/q]$$**, averages over $$p$$, usually the *data*. Wherever $$p$$ has mass and $$q$$ is small, $$\log(p/q)$$ is large. So $$q$$ has to cover every place where $$p$$ has mass ("mass-covering"), even if that means putting mass in the gaps in between.
- **Reverse KL, $$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}[\log q/p]$$**, averages over $$q$$, the *model*. Places where $$q$$ has almost no mass hardly count, so ignoring part of $$p$$ costs little. But putting mass where $$p$$ is close to 0 costs a lot. So if $$q$$ can only have one peak, it tends to sit on one mode of $$p$$ ("mode-seeking").

Figure 1c shows the same contrast for a Gaussian fitted to real data with two clumps.

**Where each direction is used.** Maximum likelihood minimizes forward KL. Variational inference replaces a distribution $$p$$ that is too hard to compute with a simpler $$q$$, for example a Gaussian. It uses reverse KL, and so do VAEs, which are built on it ([[Autoencoders and VAEs]]). The reason is practical: reverse KL is an average over $$q$$, and we can draw samples from the simple $$q$$ to estimate it, but not from $$p$$. The KL penalty in RLHF, the training of a language model on human preferences, is $$\mathrm{KL}(\pi \,\Vert\, \pi_{\text{ref}})$$. Here $$\pi$$ is the model being trained and $$\pi_{\text{ref}}$$ is the model it started from. The penalty keeps the new model from moving too far away from the old one. This average is also taken over the model being trained.

## Cross-entropy and KL across the book

- [[Logistic Regression]] minimizes binary cross-entropy. Classifiers with more than two classes, such as [[Softmax]] regression and most neural networks, minimize $$-\log q(y)$$, also called categorical cross-entropy.
- [[Language Models]] minimize the cross-entropy of the next token (word piece). The perplexity is $$e^{H}$$, where $$H$$ is this cross-entropy in nats.
- [[Autoencoders and VAEs]]: a VAE describes each input $$\mathbf{x}$$ by a random vector $$\mathbf{z}$$ with distribution $$q(\mathbf{z} \mid \mathbf{x})$$. Its loss has a KL term $$\mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z}))$$ that pulls this distribution toward a fixed one, $$p(\mathbf{z})$$, usually a standard Gaussian.
- [[Numerical Stability]]: if you first compute the softmax probabilities and then take the log, a very small probability can be rounded to 0, and $$\log 0$$ is infinite. So use one function that computes the loss directly from the logits, such as `cross_entropy(logits, y)`, and not `log(softmax(logits))`. PyTorch's `F.cross_entropy` works this way: it takes logits, not probabilities, and applies log-softmax itself.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">In bits, compute $$H(p)$$, $$H(p, q)$$ and $$\mathrm{KL}(p \,\Vert\, q)$$ for $$p = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$$ and the uniform $$q = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$$.</summary>

$$H(p) = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + 2 \cdot \tfrac18 \cdot 3 = 1.75$$ bits. Every outcome costs $$-\log_2 \tfrac14 = 2$$ bits under $$q$$, so $$H(p, q) = 2$$ bits. The difference, $$\mathrm{KL}(p \,\Vert\, q) = 0.25$$ bits, is what a code built for $$q$$ wastes on data from $$p$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A freshly initialized classifier over 1000 classes reports a cross-entropy of 45 nats on its first batch. What would you expect, and what does the gap suggest?</summary>

A model that knows nothing should predict roughly uniformly, giving $$\ln 1000 \approx 6.91$$ nats. A loss of 45 means it is confidently wrong from the start. The usual cause is initial logits that are far too large, because the weights were drawn with too large a variance or the inputs were never normalized. Two other common bugs do not fit. Wrong labels alone cannot do it, since a uniform guess costs 6.91 nats whatever the label is. Nor can passing probabilities where logits are expected: values between 0 and 1 are all close together, so softmax turns them into almost equal probabilities. Even if the true class has the value 1 and all others 0, the loss is $$\ln(999 + e) - 1 \approx 5.91$$ nats, so it would stay between 5.91 and 6.91.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Test accuracy has been flat for many epochs while the test cross-entropy rises. Can both be true, and what is happening?</summary>

Yes. Cross-entropy also scores confidence: as the model grows more confident, the loss on the correct answers shrinks a little, for example from 0.02 to 0.01. The loss on a mistake can grow a lot, for example from 3 to 6. The set of correct answers barely changes, so the accuracy stays flat. Figure 1b shows this on real data.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fit a single Gaussian $$q$$ to data with two well-separated clumps. Where does it end up if you minimize $$\mathrm{KL}(p \,\Vert\, q)$$, and where if you minimize $$\mathrm{KL}(q \,\Vert\, p)$$?</summary>

Forward KL averages over the data, so $$q$$ must cover both clumps and spreads across the gap between them (mass-covering); this is what maximum likelihood does. Reverse KL averages over $$q$$, so putting mass in the empty gap is punished and $$q$$ settles on one clump (mode-seeking). See [Forward and reverse KL](#forward-and-reverse-kl).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is it a serious problem if a model assigns probability exactly 0 to an outcome that can occur?</summary>

If that outcome turns up, its loss $$-\log 0$$ is infinite, and so is $$\mathrm{KL}(p \,\Vert\, q)$$: one such example makes the whole average infinite. In theory softmax never gives exactly 0, but a computer may round a very small value to 0. This is one reason to compute the loss directly from the logits with `cross_entropy`.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory), on KL divergence and cross-entropy; chapter 5, section 5.5 for the link to maximum likelihood.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), sections on relative entropy (KL divergence).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, chapter 2 (logistic regression and multi-class classification), where the cross-entropy loss is derived from maximum likelihood.
- [Dive into Deep Learning](https://d2l.ai/): the "Softmax Regression" section of the Linear Classification chapter, and "Entropy, Cross-Entropy, and KL Divergence" in the mathematics part.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Cross-entropy and KL computed on real data. (a) A classifier for images of handwritten digits with 8×8 pixels: a linear function of the pixels followed by softmax. It was trained on 300 digits by gradient descent and scored on the other 1497 (at the step where test cross-entropy is lowest, 0.187 nats). Most correct answers have a loss below 0.1. The 83 mistakes (5.5% of digits) carry 73% of the total loss, and the worst one, with q(y) = 1.5·10⁻⁵, costs 11.1 nats on its own.

(b) Nothing holds the weights back here (no regularization), so the training loss keeps falling to 0.004 and training accuracy reaches 100%. The test error rate stays between 5.5% and 5.8% from step 3,000 on, while test cross-entropy creeps back up from 0.187 to 0.203 nats: the model grows more confident, which helps the loss on the right answers and hurts it on the wrong ones.

(c) Petal lengths of 150 iris flowers have two clumps, setosa near 1.5 cm and the other two species at 3–7 cm. Taking p to be a smoothed histogram of the data, the Gaussian q that minimizes KL(p ‖ q) (blue) matches the data's mean and spread (3.75 cm, 1.79 cm) and covers both clumps. That puts 17% of its mass between 2 and 3 cm, where there is not a single flower. Minimizing KL(q ‖ p) (orange) gives mean 4.84 cm and spread 0.96 cm, which locks onto the larger clump and ignores the 50 setosas. Each fit is worse when measured by the other KL: KL(p ‖ q) is 0.35 nats for blue and 1.62 for orange, while KL(q ‖ p) is 0.78 for blue and 0.39 for orange.

</div>
