---
title: Cross-Entropy and KL Divergence
updated: 2027-01-01
order: 2
tags: [information-theory]
aliases: [Cross-Entropy, KL Divergence]
parents: [Loss Functions]
---

> **Why it matters.** Cross-entropy is the standard loss for classification and language modelling. It scores how well a predicted distribution matches the true one. KL divergence is the part of it that measures how far apart the two distributions are, and it is also used in VAEs, knowledge distillation, RLHF penalties and variational inference.

**Builds on:** [[Entropy]] · [[Maximum Likelihood and MAP Estimation]]<br>**Leads to:** [[Mutual Information]] · [[Logistic Regression]] · [[Softmax]] · [[Language Models]] · [[Autoencoders and VAEs]] · [[Loss Functions]] · [[Knowledge Distillation]]
{: .nb-path}

## Surprise under the wrong belief

Take a coin that lands heads 90% of the time. Someone who knows this is surprised by 0.47 bits per flip on average, the entropy of the coin. You believe the coin is fair, so every flip surprises you by 1 bit, whatever it shows. Your wrong belief costs you about 0.53 extra bits per flip.

In general, suppose outcomes really come from a distribution $$p$$, but you *believe* they come from $$q$$ and design your expectations (or your code) for $$q$$. Your average surprise is then the **cross-entropy** $$H(p, q)$$. It can never be lower than the true entropy $$H(p)$$, because wrong beliefs add extra surprise on average.

That extra cost is the **KL divergence**: $$\mathrm{KL}(p \,\Vert\, q) = H(p, q) - H(p)$$. It is zero only when $$q = p$$.

In training, $$p$$ is the data (often a one-hot label) and $$q$$ is the model's prediction. Minimizing cross-entropy pushes the model's distribution toward the data's.

<div class="nb-scene">
<img src="/assets/img/notebook/scenes/cross-entropy.svg" alt="" width="120" height="84">
<div markdown="1">

**The price of a wrong belief.** The blue bars are what really happens, $$p$$. The orange bars are what you believe, $$q$$. How does the extra cost change while the belief moves toward the truth? And is the cost the same if you swap the two?

</div>
</div>

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.5,0.25,0.25],"q":[0.25,0.25,0.5],"play":true}'></div>
<figcaption>Press Play: the belief q moves toward the truth p, and KL(p ‖ q) falls from 0.25 bits to 0. Below each outcome is its term p·log₂(p/q). At the start q gives A too little (+0.50) and C too much (−0.25). Then drag the bars yourself.</figcaption>
</figure>

What to notice:

- **The cost is never negative.** However you drag the bars, KL does not go below 0.
- **It is 0 only when the two sets of bars are equal.**
- **Never say never.** Drag an orange bar to 0 while its blue bar is positive, and the cost becomes infinite.
- **The two directions differ.** KL(p ‖ q) and KL(q ‖ p) happen to be equal at the start; drag any bar and they separate.

## Cross-entropy = entropy + KL

For distributions $$p$$ (true) and $$q$$ (model) over the same outcomes:

$$
H(p, q) = -\sum_x p(x) \log q(x), \qquad
\mathrm{KL}(p \,\Vert\, q) = \sum_x p(x) \log \frac{p(x)}{q(x)} = H(p, q) - H(p).
$$

The last equality is one line: split the log of the ratio, $$\log \frac{p(x)}{q(x)} = -\log q(x) - \big(-\log p(x)\big)$$, and average both parts under $$p$$. In the coding language of [[Entropy]]: $$H(p)$$ is the average code length with the ideal code for $$p$$, $$H(p, q)$$ is the average length with a code built for $$q$$, and KL is the number of bits wasted.

- $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$, with equality iff $$p = q$$ (Gibbs' inequality, proved below).
- **Not symmetric:** $$\mathrm{KL}(p \,\Vert\, q) \ne \mathrm{KL}(q \,\Vert\, p)$$ in general, so it is not a true distance.
- If $$q(x) = 0$$ where $$p(x) > 0$$, the KL is infinite: a model must never call a possible outcome impossible.
- Since $$H(p)$$ does not depend on the model, **minimizing cross-entropy over $$q$$ = minimizing KL to $$p$$**.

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

3. KL: $$1.75 - 1.5 = 0.25$$ bits. Directly: $$0.5 \log_2 2 + 0.25 \log_2 1 + 0.25 \log_2 0.5 = 0.5 + 0 - 0.25 = 0.25$$. ✓

Individual terms can be negative (outcome C above), but the total never is. Why not?

### Why KL is never negative

The logarithm curve always lies below its tangent line. This is why KL is never negative: the gains from outcomes you overrated can never make up for the losses from outcomes you underrated.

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

So $$\mathrm{KL}(p \,\Vert\, q) \ge 0$$. Equality needs $$t = 1$$ in every term, i.e. $$q(x) = p(x)$$ wherever $$p(x) > 0$$, which (since both sum to 1) means $$q = p$$. Two corollaries: $$H(p, q) \ge H(p)$$, and the uniform distribution has the largest entropy (shown in [[Entropy]]).

</details>

## Cross-entropy as a training loss

### Classification with one-hot labels

With a one-hot label ($$p = 1$$ on the true class $$y$$, 0 elsewhere), the sum collapses to one term:

$$
H(p, q) = -\log q(y),
$$

the negative log-probability the model gave the right answer, which is the NLL of [[Maximum Likelihood Estimation]]. For two classes with predicted $$\hat y = q(1)$$ this is the **binary cross-entropy** $$-\big[y \log \hat y + (1 - y)\log(1 - \hat y)\big]$$. Since a one-hot $$p$$ has $$H(p) = 0$$, here cross-entropy and KL are the same number.

In nats, when the true class is "cat":

- Model gives cat probability 0.7: loss $$= -\ln 0.7 \approx 0.357$$.
- Model gives cat probability 0.1: loss $$= -\ln 0.1 \approx 2.303$$.
- Model gives cat probability 0.001: loss $$\approx 6.91$$. Confident mistakes are punished hard.

A uniform guess over 10 classes scores $$\ln 10 \approx 2.30$$, which is a useful check for the loss at initialization.

The loss is not the accuracy. It keeps rewarding more confidence in answers that are already correct, so it can keep falling while accuracy is flat, and vice versa.

Figure 1 shows both effects for a real classifier, together with the forward/reverse KL contrast from later in this note.

<figure class="nb-fig">
<img src="/assets/img/notebook/cross-entropy-digits-iris.png" alt="Three panels. a: histogram, on a log axis, of the cross-entropy loss of each of 1497 held-out handwritten digits; most correct digits have losses between 0.0001 and 0.1 nats, while the 83 misclassified digits, in red, sit at the right end between about 0.7 and 11 nats, a third of them beyond the dashed line at ln 10. b: against gradient-descent steps on a log axis, training cross-entropy falls to almost zero, test cross-entropy falls to a minimum near 0.19 (marked) and then rises slightly, and the test error rate flattens near 0.06. c: histogram of 150 iris petal lengths with two separate clumps near 1.5 cm and 4 to 6 cm; a wide blue Gaussian fitted by forward KL spans both clumps and the empty gap, while a narrow orange Gaussian fitted by reverse KL sits on the larger clump only." loading="lazy">
<figcaption>Figure 1. Cross-entropy on real data. (a) Reading handwritten digits: the few mistakes (5.5%) carry 73% of the total loss. (b) Train too long and the test loss creeps up although the error rate stays the same: the model becomes overconfident. (c) Fitting one bell to two clumps: forward KL (blue) covers both, reverse KL (orange) picks one. <a href="#figure-1-numbers">All the numbers</a>
<span class="nb-credit">Data: Optical Recognition of Handwritten Digits (Alpaydin and Kaynak) and Fisher's Iris data, UCI Machine Learning Repository, CC BY 4.0 (as bundled with scikit-learn). Figure drawn for this notebook.</span></figcaption>
</figure>

### Minimizing cross-entropy is maximum likelihood

Take the average loss over a dataset and group equal outcomes together. What you get is exactly the cross-entropy from the data to the model. So "make the data most probable" and "get as close as possible in KL" are the same goal.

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

Maximum likelihood finds the model closest in KL to the data, and as $$n$$ grows $$\hat p$$ approaches the true distribution. Check with the coin of [[Maximum Likelihood and MAP Estimation]]: 7 heads in 10 gives $$\hat p = (0.7, 0.3)$$, so $$H(\hat p, q_\theta) = -0.7 \ln \theta - 0.3 \ln(1 - \theta)$$, which is the log-likelihood divided by $$-10$$. It is smallest at $$\theta = 0.7$$, where $$q_\theta = \hat p$$ and the KL is 0. For a classifier the same argument applies to each input: the loss averages $$H\big(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x})\big)$$ over the training inputs.

</details>

### Soft targets in label smoothing and distillation

Nothing forces the target $$p$$ to be one-hot.

**The problem with one-hot targets.** The loss $$-\log q(y)$$ keeps falling as $$q(y)$$ gets closer to 1, and it reaches 0 only at exactly 1. A classifier computes its probabilities from raw scores called logits, using a function called [[Softmax|softmax]]. To get a probability of 1, the logit of the true class would have to be infinitely far above the others. So training never stops pushing the logits apart, and the model becomes overconfident.

**Label smoothing** takes a small share $$\varepsilon$$ of the probability away from the one-hot target and spreads it evenly over all $$K$$ classes. With $$\varepsilon = 0.1$$ and $$K = 10$$, the true class keeps 0.9 and gets back a tenth of 0.1, so its target is $$0.91$$. Each other class gets $$0.01$$.

The table compares the two losses in nats for a model that gives the true class $$q(y)$$ and shares the rest equally among the other nine:

| $$q(y)$$ | Loss with the one-hot target | Loss with the smoothed target |
| --- | --- | --- |
| 0.5 | 0.693 | 0.891 |
| 0.91 | 0.094 | 0.500 |
| 0.99 | 0.010 | 0.621 |
| 0.999 | 0.001 | 0.820 |

The one-hot loss always rewards more confidence. The smoothed loss is smallest at 0.91 and rises again after that, so the model has a reason to stop.

**In general.** Write $$e_y$$ for the one-hot target and $$u$$ for the uniform distribution. The smoothed target is $$p_\varepsilon = (1 - \varepsilon)\, e_y + \varepsilon\, u$$. Cross-entropy is a sum weighted by the target, so it splits into two parts in the same proportions:

$$
H(p_\varepsilon, q) = (1 - \varepsilon)\big(-\log q(y)\big) + \varepsilon\, H(u, q) .
$$

The first part is the usual loss. The second grows when $$q$$ puts almost no mass on some class, which is what stops the model from pushing the correct probability all the way to 1. The minimum of the loss is at $$q = p_\varepsilon$$. The original Transformer was trained with $$\varepsilon = 0.1$$.

**Knowledge distillation** uses a large teacher model's predicted distribution as the target for a smaller student: the student minimizes $$H(p_{\text{teacher}}, q_{\text{student}})$$, which also teaches it which wrong answers are "nearly right".

## Forward and reverse KL

Because KL is not symmetric, the order of the arguments is a modelling decision.

<details class="nb-more" markdown="1">
<summary markdown="span">Try it: for the coins $$(0.5, 0.5)$$ and $$(0.9, 0.1)$$, how different are the two directions?</summary>

For $$p = (0.5, 0.5)$$ and $$q = (0.9, 0.1)$$:
$$\mathrm{KL}(p \,\Vert\, q) = 0.5\log_2\frac{0.5}{0.9} + 0.5\log_2\frac{0.5}{0.1} \approx -0.424 + 1.161 = 0.737$$ bits, but
$$\mathrm{KL}(q \,\Vert\, p) = 0.9\log_2 1.8 + 0.1\log_2 0.2 \approx 0.763 - 0.232 = 0.531$$ bits.

</details>

The two directions differ because each takes its average under a different distribution, so each one checks different places.

**A two-mode example, in nats.** A mode is a place where a distribution has a peak. Let $$p = (0.49, 0.02, 0.49)$$: two modes A and C with a gap at B. Suppose no $$q$$ you can choose fits $$p$$ exactly, and you have to pick one of these two:

| $$q$$ | Forward KL, $$\mathrm{KL}(p \,\Vert\, q)$$ | Reverse KL, $$\mathrm{KL}(q \,\Vert\, p)$$ |
| --- | --- | --- |
| locks onto A: $$(0.96, 0.02, 0.02)$$ | 1.24 | 0.58 |
| spreads out: $$(0.3, 0.4, 0.3)$$ | 0.42 | 0.90 |

Forward KL prefers the spread-out $$q$$, and reverse KL prefers the one that locks onto a single mode. One term in each sum explains most of this:

- **Forward KL punishes missing a mode.** The $$q$$ that locks onto A gives C only 0.02, but C happens 49% of the time. That term alone is $$0.49 \ln \frac{0.49}{0.02} \approx 1.57$$.
- **Reverse KL hardly notices a missed mode.** It weights C by $$q$$, which is only 0.02 there, so the term is $$0.02 \ln \frac{0.02}{0.49} \approx -0.06$$.
- **Reverse KL punishes mass in the gap.** The spread-out $$q$$ puts 0.4 on B, where $$p$$ has only 0.02. That term is $$0.4 \ln \frac{0.4}{0.02} \approx 1.20$$.
- **Forward KL hardly notices mass in the gap.** It weights B by $$p$$, so the term is $$0.02 \ln \frac{0.02}{0.4} \approx -0.06$$.

<figure class="nb-fig">
<div class="nb-widget" data-widget="divergence" data-config='{"labels":["A","B","C"],"p":[0.49,0.02,0.49],"q":[0.96,0.02,0.02],"unit":"nats"}'></div>
<figcaption>Try it: p has two modes (A and C). The q shown locks onto A: KL(p ‖ q) ≈ 1.24 nats but KL(q ‖ p) ≈ 0.58. Drag q to (0.3, 0.4, 0.3) and the order flips: forward KL ≈ 0.42, reverse ≈ 0.90.</figcaption>
</figure>

**In general:**

- **Forward KL, $$\mathrm{KL}(p \,\Vert\, q) = \mathbb{E}_{p}[\log p/q]$$**, averages over the *data*. Wherever $$p$$ has mass and $$q$$ is small, $$\log(p/q)$$ is large. So $$q$$ is forced to cover everything $$p$$ can do ("mass-covering"), even if that means putting mass in between.
- **Reverse KL, $$\mathrm{KL}(q \,\Vert\, p) = \mathbb{E}_{q}[\log q/p]$$**, averages over the *model*. Only places where $$q$$ puts mass are checked; ignoring part of $$p$$ costs little, but putting mass where $$p$$ is tiny is punished. So $$q$$ tends to lock onto one mode ("mode-seeking").

Figure 1c shows the same contrast for a Gaussian fitted to real data with two clumps.

**Where each direction is used.** Maximum likelihood minimizes forward KL. Variational inference, which replaces a distribution that is too hard to compute with a simpler $$q$$, uses reverse KL, and so do VAEs ([[Autoencoders and VAEs]]). The reason is practical: expectations under $$q$$ are the ones we can sample. The KL penalty in RLHF, the training of a language model on human preferences, is $$\mathrm{KL}(\pi \,\Vert\, \pi_{\text{ref}})$$. Here $$\pi$$ is the model being trained and $$\pi_{\text{ref}}$$ is the model it started from, so this average is also taken under the model being trained.

## Cross-entropy and KL across the book

- [[Logistic Regression]] minimizes binary cross-entropy; [[Softmax]] regression and every neural classifier minimize categorical cross-entropy.
- [[Language Models]] minimize the cross-entropy of the next token; perplexity is $$e^{H}$$ with $$H$$ in nats.
- [[Autoencoders and VAEs]]: the VAE loss has a KL term $$\mathrm{KL}(q(\mathbf{z} \mid \mathbf{x}) \,\Vert\, p(\mathbf{z}))$$ pulling the encoder toward the prior.
- [[Numerical Stability]]: computing $$-\log \mathrm{softmax}$$ directly from logits with the log-sum-exp trick avoids $$\log 0$$ and overflow — use the fused `cross_entropy(logits, y)`, never `log(softmax(logits))`. This is why PyTorch's `F.cross_entropy` takes logits, not probabilities: it applies log-softmax itself.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">In bits, compute $$H(p)$$, $$H(p, q)$$ and $$\mathrm{KL}(p \,\Vert\, q)$$ for $$p = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$$ and the uniform $$q = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$$.</summary>

$$H(p) = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + 2 \cdot \tfrac18 \cdot 3 = 1.75$$ bits. Every outcome costs $$-\log_2 \tfrac14 = 2$$ bits under $$q$$, so $$H(p, q) = 2$$ bits. The difference, $$\mathrm{KL}(p \,\Vert\, q) = 0.25$$ bits, is what a code built for $$q$$ wastes on data from $$p$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A freshly initialized classifier over 1000 classes reports a cross-entropy of 45 nats on its first batch. What would you expect, and what does the gap suggest?</summary>

A model that knows nothing should predict roughly uniformly, giving $$\ln 1000 \approx 6.91$$ nats. A loss of 45 means it is confidently wrong from the start. The usual cause is initial logits that are far too large, because the weights were drawn with too large a variance or the inputs were never normalized. Two other common bugs do not fit. Wrong labels alone cannot do it, since a uniform guess costs 6.91 nats whatever the label is. Nor can passing probabilities where logits are expected: values between 0 and 1 give an almost uniform softmax, so the loss would stay between 5.91 and 6.91 nats.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Test accuracy has been flat for many epochs while the test cross-entropy rises. Can both be true, and what is happening?</summary>

Yes. Cross-entropy also scores confidence: as the model grows more confident, the loss on correct answers shrinks a little and the loss on the remaining mistakes grows a lot, while the set of correct answers barely changes. Figure 1b shows exactly this. The loss is not the accuracy.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You fit a single Gaussian $$q$$ to data with two well-separated clumps. Where does it end up if you minimize $$\mathrm{KL}(p \,\Vert\, q)$$, and where if you minimize $$\mathrm{KL}(q \,\Vert\, p)$$?</summary>

Forward KL averages over the data, so $$q$$ must cover both clumps and spreads across the gap between them (mass-covering); this is what maximum likelihood does. Reverse KL averages over $$q$$, so putting mass in the empty gap is punished and $$q$$ settles on one clump (mode-seeking). See [Forward and reverse KL](#forward-and-reverse-kl).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is it a serious problem if a model assigns probability exactly 0 to an outcome that can occur?</summary>

If that outcome turns up, its loss $$-\log 0$$ is infinite, and so is $$\mathrm{KL}(p \,\Vert\, q)$$: one example ruins the whole average. Softmax never gives exactly 0 in exact arithmetic, but rounding can, which is one reason to compute the loss from logits with a fused `cross_entropy`.

</details>

## Learn more

- [Deep Learning book](https://www.deeplearningbook.org/): chapter 3, section 3.13 (Information Theory), on KL divergence and cross-entropy; chapter 5, section 5.5 for the link to maximum likelihood.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 1, chapter 6 (Information theory), sections on relative entropy (KL divergence).
- [CS229](https://cs229.stanford.edu/main_notes.pdf): the main lecture notes, chapter 2 (logistic regression and multi-class classification), where the cross-entropy loss is derived from maximum likelihood.
- [Dive into Deep Learning](https://d2l.ai/): the "Softmax Regression" section of the Linear Classification chapter, and "Entropy, Cross-Entropy, and KL Divergence" in the mathematics part.

<div class="nb-fignote" id="figure-1-numbers" markdown="1">

**Figure 1: all the numbers.** Cross-entropy and KL computed on real data. (a) A linear softmax classifier for the 8×8 handwritten digits, trained on 300 of them by gradient descent and scored on the other 1497 (at the step where test cross-entropy is lowest, 0.187 nats). Correct answers cost little. The 83 mistakes (5.5% of digits) carry 73% of the total loss, and the worst one, with q(y) = 1.5·10⁻⁵, costs 11.1 nats on its own.

(b) Without regularization the training loss keeps falling to 0.004 and training accuracy reaches 100%. The test error rate stays between 5.5% and 5.8% from step 3,000 on, while test cross-entropy creeps back up from 0.187 to 0.203 nats: the model grows more confident, which helps the loss on the right answers and hurts it on the wrong ones.

(c) Petal lengths of 150 iris flowers have two clumps, setosa near 1.5 cm and the other two species at 3–7 cm. Taking p to be a smoothed histogram of the data, the Gaussian q that minimizes KL(p ‖ q) (blue) matches the data's mean and spread (3.75 cm, 1.79 cm) and covers both clumps. That puts 17% of its mass between 2 and 3 cm, where there is not a single flower. Minimizing KL(q ‖ p) (orange) gives mean 4.84 cm and spread 0.96 cm, which locks onto the larger clump and ignores the 50 setosas. Each fit is poor by the other measure: KL(p ‖ q) is 0.35 nats for blue and 1.62 for orange, while KL(q ‖ p) is 0.78 for blue and 0.39 for orange.

</div>
