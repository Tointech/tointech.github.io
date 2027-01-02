---
title: Loss Functions
updated: 2027-01-02
order: 2
tags: [foundations]
aliases: [Loss Function, Loss]
---

> **Why it matters.** A model only learns to make its loss small. The loss turns "how bad is this prediction?" into one number, and training changes the parameters step by step to reduce it. Which loss you choose (squared, absolute, cross-entropy) decides how much a few extreme values, called outliers, pull on the model, how hard a confident mistake is punished, and what you assume about the noise in the data.

**Builds on:** [[What Is Machine Learning]] · [[Gaussian Distribution]] · [[Maximum Likelihood Estimation]] · [[Cross-Entropy and KL Divergence]]<br>**Leads to:** [[Linear Regression]] · [[Logistic Regression]] · [[Softmax]] · [[Gradient Descent]]
{: .nb-path}

## Three penalty schedules

A loss says how large the penalty is for each size of mistake. Three losses are used most:

- **Squared loss** squares the error. Being off by 1 costs $$1^2 = 1$$, and being off by 2 costs $$2^2 = 4$$. One big miss can therefore cost more than many small ones together.
- **Absolute loss** is the size of the error without its sign. Being off by 2 costs 2, twice as much as being off by 1.
- **Cross-entropy** is for classifiers that output probabilities. It is $$-\log$$ of the probability that the classifier gave to what really happened (natural logarithm, as everywhere in this note). If it gave 90%, the cost is $$-\log 0.9 \approx 0.1$$. If it gave 1%, the cost is $$-\log 0.01 \approx 4.6$$. So a *confident* mistake is expensive.

A loss $$\ell(\hat{y}, y)$$ compares one prediction $$\hat{y}$$ with its **target** $$y$$, the true value or class. Training minimizes the average loss over the training examples (the empirical risk of [[What Is Machine Learning]]). When the target is a number, the difference $$r = \hat{y} - y$$ is called the **residual**. Predicting 4 when the truth is 2 gives $$r = 2$$.

The table lists the common losses. Here is how to read it:

- **Names.** MSE, the **mean squared error**, is the squared loss averaged over the data, and MAE, the **mean absolute error**, is the averaged absolute loss. **Huber** loss is a mix: squared for residuals up to a size $$\delta$$ that you choose, absolute beyond it.
- **Symbols.** In the last two rows $$p$$ is the predicted probability. With two classes, labelled 0 and 1, it is the probability of class 1. With $$K$$ classes there is a whole list of probabilities, and $$p_y$$ is the one given to the true class $$y$$.
- **Gradient.** This is the slope of the loss as the prediction changes, so it says how hard training pushes. $$\operatorname{sign}(r)$$ is +1 for a positive residual and −1 for a negative one. "Clipped" means that a value outside $$[-\delta, \delta]$$ is replaced by the nearest end. In the last two rows the gradient is taken with respect to the **logit**, the raw score that a classifier turns into a probability ([[Logistic Regression]]). With $$K$$ classes there is one logit per class, and $$\text{onehot}(y)$$ is a list with 1 for the true class and 0 for the others.
- **Noise model.** This is the distribution of the targets around the prediction for which the loss is the natural choice, in the sense of maximum likelihood estimation (MLE). It is explained in [Each loss is a negative log-likelihood](#each-loss-is-a-negative-log-likelihood).

| Loss | Formula | Gradient | Noise model it assumes (MLE) |
|---|---|---|---|
| Squared (L2), MSE | $$r^2$$ | $$2r$$ | Gaussian |
| Absolute (L1), MAE | $$\lvert r \rvert$$ | $$\operatorname{sign}(r)$$ | Laplace |
| Huber with threshold $$\delta$$ | $$\tfrac12 r^2$$ if $$\lvert r \rvert \le \delta$$, else $$\delta \lvert r \rvert - \tfrac12 \delta^2$$ | $$r$$ clipped to $$[-\delta, \delta]$$ | Gaussian core, Laplace tails |
| Binary cross-entropy | $$-y \log p - (1 - y)\log(1 - p)$$ | $$p - y$$ (w.r.t. the logit) | Bernoulli |
| Cross-entropy, $$K$$ classes | $$-\log p_{y}$$ | $$p - \text{onehot}(y)$$ (w.r.t. the logits) | Categorical |

<figure class="nb-fig">
<svg viewBox="0 0 600 262" width="600" role="img" aria-label="Squared, absolute and Huber loss against the residual; cross-entropy and squared error against the predicted probability of the true class">
<line class="ax" x1="40" y1="220" x2="280" y2="220"/>
<line class="ax" x1="160" y1="220" x2="160" y2="50"/>
<text class="ts tc" x="40" y="235">−3</text>
<text class="ts tc" x="80" y="235">−2</text>
<text class="ts tc" x="120" y="235">−1</text>
<text class="ts tc" x="200" y="235">1</text>
<text class="ts tc" x="240" y="235">2</text>
<text class="ts tc" x="280" y="235">3</text>
<line class="grid" x1="40" y1="177.5" x2="280" y2="177.5"/>
<text class="ts" x="28" y="181.5">1</text>
<line class="grid" x1="40" y1="135" x2="280" y2="135"/>
<text class="ts" x="28" y="139">2</text>
<line class="grid" x1="40" y1="92.5" x2="280" y2="92.5"/>
<text class="ts" x="28" y="96.5">3</text>
<line class="grid" x1="40" y1="50" x2="280" y2="50"/>
<text class="ts" x="28" y="54">4</text>
<path class="c1 thick" d="M80,50 L84,66.6 L88,82.3 L92,97.2 L96,111.2 L100,124.4 L104,136.7 L108,148.2 L112,158.8 L116,168.6 L120,177.5 L124,185.6 L128,192.8 L132,199.2 L136,204.7 L140,209.4 L144,213.2 L148,216.2 L152,218.3 L156,219.6 L160,220 L164,219.6 L168,218.3 L172,216.2 L176,213.2 L180,209.4 L184,204.7 L188,199.2 L192,192.8 L196,185.6 L200,177.5 L204,168.6 L208,158.8 L212,148.2 L216,136.7 L220,124.4 L224,111.2 L228,97.2 L232,82.3 L236,66.6 L240,50"/>
<path class="c2 thick" d="M40,92.5 L160,220 L280,92.5"/>
<path class="c3 thick dash" d="M40,113.8 L120,198.8 L124,202.8 L128,206.4 L132,209.6 L136,212.3 L140,214.7 L144,216.6 L148,218.1 L152,219.2 L156,219.8 L160,220 L164,219.8 L168,219.2 L172,218.1 L176,216.6 L180,214.7 L184,212.3 L188,209.6 L192,206.4 L196,202.8 L200,198.8 L280,113.8"/>
<text class="t tc" x="160" y="254">residual r = ŷ − y</text>
<line class="c1 thick" x1="48" y1="36" x2="64" y2="36"/>
<text class="ts" x="68" y="40">squared r²</text>
<line class="c2 thick" x1="142" y1="36" x2="158" y2="36"/>
<text class="ts" x="162" y="40">absolute ∣r∣</text>
<line class="c3 thick dash" x1="248" y1="36" x2="264" y2="36"/>
<text class="ts" x="268" y="40">Huber</text>
<line class="ax" x1="360" y1="220" x2="590" y2="220"/>
<line class="ax" x1="360" y1="220" x2="360" y2="50"/>
<text class="ts tc" x="360" y="235">0</text>
<text class="ts tc" x="475" y="235">0.5</text>
<text class="ts tc" x="590" y="235">1</text>
<line class="grid" x1="360" y1="177.5" x2="590" y2="177.5"/>
<text class="ts" x="348" y="181.5">1</text>
<line class="grid" x1="360" y1="135" x2="590" y2="135"/>
<text class="ts" x="348" y="139">2</text>
<line class="grid" x1="360" y1="92.5" x2="590" y2="92.5"/>
<text class="ts" x="348" y="96.5">3</text>
<line class="grid" x1="360" y1="50" x2="590" y2="50"/>
<text class="ts" x="348" y="54">4</text>
<path class="c1 thick" d="M364.2,50 L364.6,53.9 L365.1,57.7 L365.5,61.6 L366.1,65.5 L366.6,69.3 L367.3,73.2 L368,77 L368.7,80.9 L369.5,84.8 L370.5,88.6 L371.5,92.5 L372.5,96.4 L373.7,100.2 L375,104.1 L376.5,108 L378,111.8 L379.8,115.7 L381.6,119.5 L383.7,123.4 L386,127.3 L388.4,131.1 L391.1,135 L394.1,138.9 L397.3,142.7 L400.9,146.6 L404.8,150.5 L409,154.3 L413.7,158.2 L418.8,162 L424.4,165.9 L430.5,169.8 L437.3,173.6 L444.6,177.5 L452.7,181.4 L461.5,185.2 L471.1,189.1 L481.7,193 L493.3,196.8 L506,200.7 L519.9,204.5 L535.1,208.4 L551.8,212.3 L570,216.1 L590,220"/>
<path class="c2 thick dash" d="M360,177.5 L371.5,181.6 L383,185.6 L394.5,189.3 L406,192.8 L417.5,196.1 L429,199.2 L440.5,202 L452,204.7 L463.5,207.1 L475,209.4 L486.5,211.4 L498,213.2 L509.5,214.8 L521,216.2 L532.5,217.3 L544,218.3 L555.5,219 L567,219.6 L578.5,219.9 L590,220"/>
<text class="t tc" x="475" y="254">probability given to the true class p</text>
<line class="c1 thick" x1="456.6" y1="75.5" x2="472.6" y2="75.5"/>
<text class="ts" x="476.6" y="79.5">cross-entropy −log p</text>
<line class="c2 thick dash" x1="456.6" y1="96.8" x2="472.6" y2="96.8"/>
<text class="ts" x="476.6" y="100.8">squared error (1 − p)²</text>
<text class="tb tc" x="160" y="18">Regression losses</text>
<text class="tb tc" x="475" y="18">Classification (true label y = 1)</text>
</svg>
<figcaption>Figure 1. Left: squared loss grows quadratically, so large residuals dominate; absolute loss grows linearly; Huber (here with δ = 1) is quadratic for ∣r∣ ≤ 1 and linear beyond. Right: p is the probability given to the true class. Cross-entropy −log p grows without limit as p goes to 0, while the squared error (1 − p)² can never exceed 1, its value at p = 0.</figcaption>
</figure>

## One big miss, by the numbers

Take three examples with targets $$y = (3, -1, 2)$$ and predictions $$\hat{y} = (2.5, 0, 4)$$. Subtract to get the residuals: $$r = (2.5 - 3,\ 0 - (-1),\ 4 - 2) = (-0.5, 1, 2)$$. Their squares are $$0.25, 1, 4$$ and their absolute values $$0.5, 1, 2$$, so

$$
\text{MSE} = \tfrac13(0.25 + 1 + 4) = 1.75, \qquad \text{MAE} = \tfrac13(0.5 + 1 + 2) = 1.167.
$$

The squares add up to 5.25, and the single residual of 2 contributes 4 of it, which is $$4 / 5.25 = 76\%$$ of the MSE. The absolute values add up to 3.5, and the same residual contributes only $$2 / 3.5 = 57\%$$ of the MAE. So under squared loss the worst point has more say in where the fit goes. Note also that the MSE depends on the unit: 1 metre is 1000 millimetres, so the same errors in millimetres give an MSE that is $$1000^2 = 10^6$$ times larger. Compare models only when their targets are in the same unit.

## One confident mistake, by the numbers

A classifier gives the true class probability $$p = 0.9, 0.6, 0.1$$ on three examples. The third is a confident mistake: with only 0.1 on the true class, it put 0.9 on the wrong side. Here is what each one costs:

| $$p$$ | Cross-entropy, $$-\log p$$ | Squared error, $$(1-p)^2$$ |
|---|---|---|
| 0.9 | 0.105 | 0.01 |
| 0.6 | 0.511 | 0.16 |
| 0.1 | 2.303 | 0.81 |

The mean cross-entropy is $$(0.105 + 0.511 + 2.303)/3 = 0.973$$. The confident mistake costs 2.3 under cross-entropy but less than 1 under squared error.

Training changes the parameters in proportion to the gradient, so a loss with a small gradient teaches little. Compare the gradients too. The classifier first computes a raw score, the logit $$z$$, which can be any number. The **sigmoid** function $$\sigma$$ then turns it into a probability between 0 and 1, $$p = \sigma(z)$$. Here we take the true class to be class 1, so $$p$$ is the probability of the true class. The slope of the sigmoid is $$p(1 - p)$$ (derived in [[Logistic Regression]]). For the third example, $$p = 0.1$$, the gradients with respect to $$z$$ are:

- **Cross-entropy:** the slope of $$-\log p$$ is $$-1/p$$. Times the slope of the sigmoid, this is $$-\frac{1}{p} \cdot p(1 - p) = p - 1 = 0.1 - 1 = -0.9$$. The factor $$p$$ cancels.
- **Squared error:** the slope of $$(1 - p)^2$$ is $$2(p - 1)$$. Times the slope of the sigmoid, this is $$2(p - 1)\,p(1 - p) = 2 \cdot (-0.9) \cdot 0.1 \cdot 0.9 = -0.162$$. Here the factor $$p(1 - p)$$ stays.

That factor goes to 0 as $$p \to 0$$. The size of the squared-error gradient, $$2p(1 - p)^2$$, is largest at $$p = 1/3$$. Below that, the more confident the mistake, the less squared error learns from it. The cross-entropy gradient has size $$1 - p$$, which is largest for the worst mistakes. That is the main reason why classifiers are usually trained with cross-entropy.

## Each loss is a negative log-likelihood

Why these formulas and not others? Because each one is what you get from [[Maximum Likelihood Estimation|maximum likelihood]] once you say how the target is scattered around the prediction. Maximum likelihood chooses the model under which the observed data are most probable. The recipe is the same every time: write the probability of the observed target, take $$-\log$$ (so that "most probable" becomes "smallest"), and drop the terms that do not depend on the prediction, because they do not change which prediction is best.

**Gaussian noise gives squared loss.** Assume $$y = \hat{y} + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. In words: each target is the prediction plus a random error $$\varepsilon$$ (epsilon), which follows a bell curve with mean 0 and standard deviation $$\sigma$$ ([[Gaussian Distribution]]). Put this into the formula of the bell curve, and then take $$-\log$$:

$$
p(y \mid x) = \frac{1}{\sqrt{2\pi\sigma^2}} \exp\Big(-\frac{(y - \hat{y})^2}{2\sigma^2}\Big),
$$

$$
-\log p(y \mid x) = \frac{(y - \hat{y})^2}{2\sigma^2} + \tfrac12 \log(2\pi\sigma^2).
$$

With $$\sigma$$ fixed, the second term is a constant and the first is the squared error times $$1/(2\sigma^2)$$, a positive factor that does not change where the minimum is. So with Gaussian noise, maximizing the likelihood and minimizing the squared error (called **least squares**) give the same predictions.

**Laplace noise gives absolute loss.** The Laplace distribution has a sharp peak at the centre and falls off more slowly than the bell curve. Its width is set by a number $$b > 0$$, the scale. Its density is $$p(y \mid x) = \frac{1}{2b}\exp\big(-\lvert y - \hat{y} \rvert / b\big)$$, so $$-\log p = \lvert y - \hat{y} \rvert / b + \log 2b$$: the absolute error, divided by a constant and with a constant added.

The two distributions differ most in their **tails**, the parts far from the centre, and this explains how each loss treats outliers. Take a residual of 10 noise widths. For the Gaussian that is $$r = 10\sigma$$, so the density contains the factor $$e^{-10^2/2} = e^{-50}$$, about $$2 \times 10^{-22}$$. Such a point should practically never happen, so the fit moves far toward it to make the residual smaller. For the Laplace, $$\lvert r \rvert = 10b$$ gives the factor $$e^{-10}$$, about $$0.00005$$. That is rare but possible, so one outlier pulls the fit much less.

**A Bernoulli output gives binary cross-entropy.** A Bernoulli variable takes only the values 0 and 1, like a coin flip. So let the label $$y$$ be 0 or 1, and let $$p = P(y = 1 \mid x)$$ be the predicted probability of 1 for the input $$x$$. One formula covers both cases: $$P(y \mid x) = p^{y}(1 - p)^{1 - y}$$ (it equals $$p$$ when $$y = 1$$ and $$1 - p$$ when $$y = 0$$). Taking $$-\log$$:

$$
-\log P(y \mid x) = -y \log p - (1 - y)\log(1 - p).
$$

**A categorical output gives cross-entropy.** A categorical variable takes one of $$K$$ values, like the roll of a die with $$K$$ sides. If the predicted probabilities are $$p_1, \dots, p_K$$ and the observed class is $$y$$, the probability of what we observed is $$p_y$$, so the loss is $$-\log p_y$$ ([[Cross-Entropy and KL Divergence]]).

**From one example to the dataset.** For independent examples the likelihood is a product, and $$-\log$$ turns it into a sum: $$-\log \prod_i p(y_i \mid x_i) = \sum_i -\log p(y_i \mid x_i)$$. ($$\prod$$ means multiply over all examples, $$\sum$$ means add.) So minimizing the average loss is the same as maximizing the likelihood of the whole dataset. In this sense, choosing one of these losses means assuming the matching noise model.

## What each loss estimates

Suppose the model may only predict one constant $$c$$ for all $$n$$ targets. Which $$c$$ does each loss pick?

**Squared loss picks the mean.** Set the derivative of the average loss to zero:

$$
\frac{d}{dc}\,\frac{1}{n}\sum_i (y_i - c)^2 = -\frac{2}{n}\sum_i (y_i - c) = 0 \quad\Longrightarrow\quad c = \frac{1}{n}\sum_i y_i = \bar{y}.
$$

**Absolute loss picks the median.** Each term $$\lvert y_i - c \rvert$$ has slope $$-1$$ if $$y_i > c$$ and $$+1$$ if $$y_i < c$$. Adding these up, the slope of the sum is (number of targets below $$c$$) minus (number above $$c$$). It changes from negative to positive at the point with as many targets below it as above it. That is the **median**, the middle value when the targets are sorted.

For the targets $$(1, 2, 3, 4, 100)$$ the mean is $$110/5 = 22$$ and the median is $$3$$. The one outlier, 100, pulls the mean far away from the other four points. The median would be 3 even if the 100 were 1,000. A loss whose result changes little because of a few outliers is called **robust**. Absolute loss is robust, and so is Huber loss, because it is also linear for large residuals.

The same holds for a model whose prediction depends on the input $$x$$. Think of all the targets that occur with one particular $$x$$, for example the weights of all birds with a flipper of 200 mm. The best prediction for that $$x$$ is their mean under squared loss, written $$\mathbb{E}[y \mid x]$$ and called the **conditional mean**. Under absolute loss it is their median, the **conditional median**.

For cross-entropy the best prediction is the list of true probabilities. Let $$q_k$$ be the true probability of class $$k$$ for this input, and $$p_k$$ the predicted one. The expected loss is $$-\sum_k q_k \log p_k = H(q) + \mathrm{KL}(q \,\Vert\, p)$$, the sum of two parts ([[Cross-Entropy and KL Divergence]]). The entropy $$H(q)$$ does not depend on the prediction. The KL divergence measures how far $$p$$ is from $$q$$ and is zero only when $$p = q$$. So the loss is smallest when the model predicts the true probabilities. If inputs like this one are spam 70% of the time, the best answer is 0.7, not 1. Probabilities that match the true frequencies in this way are called **calibrated**.

Figure 2 shows both behaviours on real data: how a few bad targets pull each regression loss, and how cross-entropy and squared error recover from confident mistakes.

<figure class="nb-fig">
<img src="/assets/img/notebook/loss-functions-robustness.png" alt="Three panels. a: penguin body mass against flipper length, with 17 of 342 masses replaced by their value in pounds, which sit far above the rest; the squared-loss line is pulled upward, while the absolute and Huber lines lie on top of the least-squares line fitted to the clean data. b: error of each fitted line against the true masses as the share of rows recorded in pounds grows from 0 to 30%; the squared-loss error climbs from 0.39 to 1.61 kg, the absolute and Huber errors stay below 0.49 kg. c: training accuracy of logistic regression on digits 3 and 8 against the gradient step, starting from weights that get every image confidently wrong; with cross-entropy accuracy passes 90% within 10 steps at learning rate 1 and 2 steps at learning rate 10, with squared error on the probability it takes 106 and 13 steps." loading="lazy">
<figcaption>Figure 2. What the choice of loss does, on real data. (a) Body mass of 342 penguins, with 5% of the masses entered in pounds by mistake: least squares bends toward the bad rows, absolute and Huber loss barely move. (b) The error against the true masses as more rows go bad: least squares goes from 0.39 kg to 1.61 kg at 30% bad rows, the other two stay below 0.49 kg. (c) A classifier of handwritten 3s and 8s that starts out confidently wrong on every image: with cross-entropy it gets more than 90% right after 10 training steps, with squared error it needs 106. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0 (entry errors simulated); Optical Recognition of Handwritten Digits, Alpaydin and Kaynak (1998), UCI, CC BY 4.0, as bundled with scikit-learn. Figure drawn for this notebook.</span></figcaption>
</figure>

## Predicting a range

The losses above return one number per input. Two common losses also say how far off that number may be.

**Quantile loss** (also called pinball loss) is for cases where the two directions of error cost different amounts.

*Example.* A bakery loses 3 € for each loaf it could have sold and 1 € for each loaf left over. On five past days it could have sold $$8, 10, 12, 14, 30$$ loaves. How many should it bake each day? Take 12 loaves as an example. On the day it could have sold 8, four are left over, which costs $$4 \cdot 1 = 4$$ €. On the day it could have sold 30, it is 18 short, which costs $$18 \cdot 3 = 54$$ €. The table adds up all five days in the order above:

| Loaves baked | Total cost over the five days |
|---|---|
| 10 | $$2 + 0 + 6 + 12 + 60 = 80$$ € |
| 12 (the median) | $$4 + 2 + 0 + 6 + 54 = 66$$ € |
| 14 | $$6 + 4 + 2 + 0 + 48 = 60$$ € |
| 30 | $$22 + 20 + 18 + 16 + 0 = 76$$ € |

Baking 14 is the cheapest of all. Running out is three times as expensive as a leftover loaf, so it pays to bake more than the median.

The general loss has a level $$q$$ between 0 and 1. Predicting too low costs $$q$$ per unit, and predicting too high costs $$1 - q$$:

$$
\ell_q(\hat y, y) = \begin{cases} q\,(y - \hat y) & y \ge \hat y \\ (1 - q)\,(\hat y - y) & y < \hat y \end{cases}
$$

Only the ratio of the two costs matters. The bakery pays 3 € against 1 €, so $$q = 3/(3 + 1) = 0.75$$ and $$1 - q = 0.25$$. Multiplied by 4, these are its 3 € and 1 €.

The best prediction is the **$$q$$-quantile**, the value that has a fraction $$q$$ of the targets below it. To see why, repeat the slope argument above. The total slope is $$(1 - q)$$ times the number of targets below $$\hat y$$ minus $$q$$ times the number above, and it is zero when a fraction $$q$$ of the targets lies below. In the bakery, 14 has three of the five days below it (60%) and the next value, 30, has four (80%). The slope therefore changes sign at 14, where the fraction passes 75%. At $$q = 0.5$$ the loss is half the absolute loss, and the quantile is the median.

So the two costs fix $$q$$, and you do not have to try several values. The same loss also gives a range. Train one output at $$q = 0.05$$ and another at $$q = 0.95$$: if both are right, 5% of the targets lie below the first and 5% above the second, so 90% lie between them. This needs no assumption about the shape of the noise. But 90% is only what was aimed for. On examples not used for training, count how many targets really fall in the range (its **coverage**). If it is not 90%, a method called conformal prediction can widen or narrow the range until it is ([[Calibration and Uncertainty]]).

**Gaussian likelihood with a learned variance.** The derivation of squared loss above assumed one fixed $$\sigma$$. If the noise changes with the input (**heteroscedastic** noise: a 5-minute trip is easier to time than a 5-hour one), let the model output two numbers for each input: the prediction itself, now written $$\mu(x)$$, and the noise variance $$\sigma(x)^2$$. The term with $$\log \sigma^2$$ now depends on the model's output, so we can no longer drop it ("const" is the part $$\tfrac12 \log 2\pi$$ that never changes):

$$
-\log p(y \mid x) = \frac{(y - \mu(x))^2}{2\sigma(x)^2} + \tfrac12 \log \sigma(x)^2 + \text{const}.
$$

The first term lets the model excuse a large error by claiming a large $$\sigma$$; the second charges for that claim. For an error $$y - \mu(x) = 2$$, leave out the constant and compute the loss $$\frac{2^2}{2\sigma^2} + \log \sigma$$ for three values of $$\sigma$$:

- $$\sigma = 1$$: $$2 + 0 = 2.0$$
- $$\sigma = 2$$: $$0.5 + 0.69 = 1.19$$
- $$\sigma = 4$$: $$0.125 + 1.386 = 1.51$$

The best $$\sigma$$ matches the real size of the error, 2. In practice the model outputs $$\log \sigma^2$$ instead of $$\sigma^2$$. A logarithm may be any number, positive or negative, while a variance must stay positive, and the loss then never divides by zero (Kendall and Gal, 2017).

This loss can get stuck. Its gradient with respect to $$\mu$$ is $$(\mu - y)/\sigma^2$$. Where the model fits badly at first, it learns a large $$\sigma$$. Dividing by a large $$\sigma^2$$ makes the gradient small, so the prediction there hardly improves and may stay bad (Seitzer et al., 2022). To check for this, train the same model with plain squared loss. If its predictions have a lower squared error than $$\mu(x)$$, the learned variance is holding $$\mu(x)$$ back. Also, $$\sigma(x)$$ describes the noise in the data, not the model's ignorance about inputs it has never seen.

## Other losses, and the metric you report

- [[Support Vector Machines]] use the hinge loss $$\max(0, 1 - y s)$$ on a score $$s$$ and a label $$y$$ that is $$-1$$ or $$+1$$. It is zero once the score has the right sign and a size of at least 1, and grows linearly otherwise.
- [[Regularization]] adds to the loss a penalty for large weights (the parameters that multiply the inputs).
- [[Language Models]] predict the next word or piece of a word (token) of a text, and are trained with cross-entropy, where the classes are all the tokens they know. If the average loss is $$L$$, the number $$e^{L}$$ is called the **perplexity**. A perplexity of 20 means the model is as unsure as if it chose evenly among 20 tokens.
- **Focal loss** (Lin et al., 2017) is $$-(1 - p)^\gamma \log p$$, where $$p$$ is the probability of the true class and $$\gamma$$ (gamma) is a number you choose. It is cross-entropy times the factor $$(1 - p)^\gamma$$, which is close to 0 for examples the model already gets right. Without it, thousands of easy examples can add up to more loss than a few hard ones. With $$\gamma = 2$$, an example at $$p = 0.9$$ gets the factor $$0.1^2 = 0.01$$, so it counts 100 times less. The paper used it in a detector, a model that finds objects in an image by checking many candidate boxes, almost all of which contain only background. There it raised the average precision, a score from 0 to 100 explained in [[Evaluation Metrics]], from 31.1 to 34.0. The price is that the loss is no longer smallest at the true probabilities. If the true probability is 0.9, the output with the smallest expected loss for $$\gamma = 2$$ is about 0.69 (found by computing the loss for all values of $$p$$), so the model's probabilities come out too cautious. See [[Object Detection]] and [[Data Quality]].
- **Ranking and contrastive losses** score *comparisons*, for cases where no single item has a correct value. Suppose people preferred answer A to answer B, and the model gives them the scores $$s_{+}$$ and $$s_{-}$$. The pairwise loss $$-\log \sigma(s_{+} - s_{-})$$, where $$\sigma$$ is the sigmoid from above, is small when the preferred item scores higher. It is used to train models that score the answers of a chatbot, called reward models ([[RLHF and DPO]]). InfoNCE is a cross-entropy whose classes are candidate partners: given an image, for example, pick its own caption among many captions ([[Contrastive Learning]]).

The loss you train on need not be the number you report. You may report accuracy, the share of correct answers, or other scores from [[Evaluation Metrics]]. Accuracy cannot be used for training directly: a tiny change of the parameters usually changes no answer, so its slope is zero almost everywhere. A loss such as cross-entropy changes smoothly and is used in its place.

**How to choose.** Start from what the prediction is for:

| You need | Start with |
|---|---|
| The average (totals, energy use) | Squared loss |
| The typical value, with some bad or extreme targets | Absolute or Huber loss |
| A safe level or an interval; errors cost more on one side | Quantile loss |
| A number and its noise level, with roughly Gaussian noise | Gaussian likelihood with learned variance |
| Class probabilities | Cross-entropy |
| Class probabilities, when most examples are easy and only a few are hard | Cross-entropy first, then try focal loss |
| An order or a match between items | Pairwise or contrastive loss |

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A model may predict only one constant $$c$$ for the targets $$1, 2, 6$$. Which $$c$$ minimizes the MSE, which minimizes the MAE, and what is each loss at its minimizer?</summary>

The MSE is minimized by the mean, $$c = (1 + 2 + 6)/3 = 3$$. The squared errors are $$4, 1, 9$$, so the MSE is $$14/3 \approx 4.67$$. The MAE is minimized by the median, the middle value $$c = 2$$. The absolute errors are $$1, 0, 4$$, so the MAE is $$5/3 \approx 1.67$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A sigmoid classifier gives the true class probability $$p = 0.01$$. Compare the gradient with respect to the logit under cross-entropy and under squared error $$(1 - p)^2$$, and say what this means for training.</summary>

Cross-entropy gives $$p - 1 = -0.99$$. Squared error gives $$2(p - 1)\,p(1 - p) = 2 \times (-0.99) \times 0.01 \times 0.99 \approx -0.0196$$, fifty times smaller, because of the sigmoid's slope $$p(1 - p)$$. Cross-entropy pushes hardest on confident mistakes; squared error on probabilities barely moves them (Figure 2c).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">"To get a low cross-entropy, a classifier should always put probability 1 on its best guess." What is wrong with this?</summary>

If inputs like this one belong to the guessed class only 70% of the time, the other 30% cost $$-\log 0 = \infty$$. One such case is enough to make the average loss infinite. The expected loss is $$H(q) + \mathrm{KL}(q \,\Vert\, p)$$: a part that does not depend on the prediction, plus the distance from the predicted probabilities $$p$$ to the true ones $$q$$. It is smallest at $$p = q$$, which here means predicting 0.7 (see [What each loss estimates](#what-each-loss-estimates)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You predict delivery times; most orders take 20 to 40 minutes but a few are delayed by hours. You want the model to predict the typical time. Which loss should you train with?</summary>

Absolute loss (or Huber). Its minimizer is the conditional median, which ignores how far the rare delays are, while squared loss estimates the conditional mean, which the few huge delays pull upward. In likelihood terms, the Laplace tails tolerate rare large residuals.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Minimizing the squared error amounts to maximum likelihood under which noise model, and why does the noise level $$\sigma$$ not change the fitted predictions?</summary>

Gaussian noise, $$y = \hat y + \varepsilon$$ with $$\varepsilon \sim \mathcal{N}(0, \sigma^2)$$. The negative log-likelihood is $$(y - \hat y)^2 / (2\sigma^2)$$ plus a constant; with $$\sigma$$ fixed, the factor $$1/(2\sigma^2)$$ scales the loss without moving its minimum.

</details>

## Learn more

- [CS229 main lecture notes](https://cs229.stanford.edu/main_notes.pdf): linear regression's "probabilistic interpretation" (least squares = Gaussian MLE) and the logistic regression section.
- [CS229 supervised learning cheatsheet](https://stanford.edu/~shervine/teaching/cs-229/cheatsheet-supervised-learning): the compact table of common loss functions.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 6, section 6.2 "Gradient-Based Learning": cost functions derived from maximum likelihood, and output units.
- [Probabilistic Machine Learning](https://probml.github.io/pml-book/) (Murphy, book 1): the robust linear regression section (Laplace and Huber losses).
- [Kendall and Gal, What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?](https://arxiv.org/abs/1703.04977): learned noise levels, and how they differ from model uncertainty.
- [Seitzer et al., On the Pitfalls of Heteroscedastic Uncertainty Estimation](https://arxiv.org/abs/2203.09168): why the learned-variance loss can get stuck, and a simple reweighting that helps.
- [Lin et al., Focal Loss for Dense Object Detection](https://arxiv.org/abs/1708.02002): the source of the focal loss numbers above.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** What the choice of loss does, on real data.

(a) Body mass against flipper length for 342 Palmer penguins, where 17 masses (5%) were replaced by their value in pounds, a simulated data-entry error. Least squares bends toward the bad rows (slope 51.5 g/mm instead of 49.7 on the clean data); absolute and Huber loss (δ = 0.5 kg) give lines almost on top of the clean fit.

(b) The damage as more rows go bad, measured as the RMSE (the square root of the MSE, so it is in kg) of each fitted line against the true masses (mean over 20 random choices of the bad rows). Least squares goes from 0.39 kg to 0.48 at 5%, 0.66 at 10% and 1.61 at 30%. Absolute loss stays at 0.45 or below, Huber at 0.48 or below.

(c) [[Logistic Regression]], a linear classifier with a sigmoid at the end, telling 3s from 8s in 357 scikit-learn digit images. The learning rate sets the size of each training step. The model started from weights that put the true class at an average probability of 0.008. With cross-entropy the training accuracy passes 90% after 10 gradient steps at learning rate 1 (2 steps at learning rate 10). Squared error on the probability needs 106 steps (13 at learning rate 10), because its gradient carries the factor p(1 − p), which is nearly zero on confident mistakes.

</div>
