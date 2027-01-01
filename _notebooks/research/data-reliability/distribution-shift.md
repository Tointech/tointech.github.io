---
title: Distribution Shift
updated: 2027-01-01
order: 3
tags: [data-reliability, robustness]
aliases: [Domain Shift, Covariate Shift, Domain Generalization]
---
> **Why it matters.** Every guarantee about test error assumes the test data comes from the same distribution as the training data. Deployment breaks that assumption all the time: a new camera with different colours and lighting, a new user population, a new year of text. A model with an AUC of 0.95 on its internal test set can drop to 0.75 elsewhere, and nothing in the internal numbers warns you. Knowing which kind of shift you face tells you what can be corrected, what can be detected, and how to evaluate honestly.

**Builds on:** [[Data Quality]] · [[Train, Validation and Test Sets]] · [[Bayes' Theorem]]<br>**Leads to:** [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## A model that worked at site A

Suppose you train a classifier that tells whether a wildlife camera-trap photo contains an animal or is an empty frame. You use 20,000 photos from the cameras at site A, split by camera, and get a test AUC of 0.95. Site B uses a different camera model whose night images come out greener and noisier, its cameras sit near grass that wind sets moving, so far more frames are empty, and its annotators count a frame showing only a tail as "animal" where site A's annotators did not. Each of these is a different change in the joint distribution of inputs and labels, and they call for different responses. Write $$p(x, y)$$ for the training distribution and $$q(x, y)$$ for the deployment one. Expected risk under deployment is

$$
R_q(f) = \mathbb{E}_{(x, y) \sim q}\big[\ell(f(x), y)\big],
$$

and everything we can measure is an average over $$p$$.

## Three kinds of shift

The joint distribution can be factored two ways, $$p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)$$. Each kind of shift says which factor changes and which stays fixed.

The three main types, what they assume and an example from the camera traps:

| shift | what changes | what stays the same | example at site B |
|---|---|---|---|
| covariate | $$p(x)$$ | $$p(y \mid x)$$ | camera colour, noise and lighting |
| label (prior) | $$p(y)$$ | $$p(x \mid y)$$ | more empty frames: animals rarer |
| concept | $$p(y \mid x)$$ | (nothing in general) | different labelling guideline |

Covariate shift says the *meaning* of an input is unchanged: a photo of a deer shows an animal at both sites, but the inputs look different or occur with different frequency. Label shift says the classes look the same but their proportions change: an animal looks like an animal, there are just fewer of them. Concept shift is the hard case: the labelling rule itself changes, and no amount of unlabelled target data reveals it. Real shifts mix all three, but the idealized types tell you what can be fixed.

## Correcting covariate shift by importance weighting

### The identity

**An example.** A camera-trap model is wrong on 5% of day photos and on 30% of night photos. Site A takes mostly day photos, the new site mostly night photos:

| photo | share at site A | share at the new site | weight | error |
|---|---|---|---|---|
| day | 0.8 | 0.4 | $$0.4/0.8 = 0.5$$ | 5% |
| night | 0.2 | 0.6 | $$0.6/0.2 = 3$$ | 30% |

At site A the error is $$0.8 \cdot 0.05 + 0.2 \cdot 0.30 = 10\%$$. At the new site it will be $$0.4 \cdot 0.05 + 0.6 \cdot 0.30 = 20\%$$.

You can find that 20% without any label from the new site. Take the labelled photos from site A, count each day photo half and each night photo three times:

$$
0.8 \cdot 0.5 \cdot 0.05 + 0.2 \cdot 3 \cdot 0.30 = 0.20 .
$$

This works because only the mix of photos changed. A night photo is as hard at one site as at the other.

**In general.** The weight of an input is its probability at deployment divided by its probability in training. If $$p(y \mid x) = q(y \mid x)$$, the deployment risk can be rewritten as a training-distribution average. Starting from the definition and multiplying and dividing by $$p(x)$$:

$$
R_q(f) = \int q(x)\, \mathbb{E}_{y \sim q(y \mid x)}\big[\ell(f(x), y)\big]\, dx
$$

$$
= \int p(x)\, \frac{q(x)}{p(x)}\, \mathbb{E}_{y \sim p(y \mid x)}\big[\ell(f(x), y)\big]\, dx
$$

$$
= \mathbb{E}_{(x, y) \sim p}\big[w(x)\, \ell(f(x), y)\big], \qquad w(x) = \frac{q(x)}{p(x)}.
$$

The second line used the covariate-shift assumption to replace $$q(y \mid x)$$ by $$p(y \mid x)$$. So weighting each training example by the **importance weight** $$w(x)$$ gives an unbiased estimate of deployment risk, and minimizing the weighted training loss targets the deployment distribution. This is the same trick as importance sampling in [[Sampling and Monte Carlo|Monte Carlo]], and it needs $$p(x) > 0$$ wherever $$q(x) > 0$$: no reweighting can teach a model about inputs it never saw.

### Weights cost samples

Weighting is right on average, but the estimate can be very noisy, because a few examples with large weights decide the result. Take 1,000 photos from site A in the example above: 800 day photos with weight 0.5 and 200 night photos with weight 3. The night photos are a fifth of the data, but they hold 600 of the total weight of 1,000.

A standard measure of the loss is the **effective sample size**. It says roughly how many equally weighted examples would be as informative:

$$
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} .
$$

Here the weights sum to $$1{,}000$$ and their squares to $$800 \cdot 0.25 + 200 \cdot 9 = 2{,}000$$, so $$n_{\text{eff}} = 1{,}000^2 / 2{,}000 = 500$$. Half of the data is lost.

**How fast it gets worse.** For $$n$$ examples drawn from $$p$$, the sums are about $$n$$ times the averages, and the average weight is $$\mathbb{E}_p[w] = \int p\, (q / p) = 1$$. So

$$
n_{\text{eff}} \approx n\, \frac{\big(\mathbb{E}_p[w]\big)^2}{\mathbb{E}_p[w^2]} = \frac{n}{\mathbb{E}_p[w^2]} .
$$

Take a one-dimensional example: $$p = \mathcal{N}(0, 1)$$ and $$q = \mathcal{N}(\mu, 1)$$. The ratio of the two [[Gaussian Distribution|Gaussian]] densities is

$$
w(x) = \frac{e^{-(x - \mu)^2 / 2}}{e^{-x^2 / 2}} = e^{\mu x - \mu^2 / 2}.
$$

Then, using $$\mathbb{E}[e^{t x}] = e^{t^2 / 2}$$ for a standard normal with $$t = 2\mu$$,

$$
\mathbb{E}_p[w^2] = e^{-\mu^2}\, \mathbb{E}_p\big[e^{2 \mu x}\big] = e^{-\mu^2} e^{2 \mu^2} = e^{\mu^2}.
$$

So $$n_{\text{eff}} \approx n\, e^{-\mu^2}$$. A shift of one standard deviation keeps 37% of the data; a shift of two keeps 1.8%, because a handful of training points in the far tail carry almost all the weight. In high dimensions, small shifts per coordinate multiply, and the weights degenerate quickly. In practice weights are clipped or flattened ($$w^{\lambda}$$ with $$0 < \lambda < 1$$), trading bias for variance.

<figure class="nb-fig">
<svg viewBox="0 0 500 280" width="500" role="img" aria-label="Training density N(0,1), test density N(1,1), and the importance weight w(x)=exp(x-0.5)">
<line class="ax" x1="50" y1="240" x2="450" y2="240"/>
<text class="ts tc" x="75.0" y="256">-3</text>
<text class="ts tc" x="125.0" y="256">-2</text>
<text class="ts tc" x="175.0" y="256">-1</text>
<text class="ts tc" x="225.0" y="256">0</text>
<text class="ts tc" x="275.0" y="256">1</text>
<text class="ts tc" x="325.0" y="256">2</text>
<text class="ts tc" x="375.0" y="256">3</text>
<text class="ts tc" x="425.0" y="256">4</text>
<text class="t tc" x="250.0" y="274">x</text>
<path class="c1 thick" d="M50.0,239.6 L52.5,239.5 L55.0,239.4 L57.5,239.3 L60.0,239.2 L62.5,239.1 L65.0,238.9 L67.5,238.7 L70.0,238.5 L72.5,238.2 L75.0,237.9 L77.5,237.6 L80.0,237.2 L82.5,236.8 L85.0,236.3 L87.5,235.8 L90.0,235.1 L92.5,234.4 L95.0,233.7 L97.5,232.8 L100.0,231.8 L102.5,230.7 L105.0,229.5 L107.5,228.2 L110.0,226.8 L112.5,225.2 L115.0,223.4 L117.5,221.5 L120.0,219.5 L122.5,217.2 L125.0,214.8 L127.5,212.2 L130.0,209.4 L132.5,206.4 L135.0,203.2 L137.5,199.7 L140.0,196.1 L142.5,192.3 L145.0,188.2 L147.5,184.0 L150.0,179.6 L152.5,174.9 L155.0,170.1 L157.5,165.2 L160.0,160.0 L162.5,154.8 L165.0,149.4 L167.5,143.9 L170.0,138.3 L172.5,132.7 L175.0,127.1 L177.5,121.4 L180.0,115.8 L182.5,110.3 L185.0,104.8 L187.5,99.5 L190.0,94.3 L192.5,89.3 L195.0,84.5 L197.5,80.0 L200.0,75.7 L202.5,71.8 L205.0,68.1 L207.5,64.9 L210.0,62.0 L212.5,59.6 L215.0,57.5 L217.5,55.9 L220.0,54.8 L222.5,54.1 L225.0,53.8 L227.5,54.1 L230.0,54.8 L232.5,55.9 L235.0,57.5 L237.5,59.6 L240.0,62.0 L242.5,64.9 L245.0,68.1 L247.5,71.8 L250.0,75.7 L252.5,80.0 L255.0,84.5 L257.5,89.3 L260.0,94.3 L262.5,99.5 L265.0,104.8 L267.5,110.3 L270.0,115.8 L272.5,121.4 L275.0,127.1 L277.5,132.7 L280.0,138.3 L282.5,143.9 L285.0,149.4 L287.5,154.8 L290.0,160.0 L292.5,165.2 L295.0,170.1 L297.5,174.9 L300.0,179.6 L302.5,184.0 L305.0,188.2 L307.5,192.3 L310.0,196.1 L312.5,199.7 L315.0,203.2 L317.5,206.4 L320.0,209.4 L322.5,212.2 L325.0,214.8 L327.5,217.2 L330.0,219.5 L332.5,221.5 L335.0,223.4 L337.5,225.2 L340.0,226.8 L342.5,228.2 L345.0,229.5 L347.5,230.7 L350.0,231.8 L352.5,232.8 L355.0,233.7 L357.5,234.4 L360.0,235.1 L362.5,235.8 L365.0,236.3 L367.5,236.8 L370.0,237.2 L372.5,237.6 L375.0,237.9 L377.5,238.2 L380.0,238.5 L382.5,238.7 L385.0,238.9 L387.5,239.1 L390.0,239.2 L392.5,239.3 L395.0,239.4 L397.5,239.5 L400.0,239.6 L402.5,239.7 L405.0,239.7 L407.5,239.8 L410.0,239.8 L412.5,239.8 L415.0,239.9 L417.5,239.9 L420.0,239.9 L422.5,239.9 L425.0,239.9 L427.5,239.9 L430.0,240.0 L432.5,240.0 L435.0,240.0 L437.5,240.0 L440.0,240.0 L442.5,240.0 L445.0,240.0 L447.5,240.0 L450.0,240.0"/>
<path class="c2 thick" d="M50.0,240.0 L52.5,240.0 L55.0,240.0 L57.5,240.0 L60.0,240.0 L62.5,240.0 L65.0,240.0 L67.5,240.0 L70.0,240.0 L72.5,239.9 L75.0,239.9 L77.5,239.9 L80.0,239.9 L82.5,239.9 L85.0,239.9 L87.5,239.8 L90.0,239.8 L92.5,239.8 L95.0,239.7 L97.5,239.7 L100.0,239.6 L102.5,239.5 L105.0,239.4 L107.5,239.3 L110.0,239.2 L112.5,239.1 L115.0,238.9 L117.5,238.7 L120.0,238.5 L122.5,238.2 L125.0,237.9 L127.5,237.6 L130.0,237.2 L132.5,236.8 L135.0,236.3 L137.5,235.8 L140.0,235.1 L142.5,234.4 L145.0,233.7 L147.5,232.8 L150.0,231.8 L152.5,230.7 L155.0,229.5 L157.5,228.2 L160.0,226.8 L162.5,225.2 L165.0,223.4 L167.5,221.5 L170.0,219.5 L172.5,217.2 L175.0,214.8 L177.5,212.2 L180.0,209.4 L182.5,206.4 L185.0,203.2 L187.5,199.7 L190.0,196.1 L192.5,192.3 L195.0,188.2 L197.5,184.0 L200.0,179.6 L202.5,174.9 L205.0,170.1 L207.5,165.2 L210.0,160.0 L212.5,154.8 L215.0,149.4 L217.5,143.9 L220.0,138.3 L222.5,132.7 L225.0,127.1 L227.5,121.4 L230.0,115.8 L232.5,110.3 L235.0,104.8 L237.5,99.5 L240.0,94.3 L242.5,89.3 L245.0,84.5 L247.5,80.0 L250.0,75.7 L252.5,71.8 L255.0,68.1 L257.5,64.9 L260.0,62.0 L262.5,59.6 L265.0,57.5 L267.5,55.9 L270.0,54.8 L272.5,54.1 L275.0,53.8 L277.5,54.1 L280.0,54.8 L282.5,55.9 L285.0,57.5 L287.5,59.6 L290.0,62.0 L292.5,64.9 L295.0,68.1 L297.5,71.8 L300.0,75.7 L302.5,80.0 L305.0,84.5 L307.5,89.3 L310.0,94.3 L312.5,99.5 L315.0,104.8 L317.5,110.3 L320.0,115.8 L322.5,121.4 L325.0,127.1 L327.5,132.7 L330.0,138.3 L332.5,143.9 L335.0,149.4 L337.5,154.8 L340.0,160.0 L342.5,165.2 L345.0,170.1 L347.5,174.9 L350.0,179.6 L352.5,184.0 L355.0,188.2 L357.5,192.3 L360.0,196.1 L362.5,199.7 L365.0,203.2 L367.5,206.4 L370.0,209.4 L372.5,212.2 L375.0,214.8 L377.5,217.2 L380.0,219.5 L382.5,221.5 L385.0,223.4 L387.5,225.2 L390.0,226.8 L392.5,228.2 L395.0,229.5 L397.5,230.7 L400.0,231.8 L402.5,232.8 L405.0,233.7 L407.5,234.4 L410.0,235.1 L412.5,235.8 L415.0,236.3 L417.5,236.8 L420.0,237.2 L422.5,237.6 L425.0,237.9 L427.5,238.2 L430.0,238.5 L432.5,238.7 L435.0,238.9 L437.5,239.1 L440.0,239.2 L442.5,239.3 L445.0,239.4 L447.5,239.5 L450.0,239.6"/>
<path class="c3 thick dash" d="M50.0,239.4 L52.5,239.3 L55.0,239.3 L57.5,239.3 L60.0,239.2 L62.5,239.2 L65.0,239.1 L67.5,239.1 L70.0,239.0 L72.5,239.0 L75.0,238.9 L77.5,238.9 L80.0,238.8 L82.5,238.8 L85.0,238.7 L87.5,238.6 L90.0,238.6 L92.5,238.5 L95.0,238.4 L97.5,238.3 L100.0,238.3 L102.5,238.2 L105.0,238.1 L107.5,238.0 L110.0,237.9 L112.5,237.8 L115.0,237.6 L117.5,237.5 L120.0,237.4 L122.5,237.3 L125.0,237.1 L127.5,237.0 L130.0,236.8 L132.5,236.7 L135.0,236.5 L137.5,236.3 L140.0,236.1 L142.5,235.9 L145.0,235.7 L147.5,235.5 L150.0,235.3 L152.5,235.0 L155.0,234.8 L157.5,234.5 L160.0,234.2 L162.5,233.9 L165.0,233.6 L167.5,233.3 L170.0,232.9 L172.5,232.6 L175.0,232.2 L177.5,231.8 L180.0,231.4 L182.5,230.9 L185.0,230.5 L187.5,230.0 L190.0,229.5 L192.5,228.9 L195.0,228.3 L197.5,227.8 L200.0,227.1 L202.5,226.5 L205.0,225.8 L207.5,225.0 L210.0,224.3 L212.5,223.5 L215.0,222.6 L217.5,221.7 L220.0,220.8 L222.5,219.8 L225.0,218.8 L227.5,217.7 L230.0,216.5 L232.5,215.3 L235.0,214.1 L237.5,212.7 L240.0,211.3 L242.5,209.9 L245.0,208.3 L247.5,206.7 L250.0,205.0 L252.5,203.2 L255.0,201.3 L257.5,199.3 L260.0,197.3 L262.5,195.1 L265.0,192.8 L267.5,190.3 L270.0,187.8 L272.5,185.1 L275.0,182.3 L277.5,179.3 L280.0,176.2 L282.5,173.0 L285.0,169.5 L287.5,165.9 L290.0,162.1 L292.5,158.1 L295.0,153.9 L297.5,149.5 L300.0,144.9 L302.5,140.0 L305.0,134.9 L307.5,129.5 L310.0,123.8 L312.5,117.8 L315.0,111.6 L317.5,105.0 L320.0,98.1 L322.5,90.8 L325.0,83.1 L327.5,75.1 L330.0,66.6 L332.5,57.8 L335.0,48.4 L337.5,38.6 L340.0,28.3"/>
<line class="ax" x1="450" y1="240" x2="450" y2="30"/>
<text class="ts" x="455" y="244.0">0</text>
<text class="ts" x="455" y="174.0">2</text>
<text class="ts" x="455" y="104.0">4</text>
<text class="ts" x="455" y="34.0">6</text>
<line class="grid" x1="50" y1="205.0" x2="450" y2="205.0"/>
<text class="t" x="80.0" y="100.0">train p(x)</text>
<text class="t" x="350.0" y="146.7">test q(x)</text>
<text class="t" x="270.0" y="44.0">w(x) = q/p (right axis)</text>
<text class="ts" x="55.0" y="201.0">w = 1</text>
</svg>
<figcaption>Figure 1. Training data from N(0, 1), deployment from N(1, 1). The importance weight w(x) = exp(x − 0.5) grows exponentially into the region the training data rarely covers, so a few tail points dominate the weighted loss: here the effective sample size is n/e ≈ 0.37n.</figcaption>
</figure>

### Estimating the weights with a domain classifier

We never know $$p(x)$$ and $$q(x)$$, and estimating densities of images is hopeless. But the weight only needs their ratio, and a classifier can estimate that.

Mix 1,000 training photos with 1,000 unlabelled photos from the new site, and train a classifier to tell which site a photo comes from. Suppose it says 0.75 for a certain kind of photo: three in four of them come from the new site. Then such photos are $$0.75 / 0.25 = 3$$ times as common there, and 3 is exactly the weight they need.

**In general**, pool $$n_p$$ training inputs (label $$d = 0$$) with $$n_q$$ unlabelled deployment inputs ($$d = 1$$) and train a probabilistic classifier $$c(x) \approx P(d = 1 \mid x)$$. By [[Bayes' Theorem]],

$$
\frac{c(x)}{1 - c(x)} = \frac{n_q\, q(x)}{n_p\, p(x)} \quad\Longrightarrow\quad w(x) = \frac{n_p}{n_q} \cdot \frac{c(x)}{1 - c(x)} .
$$

The classifier must be calibrated for this to work: its 0.75 must really mean three in four ([[Calibration and Uncertainty]]). It is usually trained on frozen features of the main model rather than on pixels.

## Correcting label shift

Under label shift, $$p(x \mid y)$$ is fixed and only the class proportions move from $$\pi_p(y)$$ to $$\pi_q(y)$$. If the new proportions are known, the correction is the prior adjustment derived in [[Data Quality]]: multiply each predicted probability by $$\pi_q(y) / \pi_p(y)$$ and renormalize. No retraining is needed, but the probabilities must be calibrated on the source.

If they are unknown, they can be estimated from unlabelled deployment data and the model's own error rates. This is called **black-box shift estimation** (Lipton et al., 2018).

**An example.** On labelled validation data from the source site, the model flags 80% of frames with an animal and 10% of empty frames. On 1,000 photos from the target site it flags 24%. What share $$\pi$$ of them really shows an animal? It need not be 24%, because some flagged photos are empty and some animals are missed. The flags come from two groups, 80% of the animal photos and 10% of the empty ones:

$$
0.8\, \pi + 0.1\, (1 - \pi) = 0.24
$$

$$
0.7\, \pi = 0.14 \quad\Longrightarrow\quad \pi = 0.2 .
$$

Check it with counts: 200 photos show an animal and 160 of them are flagged, 800 are empty and 80 of them are flagged, 240 flags in all.

With the source at 50% prevalence, the target weights are $$0.2 / 0.5 = 0.4$$ for positives and $$0.8 / 0.5 = 1.6$$ for negatives.

**In general.** We could reuse the 80% and the 10% at the target because $$p(x \mid y)$$ is fixed under label shift. So the distribution of predictions given the true class, $$C(\hat y \mid y)$$, is fixed too. It is the model's confusion matrix, measured on source validation data. The distribution of predictions on the target is then

$$
q(\hat y) = \sum_y C(\hat y \mid y)\, \pi_q(y),
$$

a linear system in the unknown $$\pi_q$$, with one equation per class.

The estimate of $$\pi$$ does not need calibrated probabilities, but it has two conditions. Every class that occurs at the target must also occur in the source, and the confusion matrix must be invertible: a model that flags both classes equally often says nothing about $$\pi$$. The division also amplifies noise. The 24% from 1,000 photos has a standard error of 1.35 points, which becomes $$1.35 / 0.7 = 1.9$$ points for $$\pi$$, before counting the noise in the confusion matrix itself.

## Detecting shift

You cannot always correct shift, but you can usually notice it. Detection is a **two-sample test**: are the training inputs and the new inputs drawn from the same distribution?

- **Classifier two-sample test.** Train the domain classifier of the previous section with a held-out split. If it cannot beat an AUC of 0.5 the shift is undetectable with these features; an AUC of 0.99 means the domains are trivially separable. It also tells you *what* changed: look at the inputs it is most confident about.
- **Kernel tests.** The maximum mean discrepancy (MMD) compares mean embeddings of the two samples in a kernel feature space, with a permutation test for a p-value. It works well on low-dimensional summaries such as the model's penultimate-layer features.
- **Monitoring outputs.** In deployment, track the distribution of predicted classes, of confidences, and of simple input statistics (brightness, colour histogram, image size, camera model). A jump in the fraction of positive predictions is often the first sign.

Detectable shift is not always harmful: a classifier that separates camera models perfectly says nothing about whether the animal detector still works. The only way to know accuracy is with some labelled target data, even a few dozen cases.

## Adapting and generalizing

The tools differ by what you have from the target domain.

### Domain adaptation

If unlabelled target inputs are available during training, you can push the model to use features that look the same in both domains. **Domain-adversarial training** (DANN, Ganin and Lempitsky) adds a domain classifier on top of the feature extractor and a *gradient reversal* layer between them: the domain head learns to tell domains apart, while the reversed gradient trains the features to make that impossible. The task head is trained on labelled source data as usual. Feature alignment helps when the shift is purely in appearance; it can hurt under label shift, because forcing the feature distributions to match also forces the class proportions to match.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-gradient-reversal.png" alt="Network diagram. An input x passes through a green feature extractor G_f to features f, which feed two heads: a blue label predictor G_y ending in the class label y and loss L_y, and, through a gradient reversal layer, a pink domain classifier G_d ending in the domain label d and loss L_d. Backward arrows show the gradient of L_y reaching the feature extractor unchanged, and the gradient of L_d reaching it multiplied by minus lambda." width="640" loading="lazy">
<figcaption>Figure 2. Domain-adversarial training. The feature extractor (green) feeds a label predictor (blue) and a domain classifier (pink). In the backward pass the label loss trains the features as usual, while the domain loss arrives through the gradient reversal layer multiplied by −λ: the domain head gets better at telling domains apart, and the features are pushed to make that impossible.
<span class="nb-credit">Source: Ganin and Lempitsky (2015), <a href="https://arxiv.org/abs/1409.7495">Unsupervised Domain Adaptation by Backpropagation</a>, Fig. 1.</span></figcaption>
</figure>

### Domain generalization

Often you must ship a model to sites, devices or users you have never seen. **Domain generalization** methods train on several source domains and hope to cover the next one. Many specialized algorithms have been proposed, but a careful benchmark (Gulrajani and Lopez-Paz, "In Search of Lost Domain Generalization") found that plain empirical risk minimization on the pooled sources, with strong augmentation and fair model selection, matched most of them. The reliable levers are boring ones: more diverse training sites, augmentation that simulates the expected variation, and pretrained features that have already seen that variation.

### Test-time adaptation

A third option adapts the model on the deployment batch itself, without labels. The simplest form recomputes [[Initialization and Normalization|batch-normalization]] statistics on target data, so that features are re-centred for the new domain. **TENT** (Wang et al., 2021) goes further and updates only the normalization's scale and shift parameters to minimize the entropy of the model's predictions on the target batch. Both are cheap; both can fail silently when the batch is small or contains one class only, so they need monitoring like everything else.

Why minimizing entropy should help at all is an empirical observation, shown in Figure 3: on shifted data, the model's confident predictions are much more often right than its uncertain ones, so pushing predictions toward confidence tends to push them toward the right answer. The same relation makes the average prediction entropy a useful label-free quantity to monitor in deployment.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-entropy-vs-error.png" alt="Bar chart of error in percent against prediction entropy in ten bins from 0 to 1. The error rises steadily from about 17% in the lowest-entropy bin to about 45% in the second, 64% in the fourth and 88% in the highest-entropy bin." width="440" loading="lazy">
<figcaption>Figure 3. Error rate of a classifier on corrupted CIFAR-100 images (CIFAR-100-C), with test predictions grouped by their entropy. Predictions with entropy below 0.1 are wrong 17% of the time, those above 0.9 are wrong 88% of the time. Entropy is computed without labels, which is what lets TENT use it as a training signal on the target batch.
<span class="nb-credit">Source: Wang, Shelhamer, Liu, Olshausen and Darrell (2021), <a href="https://arxiv.org/abs/2006.10726">Tent: Fully Test-Time Adaptation by Entropy Minimization</a>, Fig. 1.</span></figcaption>
</figure>

## Shifts in input style

A common special case of covariate shift changes the *style* of the input but not its content. Photos from another camera have a different white balance, noise level and sharpness; speech recorded with another microphone in another room has a different frequency response and reverberation; scanned documents differ in resolution, contrast and compression. A model trained on one style often reacts to these differences even though the label does not depend on them. There are two complementary responses.

### Normalize the inputs

The first is to remove the style before the model sees it, by mapping every input to a common reference. Simple versions standardize low-order statistics: match each image's per-channel mean and standard deviation (or its colour histogram) to a reference, or, in speech, subtract each recording's mean cepstrum and divide by its standard deviation (cepstral mean and variance normalization); the mean subtraction cancels a fixed linear channel such as a microphone's frequency response. More specialized versions model how the style arises physically; stain normalization of stained tissue images, which separates the dyes and re-renders them with a reference slide's colours, is one example. Normalization reduces variation but can introduce artefacts, depends on the reference chosen, and adds a preprocessing step that must run identically at deployment.

### Augment during training

The alternative is to make the model insensitive rather than the inputs uniform. **Augmentation** applies random style changes during training so that the model never learns to rely on them: colour jitter (hue, saturation, brightness, contrast), blur, noise and JPEG compression for camera shift; added noise, reverberation and speed or pitch changes for audio. The perturbations should cover the variation expected at deployment, and they must not change the label (a colour change that turns a ripe fruit into an unripe one is not a harmless augmentation). Under the importance-weighting view, augmentation widens $$p(x)$$ so that it covers more of $$q(x)$$. Today the strongest lever is often a backbone pretrained with [[Self-Supervised Learning|self-supervised learning]] on very large and varied data: it has already seen many styles, which is one reason such features transfer better than features trained on a single narrow dataset.

## Evaluating across sites

The honest question is how the model will do at a site it has not seen. The evaluation should answer that directly:

- **Hold out whole sites.** Leave-one-site-out cross-validation: train on all sites but one, test on that one, repeat. Report each site's metric, not only the mean, and the worst site.
- **External validation.** Test once on data from a source (a site, device, organization or later time period) that contributed nothing to training or model selection. The gap between internal and external performance is the number reviewers care most about.
- **Check for site-label confounding.** If the label rate differs strongly between sites, the model can learn the site; compare per-site AUCs and test whether the site can be predicted from the model's features ([[Data Quality]] on shortcuts).
- **Re-check calibration and thresholds per site.** Under shift, accuracy often degrades gracefully while calibration degrades badly, and a threshold tuned at one site gives a different sensitivity at another ([[Calibration and Uncertainty]]).

The **WILDS** benchmark collects real shifts of this kind, with domains such as camera-trap locations, hospitals, satellite-image regions and years; on each of its ten datasets the out-of-distribution performance of standard training is well below the in-distribution performance.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-iwildcam-locations.jpg" alt="Grid of camera-trap photos with species labels. Train section: photos from location 1 (a black-and-white scene with vulturine guineafowl, a close-up of a cow), location 2 (elephants and cows at a waterhole in daylight) and location 245 (dark forest frames, one labelled unknown, one with a pig-tailed macaque). Test (ID) section: new photos from the same three locations (giraffe, impala, sun bear). Test (OOD) section: photos from location 246, not seen in training, of a wild horse and a great curassow on a forest floor." width="600" loading="lazy">
<figcaption>Figure 4. Holding out whole sites, in the iWildCam camera-trap dataset of WILDS. Each location d has its own background, lighting and camera. The in-distribution test set (ID) uses new photos from training locations; the out-of-distribution test set (OOD) uses locations never seen in training, which is the question that matters at deployment.
<span class="nb-credit">Source: Koh et al. (2021), <a href="https://arxiv.org/abs/2012.07421">WILDS: A Benchmark of in-the-Wild Distribution Shifts</a>, Fig. 3.</span></figcaption>
</figure>

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">After a guideline change, reviews that annotators used to label "neutral" are now labelled "negative", while the reviews themselves look the same. Which kind of shift is this, and can unlabelled new data correct it?</summary>

Concept shift: $$p(y \mid x)$$ itself changed. Unlabelled inputs cannot reveal it, because their distribution $$p(x)$$ did not move; you need labelled data under the new guideline ([Three kinds of shift](#three-kinds-of-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On source validation data a detector flags 90% of frames that contain an animal and 20% of empty frames. On a batch of target photos it flags 34%. Under label shift, what fraction of target frames contain an animal?</summary>

Solve $$0.9\,\pi + 0.2\,(1 - \pi) = 0.34$$: $$0.7\,\pi = 0.14$$, so $$\pi = 0.2$$. Check: $$0.9 \cdot 0.2 + 0.2 \cdot 0.8 = 0.18 + 0.16 = 0.34$$. The naive answer of 34% counts the false alarms on empty frames as animals ([Correcting label shift](#correcting-label-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A domain classifier separates your training inputs from new deployment inputs with an AUC of 0.99. Does that mean your model's accuracy has dropped, and what do you do next?</summary>

Not necessarily: detectable shift is not always harmful, since the domain classifier may only be picking up camera model or image size. Look at the inputs it is most confident about to see what changed, and label even a few dozen deployment cases to measure the accuracy directly ([Detecting shift](#detecting-shift)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Importance weighting gives an unbiased estimate of deployment risk under covariate shift. Why can it still work badly when the shift is large?</summary>

Unbiased is not the same as precise. The weights $$q(x)/p(x)$$ become huge on the few training points in the region the deployment data favours, so they dominate the loss and the effective sample size collapses: for a Gaussian mean shift of $$\mu$$ standard deviations it is about $$n\,e^{-\mu^2}$$. And where training data has no support at all, no weight can help ([Weights cost samples](#weights-cost-samples)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You have labelled data from six sites and want to estimate how the model will do at a seventh site it has never seen. How do you set up the evaluation?</summary>

Leave-one-site-out cross-validation: train on five sites, test on the held-out one, and repeat for each site; report every site's metric and the worst one, not only the mean. If possible, add an external test set from a source that played no part in training or model selection, and re-check calibration and thresholds per site ([Evaluating across sites](#evaluating-across-sites)).

</details>

## Learn more

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 2, the chapter on distribution shift (covariate, label and concept shift, detection and adaptation).
- Koh et al., [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://arxiv.org/abs/2012.07421): real-world shifts across cameras, regions, hospitals and time.
- Lipton, Wang and Smola, [Detecting and Correcting for Label Shift with Black Box Predictors](https://arxiv.org/abs/1802.03916).
- Ganin and Lempitsky, [Unsupervised Domain Adaptation by Backpropagation](https://arxiv.org/abs/1409.7495): gradient reversal and domain-adversarial training.
- Gulrajani and Lopez-Paz, [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434): why ERM is a strong baseline when model selection is done fairly.
- Wang et al., [Tent: Fully Test-time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726).
