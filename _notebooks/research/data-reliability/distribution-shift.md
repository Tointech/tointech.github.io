---
title: Distribution Shift
updated: 2027-01-02
order: 3
tags: [data-reliability, robustness]
aliases: [Domain Shift, Covariate Shift, Domain Generalization]
---
> **Why it matters.** Every guarantee about test error assumes the test data comes from the same distribution as the training data. Deployment breaks that assumption all the time: a new camera with different colours and lighting, a new user population, a new year of text. Take the AUC, where 0.5 is guessing and 1 is perfect. A model with an AUC of 0.95 on a test set from its own source can drop to 0.75 elsewhere, and the test score gives no warning, because it was measured on the old kind of data. Knowing which kind of shift you face tells you what can be corrected, what can be detected, and how to evaluate honestly.

**Builds on:** [[Data Quality]] · [[Train, Validation and Test Sets]] · [[Bayes' Theorem]]<br>**Leads to:** [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## A model that worked at site A

Suppose you train a classifier that tells whether a wildlife camera-trap photo contains an animal or is an empty frame. You use 20,000 photos from the cameras at site A and keep the photos of some cameras only for testing. On these the AUC is 0.95, which means that a random animal photo gets a higher score than a random empty one 95% of the time. Then you use the model at site B, where three things are different:

- The cameras are another model, whose night images come out greener and noisier.
- They stand near grass. A camera trap takes a photo when something moves, and here the wind moves the grass, so far more frames are empty.
- The annotators count a frame that shows only a tail as "animal". The annotators at site A did not.

Each of these needs a different response. To tell them apart, write $$x$$ for a photo and $$y$$ for its label, $$p(x, y)$$ for the probability of meeting this photo with this label in the training data, and $$q(x, y)$$ for the same at deployment, when the model is in use. Let $$f(x)$$ be the model's prediction and $$\ell(f(x), y)$$ its loss on one example. What we care about is the average loss at deployment, called the **risk**:

$$
R_q(f) = \mathbb{E}_{(x, y) \sim q}\big[\ell(f(x), y)\big],
$$

where $$\mathbb{E}_{(x, y) \sim q}$$ means the average over examples drawn from $$q$$. But our labelled data comes from $$p$$, so what we can measure directly is the average over $$p$$.

## Three kinds of shift

The probability of a photo with its label can be split into a product in two ways, $$p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)$$. The four factors are:

- $$p(x)$$: how often inputs like this one occur;
- $$p(y \mid x)$$: which label an input gets;
- $$p(y)$$: how common each class is;
- $$p(x \mid y)$$: what the inputs of one class look like.

Each kind of shift says which factor changes and which stays fixed.

The three main types, what they assume and an example from the camera traps:

| shift | what changes | what stays the same | example at site B |
|---|---|---|---|
| covariate | $$p(x)$$ | $$p(y \mid x)$$ | camera colour, noise and lighting |
| label (prior) | $$p(y)$$ | $$p(x \mid y)$$ | more empty frames: animals rarer |
| concept | $$p(y \mid x)$$ | (nothing in general) | different labelling guideline |

Covariate shift says the *meaning* of an input is unchanged: a photo of a deer shows an animal at both sites, but the inputs look different or occur with different frequency. Label shift says the classes look the same but their proportions change: an animal looks like an animal, there are just fewer of them. Concept shift is the hard case: the labelling rule itself changes, and you cannot see this in photos without labels, because the photos themselves have not changed. Real shifts mix all three. The pure types still help, because each of them allows a different correction, described below. The place the training data comes from is called the **source**, the place where the model is used the **target**.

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

The first line averages the loss over all inputs $$x$$ and, inside, over the labels of each input. The second line multiplies and divides by $$p(x)$$ and replaces $$q(y \mid x)$$ by $$p(y \mid x)$$, which covariate shift allows. The third line reads the result as an average over the training distribution. So if you multiply the loss of each training example by its **importance weight** $$w(x)$$, the average estimates the risk at deployment, and the estimate is right on average (unbiased). Training on this weighted loss fits the model to the deployment data instead of the training data. This is the same trick as importance sampling in [[Sampling and Monte Carlo|Monte Carlo]]. It only works if every kind of input at deployment also occurs in training ($$p(x) > 0$$ wherever $$q(x) > 0$$). If site A has no night photos at all, no weight can teach the model about them.

### Weights cost samples

Weighting is right on average, but the estimate can be very noisy, because a few examples with large weights decide the result. Take 1,000 photos from site A in the example above: 800 day photos with weight 0.5 and 200 night photos with weight 3. The night photos are a fifth of the data, but they hold $$200 \cdot 3 = 600$$ of the total weight. The day photos hold only $$800 \cdot 0.5 = 400$$.

A standard measure of the loss is the **effective sample size**. It says roughly how many equally weighted examples would give an equally precise estimate. With $$w_i$$ for the weight of example $$i$$, it is

$$
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} .
$$

If all weights are equal, this is just the number of examples. Here the weights sum to $$600 + 400 = 1{,}000$$ and their squares to $$800 \cdot 0.25 + 200 \cdot 9 = 2{,}000$$, so $$n_{\text{eff}} = 1{,}000^2 / 2{,}000 = 500$$. So the 1,000 photos are worth only about 500.

**How fast it gets worse.** For $$n$$ examples drawn from $$p$$, the sums are about $$n$$ times the averages, and the average weight is $$\mathbb{E}_p[w] = \int p\, (q / p) = \int q = 1$$, because the probabilities in $$q$$ sum to 1. So

$$
n_{\text{eff}} \approx n\, \frac{\big(\mathbb{E}_p[w]\big)^2}{\mathbb{E}_p[w^2]} = \frac{n}{\mathbb{E}_p[w^2]} .
$$

How large is $$\mathbb{E}_p[w^2]$$? Take inputs that are single numbers, such as the brightness of a photo. In training they follow $$p = \mathcal{N}(0, 1)$$, a bell curve with mean 0 and standard deviation 1. At deployment they follow $$q = \mathcal{N}(\mu, 1)$$, the same curve moved by $$\mu$$. The ratio of the two [[Gaussian Distribution|Gaussian]] densities is

$$
w(x) = \frac{e^{-(x - \mu)^2 / 2}}{e^{-x^2 / 2}} = e^{\mu x - \mu^2 / 2}.
$$

Its square is $$w(x)^2 = e^{-\mu^2} e^{2 \mu x}$$. For $$x$$ drawn from $$\mathcal{N}(0, 1)$$ there is a known formula, $$\mathbb{E}[e^{t x}] = e^{t^2 / 2}$$. With $$t = 2\mu$$ it gives

$$
\mathbb{E}_p[w^2] = e^{-\mu^2}\, \mathbb{E}_p\big[e^{2 \mu x}\big] = e^{-\mu^2} e^{2 \mu^2} = e^{\mu^2}.
$$

So $$n_{\text{eff}} \approx n\, e^{-\mu^2}$$. A shift of one standard deviation ($$\mu = 1$$) keeps $$e^{-1} = 37\%$$ of the data. A shift of two keeps only $$e^{-4} = 1.8\%$$, because a few training points far out on one side carry almost all the weight.

Inputs with many entries are worse, because the losses multiply. If each of 10 independent entries is shifted by only half a standard deviation, each keeps $$e^{-0.25} = 78\%$$, and together they keep $$0.78^{10} = 8\%$$. In practice the largest weights are therefore cut off at a maximum (clipped), or all weights are made more equal by using $$w^{\lambda}$$ with $$0 < \lambda < 1$$. The estimate is then slightly wrong on average but varies much less.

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
<figcaption>Figure 1. Training data from N(0, 1), deployment from N(1, 1). This is the formula above with μ = 1, so the importance weight is w(x) = exp(x − 0.5). It grows exponentially to the right, where there are few training points. These few points therefore decide most of the weighted loss, and the effective sample size is n/e ≈ 0.37n.</figcaption>
</figure>

### Estimating the weights with a domain classifier

We never know $$p(x)$$ and $$q(x)$$, and no method can estimate the probability of a whole photo with millions of pixel values reliably from a few thousand examples. But the weight only needs their ratio, and a classifier can estimate that.

Mix 1,000 training photos with 1,000 unlabelled photos from the new site, and train a classifier to tell which site a photo comes from. Suppose it says 0.75 for a certain kind of photo: three in four of them come from the new site. Then such photos are $$0.75 / 0.25 = 3$$ times as common there, and 3 is exactly the weight they need. Training and new data are also called two **domains**, and this classifier a **domain classifier**.

**In general**, pool $$n_p$$ training inputs (label $$d = 0$$) with $$n_q$$ unlabelled deployment inputs ($$d = 1$$) and train a classifier whose output $$c(x)$$ estimates $$P(d = 1 \mid x)$$, the probability that $$x$$ is a deployment input (0.75 above). By [[Bayes' Theorem]], the ratio of the two outputs is the ratio of how many such inputs each side puts into the pool:

$$
\frac{c(x)}{1 - c(x)} = \frac{n_q\, q(x)}{n_p\, p(x)} \quad\Longrightarrow\quad w(x) = \frac{n_p}{n_q} \cdot \frac{c(x)}{1 - c(x)} .
$$

The classifier must be calibrated for this to work: its 0.75 must really mean three in four ([[Calibration and Uncertainty]]). It is usually trained on the vectors that a late layer of the main model computes for each photo (its **features**), not on the pixels.

## Correcting label shift

Under label shift, $$p(x \mid y)$$ is fixed and only the class proportions move, from $$\pi_p(y)$$ at the source to $$\pi_q(y)$$ at the target. What an animal looks like is the same; animals are just rarer. If the new proportions are known, the correction is the prior adjustment derived in [[Data Quality]]: multiply each predicted probability by $$\pi_q(y) / \pi_p(y)$$ and divide by the sum, so that they add up to 1 again. No retraining is needed, but the probabilities must be right for the source: of the photos given 0.7 there, 70% must show an animal.

If they are unknown, they can be estimated from unlabelled deployment data and the model's own error rates. This is called **black-box shift estimation** (Lipton et al., 2018).

**An example.** On labelled validation data from the source site, the model says "animal" for (flags) 80% of the frames with an animal and 10% of the empty frames. On 1,000 photos from the target site it flags 24%. What share $$\pi$$ of them really shows an animal? It need not be 24%, because some flagged photos are empty and some animals are missed. The flags come from two groups, 80% of the animal photos (share $$\pi$$) and 10% of the empty ones (share $$1 - \pi$$). Collecting the terms with $$\pi$$ gives $$0.8 - 0.1 = 0.7$$ on the left and $$0.24 - 0.1 = 0.14$$ on the right:

$$
0.8\, \pi + 0.1\, (1 - \pi) = 0.24
$$

$$
0.7\, \pi = 0.14 \quad\Longrightarrow\quad \pi = 0.2 .
$$

Check it with counts: 200 photos show an animal and 160 of them are flagged, 800 are empty and 80 of them are flagged, 240 flags in all.

Now the predictions can be corrected as described above. Suppose half of the source photos show an animal. Then the factors $$\pi_q(y) / \pi_p(y)$$ are $$0.2 / 0.5 = 0.4$$ for "animal" and $$0.8 / 0.5 = 1.6$$ for "empty".

**In general.** We could reuse the 80% and the 10% at the target because $$p(x \mid y)$$ is fixed under label shift. The same inputs get the same predictions, so $$C(\hat y \mid y)$$, the share of inputs of true class $$y$$ for which the model predicts $$\hat y$$, is fixed too. In the example $$C(\text{animal} \mid \text{animal}) = 0.8$$ and $$C(\text{animal} \mid \text{empty}) = 0.1$$. The table of all these shares is the model's **confusion matrix**, measured on source validation data. The share of each prediction at the target is then

$$
q(\hat y) = \sum_y C(\hat y \mid y)\, \pi_q(y),
$$

which is the equation of the example written for any number of classes. There is one such equation per class, and the unknowns are the shares $$\pi_q(y)$$.

The estimate of $$\pi$$ does not need calibrated probabilities, but it has two conditions. Every class that occurs at the target must also occur in the source, and the equations must have exactly one solution (the confusion matrix must be invertible). A model that flags both classes equally often says nothing about $$\pi$$. Dividing by 0.7 also makes errors larger. The 24% was measured on 1,000 photos, so its standard error is $$\sqrt{0.24 \cdot 0.76 / 1{,}000} = 1.35$$ percentage points. For $$\pi$$ this becomes $$1.35 / 0.7 = 1.9$$ points, and the 80% and 10% are only estimates too.

## Detecting shift

You cannot always correct shift, but you can usually notice it. Detection is a **two-sample test**: are the training inputs and the new inputs drawn from the same distribution?

- **Classifier two-sample test.** Train the domain classifier from above, which tells training inputs from new ones, and measure its AUC on inputs it was not trained on. An AUC near 0.5 means that it can only guess, so no shift is visible in these features. An AUC of 0.99 means that the two domains are almost perfectly separable. To see *what* changed, look at the inputs it is most confident about.
- **Kernel tests.** The maximum mean discrepancy (MMD) uses a kernel, a function that says how similar two inputs are. If the two samples come from the same distribution, inputs from different samples are as similar on average as inputs from the same sample. To see whether the measured difference could be chance, mix the two samples, split them at random many times and count how often the difference is as large (a permutation test). The test is usually run on vectors with few entries, such as the features from the model's second-to-last layer, not on pixels.
- **Monitoring outputs.** In deployment, track the distribution of predicted classes, of confidences, and of simple input statistics (brightness, colour histogram, image size, camera model). A jump in the fraction of positive predictions is often the first sign.

Detectable shift is not always harmful: a classifier that separates camera models perfectly says nothing about whether the animal detector still works. To know the accuracy at the target, you need some labelled data from there, even if it is only a few dozen cases.

## Adapting and generalizing

The tools differ by what you have from the target domain.

### Domain adaptation

If unlabelled target inputs are available during training, you can push the model to use features that look the same in both domains. **Domain-adversarial training** (DANN, Ganin and Lempitsky) does this with three parts. The feature extractor turns an input into a feature vector. A first small network on top of it, the task head, predicts the label and is trained on labelled source data as usual. A second one, the domain head, tries to tell from the features whether the input is from the source or the target. Between the features and the domain head sits a *gradient reversal* layer. It multiplies the gradient by a negative number on the way back, so the domain head learns to tell the domains apart while the features are changed to make this impossible. This helps when only the appearance differs. It can hurt when the class proportions differ too: if half of the source photos but only a fifth of the target photos show an animal, the features can only look the same in both domains if some empty target photos get features like those of animals.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-gradient-reversal.png" alt="Network diagram. An input x passes through a green feature extractor G_f to features f, which feed two heads: a blue label predictor G_y ending in the class label y and loss L_y, and, through a gradient reversal layer, a pink domain classifier G_d ending in the domain label d and loss L_d. Backward arrows show the gradient of L_y reaching the feature extractor unchanged, and the gradient of L_d reaching it multiplied by minus lambda." width="640" loading="lazy">
<figcaption>Figure 2. Domain-adversarial training. The feature extractor (green) feeds a label predictor (blue) and a domain classifier (pink). In the backward pass the label loss trains the features as usual, while the domain loss arrives through the gradient reversal layer multiplied by −λ, where λ &gt; 0 sets how strong this effect is: the domain head gets better at telling domains apart, and the features are pushed to make that impossible.
<span class="nb-credit">Source: Ganin and Lempitsky (2015), <a href="https://arxiv.org/abs/1409.7495">Unsupervised Domain Adaptation by Backpropagation</a>, Fig. 1.</span></figcaption>
</figure>

### Domain generalization

Often you must ship a model to sites, devices or users you have never seen. **Domain generalization** methods train on several source domains and hope to cover the next one. Many specialized algorithms have been proposed, but a careful benchmark (Gulrajani and Lopez-Paz, "In Search of Lost Domain Generalization") found that most of them were no better than ordinary training on the data of all sources together (**empirical risk minimization**, ERM). This held when every method used the same augmentation (random changes to the training images) and chose its settings without looking at the test domain. What can be relied on is less special: training data from more and more varied sites, augmentation that imitates the variation you expect, and features pretrained on data that already contains it.

### Test-time adaptation

A third option adapts the model on the deployment batch itself, without labels. The simplest form uses [[Initialization and Normalization|batch normalization]], a layer that subtracts a mean from each feature and divides by a standard deviation. These two numbers normally come from the training data. Here they are computed again on target data, so that the features are centred for the new domain. **TENT** (Wang et al., 2021) also trains the layer's two learned parameters, which scale and shift each feature. It changes them to lower the **entropy** of the predictions on the target batch. Entropy is high when the probability is spread over many classes and 0 when one class gets all of it, so lower entropy means more confident predictions. Both methods are cheap, because most of the network stays as it is. Both can fail without any error message when the batch is small or contains only one class, because the mean and standard deviation then do not represent the domain. So keep checking the accuracy on some labelled data.

Why should more confident predictions be better ones? There is no proof, only the observation in Figure 3: on shifted data, the model's confident predictions are much more often right than its uncertain ones. So changes that make the predictions more confident often also make them more correct. For the same reason, the average entropy of the predictions is worth monitoring at deployment: it needs no labels, and a rise suggests more errors.

<figure class="nb-fig">
<img src="/assets/img/notebook/distribution-shift-entropy-vs-error.png" alt="Bar chart of error in percent against prediction entropy in ten bins from 0 to 1. The error rises steadily from about 17% in the lowest-entropy bin to about 45% in the second, 64% in the fourth and 88% in the highest-entropy bin." width="440" loading="lazy">
<figcaption>Figure 3. Error rate of a classifier on CIFAR-100-C, small photos from 100 classes that were damaged with noise, blur and similar effects. The test predictions are grouped by their entropy, scaled to lie between 0 and 1. Predictions with entropy below 0.1 are wrong 17% of the time, those above 0.9 are wrong 88% of the time. Entropy is computed without labels, which is what lets TENT use it as a training signal on the target batch.
<span class="nb-credit">Source: Wang, Shelhamer, Liu, Olshausen and Darrell (2021), <a href="https://arxiv.org/abs/2006.10726">Tent: Fully Test-Time Adaptation by Entropy Minimization</a>, Fig. 1.</span></figcaption>
</figure>

## Shifts in input style

A common special case of covariate shift changes the *style* of the input but not its content. Photos from another camera have a different colour tint, noise level and sharpness; speech recorded with another microphone in another room has other pitches made louder or quieter and a different echo; scanned documents differ in resolution, contrast and compression. A model trained on one style often reacts to these differences even though the label does not depend on them. There are two complementary responses.

### Normalize the inputs

The first is to remove the style before the model sees it, by mapping every input to a common reference. For images, a simple version shifts and scales the red, green and blue values of each image so that their means and standard deviations match those of a reference image. For speech, each short piece of a recording is described by a list of numbers, the cepstrum, which is a logarithmic description of its frequencies. A microphone multiplies each frequency by a fixed factor. After the logarithm this becomes a fixed amount added to every piece, so subtracting the recording's average cepstrum removes it. Dividing by the standard deviation as well gives **cepstral mean and variance normalization**.

Other versions use knowledge of how the style arises. Tissue samples for the microscope, for example, are coloured with dyes, and the shades differ between laboratories. Stain normalization computes how much of each dye is in every pixel and draws the image again with the dye colours of a reference sample.

Normalization has three costs. It can create patterns that were not in the original image (artefacts), the result depends on the reference you choose, and the same step must run in exactly the same way at deployment.

### Augment during training

The alternative is to leave the inputs as they are and teach the model to ignore the style. **Augmentation** applies random style changes during training so that the model never learns to rely on them: colour jitter (hue, saturation, brightness, contrast), blur, noise and JPEG compression for camera shift; added noise, reverberation and speed or pitch changes for audio. The perturbations should cover the variation expected at deployment, and they must not change the label (a colour change that turns a ripe fruit into an unripe one is not a harmless augmentation). Under the importance-weighting view, augmentation widens $$p(x)$$ so that it covers more of $$q(x)$$. Today the biggest gain often comes from starting with a network that was pretrained with [[Self-Supervised Learning|self-supervised learning]] (training on unlabelled data) on very large and varied data. It has already seen many styles. This is one reason why its features work better on new domains than features trained on a single small dataset.

## Evaluating across sites

The honest question is how the model will do at a site it has not seen. The evaluation should answer that directly:

- **Hold out whole sites.** Leave-one-site-out cross-validation: train on all sites but one, test on that one, repeat. Report each site's metric, not only the mean, and the worst site.
- **External validation.** Test once on data from a source (a site, device, organization or later time period) that contributed nothing to training or model selection. The gap between internal and external performance is the number reviewers care most about.
- **Check for site-label confounding.** Suppose 80% of the photos from one site show an animal and only 10% from another. Then a model can score well by recognizing the site instead of the animal. To find out, compare per-site AUCs and test whether the site can be predicted from the model's features ([[Data Quality]] on shortcuts).
- **Re-check calibration and thresholds per site.** Under shift, accuracy often falls a little while the probabilities become badly wrong: predictions given 0.9 may be right far less than 90% of the time. And a threshold that finds 95% of the animals at one site may find a different share at another ([[Calibration and Uncertainty]]).

The **WILDS** benchmark collects real shifts of this kind, with domains such as camera-trap locations, hospitals, satellite-image regions and years; on each of its ten datasets, a model trained in the standard way does clearly worse on domains it has not seen (out-of-distribution, OOD) than on new data from the training domains (in-distribution, ID).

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

Unbiased is not the same as precise. The weights $$q(x)/p(x)$$ become huge on the few training points in the region the deployment data favours, so they dominate the loss and the effective sample size collapses: for a Gaussian mean shift of $$\mu$$ standard deviations it is about $$n\,e^{-\mu^2}$$. And if some kind of deployment input never occurs in the training data, no weight can help ([Weights cost samples](#weights-cost-samples)).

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
