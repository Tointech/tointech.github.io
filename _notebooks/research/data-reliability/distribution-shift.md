---
title: Distribution Shift
status: leaf
updated: 2026-12-06
order: 2
tags: [data-reliability, robustness]
aliases: [Domain Shift, Covariate Shift, Domain Generalization, Stain Normalization]
---
> **Why it matters.** Every guarantee about test error assumes the test data comes from the same distribution as the training data. Deployment breaks that assumption all the time: a new hospital with a different scanner and stain, a new patient population, a new year of text. A model with an AUC of 0.95 on its internal test set can drop to 0.75 elsewhere, and nothing in the internal numbers warns you. Knowing which kind of shift you face tells you what can be corrected, what can be detected, and how to evaluate honestly.

**Builds on:** [[Data Quality]] · [[Train, Validation and Test Sets]] · [[Bayes' Theorem]] · [[Multiple Instance Learning]]<br>**Leads to:** [[Calibration and Uncertainty]] · [[Interpretability]]
{: .nb-path}

## A model that worked at hospital A

Suppose you train a slide-level tumour classifier on 2,000 slides from hospital A, with a patient-level split, and get a test AUC of 0.95. Hospital B scans its slides on a different scanner, its H&E staining comes out more purple, its patients are referred from screening so tumours are rarer and smaller, and its pathologists grade borderline cases slightly differently. Each of these is a different change in the joint distribution of inputs and labels, and they call for different responses. Write $$p(x, y)$$ for the training distribution and $$q(x, y)$$ for the deployment one. Expected risk under deployment is

$$
R_q(f) = \mathbb{E}_{(x, y) \sim q}\big[\ell(f(x), y)\big],
$$

and everything we can measure is an average over $$p$$.

## Three kinds of shift

The joint distribution can be factored two ways, $$p(x, y) = p(x)\, p(y \mid x) = p(y)\, p(x \mid y)$$. Each kind of shift says which factor changes and which stays fixed.

The three main types, what they assume and a pathology example:

| shift | what changes | what stays the same | example at hospital B |
|---|---|---|---|
| covariate | $$p(x)$$ | $$p(y \mid x)$$ | stain colour and scanner optics |
| label (prior) | $$p(y)$$ | $$p(x \mid y)$$ | screening population: tumours rarer |
| concept | $$p(y \mid x)$$ | (nothing in general) | different grading guideline |

Covariate shift says the *meaning* of an input is unchanged: a given tissue pattern is tumour at both hospitals, but the inputs look different or occur with different frequency. Label shift says the classes look the same but their proportions change: a tumour looks like a tumour, there are just fewer of them. Concept shift is the hard case: the labelling rule itself changes, and no amount of unlabelled target data reveals it. Real shifts mix all three, but the idealized types tell you what can be fixed.

## Correcting covariate shift by importance weighting

### The identity

If $$p(y \mid x) = q(y \mid x)$$, the deployment risk can be rewritten as a training-distribution average. Starting from the definition and multiplying and dividing by $$p(x)$$:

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

Weighting is unbiased but can have enormous variance. A standard measure is the **effective sample size** of $$n$$ weighted examples,

$$
n_{\text{eff}} = \frac{\big(\sum_i w_i\big)^2}{\sum_i w_i^2} \approx n\, \frac{\big(\mathbb{E}_p[w]\big)^2}{\mathbb{E}_p[w^2]} = \frac{n}{\mathbb{E}_p[w^2]},
$$

using $$\mathbb{E}_p[w] = \int p\, (q / p) = 1$$. Take a one-dimensional example: $$p = \mathcal{N}(0, 1)$$ and $$q = \mathcal{N}(\mu, 1)$$. The ratio of the two [[Gaussian Distribution|Gaussian]] densities is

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

We never know $$p(x)$$ and $$q(x)$$, and estimating densities of images is hopeless. But their ratio can be estimated by a classifier. Pool $$n_p$$ training inputs (label $$d = 0$$) with $$n_q$$ unlabelled deployment inputs ($$d = 1$$) and train a probabilistic classifier $$c(x) \approx P(d = 1 \mid x)$$. By [[Bayes' Theorem]],

$$
\frac{c(x)}{1 - c(x)} = \frac{n_q\, q(x)}{n_p\, p(x)} \quad\Longrightarrow\quad w(x) = \frac{n_p}{n_q} \cdot \frac{c(x)}{1 - c(x)} .
$$

The classifier must be calibrated for this to work ([[Calibration and Uncertainty]]), and it is usually trained on frozen features of the main model rather than on pixels.

## Correcting label shift

Under label shift, $$p(x \mid y)$$ is fixed and only the class proportions move from $$\pi_p(y)$$ to $$\pi_q(y)$$. If the new proportions are known, the correction is the prior adjustment derived in [[Data Quality]]: multiply each predicted probability by $$\pi_q(y) / \pi_p(y)$$ and renormalize. No retraining is needed.

If they are unknown, they can be estimated from unlabelled deployment data with the model's own confusion matrix (**black-box shift estimation**, Lipton et al., 2018). Because $$p(x \mid y)$$ is fixed, so is the distribution of predictions given the true class, $$C(\hat y \mid y)$$, which you measure on labelled source validation data. The distribution of predictions on the target is then

$$
q(\hat y) = \sum_y C(\hat y \mid y)\, \pi_q(y),
$$

a linear system in the unknown $$\pi_q$$. Binary example: on source validation, the model flags 80% of tumours and 10% of normals. On 1,000 target slides it flags 24%. Solving

$$
0.8\, \pi + 0.1\, (1 - \pi) = 0.24
$$

$$
0.7\, \pi = 0.14 \quad\Longrightarrow\quad \pi = 0.2 .
$$

The naive estimate, "24% flagged so 24% positive", is off because false positives and misses do not cancel. With the source at 50% prevalence, the target weights are $$0.2 / 0.5 = 0.4$$ for positives and $$0.8 / 0.5 = 1.6$$ for negatives.

## Detecting shift

You cannot always correct shift, but you can usually notice it. Detection is a **two-sample test**: are the training inputs and the new inputs drawn from the same distribution?

- **Classifier two-sample test.** Train the domain classifier of the previous section with a held-out split. If it cannot beat an AUC of 0.5 the shift is undetectable with these features; an AUC of 0.99 means the domains are trivially separable. It also tells you *what* changed: look at the inputs it is most confident about.
- **Kernel tests.** The maximum mean discrepancy (MMD) compares mean embeddings of the two samples in a kernel feature space, with a permutation test for a p-value. It works well on low-dimensional summaries such as the model's penultimate-layer features.
- **Monitoring outputs.** In deployment, track the distribution of predicted classes, of confidences, and of simple input statistics (stain colour, tissue area, scanner model). A jump in the fraction of positive predictions is often the first sign.

Detectable shift is not always harmful: a classifier that separates scanners perfectly says nothing about whether the tumour model still works. The only way to know accuracy is with some labelled target data, even a few dozen cases.

## Adapting and generalizing

The tools differ by what you have from the target domain.

### Domain adaptation: unlabelled target data at training time

If unlabelled target inputs are available during training, you can push the model to use features that look the same in both domains. **Domain-adversarial training** (DANN, Ganin and Lempitsky) adds a domain classifier on top of the feature extractor and a *gradient reversal* layer between them: the domain head learns to tell domains apart, while the reversed gradient trains the features to make that impossible. The task head is trained on labelled source data as usual. Feature alignment helps when the shift is purely in appearance; it can hurt under label shift, because forcing the feature distributions to match also forces the class proportions to match.

### Domain generalization: no target data

Often you must ship a model to hospitals you have never seen. **Domain generalization** methods train on several source domains and hope to cover the next one. Many specialized algorithms have been proposed, but a careful benchmark (Gulrajani and Lopez-Paz, "In Search of Lost Domain Generalization") found that plain empirical risk minimization on the pooled sources, with strong augmentation and fair model selection, matched most of them. The reliable levers are boring ones: more diverse training sites, augmentation that simulates the expected variation, and pretrained features that have already seen that variation.

### Test-time adaptation

A third option adapts the model on the deployment batch itself, without labels. The simplest form recomputes [[Initialization and Normalization|batch-normalization]] statistics on target data, so that features are re-centred for the new domain. **TENT** (Wang et al., 2021) goes further and updates only the normalization's scale and shift parameters to minimize the entropy of the model's predictions on the target batch. Both are cheap; both can fail silently when the batch is small or contains one class only, so they need monitoring like everything else.

## Stain and scanner shift in pathology

In H&E histology, haematoxylin stains nuclei blue-purple and eosin stains cytoplasm and stroma pink. Stain concentration, staining time, section thickness and the scanner's optics and colour processing all vary between laboratories, so the same tissue looks different at different sites. This is covariate shift in its purest form, and models trained at one site are known to be sensitive to it.

### Colour deconvolution

Light passing through stained tissue is absorbed according to the Beer-Lambert law. Converting each RGB intensity $$I$$ (with background intensity $$I_0$$) to **optical density** makes the stains add linearly:

$$
\mathrm{OD} = -\log_{10} \frac{I}{I_0} = S\, c,
$$

where $$\mathrm{OD} \in \mathbb{R}^3$$ is the pixel's optical density per colour channel, $$S \in \mathbb{R}^{3 \times 2}$$ holds the two stain vectors (the OD colour of a unit of haematoxylin and of eosin), and $$c \in \mathbb{R}^2$$ the stain concentrations at that pixel. **Colour deconvolution** (Ruifrok and Johnston) inverts this to get per-pixel stain concentrations.

### Stain normalization

**Macenko normalization** estimates a slide's own stain vectors: take the OD of tissue pixels (dropping near-white background), project onto the plane of the top two singular vectors (see [[Singular Value Decomposition]]), and take the robust extreme angles in that plane as the haematoxylin and eosin directions. Each pixel's concentrations are then recomputed and re-rendered with a reference slide's stain vectors and concentration scale. **Reinhard normalization** is cruder: match the per-channel mean and standard deviation of the image to a reference in a perceptual colour space. Normalization reduces colour variation but can introduce artefacts, depends on the reference chosen, and adds a preprocessing step that must run identically at deployment.

### Stain augmentation

The alternative is to make the model insensitive rather than the images uniform. **Stain augmentation** perturbs concentrations in the deconvolved space during training, for example scaling and shifting each stain channel by random factors such as $$c_k \leftarrow \alpha_k c_k + \beta_k$$ with $$\alpha_k$$ near 1 and $$\beta_k$$ near 0, then converting back to RGB; simpler variants jitter hue, saturation and brightness. A systematic comparison on multi-centre data (Tellez et al., 2019) found stain-colour augmentation to be the most important ingredient for generalizing to unseen centres. Today, tile encoders pretrained with [[Self-Supervised Learning|self-supervised learning]] on very large multi-site slide collections already see a wide range of stains, which is one reason their features transfer better than ImageNet features.

## Evaluating across sites

The honest question is how the model will do at a site it has not seen. The evaluation should answer that directly:

- **Hold out whole sites.** Leave-one-site-out cross-validation: train on all sites but one, test on that one, repeat. Report each site's metric, not only the mean, and the worst site.
- **External validation.** Test once on a cohort from an institution that contributed nothing to training or model selection. The gap between internal and external performance is the number reviewers care most about.
- **Check for site-label confounding.** If the label rate differs strongly between sites, the model can learn the site; compare per-site AUCs and test whether the site can be predicted from the model's features ([[Data Quality]] on shortcuts).
- **Re-check calibration and thresholds per site.** Under shift, accuracy often degrades gracefully while calibration degrades badly, and a threshold tuned at one site gives a different sensitivity at another ([[Calibration and Uncertainty]]).

The **WILDS** benchmark collects real shifts of this kind; its Camelyon17-WILDS task is exactly tumour detection in lymph-node patches with hospitals as domains, and the out-of-distribution accuracy there is well below the in-distribution accuracy for standard training.

## Learn more

- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): book 2, the chapter on distribution shift (covariate, label and concept shift, detection and adaptation).
- Koh et al., [WILDS: A Benchmark of in-the-Wild Distribution Shifts](https://arxiv.org/abs/2012.07421): real-world shifts across hospitals, cameras and time, including Camelyon17-WILDS.
- Lipton, Wang and Smola, [Detecting and Correcting for Label Shift with Black Box Predictors](https://arxiv.org/abs/1802.03916).
- Ganin and Lempitsky, [Unsupervised Domain Adaptation by Backpropagation](https://arxiv.org/abs/1409.7495): gradient reversal and domain-adversarial training.
- Gulrajani and Lopez-Paz, [In Search of Lost Domain Generalization](https://arxiv.org/abs/2007.01434): why ERM is a strong baseline when model selection is done fairly.
- Wang et al., [Tent: Fully Test-time Adaptation by Entropy Minimization](https://arxiv.org/abs/2006.10726).
- Tellez et al., "Quantifying the effects of data augmentation and stain color normalization in convolutional neural networks for computational pathology" (Medical Image Analysis, 2019).
