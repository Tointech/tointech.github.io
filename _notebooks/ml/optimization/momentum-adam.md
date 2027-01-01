---
title: Momentum and Adam
updated: 2027-01-01
order: 4
tags: [optimization]
aliases: [Adam, Momentum]
---

> **Why it matters.** Plain [[SGD]] zig-zags across narrow valleys and crawls along flat ones, and a single learning rate cannot suit parameters whose gradients differ by orders of magnitude. Momentum fixes the first problem by averaging past gradients; Adam adds a per-parameter step size. AdamW, Adam with decoupled weight decay, is the default optimizer for training a [[Transformer]].

**Builds on:** [[Gradient Descent]] · [[Stochastic Gradient Descent]] · [[Expectation and Variance]]<br>**Leads to:** [[Neural Networks]] · [[Transformer]]
{: .nb-path}

## One step size in a narrow valley

Recall the elongated bowl from [[Gradient Descent]], $$L(x, y) = \tfrac12 (x^2 + 10 y^2)$$, with curvature 1 along $$x$$ and 10 along $$y$$. Gradient descent multiplies the error along each direction by $$1 - \eta\lambda$$ per step, where $$\lambda$$ is that direction's curvature. This makes the bowl slow:

1. The steep direction limits the step. To stay stable it needs $$\eta < 2/10$$.
2. The shallow direction has to use the same $$\eta$$. Even at the limit, its error is still multiplied by $$1 - 0.2 = 0.8$$ at every step.
3. In practice $$\eta$$ is smaller, to avoid zig-zag. At $$\eta = 0.03$$ the factor is 0.97, and after 20 steps more than half of the error is still there ($$0.97^{20} \approx 0.54$$).

The gap between the curvatures, the condition number $$\kappa = \lambda_{\max}/\lambda_{\min}$$, sets the cost: about $$\kappa$$ steps to shrink the error by a factor $$e \approx 2.7$$ ([[Convexity]]).

Real losses are far worse. $$\kappa$$ can be in the thousands, and the gradients of different parameters can have wildly different sizes. In a language model, an embedding row (the numbers that stand for one word) may be used once per batch, while the gain of a normalization layer (one scaling factor) is used at every position ([[Initialization and Normalization]]). Two ideas help, and Adam combines them.

- Use the **history** of gradients: directions where the gradient keeps pointing the same way deserve bigger steps, directions where it flips sign deserve smaller ones. That is momentum.
- Use a **per-coordinate scale**: divide each parameter's step by the typical size of its own gradients. That is RMSProp.

## Momentum

Keep a velocity $$v$$, a running sum of past gradients, and step along it:

$$
v_{t} = \beta\, v_{t-1} + g_t, \qquad \theta_{t} = \theta_{t-1} - \eta\, v_{t} ,
$$

with $$g_t = \nabla L(\theta_{t-1})$$ (or a mini-batch estimate), $$v_0 = 0$$, learning rate $$\eta$$ and momentum coefficient $$\beta \in [0, 1)$$, typically $$0.9$$. The picture is a heavy ball rolling in the loss landscape: the gradient is a force, $$\beta$$ is one minus the friction. With $$\beta = 0$$ this is plain gradient descent.

### Consistent gradients add up, oscillating ones cancel

Unroll the recursion:

$$
v_t = g_t + \beta\, g_{t-1} + \beta^2 g_{t-2} + \dots = \sum_{k=0}^{t-1} \beta^k\, g_{t-k} .
$$

The velocity is a weighted sum of all past gradients, with weights decaying geometrically. Two cases show what that does.

- **A constant gradient** $$g$$ (a long gentle slope). The sum approaches $$g\,(1 + \beta + \beta^2 + \dots) = g/(1 - \beta)$$. With $$\beta = 0.9$$ the step becomes **10 times** larger than plain gradient descent would take. Flat, consistent directions speed up.
- **An alternating gradient** $$+g, -g, +g, \dots$$ (bouncing across a valley). The sum approaches $$g\,(1 - \beta + \beta^2 - \dots) = g/(1 + \beta)$$, about $$0.53\,g$$ for $$\beta = 0.9$$. Oscillating directions are damped.

In the narrow valley this is exactly what is needed: the shallow $$x$$ direction gets a consistent push and accelerates, while the $$y$$ direction, whose gradient flips sign as the iterate crosses the valley, is calmed.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.03,"momentum":0.7,"steps":40}'></div>
<figcaption>Try it: the elongated bowl L = ½(x² + 10y²) from [[Gradient Descent]], with η = 0.03 and 40 steps. With momentum β = 0.7 the loss ends near 5·10⁻⁶; set β to 0 and plain gradient descent is still at 0.7, crawling along the shallow x-direction. Push β to 0.9 and the path overshoots and spirals, ending at 0.3: too much momentum. Momentum also tolerates larger steps: heavy-ball is stable up to η = 2(1 + β)/10, which is 0.34 for β = 0.7, against 0.2 for plain gradient descent.</figcaption>
</figure>

### How much momentum helps

Momentum helps most when the valley is narrow. With the best settings, the number of steps grows with $$\sqrt\kappa$$ instead of $$\kappa$$. For $$\kappa = 100$$:

| Method | Error factor per step | Steps to cut the error by $$10^6$$ |
|---|---|---|
| best plain gradient descent | 0.980 | 691 |
| best momentum | 0.818 | 69 |

These step counts use the long-run rates alone. An actual run with momentum from rest takes about 90 steps, because the first steps are slower.

**Where these rates come from.** On a quadratic, the analysis can be done exactly (Polyak's heavy-ball method). Along an eigen-direction with curvature $$\lambda$$, the pair (error now, error before) evolves by a fixed $$2 \times 2$$ matrix, and the method converges when the eigenvalues of this matrix are smaller than 1 in size. That gives the stability range quoted in the widget caption, $$\eta < 2(1 + \beta)/\lambda_{\max}$$: momentum tolerates larger steps. The best choices are

$$
\eta = \frac{4}{\big(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\big)^2}, \qquad \beta = \left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^2 .
$$

With them the error shrinks in the long run by a factor $$(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$$ per step in every direction, against $$(\kappa - 1)/(\kappa + 1)$$ for the best plain gradient descent.

For $$\kappa = 100$$ the optimal $$\beta$$ is $$0.67$$. With noisy mini-batch gradients the theory is less clean, and $$0.9$$ is the standard default.

### Nesterov momentum

A small change evaluates the gradient where the ball is about to be rather than where it is:

$$
v_t = \beta\, v_{t-1} + \nabla L\big(\theta_{t-1} - \eta\beta\, v_{t-1}\big), \qquad \theta_t = \theta_{t-1} - \eta\, v_t .
$$

If momentum is about to carry the iterate past the valley floor, the look-ahead gradient already points back and brakes earlier. For smooth convex functions Nesterov's method achieves the optimal rate among first-order methods; in deep learning the difference from heavy-ball momentum is usually small.

**A note on conventions.** Many papers write momentum as an average, $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. That is the same method with the velocity scaled by $$1 - \beta$$, so the learning rate must be $$1/(1 - \beta)$$ times larger (10× for $$\beta = 0.9$$) to match. PyTorch's SGD uses the sum form above.

## RMSProp

Momentum still uses one learning rate for all parameters. But on the bowl the gradient along $$y$$ is $$10y$$ and along $$x$$ it is $$x$$: each coordinate's gradient carries its own curvature as a scale. Divide it out. Keep a running average of the **squared** gradient of each coordinate, and divide by its square root:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon} ,
$$

where squares, roots and division are elementwise, $$\rho$$ is around 0.9 to 0.99, and $$\epsilon$$ (e.g. $$10^{-8}$$) avoids division by zero. $$\sqrt{s_t}$$ is the root-mean-square (RMS) of recent gradients, hence the name.

What this does: a coordinate whose gradients are consistently large gets its steps shrunk; one whose gradients are tiny gets them enlarged. The ratio $$g_t/\sqrt{s_t}$$ is of order 1 for every coordinate, so all parameters move by roughly $$\eta$$ per step. Its predecessor **Adagrad** divided by the square root of the *sum* of all past squared gradients, which keeps shrinking the steps; this suits sparse convex problems but stalls long deep-learning runs, which RMSProp's exponential forgetting avoids.

The cost of this rescaling: dividing by a per-coordinate magnitude is a crude diagonal approximation of dividing by curvature ([[Taylor Series]]). It handles coordinates with different scales, but not a valley that is narrow along a diagonal direction, which mixes coordinates.

## Adam

Adam combines the two ideas. For every parameter it keeps two running averages:

- $$m_t$$, the average of recent gradients (the first moment). It says which way the gradient has been pointing, as in momentum.
- $$v_t$$, the average of recent squared gradients (the second moment). Its square root says how large the gradient usually is, as in RMSProp. This $$v$$ is not the velocity of the momentum section.

In symbols,

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 ,
$$

Both averages start at zero, so at first they are too small. Adam corrects this by dividing (explained [below](#why-bias-correction)):

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t} ,
$$

Then each parameter steps along its average gradient, divided by the usual size of its gradient:

$$
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} .
$$

The defaults from the paper are $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$, $$\epsilon = 10^{-8}$$. $$\hat m_t$$ estimates the mean gradient $$\mathbb{E}[g]$$ and $$\hat v_t$$ the mean squared gradient $$\mathbb{E}[g^2]$$ ([[Expectation and Variance]]), each over roughly the last $$1/(1 - \beta)$$ steps: 10 steps for $$\beta_1$$, 1000 for $$\beta_2$$.

### Why bias correction

Both averages start at 0, so early on they are too small. If the gradient were constant, $$g_t = g$$, then

$$
m_t = (1 - \beta_1)\big(g + \beta_1 g + \dots + \beta_1^{t-1} g\big) = (1 - \beta_1^t)\, g .
$$

The same holds in expectation for stationary random gradients. Dividing by $$1 - \beta_1^t$$ removes exactly this shrinkage. It matters most for $$v$$: with $$\beta_2 = 0.999$$, after 10 steps $$1 - \beta_2^{10} \approx 0.01$$, so the uncorrected $$v_t$$ is 100 times too small and the step $$\hat m/\sqrt{v}$$ about 10 times too large. As $$t$$ grows the corrections tend to 1 and disappear.

### What the update means

Ignore $$\epsilon$$. The step for each coordinate is $$\eta$$ times

$$
\frac{\hat m_t}{\sqrt{\hat v_t}} \approx \frac{\mathbb{E}[g]}{\sqrt{\mathbb{E}[g^2]}} .
$$

Two examples show what this ratio does:

| Gradients over four steps | $$\mathbb{E}[g]$$ | $$\mathbb{E}[g^2]$$ | Ratio |
|---|---|---|---|
| 1, 1, 1, 1 | 1 | 1 | 1 |
| 3, −1, 3, −1 | 1 | 5 | 0.45 |

Both have the same average gradient. The second keeps changing direction, so its parameter takes steps less than half as long.

In general, $$\mathbb{E}[g^2] = (\mathbb{E}[g])^2 + \mathrm{Var}[g]$$, so this ratio has magnitude at most about 1, and it is near 1 only when the gradient is consistent across steps (mean large compared with the noise). When the gradient is mostly noise, the mean is small relative to the RMS and the step shrinks. So:

- each parameter moves at most about $$\eta$$ per step, so $$\eta$$ is a step length in **parameter units**, not a multiplier of the gradient;
- the update is **invariant to rescaling the loss**: multiply $$L$$ by 100 and $$m$$ grows 100-fold, $$\sqrt v$$ too, and the step is unchanged;
- noisy coordinates are automatically damped, a signal-to-noise ratio built into the step.

Figure 1 shows the consequence on the bowl. Because every coordinate moves by about $$\eta$$, Adam's first steps head diagonally, at the same speed in $$x$$ and $$y$$, rather than straight down the steep side. It reaches the bottom region quickly, but then, with a fixed $$\eta$$, it keeps taking steps of order $$\eta$$ and circles around the minimum. That is why Adam is usually run with a learning-rate schedule that decays $$\eta$$ ([[Stochastic Gradient Descent]]).

<figure class="nb-fig">
<svg viewBox="0 0 560 260" width="560" role="img" aria-label="Paths of gradient descent, momentum and Adam on the elongated bowl one half of x squared plus 10 y squared, 40 steps each">
<path class="grid" d="M287.8,163.5 L287.6,161.9 L286.8,160.3 L285.5,158.8 L283.7,157.3 L281.4,155.9 L278.7,154.6 L275.5,153.4 L272.0,152.2 L268.1,151.2 L263.9,150.4 L259.5,149.7 L254.8,149.1 L249.9,148.7 L245.0,148.4 L240.0,148.4 L235.0,148.4 L230.1,148.7 L225.2,149.1 L220.5,149.7 L216.1,150.4 L211.9,151.2 L208.0,152.2 L204.5,153.4 L201.3,154.6 L198.6,155.9 L196.3,157.3 L194.5,158.8 L193.2,160.3 L192.4,161.9 L192.2,163.5 L192.4,165.1 L193.2,166.6 L194.5,168.2 L196.3,169.6 L198.6,171.0 L201.3,172.4 L204.5,173.6 L208.0,174.7 L211.9,175.7 L216.1,176.6 L220.5,177.3 L225.2,177.9 L230.1,178.3 L235.0,178.5 L240.0,178.6 L245.0,178.5 L249.9,178.3 L254.8,177.9 L259.5,177.3 L263.9,176.6 L268.1,175.7 L272.0,174.7 L275.5,173.6 L278.7,172.4 L281.4,171.0 L283.7,169.6 L285.5,168.2 L286.8,166.6 L287.6,165.1 L287.8,163.5 Z"/>
<path class="grid" d="M335.7,163.5 L335.1,160.3 L333.6,157.2 L331.0,154.1 L327.4,151.2 L322.8,148.4 L317.4,145.7 L311.1,143.2 L304.0,141.0 L296.2,139.0 L287.8,137.3 L278.9,135.8 L269.6,134.7 L259.9,133.9 L250.0,133.4 L240.0,133.2 L230.0,133.4 L220.1,133.9 L210.4,134.7 L201.1,135.8 L192.2,137.3 L183.8,139.0 L176.0,141.0 L168.9,143.2 L162.6,145.7 L157.2,148.4 L152.6,151.2 L149.0,154.1 L146.4,157.2 L144.9,160.3 L144.3,163.5 L144.9,166.6 L146.4,169.8 L149.0,172.8 L152.6,175.8 L157.2,178.6 L162.6,181.3 L168.9,183.7 L176.0,186.0 L183.8,187.9 L192.2,189.7 L201.1,191.1 L210.4,192.2 L220.1,193.1 L230.0,193.6 L240.0,193.7 L250.0,193.6 L259.9,193.1 L269.6,192.2 L278.9,191.1 L287.8,189.7 L296.2,187.9 L304.0,186.0 L311.1,183.7 L317.4,181.3 L322.8,178.6 L327.4,175.8 L331.0,172.8 L333.6,169.8 L335.1,166.6 L335.7,163.5 Z"/>
<path class="grid" d="M391.2,163.5 L390.4,158.5 L387.9,153.5 L383.8,148.7 L378.2,144.0 L371.0,139.6 L362.4,135.4 L352.4,131.5 L341.2,127.9 L328.9,124.8 L315.6,122.1 L301.5,119.8 L286.7,118.0 L271.4,116.7 L255.8,115.9 L240.0,115.7 L224.2,115.9 L208.6,116.7 L193.3,118.0 L178.5,119.8 L164.4,122.1 L151.1,124.8 L138.8,127.9 L127.6,131.5 L117.6,135.4 L109.0,139.6 L101.8,144.0 L96.2,148.7 L92.1,153.5 L89.6,158.5 L88.8,163.5 L89.6,168.5 L92.1,173.4 L96.2,178.3 L101.8,182.9 L109.0,187.4 L117.6,191.6 L127.6,195.5 L138.8,199.0 L151.1,202.2 L164.4,204.9 L178.5,207.2 L193.3,209.0 L208.6,210.3 L224.2,211.0 L240.0,211.3 L255.8,211.0 L271.4,210.3 L286.7,209.0 L301.5,207.2 L315.6,204.9 L328.9,202.2 L341.2,199.0 L352.4,195.5 L362.4,191.6 L371.0,187.4 L378.2,182.9 L383.8,178.3 L387.9,173.4 L390.4,168.5 L391.2,163.5 Z"/>
<path class="grid" d="M453.9,163.5 L452.7,156.4 L449.2,149.4 L443.4,142.6 L435.4,136.0 L425.2,129.7 L413.0,123.7 L398.9,118.2 L383.1,113.2 L365.7,108.8 L346.9,104.9 L327.0,101.7 L306.1,99.2 L284.5,97.3 L262.4,96.2 L240.0,95.8 L217.6,96.2 L195.5,97.3 L173.9,99.2 L153.0,101.7 L133.1,104.9 L114.3,108.8 L96.9,113.2 L81.1,118.2 L67.0,123.7 L54.8,129.7 L44.6,136.0 L36.6,142.6 L30.8,149.4 L27.3,156.4 L26.1,163.5 L27.3,170.5 L30.8,177.5 L36.6,184.4 L44.6,191.0 L54.8,197.3 L67.0,203.2 L81.1,208.7 L96.9,213.7 L114.3,218.2 L133.1,222.1 L153.0,225.3 L173.9,227.8 L195.5,229.6 L217.6,230.7 L240.0,231.1 L262.4,230.7 L284.5,229.6 L306.1,227.8 L327.0,225.3 L346.9,222.1 L365.7,218.2 L383.1,213.7 L398.9,208.7 L413.0,203.2 L425.2,197.3 L435.4,191.0 L443.4,184.4 L449.2,177.5 L452.7,170.5 L453.9,163.5 Z"/>
<path class="grid" d="M542.5,163.5 L540.8,153.5 L535.9,143.6 L527.7,133.9 L516.3,124.6 L502.0,115.7 L484.7,107.3 L464.8,99.5 L442.4,92.4 L417.8,86.1 L391.2,80.6 L363.0,76.1 L333.5,72.5 L302.9,69.9 L271.6,68.4 L240.0,67.8 L208.4,68.4 L177.1,69.9 L146.5,72.5 L117.0,76.1 L88.8,80.6 L62.2,86.1 L37.6,92.4 L15.2,99.5 L-4.7,107.3 L-22.0,115.7 L-36.3,124.6 L-47.7,133.9 L-55.9,143.6 L-60.8,153.5 L-62.5,163.5 L-60.8,173.5 L-55.9,183.4 L-47.7,193.0 L-36.3,202.4 L-22.0,211.3 L-4.7,219.7 L15.2,227.5 L37.6,234.6 L62.2,240.9 L88.8,246.3 L117.0,250.9 L146.5,254.4 L177.1,257.0 L208.4,258.6 L240.0,259.1 L271.6,258.6 L302.9,257.0 L333.5,254.4 L363.0,250.9 L391.2,246.3 L417.8,240.9 L442.4,234.6 L464.8,227.5 L484.7,219.7 L502.0,211.3 L516.3,202.4 L527.7,193.0 L535.9,183.4 L540.8,173.5 L542.5,163.5 Z"/>
<path class="c1 thick" d="M48.7,43.9 L54.4,79.8 L60.0,104.9 L65.4,122.5 L70.6,134.8 L75.7,143.4 L80.6,149.4 L85.4,153.6 L90.1,156.6 L94.6,158.7 L98.9,160.1 L103.2,161.1 L107.3,161.8 L111.2,162.3 L115.1,162.7 L118.9,162.9 L122.5,163.1 L126.0,163.2 L129.4,163.3 L132.8,163.3 L136.0,163.4 L139.1,163.4 L142.1,163.4 L145.1,163.4 L147.9,163.5 L150.7,163.5 L153.3,163.5 L155.9,163.5 L158.5,163.5 L160.9,163.5 L163.3,163.5 L165.6,163.5 L167.8,163.5 L170.0,163.5 L172.1,163.5 L174.1,163.5 L176.1,163.5 L178.0,163.5 L179.9,163.5 L181.7,163.5 L183.4,163.5"/>
<path class="c3 thick" d="M48.7,43.9 L54.4,79.8 L64.0,130.0 L76.0,175.2 L89.3,203.3 L103.2,211.1 L117.0,202.2 L130.3,184.4 L142.9,165.6 L154.7,151.9 L165.5,145.7 L175.3,146.7 L184.1,152.5 L191.9,159.8 L198.8,166.0 L204.9,169.6 L210.2,170.3 L214.8,168.7 L218.8,166.0 L222.2,163.4 L225.2,161.6 L227.7,160.9 L229.8,161.2 L231.6,162.1 L233.1,163.1 L234.3,164.0 L235.4,164.4 L236.3,164.4 L237.0,164.2 L237.6,163.8 L238.1,163.4 L238.5,163.2 L238.8,163.1 L239.1,163.2 L239.3,163.3 L239.5,163.4 L239.6,163.6 L239.7,163.6 L239.8,163.6 L239.8,163.6 L239.9,163.5"/>
<path class="c2 thick" d="M48.7,43.9 L63.0,58.3 L77.4,72.5 L91.6,86.7 L105.7,100.6 L119.7,114.1 L133.5,127.2 L147.0,139.7 L160.3,151.4 L173.1,162.2 L185.6,171.9 L197.5,180.3 L208.9,187.2 L219.6,192.8 L229.6,196.8 L238.9,199.3 L247.2,200.5 L254.7,200.5 L261.3,199.2 L266.9,197.1 L271.5,194.1 L275.1,190.5 L277.8,186.3 L279.6,181.9 L280.6,177.3 L280.7,172.6 L280.1,168.1 L278.8,163.9 L277.0,160.0 L274.7,156.6 L271.9,153.7 L268.8,151.4 L265.4,149.7 L261.9,148.6 L258.2,148.2 L254.6,148.4 L251.0,149.0 L247.4,150.2 L244.1,151.7 L241.0,153.5 L238.1,155.5"/>
<circle class="fm" cx="48.7" cy="43.9" r="6"/><text class="t" x="34.7" y="33.9">start</text>
<circle class="f2" cx="240.0" cy="163.5" r="3"/>
<line class="c1 thick" x1="306" y1="28" x2="330" y2="28"/><text class="t" x="336" y="32">gradient descent, η = 0.03</text>
<line class="c3 thick" x1="306" y1="46" x2="330" y2="46"/><text class="t" x="336" y="50">momentum, η = 0.03, β = 0.7</text>
<line class="c2 thick" x1="306" y1="64" x2="330" y2="64"/><text class="t" x="336" y="68">Adam, η = 0.3</text>
</svg>
<figcaption>Figure 1. Forty steps of three optimizers on L = ½(x² + 10y²) from (−4, 2.5). Gradient descent (blue) drops down the steep y-direction first and then crawls along x, ending at loss 0.70. Momentum (green) overshoots in y but speeds along x and ends near 5·10⁻⁶. Adam (orange) moves both coordinates at about the same rate, so it heads diagonally; with a constant η = 0.3 it then circles the minimum and ends at loss 0.14.</figcaption>
</figure>

The bowl is a toy. Figure 2 runs the same three optimizers on a real problem that is badly conditioned only because of its measurement units: logistic regression on penguin measurements recorded in millimetres and grams.

<figure class="nb-fig">
<img src="/assets/img/notebook/momentum-adam-penguins.png" alt="Three panels for logistic regression predicting penguin sex from bill length, bill depth, flipper length and body mass, full-batch, from zero weights. a: loss gap on a log scale over 2000 steps with the raw features; gradient descent (blue) and momentum (green) flatten out near the starting gap of about 0.45 after a brief initial drop, while Adam (orange) keeps falling to about 0.12 with small spikes. b: the same with standardized features over 300 steps; all three fall by many orders of magnitude, momentum fastest, then gradient descent, then Adam. c: loss gap after 2000 steps against learning rate from 10 to the minus 9 to 1, raw features; gradient descent and momentum barely improve below about 3 times 10 to the minus 7 and blow up just above it, while Adam improves over a wide range of learning rates up to 10 to the minus 2, with its best value near 3 times 10 to the minus 3." loading="lazy">
<figcaption>Figure 2. Three optimizers on a real problem, each with its best learning rate: predicting the sex of 333 penguins from four measurements. (a) Features in their raw units, some in thousands and some in tens: gradient descent and momentum barely move, Adam gets much further but does not converge. (b) After standardizing the features all three converge, momentum first (45 steps). (c) With raw features only Adam has a wide range of usable learning rates. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Two steps of Adam by hand

Minimize $$L(w) = (w - 3)^2$$ from $$w_0 = 0$$ with $$\eta = 0.1$$, $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$. The gradient is $$L'(w) = 2(w - 3)$$.

**Step 1.**

1. Gradient: $$g_1 = 2(0 - 3) = -6$$.
2. Moments: $$m_1 = 0.1 \cdot (-6) = -0.6$$; $$v_1 = 0.001 \cdot 36 = 0.036$$.
3. Bias correction: $$\hat m_1 = -0.6/0.1 = -6$$; $$\hat v_1 = 0.036/0.001 = 36$$.
4. Step: $$\eta\, \hat m_1/\sqrt{\hat v_1} = 0.1 \cdot (-6)/6 = -0.1$$, so $$w_1 = 0.1$$.

The first step is exactly $$\eta$$ times the sign of the gradient: $$\hat m_1/\sqrt{\hat v_1} = g_1/\lvert g_1 \rvert$$. Without bias correction it would be $$0.1 \cdot 0.6/\sqrt{0.036} = 0.316$$, more than three times larger, and the more so the larger $$\beta_2$$ is.

**Step 2.**

1. Gradient: $$g_2 = 2(0.1 - 3) = -5.8$$.
2. Moments: $$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$$; $$v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$$.
3. Bias correction: $$\hat m_2 = -1.12/(1 - 0.81) = -5.895$$; $$\hat v_2 = 0.069604/(1 - 0.998001) = 34.82$$, so $$\sqrt{\hat v_2} = 5.901$$.
4. Step: $$0.1 \cdot (-5.895)/5.901 = -0.0999$$, so $$w_2 = 0.1999$$.

Now redo it for $$L(w) = 100(w - 3)^2$$: every gradient is 100 times larger ($$g_1 = -600$$), $$m$$ grows 100-fold and $$\sqrt{v}$$ too, and the iterates are exactly the same, $$0.1$$ then $$0.1999$$. Gradient descent with $$\eta = 0.1$$ would instead jump to $$w_1 = 0.6$$ on the first loss and to $$w_1 = 60$$ on the second. Adam is insensitive to the scale of the gradient; the price is that it moves only about $$\eta$$ per step even when far from the minimum (here it needs about 40 steps to first reach $$w = 3$$, and then overshoots).

## AdamW

[[Regularization|L2 regularization]] adds $$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ to the loss, which adds $$\lambda\theta$$ to the gradient. For plain SGD that is the same as **weight decay**, shrinking the weights by a constant factor each step:

$$
\theta_t = \theta_{t-1} - \eta\,(g_t + \lambda\theta_{t-1}) = (1 - \eta\lambda)\,\theta_{t-1} - \eta\, g_t .
$$

Under Adam the two are no longer the same. If $$\lambda\theta$$ is added to the gradient, it goes into $$m$$ and $$v$$ and is divided by $$\sqrt{\hat v}$$ like everything else. A parameter with large gradients has a large $$\sqrt{\hat v}$$, so its decay is divided down and it is barely regularized; a parameter with tiny gradients is decayed strongly. The regularization strength ends up depending on gradient statistics, which is not what anyone intended.

**AdamW** (Loshchilov and Hutter, "Decoupled Weight Decay Regularization") applies the decay directly to the weights, outside the adaptive scaling:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1}\right) ,
$$

with $$m$$ and $$v$$ computed from the loss gradient alone. Every weight now shrinks by the same factor $$1 - \eta\lambda$$ per step. Empirically this generalizes better and makes the learning rate and the decay easier to tune separately; it is the standard optimizer for Transformers and for most large-scale training, although several of the largest recent language models use [Muon](#muon) for their weight matrices.

## Muon

Adam treats a weight matrix as a list of separate numbers, so it cannot fix a valley that is narrow along a diagonal direction (see [RMSProp](#rmsprop)). **Muon** ([Jordan et al., 2024](https://kellerjordan.github.io/posts/muon/)) rescales the whole matrix at once:

1. Keep the momentum of the gradient, as a matrix $$M$$.
2. Take its SVD, $$M = U \Sigma V^\top$$ ([[Singular Value Decomposition]]). $$U$$ and $$V$$ hold the directions in which $$M$$ acts, and the singular values in $$\Sigma$$ say how strongly it acts along each one.
3. Drop $$\Sigma$$ and step:

$$
W_t = W_{t-1} - \eta\, U V^\top .
$$

Dropping $$\Sigma$$ sets every singular value to 1. The directions stay, and the step is equally strong along all of them.

**By hand.** Tilt the bowl. Give every column $$w$$ of a $$2 \times 2$$ matrix $$W$$ the loss $$\tfrac12 w^\top A w$$ with

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

The curvature is 3 along $$(1, 1)/\sqrt2$$ and 1 along $$(1, -1)/\sqrt2$$, both diagonal directions. The gradient is $$AW$$ and the minimum is $$W = 0$$. Start at $$W_0 = I$$, where the gradient is $$A$$ itself.

- Gradient descent steps along $$A$$: three times as far in the steep direction as in the shallow one.
- Adam's first step is $$\eta$$ times the sign of each entry, here a matrix of ones. Its singular values are 2 and 0, so the shallow direction gets no step at all.
- Muon's first step has $$UV^\top = I$$, so $$W_1 = (1 - \eta)\, I$$: from this start it heads straight for the minimum.

**Avoiding the SVD.** An SVD at every step would be slow on a GPU, so Muon approximates $$UV^\top$$ using matrix products only, with the **Newton–Schulz iteration**. Scale $$M$$ so that its singular values are at most 1, then repeat $$X \leftarrow \tfrac32 X - \tfrac12 X X^\top X$$. Each pass keeps $$U$$ and $$V$$ and maps every singular value $$s$$ to $$\tfrac32 s - \tfrac12 s^3$$, which pushes it towards 1: 0.5 becomes 0.688, then 0.869, 0.975 and 0.999. Muon uses a tuned fifth-degree version and stops after about five passes, with singular values only roughly equal to 1. It stores one extra matrix per weight matrix, where Adam stores two.

**Related optimizers.** Shampoo ([Gupta et al., 2018](https://arxiv.org/abs/1802.09568)) and SOAP ([Vyas et al., 2024](https://arxiv.org/abs/2409.11321)) also rescale the whole matrix. They accumulate $$GG^\top$$ and $$G^\top G$$ over the steps, where $$G$$ is the gradient matrix: a matrix version of Adam's $$v$$. Muon keeps only the momentum.

**Where it is used.** Muon is meant for the weight matrices of hidden layers. Embeddings, the output layer, biases and normalization gains usually stay with AdamW, so one training run uses both. By the end of 2026, several of the largest open language models had been pretrained with Muon or a close variant: Kimi K2 and GLM-4.5 in 2025, GLM-5 and DeepSeek-V4 in 2026. Others stay with AdamW, for example Nemotron 3 Super (2026).

**How much it saves** is less settled. The study that scaled it up, by adding AdamW-style weight decay and rescaling each update ([Liu et al., 2025](https://arxiv.org/abs/2502.16982)), reports about twice the compute efficiency of AdamW. A comparison that tuned every optimizer ([Wen et al., 2025](https://arxiv.org/abs/2509.02046)) finds a speedup of 1.4 times at 0.1 billion parameters and only 1.1 times at 1.2 billion.

## Adam in practice

- **LLM settings.** Large language model pretraining commonly uses AdamW with $$\beta_1 = 0.9$$ and $$\beta_2 = 0.95$$ rather than 0.999; GPT-3, for example, used $$\beta_2 = 0.95$$ and weight decay 0.1. A shorter memory for $$v$$ lets the step size react faster when gradient magnitudes change suddenly, which helps against loss spikes.
- **Warmup.** In the first steps $$\hat v$$ is estimated from very few gradients, and large early updates can destabilize training. A learning-rate warmup over the first few hundred or thousand steps, followed by cosine or linear decay, is standard ([[Stochastic Gradient Descent]]).
- **What not to decay.** Weight decay is usually not applied to biases and normalization gains, which have no reason to be pulled toward zero.
- **ε matters at low precision.** $$\epsilon$$ sets a floor on the denominator. If gradients are tiny, as can happen in [[Mixed-Precision Training|mixed precision]], $$\epsilon = 10^{-8}$$ can dominate $$\sqrt{\hat v}$$ and silently turn Adam into SGD for those parameters; some codebases tune it.
- **Memory.** Adam stores two extra numbers per parameter. With mixed-precision training the usual accounting is 16 bytes per parameter: 2 for bf16 weights, 2 for bf16 gradients, and 12 for the fp32 master weights, $$m$$ and $$v$$. For a 7-billion-parameter model that is 112 GB before any activations, which is why optimizer state is the first thing sharded across GPUs ([[Data Parallelism|ZeRO]]; [[FLOPs and Memory of a Transformer]]).
- **SGD still has a place.** For convolutional networks such as ResNets, well-tuned SGD with momentum often matches or beats Adam on test accuracy. Vision Transformers are different: in the ablation of the DeiT paper ([Touvron et al., 2020](https://arxiv.org/abs/2012.12877)), one trained from scratch on ImageNet reaches 81.8% top-1 accuracy with AdamW and 74.5% with SGD. Adam's advantage is robustness: it works across very different layers (embeddings, attention, normalization) with one learning rate, which is why it dominates for Transformers.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With momentum $$\beta = 0.5$$ and a constant gradient $$g = 2$$, compute the velocity for the first three steps. What does it approach, and how far has the parameter moved after three steps with $$\eta = 0.1$$?</summary>

$$v_1 = 2$$, $$v_2 = 0.5 \times 2 + 2 = 3$$, $$v_3 = 0.5 \times 3 + 2 = 3.5$$, approaching $$g/(1 - \beta) = 4$$. The parameter has moved $$0.1 \times (2 + 3 + 3.5) = 0.85$$, against $$0.6$$ for plain gradient descent.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On Adam's first step, a parameter's gradient is $$0.002$$ and $$\eta = 0.01$$. How far does it move, and how far would it move without bias correction (with $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$)?</summary>

With bias correction $$\hat m_1 = g_1$$ and $$\sqrt{\hat v_1} = \lvert g_1 \rvert$$, so the step is exactly $$\eta = 0.01$$, whatever the size of $$g_1$$. Without it, the ratio is $$0.1\,g_1 / \sqrt{0.001\, g_1^2} = 0.1/0.0316 \approx 3.16$$, a step of about $$0.032$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Using the usual 16-bytes-per-parameter accounting for mixed-precision AdamW, how much memory do the weights, gradients and optimizer state of a 13-billion-parameter model need?</summary>

$$13 \times 10^9 \times 16$$ bytes $$= 208$$ GB, before any activations: more than two 80 GB GPUs hold. Of the 16 bytes, 12 are fp32 master weights, $$m$$ and $$v$$, which is why optimizer state is sharded first.

</details>

## Learn more

- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): the whole article; interactive analysis of momentum on quadratics.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on Momentum, Nesterov, Adagrad, RMSprop and Adam.
- [Dive into Deep Learning](https://d2l.ai/): Optimization Algorithms chapter (the Momentum, Adam and AdamW, and Muon sections, with code).
- [Keller Jordan, Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/): the original post; the update, the Newton–Schulz iteration and the link to Shampoo.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Gradient descent, heavy-ball momentum and Adam on logistic regression predicting the sex of 333 penguins from four measurements (full batch, starting from θ = 0). Each optimizer gets its best learning rate from a grid of half-decade steps, and momentum also its best β from 0.5, 0.7 and 0.9.

(a) Features as recorded: body mass in grams is in the thousands, bill depth in the tens, and with the intercept column the condition number of XᵀX is about 2 × 10¹⁰. Gradient descent and momentum must use η ≈ 3 × 10⁻⁷ to survive the body-mass direction and then barely move in the others: after 2000 steps the loss gap is still 0.43 and 0.35, against 0.45 at the start. Adam, which rescales each coordinate by its own gradient size, gets down to 0.12 (with small spikes from its fixed step), but it does not converge either.

(b) After standardizing, κ drops to 25 and all three converge: the loss gap falls below 10⁻⁶ in 45 steps with momentum (β = 0.7), 76 with gradient descent and 104 with Adam.

(c) With raw features, gradient descent and momentum have no usable learning rate: anything above about 10⁻⁶ ends worse than the start. Adam improves on the start for every η from 10⁻⁹ to 10⁻², by far the most between 10⁻⁴ and 10⁻²: its η is a step length in parameter units, not a multiplier of wildly scaled gradients. Per-coordinate scaling helps a lot, but it is a diagonal fix; standardizing the inputs first helps every optimizer more.

</div>
