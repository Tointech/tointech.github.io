---
title: Momentum and Adam
updated: 2027-01-02
order: 4
tags: [optimization]
aliases: [Adam, Momentum]
---

> **Why it matters.** In a narrow valley of the loss, plain [[SGD]] jumps from side to side and moves only slowly along the bottom. And it uses one learning rate for all parameters, even if the gradient of one is thousands of times larger than that of another. **Momentum** helps with the first problem: each step also continues the earlier steps. **Adam** also gives every parameter its own step size. A variant of it, AdamW, is the usual method for training a [[Transformer]], the kind of network behind today's language models. A method that turns gradients into steps, like these, is called an **optimizer**.

**Builds on:** [[Gradient Descent]] · [[Stochastic Gradient Descent]] · [[Expectation and Variance]]<br>**Leads to:** [[Neural Networks]] · [[Transformer]]
{: .nb-path}

## One step size in a narrow valley

Recall the elongated bowl from [[Gradient Descent]], $$L(x, y) = \tfrac12 (x^2 + 10 y^2)$$, with curvature (second derivative) 1 along $$x$$ and 10 along $$y$$ and its lowest point at $$(0, 0)$$. In a direction with curvature $$\lambda$$, each step of gradient descent multiplies the distance to the lowest point, the error, by $$1 - \eta\lambda$$, where $$\eta$$ is the learning rate. This makes the bowl slow:

1. The steep direction $$y$$ limits the step. For $$\eta$$ above $$2/10$$ its error grows at every step.
2. The flat direction $$x$$ has to use the same $$\eta$$. Even at the limit $$\eta = 0.2$$, its error is still multiplied by $$1 - 0.2 = 0.8$$ at every step.
3. For $$\eta$$ above $$1/10$$, the steps along $$y$$ jump from side to side. To avoid this, take a smaller value such as $$\eta = 0.03$$. Then the factor along $$x$$ is 0.97, and after 20 steps more than half of the error is still there ($$0.97^{20} \approx 0.54$$).

The cost depends on the ratio of the largest to the smallest curvature, the condition number $$\kappa = \lambda_{\max}/\lambda_{\min}$$. With $$\eta = 1/\lambda_{\max}$$ it takes about $$\kappa$$ steps to make the error $$e \approx 2.7$$ times smaller ([[Convexity]]).

In this bowl $$\kappa$$ is only 10. In real problems it can be in the thousands, and the gradients of different parameters can have very different sizes. In a language model, for example, some numbers stand for one rare word and get a gradient only when this word appears. Others scale the signal at every word of the text and get a gradient from all of them. Two ideas help, and Adam combines them:

- Use the **earlier gradients** too. If the gradient in some direction keeps the same sign, take larger steps there; if it keeps changing sign, take smaller ones. This is momentum.
- Use a **separate scale for each parameter**: divide its step by the typical size of its own gradients. This is RMSProp.

## Momentum

Gradient descent forgets each gradient after its step. Momentum keeps a vector $$v$$, the **velocity**, with one number per parameter. At every step it keeps a part $$\beta$$ of the old velocity, adds the new gradient, and moves along the result:

$$
v_{t} = \beta\, v_{t-1} + g_t, \qquad \theta_{t} = \theta_{t-1} - \eta\, v_{t} .
$$

Here $$g_t = \nabla L(\theta_{t-1})$$ is the gradient at the current point (or its estimate from a mini-batch), and the velocity starts at $$v_0 = 0$$. The number $$\beta$$ (beta), between 0 and 1, is chosen by us; $$0.9$$ is common. Think of a heavy ball rolling through the valley. The slope speeds it up, and it does not stop at once when the slope changes. The factor $$\beta$$ plays the role of friction: with $$\beta = 0.9$$ the ball loses 10% of its velocity at each step. With $$\beta = 0$$ nothing is kept, and this is plain gradient descent.

### Consistent gradients add up, oscillating ones cancel

Put the formula for $$v_{t-1}$$ into the one for $$v_t$$, then the one for $$v_{t-2}$$, and so on. This shows what the velocity contains:

$$
v_t = g_t + \beta\, g_{t-1} + \beta^2 g_{t-2} + \dots = \sum_{k=0}^{t-1} \beta^k\, g_{t-k} .
$$

It is a weighted sum of all past gradients. With $$\beta = 0.9$$ the weights are 1, 0.9, 0.81, 0.729 and so on, so old gradients count less and less. Two cases show what that does.

- **The gradient stays the same**, $$g$$ at every step, as on a long gentle slope. The velocity is $$g$$, then $$1.9\,g$$, then $$2.71\,g$$, and it approaches $$g\,(1 + \beta + \beta^2 + \dots) = g/(1 - \beta)$$. With $$\beta = 0.9$$ this is $$10\,g$$, so the steps become **10 times** larger than those of plain gradient descent.
- **The gradient changes sign at every step**, $$+g, -g, +g, \dots$$, as when jumping across a valley. New and old gradients now partly cancel. The velocity also changes sign, and its size approaches $$g\,(1 - \beta + \beta^2 - \dots) = g/(1 + \beta)$$. This is about $$0.53\,g$$ for $$\beta = 0.9$$, so the steps become about half as large.

Both effects help in the narrow valley. Along the flat direction $$x$$ the gradient keeps its sign, so the steps grow. Along $$y$$ the gradient changes sign whenever the path crosses the valley, so the steps shrink.

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.03,"momentum":0.7,"steps":40}'></div>
<figcaption>Try it: the elongated bowl L = ½(x² + 10y²) from [[Gradient Descent]], with η = 0.03 and 40 steps. With momentum β = 0.7 the loss ends near 5·10⁻⁶; set β to 0 and plain gradient descent is still at 0.7, moving slowly along the flat x-direction. With β = 0.9 the ball rolls past the lowest point and circles around it, and the loss after 40 steps is 0.3: too much momentum. Momentum also allows larger learning rates. It is stable up to η = 2(1 + β)/10, where 10 is the largest curvature. For β = 0.7 this is 0.34, against 0.2 for plain gradient descent.</figcaption>
</figure>

### How much momentum helps

Momentum helps most when the valley is narrow. On a bowl, with the best values of $$\eta$$ and $$\beta$$, the number of steps grows with $$\sqrt\kappa$$ instead of $$\kappa$$. For $$\kappa = 100$$ that is 10 instead of 100. The middle column of the table gives the factor by which each step multiplies the error; its formulas are below. The last column is the number of steps $$t$$ after which this factor to the power $$t$$ is $$10^{-6}$$:

| Method | Error factor per step | Steps to cut the error by $$10^6$$ |
|---|---|---|
| best plain gradient descent | 0.980 | 691 |
| best momentum | 0.818 | 69 |

In a real run, momentum needs about 90 steps and not 69. The velocity starts at 0, so the first steps are smaller, and the factor 0.818 holds only after a while.

**Where these rates come from.** On a bowl everything can be calculated exactly. (This form of momentum is also called the **heavy-ball method**, and the analysis is due to Polyak.) Look at one direction with curvature $$\lambda$$. The next error depends on the last two errors, because the velocity comes from the last move. So each step multiplies the pair (error now, error before) by a fixed $$2 \times 2$$ matrix. The errors shrink if both eigenvalues of this matrix are smaller than 1 in size. This gives the limit quoted under the figure above, $$\eta < 2(1 + \beta)/\lambda_{\max}$$. The fastest choice is

$$
\eta = \frac{4}{\big(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\big)^2}, \qquad \beta = \left(\frac{\sqrt\kappa - 1}{\sqrt\kappa + 1}\right)^2 .
$$

With these values, each step in the long run multiplies the error by $$(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$$. For $$\kappa = 100$$ this is $$9/11 = 0.818$$. The best plain gradient descent has $$(\kappa - 1)/(\kappa + 1) = 99/101 = 0.980$$.

The best $$\beta$$ for $$\kappa = 100$$ is $$(9/11)^2 = 0.67$$. For a neural network we know neither $$\kappa$$ nor the exact gradient, so these formulas cannot be used directly. People usually start with $$\beta = 0.9$$ and adjust $$\eta$$.

### Nesterov momentum

Before computing the gradient at step $$t$$, we already know a part of the coming move: the old velocity will carry the ball by $$-\eta\beta\, v_{t-1}$$. Nesterov's variant computes the gradient there, at the point where the ball is about to be:

$$
v_t = \beta\, v_{t-1} + \nabla L\big(\theta_{t-1} - \eta\beta\, v_{t-1}\big), \qquad \theta_t = \theta_{t-1} - \eta\, v_t .
$$

If the old velocity is about to carry the ball past the bottom of the valley, the gradient there already points back, so the ball slows down one step earlier. For convex losses with limited curvature, one can prove that no method using only gradients has a better worst-case rate, up to a constant factor (with suitable $$\eta$$ and $$\beta$$). In the training of neural networks the difference from ordinary momentum is usually small.

**A note on notation.** Many papers write momentum as an average and not as a sum: $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. Then $$m_t$$ is the velocity above multiplied by $$1 - \beta$$. To make the same steps, the learning rate must be $$1/(1 - \beta)$$ times larger, which is 10 times for $$\beta = 0.9$$. The SGD in the library PyTorch uses the sum.

## RMSProp

Momentum still uses one learning rate for all parameters. But in the bowl the gradient along $$y$$ is $$10y$$ and along $$x$$ it is $$x$$, so at the same distance from the minimum it is 10 times larger along $$y$$. RMSProp removes this difference. For each parameter it keeps a running average $$s$$ of its **squared** gradients, and it divides the gradient by the square root of this average:

$$
s_t = \rho\, s_{t-1} + (1 - \rho)\, g_t^2, \qquad \theta_t = \theta_{t-1} - \eta\, \frac{g_t}{\sqrt{s_t} + \epsilon} .
$$

The square, the square root and the division are done separately for each parameter. The number $$\rho$$ (rho), between about 0.9 and 0.99, says how much of the old average is kept. The tiny number $$\epsilon$$ (epsilon), for example $$10^{-8}$$, prevents a division by zero. The square root of a mean of squares is called a root mean square (RMS), which gives the method its name. It measures the typical size of the recent gradients, whatever their sign.

Suppose one parameter always has a gradient of 100 and another one of 0.01. Then $$\sqrt{s_t}$$ approaches 100 for the first and 0.01 for the second, and the ratio $$g_t/\sqrt{s_t}$$ is 1 for both. So both move by about $$\eta$$ per step, although their gradients differ by a factor of 10,000. An earlier method, **Adagrad**, divides by the square root of the *sum* of all past squared gradients. This sum only grows, so the steps become smaller and smaller, and in long training runs of neural networks they become too small to make progress. The average in RMSProp forgets old gradients and avoids this.

RMSProp has a limit. It can only stretch or shrink the steps along the axes of the parameters. If a valley is narrow along $$y$$, it helps. If a valley runs diagonally, both parameters have gradients of similar size, so dividing each by its own size changes little, and the valley stays narrow. The Muon method below deals with this case.

## Adam

Adam combines the two ideas. For every parameter it keeps two running averages:

- $$m_t$$, the average of recent gradients (the first moment). It says which way the gradient has been pointing, as in momentum.
- $$v_t$$, the average of recent squared gradients (the second moment). Its square root says how large the gradient usually is, as in RMSProp. This $$v$$ is not the velocity of the momentum section.

As formulas, where $$\beta_1$$ and $$\beta_2$$ say how much of each old average is kept:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\, g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\, g_t^2 .
$$

Both averages start at zero, so at first they are too small. Adam corrects this by a division (explained [below](#why-bias-correction)). Here $$\beta_1^t$$ is $$\beta_1$$ to the power $$t$$:

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t} .
$$

Then each parameter steps along its average gradient, divided by the usual size of its gradient:

$$
\theta_t = \theta_{t-1} - \eta\, \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} .
$$

The paper that introduced Adam recommends $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$ and $$\epsilon = 10^{-8}$$. So $$\hat m_t$$ estimates the mean gradient $$\mathbb{E}[g]$$, and $$\hat v_t$$ the mean squared gradient $$\mathbb{E}[g^2]$$ ([[Expectation and Variance]]). An average that keeps the part $$\beta$$ at each step covers roughly the last $$1/(1 - \beta)$$ steps. This is $$1/0.1 = 10$$ steps for $$\beta_1$$ and $$1/0.001 = 1000$$ for $$\beta_2$$.

### Why bias correction

Suppose the gradient is the same at every step, $$g_t = g$$. A correct average would then be $$g$$. But after the first step $$m_1 = 0.9 \cdot 0 + 0.1\, g = 0.1\,g$$, because 90% of the weight is on the starting value 0. After $$t$$ steps,

$$
m_t = (1 - \beta_1)\big(g + \beta_1 g + \dots + \beta_1^{t-1} g\big) = (1 - \beta_1^t)\, g .
$$

Dividing by $$1 - \beta_1^t$$ gives back exactly $$g$$. For gradients that vary at random around a fixed mean, the same holds on average. The correction matters most for $$v$$, whose average is slower. With $$\beta_2 = 0.999$$, after 10 steps $$1 - \beta_2^{10} \approx 0.01$$. So without the correction $$v_t$$ would be about 100 times too small, its square root 10 times too small, and the step $$\hat m/\sqrt{v}$$ about 10 times too large. As $$t$$ grows, $$\beta^t$$ goes to 0, both divisors go to 1, and the correction has no more effect.

### What the update means

Leave out the tiny $$\epsilon$$. Then the step of each parameter is $$\eta$$ times the ratio

$$
\frac{\hat m_t}{\sqrt{\hat v_t}} \approx \frac{\mathbb{E}[g]}{\sqrt{\mathbb{E}[g^2]}} .
$$

Two examples show what this ratio does:

| Gradients over four steps | $$\mathbb{E}[g]$$ | $$\mathbb{E}[g^2]$$ | Ratio |
|---|---|---|---|
| 1, 1, 1, 1 | 1 | 1 | 1 |
| 3, −1, 3, −1 | 1 | 5 | 0.45 |

In the second row the mean of the squares is $$(9 + 1 + 9 + 1)/4 = 5$$, and the ratio is $$1/\sqrt5 = 0.45$$. Both rows have the same average gradient. The second gradient keeps changing its sign, so its parameter takes steps less than half as long.

In general, $$\mathbb{E}[g^2] = (\mathbb{E}[g])^2 + \mathrm{Var}[g]$$. The denominator is therefore never smaller than the size of the numerator, and the ratio lies between −1 and 1. It is near 1 or −1 when the gradient is nearly the same at every step. It is near 0 when the gradient is mostly noise. Three things follow, as long as the gradients do not change too quickly for the running averages:

- Each parameter moves by at most about $$\eta$$ per step. So $$\eta$$ is the length of a step, measured in the same units as the parameter. In gradient descent, $$\eta$$ is a factor by which the gradient is multiplied.
- Multiplying the whole loss by 100 changes nothing. Then $$m$$ becomes 100 times larger, $$\sqrt v$$ does too, and their ratio stays the same.
- A parameter whose gradient is mostly noise takes small steps.

Figure 1 shows this on the bowl. At first both parameters move by about $$\eta$$ per step, so Adam goes diagonally, while gradient descent goes down the steep side first. Adam gets near the bottom quickly. But with a fixed $$\eta$$ its steps do not become short there, and it circles around the minimum. That is one reason why Adam is usually used with a schedule that lowers $$\eta$$ during training ([[Stochastic Gradient Descent]]).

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
<figcaption>Figure 1. Forty steps of three optimizers on L = ½(x² + 10y²) from (−4, 2.5). Gradient descent (blue, η = 0.03) goes down the steep y-direction first, then moves slowly along x, and ends at loss 0.70. Momentum (green, η = 0.03, β = 0.7) goes too far in y at first, but moves quickly along x and ends near 5·10⁻⁶. Adam (orange, η = 0.3) moves x and y at about the same rate, so it goes diagonally; then it circles around the minimum and ends at loss 0.14.</figcaption>
</figure>

Figure 2 runs the same three optimizers on real data: [[Logistic Regression]] that predicts the sex of a penguin from four measurements. Lengths are in millimetres and the body mass is in grams. Only because of these units, the condition number is very large, so the loss is an extremely narrow valley.

<figure class="nb-fig">
<img src="/assets/img/notebook/momentum-adam-penguins.png" alt="Three panels for logistic regression predicting penguin sex from bill length, bill depth, flipper length and body mass, full-batch, from zero weights. a: loss gap on a log scale over 2000 steps with the raw features; gradient descent (blue) and momentum (green) flatten out near the starting gap of about 0.45 after a brief initial drop, while Adam (orange) keeps falling to about 0.12 with small spikes. b: the same with standardized features over 300 steps; all three fall by many orders of magnitude, momentum fastest, then gradient descent, then Adam. c: loss gap after 2000 steps against learning rate from 10 to the minus 9 to 1, raw features; gradient descent and momentum barely improve below about 3 times 10 to the minus 7 and blow up just above it, while Adam improves over a wide range of learning rates up to 10 to the minus 2, with its best value near 3 times 10 to the minus 3." loading="lazy">
<figcaption>Figure 2. Three optimizers on a real problem, each with its best learning rate: predicting the sex of 333 penguins from four measurements. The loss gap is the loss minus its lowest possible value. (a) Features in their raw units, some in the thousands and some in the tens: the gap starts at 0.45, and after 2000 steps gradient descent is at 0.43, momentum at 0.35 and Adam at 0.12, so none has reached the minimum. (b) After standardizing the features (mean 0, standard deviation 1) all three reach the minimum, momentum first: its gap is below one millionth after 45 steps. (c) With raw features only Adam has a wide range of learning rates that improve the loss clearly. <a href="#figure-2-numbers">All the numbers</a>
<span class="nb-credit">Data: Gorman, Williams and Fraser (2014), Palmer Archipelago penguins, CC0. Figure drawn for this notebook.</span></figcaption>
</figure>

## Two steps of Adam by hand

Take the valley $$L(w) = (w - 3)^2$$ from [[Gradient Descent]], with one parameter and its lowest point at $$w = 3$$. Its gradient is $$L'(w) = 2(w - 3)$$. Start at $$w_0 = 0$$ with $$m_0 = v_0 = 0$$ and choose $$\eta = 0.1$$, with the usual $$\beta_1 = 0.9$$ and $$\beta_2 = 0.999$$.

**Step 1.**

1. Gradient: $$g_1 = 2(0 - 3) = -6$$.
2. Averages: $$m_1 = 0.1 \cdot (-6) = -0.6$$, where 0.1 is $$1 - \beta_1$$, and $$v_1 = 0.001 \cdot 36 = 0.036$$, where 0.001 is $$1 - \beta_2$$ and 36 is $$g_1^2$$.
3. Bias correction: $$\hat m_1 = -0.6/0.1 = -6$$; $$\hat v_1 = 0.036/0.001 = 36$$.
4. Step: $$\eta\, \hat m_1/\sqrt{\hat v_1} = 0.1 \cdot (-6)/6 = -0.1$$. This is subtracted from $$w_0 = 0$$, so $$w_1 = 0.1$$.

In the first step the ratio is always $$\hat m_1/\sqrt{\hat v_1} = g_1/\lvert g_1 \rvert$$, which is 1 or −1. So the first step has length exactly $$\eta$$, whatever the gradient is. Without the bias correction its length would be $$0.1 \cdot 0.6/\sqrt{0.036} = 0.316$$, more than three times larger.

**Step 2.**

1. Gradient: $$g_2 = 2(0.1 - 3) = -5.8$$.
2. Averages: $$m_2 = 0.9 \cdot (-0.6) + 0.1 \cdot (-5.8) = -1.12$$; $$v_2 = 0.999 \cdot 0.036 + 0.001 \cdot 33.64 = 0.069604$$, where $$33.64 = 5.8^2$$.
3. Bias correction, with $$0.9^2 = 0.81$$ and $$0.999^2 = 0.998001$$: $$\hat m_2 = -1.12/(1 - 0.81) = -5.895$$; $$\hat v_2 = 0.069604/(1 - 0.998001) = 34.82$$, so $$\sqrt{\hat v_2} = 5.901$$.
4. Step: $$0.1 \cdot (-5.895)/5.901 = -0.0999$$, so $$w_2 = 0.1999$$.

Now repeat this for $$L(w) = 100(w - 3)^2$$. Every gradient is 100 times larger, for example $$g_1 = -600$$. Both $$m$$ and $$\sqrt{v}$$ become 100 times larger too, and Adam goes through exactly the same points, $$0.1$$ and then $$0.1999$$. Gradient descent with $$\eta = 0.1$$ would jump to $$w_1 = 0.1 \cdot 6 = 0.6$$ on the first loss and to $$w_1 = 0.1 \cdot 600 = 60$$ on the second. So with Adam the learning rate need not be changed when the loss is scaled. But Adam also moves only about $$\eta$$ per step when the minimum is far away. Here it needs about 40 steps to reach $$w = 3$$ for the first time, and then it goes past it, because $$m$$ still contains the earlier gradients.

## AdamW

[[Regularization|L2 regularization]] keeps the weights small by adding $$\tfrac{\lambda}{2}\lVert\theta\rVert^2$$ to the loss. (Here $$\lambda$$ is the strength of this penalty, not a curvature.) Its derivative is $$\lambda\theta$$, so this is added to the gradient. With plain SGD the result is the same as **weight decay**: at every step, first multiply all weights by a number slightly below 1, then make the usual step:

$$
\theta_t = \theta_{t-1} - \eta\,(g_t + \lambda\theta_{t-1}) = (1 - \eta\lambda)\,\theta_{t-1} - \eta\, g_t .
$$

With Adam the two are no longer the same. If $$\lambda\theta$$ is added to the gradient, it goes into $$m$$ and $$v$$ and is divided by $$\sqrt{\hat v}$$ like the rest. Take two parameters with the same value, one with typical gradients of size 10 and one of size 0.1. The decay of the first is divided by about 10 and that of the second by about 0.1, so the second shrinks about 100 times as strongly. This was not the purpose of the penalty, which should treat both alike.

**AdamW** (Loshchilov and Hutter, "Decoupled Weight Decay Regularization") keeps the decay separate from the gradient ("decoupled"). It is applied directly to the weights and not divided by $$\sqrt{\hat v_t}$$:

$$
\theta_t = \theta_{t-1} - \eta\left(\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda\, \theta_{t-1}\right) .
$$

Here $$m$$ and $$v$$ are computed from the gradient of the loss without the penalty. Now the decay multiplies every weight by the same factor $$1 - \eta\lambda$$ per step. In the experiments of the paper this gave lower errors on test data, and good values of $$\eta$$ and $$\lambda$$ could be chosen more independently of each other. AdamW became the usual optimizer for Transformers and for most large training runs. Several of the largest recent language models, however, use [Muon](#muon) for their weight matrices.

## Muon

Most weights of a neural network are arranged in matrices, one or more per layer. Adam treats such a matrix as a list of separate numbers, so it cannot correct a valley that runs diagonally (see [RMSProp](#rmsprop)). **Muon** ([Jordan et al., 2024](https://kellerjordan.github.io/posts/muon/)) treats the matrix $$W$$ as a whole. At each step:

1. Compute the velocity as in momentum. It has one number per weight, so it is a matrix $$M$$ of the same shape as $$W$$.
2. Take its SVD, $$M = U \Sigma V^\top$$ ([[Singular Value Decomposition]]). $$U$$ and $$V$$ hold the directions in which $$M$$ acts, and the singular values in $$\Sigma$$ say how strongly it acts along each one.
3. Leave out $$\Sigma$$ and make the step with the rest:

$$
W_t = W_{t-1} - \eta\, U V^\top .
$$

Leaving out $$\Sigma$$ is the same as setting every singular value to 1. The directions stay as they were, but the step is equally strong along all of them. RMSProp makes the steps of all parameters similar in size; Muon does this for the directions of the matrix.

**By hand.** Take a small case with a diagonal valley. $$W$$ is a $$2 \times 2$$ matrix. The loss is the sum over its two columns $$w$$ of $$\tfrac12 w^\top A w$$, with

$$
A = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix} .
$$

The curvatures are the eigenvalues of $$A$$: 3 along $$(1, 1)/\sqrt2$$ and 1 along $$(1, -1)/\sqrt2$$. Both directions are diagonal. The gradient is $$AW$$, and the loss is lowest at $$W = 0$$. Start at the identity matrix, $$W_0 = I$$, where the gradient is $$A$$ itself, and make the first step:

- Gradient descent moves by $$-\eta A$$. This is three times as far in the steep direction as in the flat one.
- Adam's first step has length $$\eta$$ for every entry, with the sign of its gradient. All entries of $$A$$ are positive, so the step is $$-\eta$$ times a matrix of ones. Its singular values are 2, along the steep direction, and 0, along the flat one. So nothing moves in the flat direction.
- For Muon, the matrix is symmetric with positive eigenvalues, so $$U$$ and $$V$$ are equal and $$UV^\top = I$$. The step leads to $$W_1 = (1 - \eta)\, I$$, straight toward the minimum $$W = 0$$.

**Avoiding the SVD.** Computing an SVD at every step would be slow on graphics processors (GPUs), which are fastest at multiplying matrices. So Muon approximates $$UV^\top$$ with matrix products only, by the **Newton–Schulz iteration**. First divide $$M$$ by a number so that its singular values are at most 1, and call the result $$X$$. Then replace $$X$$ several times by $$\tfrac32 X - \tfrac12 X X^\top X$$. Each pass keeps $$U$$ and $$V$$ and changes every singular value $$s$$ to $$\tfrac32 s - \tfrac12 s^3$$, which is closer to 1. For example, 0.5 becomes 0.688, then 0.869, 0.975 and 0.999. Muon uses a similar formula with a fifth power, adjusted so that small values grow faster. It stops after about five passes, when the singular values are only roughly 1. Muon stores one extra matrix for each weight matrix, and Adam stores two.

**Related optimizers.** Shampoo ([Gupta et al., 2018](https://arxiv.org/abs/1802.09568)) and SOAP ([Vyas et al., 2024](https://arxiv.org/abs/2409.11321)) also treat the matrix as a whole. They collect the products $$GG^\top$$ and $$G^\top G$$ over the steps, where $$G$$ is the gradient matrix. These play the role of Adam's average of squared gradients. Muon does not store them.

**Where it is used.** Muon is used for the weight matrices inside the network. The matrices at the input and at the output, and parameters that are not matrices, usually stay with AdamW, so one training run uses both. By the end of 2026, several of the largest language models with freely available weights had been trained with Muon or a close variant: Kimi K2 and GLM-4.5 in 2025, GLM-5 and DeepSeek-V4 in 2026. Others stay with AdamW, for example Nemotron 3 Super (2026).

**How much it saves** is less clear. One study adapted it for large models, by adding weight decay as in AdamW and adjusting the size of each step ([Liu et al., 2025](https://arxiv.org/abs/2502.16982)). It reports that Muon needs about half the computing of AdamW for the same result. Another study chose the best settings for every optimizer before comparing ([Wen et al., 2025](https://arxiv.org/abs/2509.02046)). It finds that Muon is 1.4 times faster for a model with 0.1 billion parameters and only 1.1 times faster at 1.2 billion.

## Adam in practice

- **Settings for language models.** Large language models are commonly trained using AdamW with $$\beta_1 = 0.9$$ and $$\beta_2 = 0.95$$. GPT-3, for example, a language model from 2020, used these values and a weight decay of 0.1. With $$\beta_2 = 0.95$$ the average $$v$$ covers only about the last $$1/0.05 = 20$$ steps instead of 1000. So if the gradients suddenly become larger, $$v$$ grows quickly and the steps do not become too long. This helps to avoid sudden jumps of the loss.
- **Warmup.** In the first steps $$\hat v$$ is estimated from very few gradients, so it can be far from the typical size, and some steps can be much too large. The usual remedy is to raise the learning rate slowly over the first few hundred or thousand steps, and to lower it later along a cosine or a straight line ([[Stochastic Gradient Descent]]).
- **What not to decay.** Weight decay is usually applied only to weight matrices. It is left out for the constants that a layer adds (biases) and for scaling factors whose neutral value is 1, because there is no reason to pull these toward 0.
- **The choice of ε can matter.** If the gradients of a parameter are much smaller than $$\epsilon$$, then $$\epsilon$$ is the larger part of $$\sqrt{\hat v} + \epsilon$$. The division is then by a nearly constant number, and the step is proportional to the gradient again, as in SGD with momentum. This can happen with very small gradients or with numbers stored in few bits ([[Mixed-Precision Training|mixed precision]]). Some training programs therefore use another value than $$10^{-8}$$.
- **Memory.** Adam stores two extra numbers, $$m$$ and $$v$$, for each parameter. Large models are usually trained in mixed precision. Most calculations use short numbers of 2 bytes, while a more exact copy of the weights, $$m$$ and $$v$$ are kept as long numbers of 4 bytes. Per parameter this gives 2 bytes for the weight, 2 for the gradient, and $$3 \times 4 = 12$$ for the exact copy, $$m$$ and $$v$$: together 16. For a model with 7 billion parameters that is 112 GB, before storing any intermediate results. A GPU with 80 GB of memory cannot hold this alone, so $$m$$, $$v$$ and the exact weights are often the first things to be divided among several GPUs ([[Data Parallelism|ZeRO]]; [[FLOPs and Memory of a Transformer]]).
- **SGD is still used.** For convolutional networks, a common type for images, SGD with momentum and carefully chosen settings often has the same accuracy on test data as Adam or a better one. For Transformers on images the result is different. In an experiment of the DeiT paper ([Touvron et al., 2020](https://arxiv.org/abs/2012.12877)), such a network was trained on ImageNet, a set of photos in 1000 classes. With AdamW it classified 81.8% of the test images correctly, and with SGD 74.5%. One explanation is that a Transformer contains very different kinds of layers, whose gradients differ in size, and Adam adjusts the step for each parameter.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">With momentum $$\beta = 0.5$$ and a constant gradient $$g = 2$$, compute the velocity for the first three steps. What does it approach, and how far has the parameter moved after three steps with $$\eta = 0.1$$?</summary>

Each new velocity is half of the old one plus the gradient: $$v_1 = 2$$, $$v_2 = 0.5 \times 2 + 2 = 3$$, $$v_3 = 0.5 \times 3 + 2 = 3.5$$. It approaches $$g/(1 - \beta) = 2/0.5 = 4$$. The parameter has moved $$0.1 \times (2 + 3 + 3.5) = 0.85$$. Plain gradient descent would have moved $$3 \times 0.1 \times 2 = 0.6$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">On Adam's first step, a parameter's gradient is $$0.002$$ and $$\eta = 0.01$$. How far does it move, and how far would it move without bias correction (with $$\beta_1 = 0.9$$, $$\beta_2 = 0.999$$)?</summary>

With bias correction $$\hat m_1 = g_1$$ and $$\sqrt{\hat v_1} = \lvert g_1 \rvert$$, so the step is exactly $$\eta = 0.01$$, whatever the size of $$g_1$$. Without it, the ratio is $$0.1\,g_1 / \sqrt{0.001\, g_1^2} = 0.1/0.0316 \approx 3.16$$, a step of about $$0.032$$.

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Using the usual 16-bytes-per-parameter accounting for mixed-precision AdamW, how much memory do the weights, gradients and optimizer state of a 13-billion-parameter model need?</summary>

$$13 \times 10^9 \times 16$$ bytes $$= 208$$ GB, before storing any intermediate results. Two GPUs with 80 GB each hold only 160 GB. Of the 16 bytes, 12 are for the exact copy of the weights, $$m$$ and $$v$$, so dividing these among several GPUs saves the most memory.

</details>

## Learn more

- [Distill, Why Momentum Really Works](https://distill.pub/2017/momentum/): the whole article; interactive analysis of momentum on quadratics.
- [Sebastian Ruder, An overview of gradient descent optimization algorithms](https://www.ruder.io/optimizing-gradient-descent/): sections on Momentum, Nesterov, Adagrad, RMSprop and Adam.
- [Dive into Deep Learning](https://d2l.ai/): Optimization Algorithms chapter (the Momentum, Adam and AdamW, and Muon sections, with code).
- [Keller Jordan, Muon: An optimizer for hidden layers in neural networks](https://kellerjordan.github.io/posts/muon/): the original post; the update, the Newton–Schulz iteration and the link to Shampoo.

<div class="nb-fignote" id="figure-2-numbers" markdown="1">

**Figure 2: all the numbers.** Gradient descent, heavy-ball momentum and Adam on logistic regression predicting the sex of 333 penguins from four measurements (full batch, starting from θ = 0). Each optimizer gets its best learning rate from a grid in which neighbouring values differ by a factor of about 3, and momentum also its best β from 0.5, 0.7 and 0.9.

(a) Features as recorded: body mass in grams is in the thousands, bill depth in the tens, and with the intercept column the condition number of XᵀX is about 2 × 10¹⁰. Gradient descent and momentum must use η ≈ 3 × 10⁻⁷ to survive the body-mass direction and then barely move in the others: after 2000 steps the loss gap is still 0.43 and 0.35, against 0.45 at the start. Adam, which rescales each coordinate by its own gradient size, gets down to 0.12 (with small spikes from its fixed step), but it does not converge either.

(b) After standardizing, κ drops to 25 and all three converge: the loss gap falls below 10⁻⁶ in 45 steps with momentum (β = 0.7), 76 with gradient descent and 104 with Adam.

(c) With raw features, gradient descent and momentum have no usable learning rate: anything above about 10⁻⁶ ends worse than the start. Adam improves on the start for every η from 10⁻⁹ to 10⁻², by far the most between 10⁻⁴ and 10⁻²: its η is a step length in parameter units, not a multiplier of wildly scaled gradients. Scaling each parameter separately helps a lot, but it cannot correct a valley that runs diagonally; standardizing the inputs first helps every optimizer more.

</div>
