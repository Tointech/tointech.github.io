---
title: Debugging Training
updated: 2027-01-01
order: 1
tags: [experiments, debugging]
aliases: [Training Instability, Loss Spikes]
---
> **Why it matters.** A buggy training run rarely crashes. It trains, the loss goes down, and the model is a few points worse than it should be, or quietly learns a shortcut. Most lost weeks in a research project come from bugs like these, not from bad ideas. A fixed order of cheap checks, plus a few signals watched during training, catches most of them before they cost a full run.

**Builds on:** [[Stochastic Gradient Descent]] · [[Initialization and Normalization]] · [[Backpropagation]] · [[Mixed-Precision Training]] · [[Numerical Stability]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Data Quality]] · [[Monitoring GPUs]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Why training bugs are silent

Ordinary code fails loudly: a wrong index throws an exception and a wrong formula gives a wrong number that a test catches. A neural network training loop is built to absorb errors. Gradient descent adjusts millions of parameters to lower whatever loss it is given, so the network works around most mistakes:

- If the inputs are normalized with the wrong mean, the first layer's bias learns to compensate, partly.
- If a quarter of the labels are shuffled against their images, the model fits the other three quarters and reaches a lower accuracy.
- If the augmentation flips images but the task is left versus right, the model learns to ignore the cue it needed.
- If a language model's causal mask is missing, every position can see the token it must predict, and the training loss falls fast and far. It looks like a great run.

In each case the loss curve looks plausible. So you cannot debug by watching whether the loss goes down. You have to check *predictions you can make in advance*: what the loss should be at step 0, that a tiny dataset can be memorized, that a known baseline number is reproduced. A check that fails says exactly where to look. Figure 1 shows an order that works well, from the cheapest checks to the most expensive.

<figure class="nb-fig">
<svg viewBox="0 0 640 260" width="640" role="img" aria-label="A debugging order for training runs: six checks from inspecting the data to scaling up">
<rect class="fm" x="20" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="20" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="110.0" y="50">1. Look at the data</text>
<text class="ts tc" x="110.0" y="67">the exact tensors the</text>
<text class="ts tc" x="110.0" y="81">model receives</text>
<text class="ts tc" x="110.0" y="108">✗ mislabeled / misaligned</text>
<text class="ts tc" x="110.0" y="121">/ mis-normalized inputs</text>
<rect class="fm" x="230" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="230" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="320.0" y="50">2. Loss at step 0</text>
<text class="ts tc" x="320.0" y="67">≈ ln C for C classes?</text>
<text class="ts tc" x="320.0" y="81">(uniform prediction)</text>
<text class="ts tc" x="320.0" y="108">✗ wrong init scale,</text>
<text class="ts tc" x="320.0" y="121">wrong loss, label leak</text>
<rect class="fm" x="440" y="30" width="180" height="62" rx="6"/>
<rect class="c1" x="440" y="30" width="180" height="62" rx="6"/>
<text class="tb tc" x="530.0" y="50">3. Overfit one batch</text>
<text class="ts tc" x="530.0" y="67">loss → ~0 on 2–8</text>
<text class="ts tc" x="530.0" y="81">examples, no aug/reg</text>
<text class="ts tc" x="530.0" y="108">✗ a real bug: labels,</text>
<text class="ts tc" x="530.0" y="121">double softmax, frozen params</text>
<rect class="fm" x="20" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="20" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="110.0" y="170">4. Match a baseline</text>
<text class="ts tc" x="110.0" y="187">small model, known</text>
<text class="ts tc" x="110.0" y="201">number to match</text>
<text class="ts tc" x="110.0" y="228">✗ pipeline or eval</text>
<text class="ts tc" x="110.0" y="241">differs from the reference</text>
<rect class="fm" x="230" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="230" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="320.0" y="170">5. Watch the signals</text>
<text class="ts tc" x="320.0" y="187">grad norm, update ratio,</text>
<text class="ts tc" x="320.0" y="201">activations, val loss</text>
<text class="ts tc" x="320.0" y="228">✗ LR, warmup,</text>
<text class="ts tc" x="320.0" y="241">precision, bad batches</text>
<rect class="fm" x="440" y="150" width="180" height="62" rx="6"/>
<rect class="c1" x="440" y="150" width="180" height="62" rx="6"/>
<text class="tb tc" x="530.0" y="170">6. Scale up</text>
<text class="ts tc" x="530.0" y="187">one change at a time,</text>
<text class="ts tc" x="530.0" y="201">fixed seeds, logged</text>
<text class="ts tc" x="530.0" y="228">✗ if it breaks, the</text>
<text class="ts tc" x="530.0" y="241">last change did it</text>
<line class="ax" x1="202" y1="61" x2="224" y2="61"/>
<polygon class="f1" points="228,61 220,57 220,65"/>
<line class="ax" x1="412" y1="61" x2="434" y2="61"/>
<polygon class="f1" points="438,61 430,57 430,65"/>
<line class="ax" x1="202" y1="181" x2="224" y2="181"/>
<polygon class="f1" points="228,181 220,177 220,185"/>
<line class="ax" x1="412" y1="181" x2="434" y2="181"/>
<polygon class="f1" points="438,181 430,177 430,185"/>
<path class="ax" d="M620,61 L632,61 L632,134 L8,134 L8,181 L14,181"/>
<polygon class="f1" points="18,181 10,177 10,185"/>
</svg>
<figcaption>Figure 1. A debugging order, cheapest first. Each box is a prediction you can check; the line under it names what a failure usually means. Do not move on until the current check passes: a run at step 5 cannot tell you about a bug that step 3 would have found in a minute.</figcaption>
</figure>

## Look at what the model actually sees

Most training bugs are data bugs, and the only reliable way to find them is to look at the data *at the point where it enters the model*: after loading, decoding, cropping, augmentation and normalization, as the tensor passed to `forward`. Plotting files from disk does not count, because the bug is usually in the code between the disk and the model.

Take one batch, undo the normalization, and display every example with its label. Check:

- **Labels match inputs.** Shuffling the image list but not the label list, or sorting one of them, breaks the pairing. A related bug with weak labels: crops cut from a large image inherit the image's label, so a crop of empty sky from a photo labelled "bird" is labelled "bird" (that is the setting [[Multiple Instance Learning]] is built for).
- **Value ranges.** Images in [0, 255] where the model expects [0, 1]; mean and standard deviation from ImageNet applied to images already normalized; uint8 arithmetic that wraps around (200 + 100 = 44 in uint8); RGB versus BGR channel order.
- **Augmentation keeps the label true.** A random crop of a 512 × 512 photo down to 224 × 224 may cut out the small object that made the label positive. Colour jitter strong enough to turn a red traffic light green changes the label, and a horizontal flip does the same to a left-turn sign or a handwritten letter.
- **Batches differ.** A data loader that returns the same batch every step (a seed reset inside the worker, an iterator re-created in the loop) gives a training loss that drops to zero and a validation loss that never moves.
- **Shapes are what you think.** A tensor of shape (batch, 1) minus a tensor of shape (batch,) broadcasts to (batch, batch). A regression loss computed this way is still a number and still decreases.

Also print a few summary statistics of the whole training set: the class frequencies, the range of every input feature, the number of exact duplicates. These come back in [[Data Quality]].

## The loss at step 0 is predictable

Before training, the network knows nothing, so a well-initialized classifier should predict roughly the same distribution for every input. If its logits are all close to zero, softmax gives the uniform distribution $$p_k = 1/C$$ over $$C$$ classes, and the cross-entropy of every example is

$$
\ell = -\log p_y = -\log \frac{1}{C} = \ln C.
$$

So the first logged loss should be close to $$\ln C$$:

| task | classes $$C$$ | expected initial loss |
|---|---|---|
| binary classification | 2 | 0.693 |
| CIFAR-10 | 10 | 2.303 |
| ImageNet | 1,000 | 6.908 |
| language model, 32,000-token vocabulary | 32,000 | 10.37 |
| language model, 50,257-token vocabulary (GPT-2) | 50,257 | 10.82 |

What a mismatch means:

- **Much higher than $$\ln C$$** (say 15 for a 10-class problem): the initial logits are large, so the network is confidently wrong on most examples. The cause is an output layer initialized with too large a scale, or unnormalized inputs. Training will first spend many steps just shrinking the logits, the "hockey stick" at the start of the loss curve. Initialize the last layer small (or zero) and normalize inputs (see [[Initialization and Normalization]]).
- **Much lower than $$\ln C$$**: the model has information it should not have before any training, or the loss is not what you think (averaged over the wrong axis, probabilities passed to a loss that expects log-probabilities, masked tokens counted as correct).
- **Stays at $$\ln C$$ for a long time**: nothing reaches the output. Labels may be random with respect to inputs, gradients may not flow (a `detach`, a frozen module, a learning rate of 0), or every ReLU may be dead.

### Starting from the class prior

With imbalanced classes there is a better starting point than uniform. Suppose 1% of the images in a defect-inspection dataset show a defect. A network that starts at 50% for every image first has to learn that defects are rare. It spends hundreds of steps on this one fact, and the large early gradients can destabilize everything else.

You already know this fact, so put it into the network. Set the bias of the final layer so that the first prediction is 1% for every image. For a sigmoid output, the bias that gives $$p = 0.01$$ is $$b = \ln\big(0.01 / 0.99\big) = -4.60$$.

The expected first loss changes too:

- 99% of the images have no defect, and each costs $$-\ln 0.99 = 0.010$$;
- 1% have a defect, and each costs $$-\ln 0.01 = 4.605$$.

The average is $$0.99 \cdot 0.010 + 0.01 \cdot 4.605 = 0.056$$, against $$\ln 2 = 0.693$$ for the uniform start. So a first loss near 0.056 means the bias is set correctly.

In general, if class $$k$$ has frequency $$\pi_k$$ and the initial prediction equals these frequencies, the expected loss is

$$
\mathbb{E}[\ell] = -\sum_k \pi_k \log \pi_k = H(\pi),
$$

the [[Entropy]] of the label distribution.

The same check works for regression. A network that outputs about 0 at initialization on standardized targets (mean 0, variance 1) should start with a mean squared error of about 1.

## Overfit a single batch

The most informative test in deep learning takes a few minutes. Take 2 to 8 training examples, switch off everything that fights memorization (data augmentation, dropout, weight decay, label smoothing), and train on that one batch over and over. A network with millions of parameters must drive the training loss to essentially zero and predict every label correctly.

If it cannot, something is broken, and fine adjustments of the hyperparameters will not fix it. The usual suspects:

- the labels are not the ones you think (step 1);
- the loss compares the wrong things: logits against one-hot vectors with the wrong loss function, a softmax applied twice, class indices off by one;
- some parameters are not in the optimizer, or are frozen, or the graph is cut by a `detach` or an in-place operation;
- the gradient is zeroed in the wrong place, or never zeroed, so it accumulates forever;
- the learning rate is wrong by orders of magnitude.

Once one batch works, grow the data in steps: one batch, then a few hundred examples, then the full set. Each step should behave as expected: the few hundred examples should also be memorized, and the full set should give a training loss that falls steadily with a validation loss that follows it.

A useful companion is the **random-label test**. Replace the labels with random ones and train. A large network can still memorize the training set, but validation accuracy must stay at chance. If it does not, information leaks from training into validation. How you draw the labels decides which leaks the test can see:

- Labels shuffled before any preprocessing expose a step that looked at the labels of all rows, such as feature selection done before the split.
- Duplicates, or the same user or patient on both sides, show up only if all copies of an item, or all rows of one user, get the same random label. If every row gets its own label, the copy in the validation set carries a different label from the one that was memorized, and accuracy stays at chance in spite of the leak.

See [[Train, Validation and Test Sets]] on leakage.

**Check what depends on what.** The tests so far cannot see a missing causal mask: the loss at step 0 is still $$\ln C$$, and one batch is memorized with or without the mask. So ask directly which inputs an output depends on. The gradient answers this: if changing an input cannot change the output, the gradient of the output with respect to that input is exactly zero.

1. Run one batch forward.
2. Pick one example and one position $$t$$, and sum the logits there.
3. Call `backward` on that sum, and look at the gradient with respect to the input embeddings.

In a language model the gradient must be exactly zero at every position after $$t$$, and for every other example in the batch. If it is not:

- **Non-zero after $$t$$**: the mask is missing or off by one.
- **Non-zero in another example**: a reshape or a transpose has mixed up the batch dimension, or [[Batch Normalization|batch normalization]] is in training mode, which mixes examples by design.

Karpathy's recipe, listed under [Learn more](#learn-more), recommends this check.

### Checking a gradient by finite differences

If you write a custom layer with its own backward pass, its gradient can be wrong without any error message. To check it, estimate the gradient a second way: nudge the input by a small $$h$$ and see how much the output changes.

Try it on $$f(x) = x^3$$ at $$x = 2$$, where the true derivative is 12. There are two ways to nudge:

| | formula | $$h = 0.1$$ | $$h = 0.01$$ |
|---|---|---|---|
| one-sided difference | $$\big(f(x+h) - f(x)\big)/h$$ | 12.61 | 12.0601 |
| **central difference** | $$\big(f(x+h) - f(x-h)\big)/(2h)$$ | 12.01 | 12.0001 |

The central difference is closer, and it improves faster: when $$h$$ gets 10 times smaller, its error falls 100 times, while the one-sided error falls only about 10 times. So use the central difference.

The reason is in the [[Taylor Series]]. Expanding both $$f(x + h)$$ and $$f(x - h)$$ and subtracting, the even-order terms cancel:

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

The error is of order $$h^2$$, while the one-sided difference has an error of order $$h$$. For $$f = \tanh$$ at $$x = 0.7$$ with $$h = 10^{-4}$$, the central difference has relative error $$3 \times 10^{-10}$$ and the one-sided one $$6 \times 10^{-5}$$.

Now compare the gradient from your backward pass, $$g_a$$, with the numerical one, $$g_n$$. Use the **relative error** $$\lvert g_a - g_n \rvert / \max(\lvert g_a \rvert, \lvert g_n \rvert)$$, computed in float64. Around $$10^{-7}$$ or smaller is right; $$10^{-2}$$ means the backward pass is wrong. Check a few random coordinates of every parameter tensor, not just one.

## Signals to watch during a run

Once the pipeline is right, the remaining problems are about optimization: the learning rate, the warmup, precision. A few numbers, logged every few steps, show them before the loss does.

**Training and validation loss.** Mini-batch losses are noisy ([[Stochastic Gradient Descent]] explains why), so plot a moving average. Validation loss *below* training loss is common and harmless when dropout or augmentation is active during training only. A validation loss that is suddenly much better than the training loss, or a model that scores far above published results, is more often leakage than genius.

**The global gradient norm.** $$\lVert g \rVert = \big(\sum_i g_i^2\big)^{1/2}$$ over all parameters. In a healthy run it settles into a band after warmup. Spikes in the gradient norm usually come a few steps before loss spikes, so they are an early warning. **Gradient clipping** caps it:

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big).
$$

The direction is unchanged, only the length is capped at $$c$$ (1.0 is a common choice for Transformers). Clipping is a seatbelt for rare bad batches; if it triggers on most steps, the learning rate is too high and clipping is hiding it.

**The update-to-parameter ratio.** A step of 0.001 is small for a weight of 1 and huge for a weight of 0.001. So compare the size of the step with the size of the weights: for each weight tensor, log $$\lVert \Delta\theta \rVert / \lVert \theta \rVert$$ per step. The CS231n notes suggest a ratio of around $$10^{-3}$$ as a rough rule of thumb. Much smaller, and the layer barely learns; much larger, and it is being overwritten every few hundred steps.

With [[Momentum and Adam|Adam]] the ratio is easy to predict:

1. Adam's step for coordinate $$i$$ is $$\eta\, \hat m_i / (\sqrt{\hat v_i} + \epsilon)$$. When gradients are consistent, $$\hat m_i / \sqrt{\hat v_i} \approx \pm 1$$, so each coordinate moves by about $$\eta$$.
2. A tensor with $$n$$ entries that each move by $$\eta$$ has an update of length $$\eta \sqrt{n}$$.
3. Let $$\operatorname{rms}(\theta)$$ be the root mean square of the entries, their typical size. The tensor itself then has length $$\sqrt{n}\, \operatorname{rms}(\theta)$$.

Dividing the two lengths, $$\sqrt{n}$$ cancels:

$$
\frac{\lVert \Delta\theta \rVert}{\lVert \theta \rVert} \approx \frac{\eta \sqrt{n}}{\sqrt{n}\, \operatorname{rms}(\theta)} = \frac{\eta}{\operatorname{rms}(\theta)} .
$$

With $$\eta = 3 \times 10^{-4}$$ and weights of RMS 0.02 this is 0.015 per step. It is an upper bound: noisy gradients make $$\lvert \hat m_i \rvert / \sqrt{\hat v_i}$$ well below 1. The ratio is most useful *per layer*: one layer whose ratio is 100 times the others (often the embedding or the output layer) is where instability starts.

**Activation statistics.** The mean and standard deviation of each layer's output, the fraction of ReLUs that are zero for the whole batch ("dead"), the fraction of tanh or sigmoid units saturated near ±1, the largest logit. [[Initialization and Normalization]] explains what healthy values look like: standard deviations of order 1 that do not grow or shrink with depth. In Transformers, watch the attention logits $$q^\top k / \sqrt{d}$$ and the output logits: a steady upward drift is a known precursor of divergence.

**Evaluation mode.** A model that does well in training mode and badly in evaluation mode usually has a [[Batch Normalization]] problem: its running statistics differ from the batch statistics. This happens when each batch holds samples from a single source, for example all frames of one video or all crops of one large image. The batch statistics then describe that source's lighting and colour, so the model learns to rely on them, and the running averages used at evaluation describe no source at all. Mix sources within a batch or use a normalization that does not depend on the batch (layer or group normalization).

## Spotting a bad learning rate

The learning rate causes more failed runs than any other setting. On a quadratic with curvature $$a$$, [[Gradient Descent]] multiplies the error by $$1 - \eta a$$ each step, so it diverges when $$\eta > 2/a$$. A network has many curvatures, and the largest one, $$\lambda_{\max}$$ of the [[Hessian]], sets the limit $$\eta < 2/\lambda_{\max}$$. The symptoms in practice:

- **Too low**: the loss falls slowly and almost linearly, and still falls steeply when the run ends. Increasing $$\eta$$ by 3 to 10 times would help.
- **Slightly too high**: the loss falls fast at first, then plateaus at a high value and is noisy. The iterate bounces across a valley instead of going down it.
- **Far too high**: the loss rises or becomes NaN within a few steps.

Figure 2 sketches these shapes as loss curves, the form in which you will meet them in a real run.

<figure class="nb-fig">
<img src="/assets/img/notebook/debugging-training-learning-rates.jpg" alt="Sketch of loss against epoch for four learning rates. Very high (yellow): the loss rises sharply after the first few steps. Low (blue): the loss falls almost linearly and is still decreasing at the end. High (green): the loss drops very fast and then flattens at a high plateau. Good (red): the loss falls quickly and keeps decreasing to the lowest value." width="400" loading="lazy">
<figcaption>Figure 2. Typical loss curves for different learning rates (a schematic, not a measured run). A low rate gives slow, nearly linear progress; a high rate drops fast and then stalls at a worse loss; a very high rate blows up; a good rate drops fast and keeps improving.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-3/">CS231n: Neural Networks Part 3</a>, Stanford. MIT licence.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.21,"momentum":0,"steps":30,"start":[-4,2.5]}'></div>
<figcaption>Try it: the loss ½(x² + 10y²) has curvatures 1 and 10, so the stability limit is η &lt; 2/10 = 0.2. At η = 0.21 the steep direction (y) overshoots more each step and diverges, while the shallow direction (x) is still converging slowly. Lower η to 0.19: the y-coordinate now zig-zags but converges. The largest curvature sets the limit, and the smallest curvature then sets how slowly you make progress.</figcaption>
</figure>

This is also why a run can diverge late. The sharpness $$\lambda_{\max}$$ is not fixed during training; it can grow until it reaches the stability limit for the current $$\eta$$. Warmup exists for the same reason at the start of training (see [[Stochastic Gradient Descent]]). How to choose $$\eta$$ in the first place is the topic of [[Hyperparameter Tuning]].

## NaN hunting

A NaN ("not a number") in the loss is not a gradual failure: one NaN in one parameter turns every later output into NaN. The first non-finite value is the one to find, because everything downstream is a consequence.

**Where NaNs and infinities come from.** From [[Numerical Stability]] and [[Floating-Point Numbers]]:

- $$\log 0$$ gives $$-\infty$$, and $$0 \cdot \infty$$ or $$\infty - \infty$$ gives NaN. Computing `log(softmax(z))` in two steps instead of log-softmax is the classic case.
- Dividing by a standard deviation that is 0, for example normalizing a constant input (a blank white image) without an $$\epsilon$$.
- $$\sqrt{x}$$ of a slightly negative number caused by rounding, and its gradient $$1/(2\sqrt{x})$$ at $$x = 0$$.
- $$e^{x}$$ overflow. fp16's largest value is 65,504, so $$e^{x}$$ overflows for $$x > \ln 65504 = 11.09$$; fp32 overflows above $$x \approx 88.7$$. An attention logit of 12 in fp16 without the max shift is already infinite.
- A corrupted input: a truncated image file, a NaN in a metadata column, a sequence of length 0.

**How to find it.**

1. Make it reproducible. Fix all seeds and save the batch and the checkpoint from just before the failure. A NaN you can replay in a minute is easy to find.
2. Check the inputs of that batch for non-finite values and absurd ranges first.
3. Add forward hooks that assert every module's output is finite, and run the batch. The first module that fails is where to look. PyTorch's anomaly detection (`torch.autograd.set_detect_anomaly(True)`) watches the backward pass, but only for NaN: it raises an error at the first backward operation that returns one. An infinity passes unnoticed, so an infinite gradient of $$\sqrt{x}$$ at $$x = 0$$ is reported only at the later operation that turns it into NaN. It slows training a lot, so use it only while replaying.
4. With fp16 [[Mixed-Precision Training]], a dynamic loss scaler skips steps whose gradients contain infinities and lowers the scale. An occasional skipped step is normal. Many consecutive skips mean a real overflow in the forward pass, which no loss scale will fix; bf16, with fp32's exponent range, avoids most of these.

## Loss spikes

Large runs, especially Transformer pretraining, show a characteristic failure: the loss is falling smoothly, then jumps up sharply within a few steps. Sometimes it recovers in a few hundred steps. Sometimes it never comes back to the old curve, or it diverges to NaN.

Common causes:

- **Learning rate at the edge of stability**: the peak rate is too high, or the warmup too short.
- **A bad batch**: corrupted or extremely repetitive data, an unusually long sequence, one data source oversampled. If the spike happens at the same step in two runs with the same data order but different seeds, suspect the data.
- **Growing logits**: attention logits or output logits drifting upward until a softmax saturates and its gradients become huge or vanish.
- **Adam's stale second moment**: explained below.

### Why Adam can take a huge step

[[Momentum and Adam|Adam]] moves each coordinate by $$\eta\, m / \sqrt{v}$$. Here $$m$$ is a running average of the gradients and $$v$$ a running average of their squares. Dividing by $$\sqrt{v}$$, the recent typical gradient size, normally keeps every step near $$\eta$$.

The problem is the word "recent". With the default decay $$\beta_2 = 0.999$$, $$v$$ changes by only 0.1% of the way per step. If the gradient suddenly becomes much larger, $$m$$ reacts first and $$v$$ is still small, so the step is too large.

**By hand.** A coordinate has had the gradient $$g_0$$ for a long time, so $$m = g_0$$, $$v = g_0^2$$ and the step is $$\eta$$. Then a rare token or a rare feature gives one gradient of $$100\, g_0$$. With $$\beta_1 = 0.9$$, one update gives

$$
m = 0.9\, g_0 + 0.1 \cdot 100\, g_0 = 10.9\, g_0,
$$

$$
v = \beta_2\, g_0^2 + (1 - \beta_2)\, 10^4 g_0^2 .
$$

The size of the step depends on $$\beta_2$$:

| $$\beta_2$$ | $$v$$ | $$\sqrt{v}$$ | step $$\eta\, m / \sqrt{v}$$ |
|---|---|---|---|
| 0.999 | $$(0.999 + 10)\, g_0^2 = 11.0\, g_0^2$$ | $$3.32\, g_0$$ | $$\eta \cdot 10.9 / 3.32 = 3.3\,\eta$$ |
| 0.95 | $$(0.95 + 500)\, g_0^2 = 501\, g_0^2$$ | $$22.4\, g_0$$ | $$\eta \cdot 10.9 / 22.4 = 0.49\,\eta$$ |

With the long memory, the step is more than three times the normal size. With the shorter memory, $$v$$ catches up with the new gradient scale at once.

**The extreme case.** Suppose the gradient was zero for thousands of steps, so $$m \approx 0$$ and $$v \approx 0$$. The first non-zero gradient then gives a step of $$\eta (1 - \beta_1) / \sqrt{1 - \beta_2}$$, whatever its size. That is $$3.2\,\eta$$ for $$\beta_2 = 0.999$$ and $$0.45\,\eta$$ for $$\beta_2 = 0.95$$. This is one reason large language models are commonly trained with $$\beta_2 = 0.95$$ instead of the default 0.999.

### What to do about spikes

- Lower the peak learning rate, lengthen the warmup, and make sure gradient clipping is on.
- Lower $$\beta_2$$ (0.95), and keep $$\epsilon$$ from being far below the typical $$\sqrt{v}$$, since a tiny denominator amplifies everything.
- Normalize queries and keys before the dot product ("QK-norm") so attention logits cannot grow without bound.
- Add a small auxiliary **z-loss** $$\alpha \log^2 Z$$, where $$Z = \sum_k e^{z_k}$$ is the softmax normalizer of the output layer, so the logits stay near a fixed scale. PaLM used $$\alpha = 10^{-4}$$.
- As a last resort, restart from a checkpoint a little before the spike and skip the batches around it. The PaLM report describes doing exactly this: restarting about 100 steps before a spike and skipping roughly 200 to 500 batches, after which the spike did not recur. The authors did not blame the data itself: the same batches, replayed from an earlier checkpoint, caused no spike.

Write down every spike, its step and what you changed. If spikes keep appearing at different steps after you skipped data, the data is not the cause.

## Working habits that prevent bugs

- **Change one thing at a time.** If five changes go in together and the result is worse, you have learned nothing about any of them.
- **Start from something that works.** Reproduce a published or internal baseline on a small configuration before adding your idea. Your number should match within the seed-to-seed spread ([[Experiments and Statistics]] explains how big that is). If it does not, the difference is in your pipeline, and it will contaminate every later comparison.
- **Fix seeds and log everything**: the code version, the config, the data version, the seed, the loss curves. Note that bitwise reproducibility on GPUs needs deterministic kernels, which are slower; seeds alone make runs *statistically* comparable, not identical.
- **Make the small run fast.** A configuration that trains in 5 minutes on one GPU lets you test 50 hypotheses in a day; one that takes a day lets you test one.
- **Distrust results that are too good.** A model that reaches 0.99 AUC on a task where experts disagree has probably found a shortcut: the device that captured the input, text burned into the image, a watermark, the same user or patient in both splits. [[Distribution Shift]] covers how to test for this.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A freshly initialized 100-class classifier logs a first loss of 19. What should it have been, and what does 19 suggest?</summary>

About $$\ln 100 = 4.61$$, the cross-entropy of a uniform prediction. A loss of 19 means the initial logits are large and the network is confidently wrong: usually an output layer initialized at too large a scale, or unnormalized inputs. Initialize the last layer small and normalize the inputs ([The loss at step 0 is predictable](#the-loss-at-step-0-is-predictable)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With augmentation, dropout and weight decay switched off, your network cannot drive the loss to near zero on a batch of four examples. Should you tune the learning rate next?</summary>

Mostly no: a network with millions of parameters should memorize four examples, so this points to a bug. Check, in order, that the labels match the inputs, that the loss compares the right things (no softmax applied twice, no off-by-one class indices), that all parameters are in the optimizer and not frozen or detached, and that gradients are zeroed once per step. Only a learning rate wildly off by orders of magnitude would explain it ([Overfit a single batch](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">As a leakage check, you give every user in a photo dataset one random label, the same for all of that user's photos, and train. Validation accuracy comes out clearly above chance. What does that tell you?</summary>

The same users are on both sides of the split. The random label says nothing about a photo except whose it is, so with many validation users only a model that recognizes users it met in training can beat chance. (With two labels and only ten validation users, luck alone can give 70% or more in about one run in six.) Split by user and repeat the test. Had you shuffled the labels photo by photo, two photos of one user would carry unrelated labels, and the test would have missed this leak ([Overfit a single batch](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your loss turns NaN at step 41,200. After saving the checkpoint and the batch from just before it, which PyTorch call helps find the backward operation that produced the first NaN, and why not leave it on for the whole run?</summary>

`torch.autograd.set_detect_anomaly(True)`. It checks the output of every backward operation and raises an error at the first one that returns NaN, but it slows training a lot, so turn it on only while replaying the saved batch. Check that batch's inputs first, and use forward hooks for the forward pass ([NaN hunting](#nan-hunting)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can lowering Adam's $$\beta_2$$ from 0.999 to 0.95 reduce loss spikes?</summary>

Adam divides by $$\sqrt{v}$$, a slow running average of squared gradients. When a coordinate that had tiny gradients suddenly gets a large one, a long memory leaves $$v$$ too small and the step becomes several times $$\eta$$: about $$0.1/\sqrt{0.001} = 3.2\,\eta$$ from a zero history. With $$\beta_2 = 0.95$$, $$v$$ catches up at once and the step is about $$0.45\,\eta$$ ([Why Adam can take a huge step](#why-adam-can-take-a-huge-step)).

</details>

## Learn more

- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): gradient checks (relative error, central differences), sanity checks (loss at chance, overfitting a tiny subset) and "babysitting the learning process", including the update-to-weight ratio.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): the makemore lecture "Activations & Gradients, BatchNorm" works through the initial loss, saturated activations and update-to-data ratios on a real model.
- [Andrej Karpathy, A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/): the "become one with the data, then overfit, then regularize" procedure this note follows.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 11 "Practical Methodology", section 11.5 on debugging strategies.
- [Chowdhery et al., PaLM](https://arxiv.org/abs/2204.02311): the training-instability paragraph (loss spikes, restarting and skipping batches) and the z-loss.
