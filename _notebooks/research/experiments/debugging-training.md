---
title: Debugging Training
updated: 2027-01-02
order: 1
tags: [experiments, debugging]
aliases: [Training Instability, Loss Spikes]
---
> **Why it matters.** A buggy training run rarely crashes. It trains, the loss goes down, and the accuracy ends up a few points lower than it should be, or the model learns a shortcut: it uses a cue that happens to go with the right answer in your data, such as a watermark. Such bugs can cost weeks, because nothing tells you that they are there. This note gives a fixed order of checks that take minutes, and a few numbers to watch during training, so that you find most of them before you pay for a full run.

**Builds on:** [[Stochastic Gradient Descent]] · [[Initialization and Normalization]] · [[Backpropagation]] · [[Mixed-Precision Training]] · [[Numerical Stability]]<br>**Leads to:** [[Hyperparameter Tuning]] · [[Experiments and Statistics]] · [[Data Quality]] · [[Monitoring GPUs]] · [[Experiment Tracking and Reproducibility]]
{: .nb-path}

## Why training bugs are silent

Ordinary code fails loudly: a wrong index throws an exception and a wrong formula gives a wrong number that a test catches. Training a neural network hides errors instead. Gradient descent adjusts millions of parameters to lower whatever loss it is given, and it does so even when the data or the code is wrong. The network then partly works around the mistake:

- If the inputs are normalized with the wrong mean, all of them are shifted by the same amount. The bias of the first layer, a learned number added to its output, can learn to undo part of this shift.
- If a quarter of the labels are shuffled against their images, the model fits the other three quarters and reaches a lower accuracy.
- If the augmentation (random changes to the training images) flips images left to right but the task is left versus right, the model learns to ignore the cue it needed.
- A language model learns to predict the next token, and its causal mask hides all later tokens from each position. If the mask is missing, every position can see the token it must predict. The model only has to copy it, so the training loss falls fast, close to zero. It looks like a great run.

In each case the loss goes down, so a falling loss does not show that the code is right. You have to check *predictions you can make in advance*: what the loss should be at step 0 (before any training), that the network can memorize a handful of examples, and that your code reproduces the known score of a baseline, a simple existing method. Each check tests only a small part of the code, so a check that fails also tells you where to look. Figure 1 puts the checks in order, from the cheapest to the most expensive.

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
<text class="ts tc" x="320.0" y="121">wrong loss function</text>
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
<figcaption>Figure 1. A debugging order, cheapest first. Each box is a prediction you can check; the line under it (✗) names what a failure usually means. In the boxes, C is the number of classes, "aug/reg" means augmentation and regularization, "grad norm" is the size of the gradient, and LR is the learning rate; the sections below explain each check. Do not move on until the current check passes. A bug that box 3 finds in a minute shows up in box 5 only as a run that is somewhat worse than it should be, without telling you why.</figcaption>
</figure>

## Look at what the model actually sees

Most training bugs are data bugs, and the only reliable way to find them is to look at the data *at the point where it enters the model*: after loading, decoding, cropping, augmentation and normalization, as the tensor (the array of numbers) passed to `forward`, the function that runs the model. Plotting files from disk does not count, because the bug is usually in the code between the disk and the model.

Take one batch and undo the normalization: multiply by the standard deviation and add the mean, so that the images look like images again. Then display every example with its label. Check:

- **Labels match inputs.** Shuffling the image list but not the label list, or sorting one of them, breaks the pairing. A related problem appears with weak labels, which describe a whole image and not its parts: crops cut from a large image inherit the image's label, so a crop of empty sky from a photo labelled "bird" is labelled "bird" (that is the setting [[Multiple Instance Learning]] is built for).
- **Value ranges.** Four common mistakes: pixel values from 0 to 255 where the model expects 0 to 1; normalizing twice, for example with the mean and standard deviation of the ImageNet photos on images that were already normalized; arithmetic in uint8, a number type that only holds 0 to 255 and starts again at 0 after that, so 200 + 100 gives 300 − 256 = 44; and colour channels in the order blue, green, red (BGR) where the model expects red, green, blue (RGB).
- **Augmentation keeps the label true.** A random crop of a 512 × 512 photo down to 224 × 224 may leave out the small object that the label is about. Random colour changes (colour jitter) strong enough to turn a red traffic light green changes the label, and a horizontal flip does the same to a left-turn sign or a handwritten letter.
- **Batches differ.** A data loader that returns the same batch every step gives a training loss that drops to zero, because the model memorizes this one batch, and a validation loss that does not improve. It happens when the random seed is reset for every batch, or when the loop restarts the loader at every step and always takes its first batch.
- **Shapes are what you think.** Take a batch of 32 predictions of shape (32, 1) and subtract 32 targets of shape (32,). NumPy and PyTorch stretch both shapes (broadcasting) and return a 32 × 32 table with every prediction minus every target, not 32 differences. The mean of its squares is still a number and still decreases, but it pulls each prediction towards the average of all targets in the batch.

Also print a few summary statistics of the whole training set: the class frequencies, the range of every input feature, the number of exact duplicates. One batch is too small to show a class that is almost missing, a feature with an impossible value or a file that was copied twice. [[Data Quality]] continues from here.

## The loss at step 0 is predictable

Before training, the network knows nothing, so a well-initialized classifier should predict roughly the same distribution for every input. Its last layer gives one score per class, called a logit, and softmax turns the logits into probabilities. If all logits are close to zero, all $$C$$ classes get the same probability, $$p_k = 1/C$$ for every class $$k$$. The cross-entropy loss $$\ell$$ of an example is minus the logarithm of the probability given to its correct class $$y$$, so it is the same for every example (log is the natural logarithm, ln):

$$
\ell = -\log p_y = -\log \frac{1}{C} = \ln C.
$$

So the first logged loss should be close to $$\ln C$$. The table gives it for two image datasets, CIFAR-10 and ImageNet, and for language models, which choose the next token from their whole vocabulary:

| task | classes $$C$$ | expected initial loss |
|---|---|---|
| binary classification | 2 | 0.693 |
| CIFAR-10 | 10 | 2.303 |
| ImageNet | 1,000 | 6.908 |
| language model, 32,000-token vocabulary | 32,000 | 10.37 |
| language model, 50,257-token vocabulary (GPT-2) | 50,257 | 10.82 |

What a mismatch means:

- **Much higher than $$\ln C$$** (say 15 for a 10-class problem, where $$\ln 10 = 2.3$$): the initial logits are far from zero, so the network gives a high probability to a class picked at random, which is wrong for most examples. A usual cause is an output layer whose initial weights are too large, or unnormalized inputs. Training first spends its steps on shrinking the logits. The loss curve then drops steeply and bends into a flat line, the shape of a hockey stick. Initialize the last layer small (or zero) and normalize inputs (see [[Initialization and Normalization]]).
- **Much lower than $$\ln C$$**: a network with random weights knows nothing about the labels, so it cannot do this well. Either its weights are not random, because a trained checkpoint was loaded, or the loss is not what you think. It may be divided by the wrong count, it may receive probabilities where it expects log-probabilities, or padding tokens, which only fill up short sequences, may enter the average with a loss of 0.
- **Stays at $$\ln C$$ for a long time**: the network keeps predicting the same for every input. The labels may have nothing to do with the inputs, for example after a wrong shuffle. The weights may not be updated: a learning rate of 0, a layer that is frozen (excluded from training), or a `detach`, the PyTorch call that stops gradients. Or every ReLU may output 0 for every input ("dead"), which also makes its gradient 0.

### Starting from the class prior

With imbalanced classes there is a better starting point than uniform. Suppose 1% of the images in a defect-inspection dataset show a defect. A network that starts at 50% for every image first has to learn that defects are rare. The first steps go into this one fact, and their gradients are large, because the prediction is far off for 99% of the images.

You already know this fact, so put it into the network. Set the bias of the final layer so that the first prediction is 1% for every image. With the last layer's weights near 0, its output before the sigmoid is just the bias $$b$$, and the prediction is $$p = 1/(1 + e^{-b})$$. Solved for $$b$$ this is $$b = \ln\big(p / (1 - p)\big)$$. For $$p = 0.01$$ it gives $$b = \ln\big(0.01 / 0.99\big) = -4.60$$.

The expected first loss changes too. Each image costs minus the logarithm of the probability given to the right answer:

- 99% of the images have no defect; the network gives "no defect" 0.99, and each costs $$-\ln 0.99 = 0.010$$;
- 1% have a defect, and each costs $$-\ln 0.01 = 4.605$$.

The average is $$0.99 \cdot 0.010 + 0.01 \cdot 4.605 = 0.056$$, against $$\ln 2 = 0.693$$ for a start at 50%. So a first loss near 0.056 means the bias is set correctly.

In general, suppose a share $$\pi_k$$ of the examples belongs to class $$k$$ (here 0.99 and 0.01), and the initial prediction equals these shares. Then the average loss, written $$\mathbb{E}[\ell]$$, is computed in the same way, as share times cost summed over the classes:

$$
\mathbb{E}[\ell] = -\sum_k \pi_k \log \pi_k = H(\pi).
$$

This sum is the [[Entropy]] of the label distribution, written $$H(\pi)$$.

The same check works for regression. A network that outputs about 0 at initialization on standardized targets (mean 0, variance 1) should start with a mean squared error of about 1: predicting 0 makes the error equal to the target, and the average squared target is its variance, 1.

## Overfit a single batch

The next test takes a few minutes and exercises the whole training code: data, model, loss, gradients and update. Take 2 to 8 training examples and switch off everything that makes memorizing harder: data augmentation, dropout, weight decay (which pulls weights towards 0) and label smoothing (which asks for, say, 90% confidence instead of 100%). Then train on that one batch over and over. A network with millions of parameters has more than enough freedom to memorize 8 examples, so the training loss must fall to nearly zero and every label must be predicted correctly.

If it cannot, something is broken, and fine adjustments of the hyperparameters will not fix it. The usual suspects:

- the labels are not the ones you think (box 1 of Figure 1);
- the loss compares the wrong things: class numbers that are off by one, or a softmax applied twice, once in the model and once more inside the loss function, which keeps the predicted probabilities away from 1;
- some parameters are never updated, because they were not given to the optimizer, are frozen, or get no gradient after a `detach`;
- the gradient is never reset to zero. PyTorch adds each new gradient to the old one, so every step then follows the sum of all past gradients. Or it is reset in the wrong place, between computing it and using it;
- the learning rate is wrong by a factor of 10, 100 or more.

Once one batch works, grow the data in steps: one batch, then a few hundred examples, then the full set. The few hundred examples should also be memorized. On the full set the training loss should fall steadily, and the validation loss should fall with it, at least at first.

A second test looks for **leakage**, information about the validation examples that reaches the model during training. It is the **random-label test**. Replace the labels with random ones and train. A large network can still memorize the training set, but random labels contain nothing that could be learned about new examples. So validation accuracy must stay at chance, for example 50% with two equally frequent classes. If it is clearly higher, something leaks. How you draw the labels decides which leaks the test can see:

- Labels shuffled before any preprocessing expose a step that looked at the labels of all rows, such as choosing the input features that agree best with the labels before splitting off the validation set. That choice then fits the random validation labels too.
- Duplicates, or the same user or patient on both sides, show up only if all copies of an item, or all rows of one user, get the same random label. If every row gets its own label, the copy in the validation set carries a different label from the one that was memorized, and accuracy stays at chance in spite of the leak.

See [[Train, Validation and Test Sets]] on leakage.

**Check what depends on what.** The tests so far cannot see that a language model lacks its causal mask, the rule that hides later tokens. An untrained model still starts at $$\ln C$$, and one batch is memorized with or without the mask. So ask directly which inputs an output depends on. The gradient answers this: if changing an input cannot change the output, the gradient of the output with respect to that input is exactly zero.

1. Run one batch forward.
2. Pick one example and one position $$t$$ in its sequence, and sum the logits there.
3. Call `backward` on that sum, which computes the gradients, and look at the gradient with respect to the input embeddings, the vectors that represent the input tokens.

The logits at position $$t$$ may depend on the tokens up to $$t$$ in the same example, and on nothing else. So the gradient must be exactly zero at every position after $$t$$, and for every other example in the batch. If it is not:

- **Non-zero after $$t$$**: the mask is missing or off by one.
- **Non-zero in another example**: a reshape or a transpose has mixed up the batch dimension, or [[Batch Normalization|batch normalization]] is in training mode, where it normalizes each example with the mean and spread of the whole batch, so mixing is expected.

Andrej Karpathy's "Recipe for Training Neural Networks", listed under [Learn more](#learn-more), recommends this check.

### Checking a gradient by finite differences

PyTorch derives gradients for you. If you write a layer with your own code for the backward pass (the computation of its gradient), that gradient can be wrong without any error message. To check it, estimate the gradient a second way: nudge the input by a small $$h$$ and see how much the output changes.

Try it on $$f(x) = x^3$$ at $$x = 2$$, where the derivative $$3x^2$$ is $$3 \cdot 4 = 12$$. There are two ways to nudge:

| | formula | $$h = 0.1$$ | $$h = 0.01$$ |
|---|---|---|---|
| one-sided difference | $$\big(f(x+h) - f(x)\big)/h$$ | 12.61 | 12.0601 |
| **central difference** | $$\big(f(x+h) - f(x-h)\big)/(2h)$$ | 12.01 | 12.0001 |

For $$h = 0.1$$ the values needed are $$2.1^3 = 9.261$$, $$2^3 = 8$$ and $$1.9^3 = 6.859$$. The one-sided difference is $$(9.261 - 8)/0.1 = 12.61$$ and the central one $$(9.261 - 6.859)/0.2 = 12.01$$.

The central difference is closer to 12, and it improves faster. When $$h$$ gets 10 times smaller, its error falls 100 times, from 0.01 to 0.0001. The one-sided error falls only about 10 times, from 0.61 to 0.0601. So use the central difference.

The reason is in the [[Taylor Series]], which writes $$f(x + h)$$ as $$f(x) + h f'(x) + \frac{h^2}{2} f''(x) + \frac{h^3}{6} f'''(x) + \dots$$ For $$f(x - h)$$ the terms with $$h$$ and $$h^3$$ change sign and the others stay. When we subtract the two, $$f(x)$$ and the $$h^2$$ term cancel. Dividing by $$2h$$ leaves

$$
\frac{f(x + h) - f(x - h)}{2h} = f'(x) + \frac{h^2}{6} f'''(x) + O(h^4)
$$

The error is about $$\frac{h^2}{6} f'''(x)$$; the remainder $$O(h^4)$$ shrinks like $$h^4$$. For $$x^3$$ the third derivative is 6, so the error is $$h^2$$, which is the 0.01 and 0.0001 above. In the one-sided difference the $$h^2$$ term does not cancel, and after dividing by $$h$$ its error is proportional to $$h$$.

In code $$h$$ is much smaller. For $$f = \tanh$$ at $$x = 0.7$$ with $$h = 10^{-4}$$, the error divided by the true derivative is $$3 \times 10^{-10}$$ for the central difference and $$6 \times 10^{-5}$$ for the one-sided one.

Now compare the gradient from your backward pass, $$g_a$$, with the numerical one, $$g_n$$. Use the **relative error** $$\lvert g_a - g_n \rvert / \max(\lvert g_a \rvert, \lvert g_n \rvert)$$, the difference as a share of the larger of the two. Compute it in float64 (numbers with about 16 digits), because subtracting two nearly equal values loses digits, and float32 has only about 7. A relative error around $$10^{-7}$$ or smaller means your gradient is right; $$10^{-2}$$ means the backward pass is wrong. Check a few random entries of every parameter tensor, not just one.

## Signals to watch during a run

Once the code passes these checks, the remaining problems are about optimization: the learning rate, the warmup (the first steps, during which the learning rate rises from near 0 to its full value) and the number format used for the calculations. A few numbers, logged every few steps, can show such a problem before the loss does.

**Training and validation loss.** Mini-batch losses are noisy ([[Stochastic Gradient Descent]] explains why), so plot a moving average. Validation loss *below* training loss is common and harmless when dropout or augmentation is active during training only, because they make the training examples harder than the validation examples. If you use neither and the validation loss is still much lower, or the model scores far above published results, suspect leakage first.

**The global gradient norm.** This is the length of the whole gradient, $$\lVert g \rVert = \big(\sum_i g_i^2\big)^{1/2}$$, where $$g_i$$ is the gradient of parameter $$i$$ and the sum runs over all parameters of the model. In a healthy run it stays within a fairly constant range after warmup. A sudden jump in it usually comes a few steps before a jump in the loss, so it is an early warning. **Gradient clipping** sets an upper limit $$c$$ on this length. In the update, $$g$$ is replaced by

$$
g \leftarrow g \cdot \min\Big(1, \frac{c}{\lVert g \rVert}\Big).
$$

With $$c = 1$$, a common choice for Transformers, a gradient of length 5 is multiplied by $$1/5$$ and gets length 1, while a gradient of length 0.8 stays as it is. The direction never changes. Clipping is meant for rare bad batches. If it acts on most steps, most of your steps are smaller than the learning rate you set, and the cause is usually a learning rate that is too high.

**The update-to-parameter ratio.** A step of 0.001 is small for a weight of 1 and huge for a weight of 0.001. So compare the size of the step with the size of the weights: for each weight tensor $$\theta$$, log $$\lVert \Delta\theta \rVert / \lVert \theta \rVert$$ per step, where $$\Delta\theta$$ is the change made by that step. The notes of the Stanford course CS231n suggest a ratio of around $$10^{-3}$$ as a rough rule of thumb: one step changes the weights by about a thousandth of their size. With a much smaller ratio the layer barely learns. With a much larger one, such as $$10^{-2}$$, a hundred steps in the same direction would already add up to the size of the weights themselves.

With [[Momentum and Adam|Adam]] the ratio is easy to predict:

1. Adam's step for weight $$i$$ is $$\eta\, \hat m_i / (\sqrt{\hat v_i} + \epsilon)$$. Here $$\eta$$ is the learning rate, $$\hat m_i$$ a running average of the weight's recent gradients, $$\hat v_i$$ a running average of their squares, and $$\epsilon$$ a tiny number that prevents division by zero. If the gradient is nearly the same at every step, say always 0.3, then $$\hat m_i = 0.3$$ and $$\sqrt{\hat v_i} = \sqrt{0.09} = 0.3$$. The ratio $$\hat m_i / \sqrt{\hat v_i}$$ is then 1 (or −1 for a negative gradient), so each weight moves by about $$\eta$$.
2. A tensor with $$n$$ entries that each move by $$\eta$$ has an update of length $$\sqrt{n \cdot \eta^2} = \eta \sqrt{n}$$.
3. Let $$\operatorname{rms}(\theta)$$ be the root mean square of the entries, their typical size. The tensor itself then has length $$\sqrt{n}\, \operatorname{rms}(\theta)$$.

Dividing the two lengths, $$\sqrt{n}$$ cancels:

$$
\frac{\lVert \Delta\theta \rVert}{\lVert \theta \rVert} \approx \frac{\eta \sqrt{n}}{\sqrt{n}\, \operatorname{rms}(\theta)} = \frac{\eta}{\operatorname{rms}(\theta)} .
$$

Take a learning rate of $$\eta = 3 \times 10^{-4}$$ and weights with a typical size of 0.02. The ratio is then $$0.0003 / 0.02 = 0.015$$ per step, 15 times the rule of thumb. The measured ratio is normally lower. Real gradients change sign from step to step, so positive and negative values partly cancel in $$\hat m_i$$ but not in the squares in $$\hat v_i$$, and $$\lvert \hat m_i \rvert / \sqrt{\hat v_i}$$ stays well below 1. The ratio is most useful *per layer*: one layer whose ratio is 100 times the others (often the embedding or the output layer) is where instability starts.

**Activation statistics.** Log the mean and standard deviation of each layer's output, the share of ReLUs that output 0 for the whole batch ("dead"), the share of tanh or sigmoid units at the flat ends of their curve, where the gradient is almost 0 ("saturated"), and the largest logit. [[Initialization and Normalization]] explains what healthy values look like: standard deviations around 1 that do not grow or shrink from layer to layer. In Transformers, also watch the output logits and the attention logits $$q^\top k / \sqrt{d}$$, the scores that compare a query vector $$q$$ with a key vector $$k$$ of length $$d$$ before the softmax. If they drift upward steadily, the run may be about to diverge, that is, its loss may start to grow without limit.

**Evaluation mode.** A model that does well in training mode and badly in evaluation mode usually has a [[Batch Normalization]] problem. In training mode this layer normalizes with the mean and variance of the current batch (the batch statistics). In evaluation mode it uses averages of them collected during training (the running statistics). Trouble starts when the two differ, for example when each batch holds samples from a single source, such as all frames of one video or all crops of one large image. The batch statistics then describe that source's lighting and colour, and the model learns to rely on them. The running averages used at evaluation mix all sources and fit none of them. Mix sources within a batch or use a normalization that does not depend on the batch (layer or group normalization).

## Spotting a bad learning rate

The learning rate causes more failed runs than any other setting. The simplest case shows why too high a rate fails. Take the loss $$\frac{a}{2} x^2$$, a bowl with its minimum at 0. The number $$a$$ is its curvature, which says how steep the walls are. Its gradient is $$ax$$, so one step of [[Gradient Descent]] goes from $$x$$ to $$x - \eta a x = (1 - \eta a)\,x$$. The distance to the minimum is multiplied by $$1 - \eta a$$ at every step. With $$a = 10$$ and $$\eta = 0.1$$ the factor is 0, and we arrive in one step. With $$\eta = 0.3$$ it is −2, and each step lands on the other side, twice as far away. The distance grows whenever the factor is below −1, which means $$\eta > 2/a$$.

The loss of a network curves differently in different directions. The largest curvature, written $$\lambda_{\max}$$ because it is the largest eigenvalue of the [[Hessian]] (the matrix of second derivatives), sets the limit $$\eta < 2/\lambda_{\max}$$. The symptoms in practice:

- **Too low**: the loss falls slowly and almost linearly, and still falls steeply when the run ends. Try an $$\eta$$ that is 3 to 10 times higher.
- **Slightly too high**: the loss falls fast at first, then plateaus at a high value and is noisy. The weights jump back and forth between the walls of a valley instead of going down along it.
- **Far too high**: the loss rises within a few steps, or becomes NaN ("not a number", the result of an undefined calculation; see [below](#nan-hunting)).

Figure 2 sketches these shapes as loss curves. An epoch, on its horizontal axis, is one pass over the training set.

<figure class="nb-fig">
<img src="/assets/img/notebook/debugging-training-learning-rates.jpg" alt="Sketch of loss against epoch for four learning rates. Very high (yellow): the loss rises sharply after the first few steps. Low (blue): the loss falls almost linearly and is still decreasing at the end. High (green): the loss drops very fast and then flattens at a high plateau. Good (red): the loss falls quickly and keeps decreasing to the lowest value." width="400" loading="lazy">
<figcaption>Figure 2. Typical loss curves for different learning rates (a schematic, not a measured run). A low rate gives slow, nearly linear progress; a high rate drops fast and then stalls at a worse loss; a very high rate blows up; a good rate drops fast and keeps improving.
<span class="nb-credit">Source: Andrej Karpathy, <a href="https://cs231n.github.io/neural-networks-3/">CS231n: Neural Networks Part 3</a>, Stanford. MIT licence.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="gradient-descent" data-config='{"a":1,"b":10,"lr":0.21,"momentum":0,"steps":30,"start":[-4,2.5]}'></div>
<figcaption>Try it: the loss ½(x² + 10y²) has curvatures 1 and 10, so the stability limit is η &lt; 2/10 = 0.2. At η = 0.21 each step multiplies y by 1 − 0.21 · 10 = −1.1, so y jumps to the other side and grows by 10%, while x is multiplied by 1 − 0.21 = 0.79 and shrinks. Lower η to 0.19: y is now multiplied by −0.9, so it still changes sides at every step but gets smaller. The largest curvature sets the limit, and the smallest curvature then sets how slowly you make progress.</figcaption>
</figure>

The limit also explains why a run can diverge after thousands of good steps. The largest curvature $$\lambda_{\max}$$, also called the sharpness, changes during training. It can grow until $$2/\lambda_{\max}$$ falls to the $$\eta$$ you are using. Early in training the curvature can be high too, and this is one reason for warmup, which starts with a small $$\eta$$ (see [[Stochastic Gradient Descent]]). How to choose $$\eta$$ in the first place is the topic of [[Hyperparameter Tuning]].

## NaN hunting

Any calculation with a NaN gives NaN again. So one NaN in one parameter spreads to the outputs, the loss and, after the next update, to nearly all parameters. The value to find is the first one that is not finite, meaning NaN or infinity, because all later ones follow from it.

**Where NaNs and infinities come from.** From [[Numerical Stability]] and [[Floating-Point Numbers]]:

- $$\log 0$$ gives $$-\infty$$, and $$0 \cdot \infty$$ or $$\infty - \infty$$ gives NaN. The classic case is computing `log(softmax(z))` in two steps: a very small probability is rounded to 0, and its logarithm is $$-\infty$$. The function `log_softmax` computes the same thing without this intermediate 0.
- Dividing by a standard deviation that is 0, for example normalizing a constant input (a blank white image) without adding a small number $$\epsilon$$ to the denominator.
- $$\sqrt{x}$$ of a slightly negative number caused by rounding, which gives NaN, and its gradient $$1/(2\sqrt{x})$$ at $$x = 0$$, which is infinite.
- $$e^{x}$$ overflow, a result larger than the number format can hold, which becomes infinity. The largest value in fp16, the 16-bit format, is 65,504, so $$e^{x}$$ overflows for $$x > \ln 65504 = 11.09$$. In the 32-bit format fp32 it overflows above $$x \approx 88.7$$. A logit of 12 is therefore already too much for a softmax in fp16, since $$e^{12} \approx 162{,}755$$. Library softmax functions avoid this by first subtracting the largest logit from all of them, which does not change the result.
- A corrupted input: a truncated image file, a NaN in a metadata column, a sequence of length 0.

**How to find it.**

1. Make it reproducible. Fix all seeds and save the batch and the checkpoint (a copy of the weights and the optimizer state) from just before the failure. A NaN you can replay in a minute is easy to find.
2. Check the inputs of that batch for non-finite values and absurd ranges first.
3. Add forward hooks, functions that PyTorch calls after each layer, let them check that the layer's output is finite, and run the batch. The first layer that fails is where to look. PyTorch's anomaly detection (`torch.autograd.set_detect_anomaly(True)`) watches the backward pass, but only for NaN: it raises an error at the first backward operation that returns one. An infinity passes unnoticed, so an infinite gradient of $$\sqrt{x}$$ at $$x = 0$$ is reported only at the later operation that turns it into NaN. It slows training a lot, so use it only while replaying.
4. With fp16 [[Mixed-Precision Training]], the loss is multiplied by a large number, the loss scale, so that small gradients are not rounded to 0. If the scaled gradients then contain infinities, the loss scaler skips that step and lowers the scale. An occasional skipped step is therefore normal. Many skips in a row mean that the forward pass itself overflows, which no loss scale will fix. The format bf16 avoids most of these overflows, because its largest value is about as large as that of fp32.

## Loss spikes

Long runs of large models, especially the first training of a Transformer on a large text collection (pretraining), can fail in a typical way: the loss is falling smoothly, then jumps up sharply within a few steps. Sometimes it recovers in a few hundred steps. Sometimes it never comes back to the old curve, or it diverges to NaN.

Common causes:

- **A learning rate close to the limit $$2/\lambda_{\max}$$** explained above: the highest rate of the schedule is too high, or the warmup too short.
- **A bad batch**: corrupted or extremely repetitive data, an unusually long sequence, one data source oversampled. If the spike happens at the same step in two runs with the same data order but different seeds, suspect the data.
- **Growing logits**: attention logits or output logits drifting upward until a softmax gives almost all probability to one entry. Its gradient is then nearly 0 when that entry is right, and the loss is very high when it is wrong.
- **Adam's outdated average of squared gradients**: explained below.

### Why Adam can take a huge step

[[Momentum and Adam|Adam]] moves each weight by $$\eta\, m / \sqrt{v}$$, the step from above with the small corrections left out. As before, $$m$$ is a running average of the gradients and $$v$$ a running average of their squares. Dividing by $$\sqrt{v}$$, the recent typical gradient size, normally keeps every step near $$\eta$$.

But $$v$$ can be slow to notice a change. At each step the new $$v$$ is $$\beta_2$$ times the old $$v$$ plus $$1 - \beta_2$$ times the new squared gradient. With the default $$\beta_2 = 0.999$$ the new value counts for only 0.1%. The average $$m$$ is updated the same way with $$\beta_1 = 0.9$$, so there the new gradient counts for 10%. If the gradient suddenly becomes much larger, $$m$$ grows quickly while $$\sqrt{v}$$ is still too small, and the step is too large.

**By hand.** A weight has had the same gradient $$g_0 > 0$$ for a long time, so $$m = g_0$$, $$v = g_0^2$$ and the step is $$\eta\, g_0 / g_0 = \eta$$. Then a rare token in the data gives one gradient that is 100 times larger, $$100\, g_0$$, with the square $$10^4 g_0^2$$. One update gives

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

With $$\beta_2 = 0.999$$ the step is more than three times the normal $$\eta$$. With $$\beta_2 = 0.95$$ the new square counts for 5% instead of 0.1%, so $$v$$ grows enough in this one update to keep the step below $$\eta$$.

**The extreme case.** Suppose the gradient was zero for thousands of steps, so $$m \approx 0$$ and $$v \approx 0$$. The first non-zero gradient $$g$$ then gives $$m = (1 - \beta_1)\,g$$ and $$v = (1 - \beta_2)\,g^2$$. In $$m / \sqrt{v}$$ the $$g$$ cancels, so the step is $$\eta (1 - \beta_1) / \sqrt{1 - \beta_2}$$, whatever the size of $$g$$. That is $$3.2\,\eta$$ for $$\beta_2 = 0.999$$ and $$0.45\,\eta$$ for $$\beta_2 = 0.95$$. This is one reason large language models are commonly trained with $$\beta_2 = 0.95$$ instead of the default 0.999.

### What to do about spikes

- Lower the peak learning rate, lengthen the warmup, and make sure gradient clipping is on.
- Lower $$\beta_2$$, for example to 0.95. Also check $$\epsilon$$, the number Adam adds to $$\sqrt{v}$$. If it is far smaller than the typical $$\sqrt{v}$$, it offers no protection for weights whose $$\sqrt{v}$$ happens to be tiny, and dividing by a tiny number gives a huge step.
- Normalize the query and key vectors before their dot product ("QK-norm"). The attention logits then cannot grow just because the vectors get longer.
- Add a small extra term to the loss, the **z-loss** $$\alpha \log^2 Z$$. Here $$z_k$$ is the output logit of token $$k$$ and $$Z = \sum_k e^{z_k}$$ is the sum that softmax divides by. The term is smallest when $$Z = 1$$, so it holds the logits back from drifting upward together. PaLM, a large language model from Google, used the weight $$\alpha = 10^{-4}$$.
- As a last resort, restart from a checkpoint a little before the spike and skip the batches around it. The PaLM report describes doing exactly this: restarting about 100 steps before a spike and skipping roughly 200 to 500 batches, after which the spike did not recur. The authors did not blame the data itself: the same batches, replayed from an earlier checkpoint, caused no spike.

Write down every spike, its step and what you changed. If spikes keep appearing at different steps after you skipped data, the data is not the cause.

## Working habits that prevent bugs

- **Change one thing at a time.** If five changes go in together and the result is worse, you do not know which of them caused it.
- **Start from something that works.** Reproduce a published or internal baseline on a small configuration before adding your idea. Your number should match up to the variation you get from changing the random seed ([[Experiments and Statistics]] explains how to measure it). If it does not, something in your code or data differs from the original, and it will affect every later comparison.
- **Fix seeds and log everything**: the code version, the config, the data version, the seed, the loss curves. Fixed seeds alone do not make two GPU runs identical to the last bit, because some GPU operations add numbers in a varying order. PyTorch can switch to versions of these operations that always give the same result, but they are slower. Small differences between two runs with the same seed are therefore normal.
- **Make the small run fast.** A configuration that trains in 5 minutes on one GPU lets you test 50 ideas in a little over 4 hours (50 × 5 = 250 minutes); one that takes a day lets you test one idea per day.
- **Distrust results that are too good.** A model that ranks positives above negatives almost perfectly (an AUC of 0.99, where 1 is perfect) on a task where experts disagree has probably found a shortcut: the device that captured the input, text burned into the image, a watermark, the same user or patient in both splits. [[Distribution Shift]] covers how to test for this.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">A freshly initialized 100-class classifier logs a first loss of 19. What should it have been, and what does 19 suggest?</summary>

About $$\ln 100 = 4.61$$, the cross-entropy when each of the 100 classes gets probability 1/100. A loss of 19 means the initial logits are far from zero and the network gives high probabilities to wrong classes. The usual cause is an output layer with too large initial weights, or unnormalized inputs. Initialize the last layer small and normalize the inputs ([The loss at step 0 is predictable](#the-loss-at-step-0-is-predictable)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">With augmentation, dropout and weight decay switched off, your network cannot drive the loss to near zero on a batch of four examples. Should you tune the learning rate next?</summary>

Mostly no: a network with millions of parameters should memorize four examples, so this points to a bug. Check, in order, that the labels match the inputs, that the loss compares the right things (no softmax applied twice, no off-by-one class indices), that all parameters are in the optimizer and not frozen or detached, and that gradients are zeroed once per step. The learning rate explains it only if it is wrong by a factor of 10, 100 or more ([Overfit a single batch](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">As a leakage check, you give every user in a photo dataset one random label, the same for all of that user's photos, and train. Validation accuracy comes out clearly above chance. What does that tell you?</summary>

The same users are on both sides of the split. The random label says nothing about a photo except whose it is, so with many validation users only a model that recognizes users it met in training can beat chance. (With few users luck is enough. With two labels and ten validation users, guessing is like ten coin flips, and seven or more come out right in about one run in six.) Split by user and repeat the test. Had you shuffled the labels photo by photo, two photos of one user would carry unrelated labels, and the test would have missed this leak ([Overfit a single batch](#overfit-a-single-batch)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your loss turns NaN at step 41,200. After saving the checkpoint and the batch from just before it, which PyTorch call helps find the backward operation that produced the first NaN, and why not leave it on for the whole run?</summary>

`torch.autograd.set_detect_anomaly(True)`. It checks the output of every backward operation and raises an error at the first one that returns NaN, but it slows training a lot, so turn it on only while replaying the saved batch. Check that batch's inputs first, and use forward hooks for the forward pass ([NaN hunting](#nan-hunting)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can lowering Adam's $$\beta_2$$ from 0.999 to 0.95 reduce loss spikes?</summary>

Adam divides its step by $$\sqrt{v}$$, where $$v$$ is a running average of squared gradients. With $$\beta_2 = 0.999$$ a new squared gradient counts for only 0.1% in $$v$$. When a weight that had tiny gradients suddenly gets a large one, $$v$$ stays too small and the step becomes several times the learning rate $$\eta$$. If the earlier gradients were zero, the new gradient $$g$$ gives $$m = 0.1\,g$$ and $$v = 0.001\,g^2$$, so the step is $$\eta \cdot 0.1/\sqrt{0.001} = 3.2\,\eta$$. With $$\beta_2 = 0.95$$ it is $$\eta \cdot 0.1/\sqrt{0.05} = 0.45\,\eta$$ ([Why Adam can take a huge step](#why-adam-can-take-a-huge-step)).

</details>

## Learn more

- [CS231n notes, Neural Networks Part 3](https://cs231n.github.io/neural-networks-3/): gradient checks (relative error, central differences), sanity checks (loss at chance, overfitting a tiny subset) and "babysitting the learning process", including the update-to-weight ratio.
- [Andrej Karpathy, Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): the makemore lecture "Activations & Gradients, BatchNorm" works through the initial loss, saturated activations and update-to-data ratios (the size of an update divided by the size of the weights) on a real model.
- [Andrej Karpathy, A Recipe for Training Neural Networks](http://karpathy.github.io/2019/04/25/recipe/): the "become one with the data, then overfit, then regularize" procedure this note follows.
- [Deep Learning book](https://www.deeplearningbook.org/), ch. 11 "Practical Methodology", section 11.5 on debugging strategies.
- [Chowdhery et al., PaLM](https://arxiv.org/abs/2204.02311): the training-instability paragraph (loss spikes, restarting and skipping batches) and the z-loss.
