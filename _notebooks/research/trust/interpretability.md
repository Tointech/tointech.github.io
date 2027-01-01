---
title: Interpretability
updated: 2027-01-01
subcategory: trust
order: 1
tags: [data-reliability, interpretability]
aliases: [Saliency Maps, Explainability, Probing]
---

> **Why it matters.** A test score says how often a model is right, not why. Interpretability methods try to answer the why: which pixels drove this prediction, what a hidden layer encodes, which internal mechanism computes an answer. Their most valuable use in practice is catching a model that is right for the wrong reason, such as an animal classifier that recognizes wolves by the snow behind them, or an X-ray classifier that reads the hospital's text marker in the corner of the image. They are also easy to over-read: many attractive heatmaps fail simple sanity checks, so knowing what each method can and cannot show is part of the skill.

**Builds on:** [[Partial Derivatives and Gradients]] · [[Chain Rule]] · [[Convolutional Neural Networks]] · [[Attention]] · [[Multiple Instance Learning]] · [[Data Quality]] · [[Distribution Shift]]<br>**Leads to:** [[Practice]] · [[Mechanistic Interpretability]] · [[AI Safety and Alignment]]
{: .nb-path}

## Three questions

"Explaining a model" covers three different questions, with different tools:

1. **Attribution.** For this input, which parts of it mattered for this output? Answered by saliency maps, integrated gradients, class activation maps, and in [[Multiple Instance Learning]] by attention heatmaps over instances.
2. **Representation.** What information does a layer encode, and does it encode a concept we care about? Answered by probes and concept vectors.
3. **Mechanism.** What algorithm does the network implement internally? Answered by mechanistic interpretability: features, circuits and causal interventions.

The questions get harder and the answers more complete as you go down the list. A useful attitude for all three: an interpretation is a hypothesis about the model, and it should be tested like one.

## Gradients as attributions

### The linear case

Start where everything is clear. For a linear score $$f(x) = w^\top x + b$$, the contribution of feature $$i$$ is $$w_i x_i$$, and the contributions add up exactly to $$f(x) - b$$. Two natural attributions recover this. The **gradient** $$\partial f / \partial x_i = w_i$$ says how sensitive the output is to feature $$i$$; **gradient times input** $$x_i\, \partial f / \partial x_i = w_i x_i$$ says how much feature $$i$$ actually contributed, relative to an input of zero.

### Saliency maps for deep networks

For a deep network with class score $$f_c(x)$$ (usually the logit, before the [[Softmax]]), the **saliency map** is the gradient $$\nabla_x f_c(x)$$, computed with one backward pass ([[Backpropagation]]), and displayed as its absolute value per pixel. It is the linear approximation of the network around $$x$$, a first-order [[Taylor Series|Taylor expansion]]: which pixels, nudged slightly, would change the score most.

That local view is also its weakness. Gradients measure sensitivity at one point, not contribution. Take the score $$f(x_1, x_2) = \min(1, x_1 + x_2)$$, a ReLU-like unit that saturates at 1, at input $$x = (1, 1)$$. The score is 1, and both features are responsible for it: at $$x = (0, 0)$$ it would be 0. But at $$x$$ the function is flat, so the gradient is $$(0, 0)$$ and the saliency map says nothing mattered. Deep networks are full of saturated units (a confident [[Softmax|softmax]], ReLUs switched off), so raw gradients are noisy and often miss important features.

## Integrated gradients

### Definition

In the example above, the gradient at $$x = (1, 1)$$ is zero because the score has already stopped growing there. But the score did grow on the way from $$(0, 0)$$ to $$(1, 1)$$. **Integrated gradients** (Sundararajan et al., 2017) therefore collect the gradients along the whole way, in three steps:

1. Choose a **baseline** $$x'$$, an input that means "no signal", such as a black image. In the example, $$x' = (0, 0)$$.
2. Walk in a straight line from the baseline to the input, and measure the gradient at every point on the way.
3. Average these gradients, and multiply the average by how far each feature moved, $$x_i - x'_i$$.

For feature 1 in the example, the gradient is 1 on the first half of the walk, while the score is rising, and 0 on the second half. The average is 0.5. The feature moved by $$1 - 0 = 1$$, so its attribution is $$0.5 \times 1 = 0.5$$. The gradient at the end point alone gave 0.

To write this as a formula, let $$\alpha$$ run from 0 (the baseline) to 1 (the input). The point reached at $$\alpha$$ is $$\gamma(\alpha) = x' + \alpha (x - x')$$, and the average over the walk is an integral over $$\alpha$$:

$$
\mathrm{IG}_i(x) = (x_i - x'_i) \int_0^1 \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, d\alpha .
$$

This is gradient times input with two changes: the gradient is averaged along the path, and the input is measured from the baseline.

### Completeness

The attributions add up to the change in output:

$$
\sum_i \mathrm{IG}_i(x) = f(x) - f(x') .
$$

Completeness means the attribution accounts for the whole prediction, nothing more and nothing less. For a linear model it reduces to $$w_i (x_i - x'_i)$$, the exact contribution.

<details class="nb-more" markdown="1">
<summary markdown="span">Proof</summary>

The tools are the fundamental theorem of calculus plus the [[Chain Rule]]. Define $$g(\alpha) = f(\gamma(\alpha))$$. Then

$$
f(x) - f(x') = g(1) - g(0) = \int_0^1 g'(\alpha)\, d\alpha ,
$$

and by the chain rule, since $$d\gamma_i / d\alpha = x_i - x'_i$$,

$$
g'(\alpha) = \sum_i \frac{\partial f}{\partial x_i}\big(\gamma(\alpha)\big)\, (x_i - x'_i) .
$$

Putting the sum outside the integral gives exactly $$\sum_i \mathrm{IG}_i$$.

</details>

### The saturating example by hand

Back to $$f = \min(1, x_1 + x_2)$$ with $$x = (1, 1)$$ and baseline $$x' = (0, 0)$$. Along the path, $$\gamma(\alpha) = (\alpha, \alpha)$$ and $$x_1 + x_2 = 2\alpha$$. The function is still rising while $$2\alpha < 1$$, so $$\partial f / \partial x_1 = 1$$ for $$\alpha < 0.5$$ and $$0$$ after. Therefore

$$
\mathrm{IG}_1 = (1 - 0) \int_0^{0.5} 1\, d\alpha = 0.5 ,
$$

and by symmetry $$\mathrm{IG}_2 = 0.5$$. They sum to $$1 = f(x) - f(x')$$, as completeness requires, while the plain gradient at $$x$$ gave $$(0, 0)$$.

<figure class="nb-fig">
<svg viewBox="0 0 560 250" width="560" role="img" aria-label="Integrated gradients for f(x) = min(1, x1 + x2) along the straight path from baseline 0 to input (1, 1)">
<line class="ax" x1="40" y1="200" x2="240" y2="200"/>
<line class="ax" x1="40" y1="200" x2="40" y2="40"/>
<text class="ts tc" x="40.0" y="216">0</text>
<text class="ts" x="34" y="204.0" text-anchor="end">0</text>
<text class="ts tc" x="140.0" y="216">0.5</text>
<text class="ts" x="34" y="137.3" text-anchor="end">0.5</text>
<text class="ts tc" x="240.0" y="216">1</text>
<text class="ts" x="34" y="70.7" text-anchor="end">1</text>
<text class="t tc" x="140.0" y="234">path position α</text>
<text class="tb" x="20" y="22">f along the path: min(1, 2α)</text>
<path class="c1 thick" d="M40.0,200.0 L140.0,66.7 L240.0,66.7"/>
<circle class="f2" cx="240.0" cy="66.7" r="5"/>
<text class="ts" x="150.0" y="84.7">input: slope 0</text>
<text class="ts" x="76.0" y="180.0">rise = f(x) − f(0) = 1</text>
<line class="ax" x1="330" y1="200" x2="530" y2="200"/>
<line class="ax" x1="330" y1="200" x2="330" y2="40"/>
<text class="ts tc" x="330.0" y="216">0</text>
<text class="ts" x="324" y="204.0" text-anchor="end">0</text>
<text class="ts tc" x="430.0" y="216">0.5</text>
<text class="ts" x="324" y="137.3" text-anchor="end">0.5</text>
<text class="ts tc" x="530.0" y="216">1</text>
<text class="ts" x="324" y="70.7" text-anchor="end">1</text>
<text class="t tc" x="430.0" y="234">path position α</text>
<text class="tb" x="310" y="22">∂f/∂x₁ along the path</text>
<rect class="f3" fill-opacity="0.35" x="330.0" y="66.7" width="100.0" height="133.3"/>
<path class="c3 thick" d="M330.0,66.7 L430.0,66.7 L430.0,200.0 L530.0,200.0"/>
<text class="ts" x="346.0" y="133.3">area 0.5 = IG₁</text>
<circle class="f2" cx="530.0" cy="200.0" r="5"/>
<text class="ts" x="526.0" y="188.0" text-anchor="end">at input: 0</text>
</svg>
<figcaption>Figure 1. Left: the score along the straight path from the baseline to the input rises by 1, then saturates, so the gradient at the input itself is zero. Right: integrated gradients sum the partial derivative along the whole path; the shaded area 0.5 is the attribution to x₁, and the two attributions add up to the total rise.</figcaption>
</figure>

### Baselines and steps

In practice the integral is a Riemann sum over $$m$$ points on the path, with $$m$$ between about 20 and 300; checking that $$\sum_i \mathrm{IG}_i$$ is close to $$f(x) - f(x')$$ tells you whether $$m$$ is large enough. The baseline is a real modelling choice, not a detail. A black image says "black pixels carry no information", so dark structures such as black fur or a pupil get small attributions just because they are close to the baseline. Alternatives are a blurred copy of the input, uniform noise averaged over several draws, or a plain background typical of the domain (a blank page for documents, an empty sky for aerial photos). Different baselines answer different questions ("compared to what?"), and the answer should be stated with the map.

### Smoothing and class activation maps

Two other widely used methods are less exact in theory but give more stable maps.

**SmoothGrad** averages the gradient over many noisy copies $$x + \epsilon$$, $$\epsilon \sim \mathcal{N}(0, \sigma^2 I)$$, which removes much of the high-frequency noise in raw gradient maps.

**Class activation maps** work at the last convolutional layer of a [[Convolutional Neural Networks|CNN]] instead of the pixels. This layer has many channels. Channel $$k$$ is a small grid of numbers $$A^k$$, its **feature map**, and the number at position $$(i, j)$$ says how active the channel is in that part of the image. Some channels speak for a class and others against it. So give each channel a weight for the class and add up the weighted grids. The sum shows where the evidence lies.

Here is an example with two channels and two places in the image (invented numbers):

| Place | Channel 1, weight 2 | Channel 2, weight −1 | Weighted sum |
| --- | --- | --- | --- |
| head | 3 | 1 | $$2 \cdot 3 - 1 \cdot 1 = 5$$ |
| grass | 0 | 4 | $$2 \cdot 0 - 1 \cdot 4 = -4$$ |

The head speaks for the class, and the grass against it. What remains is to find the weights, and two methods do this differently.

The plain **class activation map** (CAM) came first. It needs no gradient, but only fits networks that average the last feature maps and then apply one linear layer, as ResNet does. The weight of a channel for class $$c$$ is then simply its weight $$w_k^c$$ in that layer, and the map is $$\sum_k w_k^c A^k$$.

**Grad-CAM** (Selvaraju et al.) does not need such a last layer. It asks how much the class score $$f_c$$ would rise if the channel became a little more active. That is a gradient, and its average over the $$Z$$ positions of the grid is the weight:

$$
\alpha_k^c = \frac{1}{Z} \sum_{i, j} \frac{\partial f_c}{\partial A^k_{ij}} .
$$

The map is $$L^c = \mathrm{ReLU}\big(\sum_k \alpha_k^c A^k\big)$$, upsampled to the image size. The ReLU turns negative sums into 0, so that only evidence for the class remains: in the example, the head keeps its 5 and the grass gets 0. The map is coarse (one value per feature-map cell) but class-specific and much less noisy than pixel gradients, which is why it is common in medical imaging.

For networks that fit CAM, both methods give the same map, up to a constant factor and the ReLU.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-cam.png" alt="Three versions of one photo. Left: a puppy and a kitten on grass. Middle: the map for Labrador retriever glows on the puppy's head. Right: the map for tiger cat glows on the kitten and on the grass to its right." width="640" loading="lazy">
<figcaption>Figure 2. One photo, one network, two questions. Middle: where is the evidence for "Labrador retriever"? Right: for "tiger cat"? The network gives the dog 74% and the cat 0.1%, but it has seen both. The right-hand map spills over onto the grass: it has only 7 × 7 squares, and it shows evidence, not outlines. Computed for this notebook with ResNet-50.
<span class="nb-credit">Source: photo from Olah et al. (2017), <a href="https://distill.pub/2017/feature-visualization/">Feature Visualization</a>, Distill. CC BY 4.0.</span></figcaption>
</figure>

<figure class="nb-fig">
<div class="nb-widget" data-widget="cam" data-config='{}'></div>
<figcaption>Try it: move the slider to 1 and add the channels one step at a time, the most important first. A few already find the head. Notice the last bars: the sum first climbs to 17.5 and then falls to 11.5, because more than half of the 2,048 channels speak <em>against</em> the Labrador. Then switch to the cat.</figcaption>
</figure>

## Sanity checks for saliency

A heatmap that highlights the dog looks convincing. But a method can produce plausible-looking maps without depending on what the model learned. Adebayo et al. (2018) proposed two tests every attribution method should pass:

- **Model randomization.** Re-initialize the network's weights, layer by layer from the top, and recompute the maps. If the map barely changes, it does not explain the trained model; it reflects the input image (edges, contrast) or the architecture.
- **Data randomization.** Train the same architecture on randomly permuted labels, which forces it to memorize. The maps should differ from those of the model trained on real labels.

Plain gradients and Grad-CAM passed these tests; some methods popular at the time, such as guided backpropagation, produced nearly the same maps for a randomized network and behaved more like edge detectors.

Figure 3 shows the model-randomization test on a real image.

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-sanity-checks.jpg" alt="A grid of saliency maps for a photo of a small grey bird on a branch. Rows are eight methods: Gradient, SmoothGrad, Gradient times Input, Guided Back-propagation, GradCAM, Guided GradCAM, Integrated Gradients and Integrated Gradients with SmoothGrad. Columns go from the original explanation through 17 stages in which the network's layers are randomized, from the logits down to the first convolution. The Guided Back-propagation and Guided GradCAM rows keep showing a clear bird outline in most columns. The Gradient row is scattered dots whose pattern keeps changing, and the compact GradCAM spot on the bird becomes a shapeless patch from the third column on. In the Integrated Gradients row the bird is a pale silhouette among dots, faint in the third to fifth columns but visible again up to the last one." width="680" loading="lazy">
<figcaption>Figure 3. Cascading randomization of Inception v3: moving right, the weights are re-initialized one block at a time, from the logits down to the first convolution. Grad-CAM keeps its spot when only the logits layer is random and breaks up at the next block (mixed_7c), and gradient maps keep changing as more layers go, so both depend on what the network learned. Guided backpropagation and guided Grad-CAM still draw the bird's outline when almost the whole network is random: they reflect the image, not the model.
<span class="nb-credit">Source: Adebayo et al. (2018), <a href="https://arxiv.org/abs/1810.03292">Sanity Checks for Saliency Maps</a>, Fig. 2.</span></figcaption>
</figure>

Integrated gradients sit in between. In Figure 3 the bird can still be made out in their row when most of the network is random. The reason is that the map is multiplied by the input, so the input's structure shows through.

The attributions themselves do change: their signs are scrambled. A small example shows why this is easy to miss. Take three pixels with attributions +2, −1, +3, and later −2, +1, +3. A map that shows only the size of each number looks the same both times, 2, 1, 3, although two of the three pixels now say the opposite.

So compare these maps with a number that keeps the signs, not by eye. The rank correlation with the original map, signs included, falls to zero almost as soon as the top layers are randomized. A measure that ignores the signs is fooled in the same way as the eye: the structural similarity (SSIM) of the absolute maps stays near 0.8.

Passing these sanity checks is necessary, but it is not enough. A map can depend on the trained network and still point at the wrong pixels. So we also want to measure **faithfulness**: do the pixels that the method ranks highest really drive the score?

- **Deletion curve.** Delete the top-ranked pixels (or patches) step by step and watch the score. A faithful map makes it drop fast. The reverse, adding them step by step, gives an insertion curve.
- **ROAR** (remove and retrain). An image with deleted regions looks unnatural, and the score may drop for that reason alone. ROAR therefore removes the top-ranked features from the images, retrains the model on them, and checks whether accuracy drops more than when random features are removed.

## Attention maps are not explanations

Attention weights are tempting to read as explanations: they are positive, sum to one, and are free to compute. For a single attention-pooling layer, as in attention-based MIL, the weight $$a_k$$ really is the share of instance $$k$$ in the pooled vector, and heatmaps of it are informative ([[Multiple Instance Learning]] discusses the cautions). In a deep [[Transformer]] the reading breaks down, for several reasons:

- **Mixed tokens.** After the first layer, position $$j$$ no longer holds token $$j$$ alone; [[Attention|attention]] and residual streams have already mixed information from other positions. A weight on position $$j$$ in layer 10 is a weight on a blend.
- **Values matter.** The output is $$\sum_j \alpha_{ij} v_j$$. A large weight on a value vector with a tiny norm contributes little; a small weight on a large one can dominate.
- **Many heads and layers.** Dozens of heads per layer do different jobs, and the model's computation runs through all of them plus the MLPs.
- **Non-uniqueness.** Jain and Wallace (2019) showed that for many text classifiers one can find very different attention distributions that give the same prediction, and that attention often correlates poorly with gradient-based importance. (Wiegreffe and Pinter replied that this depends on the setting, so "not necessarily an explanation" is the safe summary.)

<figure class="nb-fig">
<img src="/assets/img/notebook/interpretability-attention-not-explanation.png" alt="The same negative movie review shown twice with attention highlighted. Left, original attention: the strongest highlight is on the word waste, a lighter one on asking. Right, adversarial attention: the highlights are on myself and was instead. Under both, the model's output f is 0.01." width="560" loading="lazy">
<figcaption>Figure 4. Two attention distributions over the same review, one learned (left) and one constructed adversarially (right). The model's prediction is 0.01 (negative) in both cases, although the learned attention points at "waste" and the constructed one at "myself" and "was". An attention map that can be swapped this freely without changing the output does not by itself say why the output is what it is.
<span class="nb-credit">Source: Jain and Wallace (2019), <a href="https://arxiv.org/abs/1902.10186">Attention is not Explanation</a>, Fig. 1.</span></figcaption>
</figure>

**Attention rollout** (Abnar and Zuidema) partly addresses mixing by multiplying the attention matrices of successive layers, with the identity added for the residual path, to trace how much each input token flows to the output. It is still a heuristic: if you need attributions, use a gradient-based method and test it.

## Probing representations

Attribution looks at inputs. **Probing** looks at hidden states. Freeze the network, collect the activations $$h(x)$$ of a layer on a labelled dataset for some property (part of speech, object category, the camera that took the photo), and train a small classifier, usually linear, to predict the property from $$h(x)$$. High accuracy means the property is **linearly decodable** from that layer. Linear probing is also the standard way to evaluate [[Self-Supervised Learning|self-supervised]] encoders ([[Contrastive Learning]]).

Two cautions keep probes honest.

- **The probe can do the work.** A powerful nonlinear probe can learn the task from almost any rich representation. Hewitt and Liang (2019) proposed **control tasks**: assign each input type a random label and see how well the same probe learns that. **Selectivity**, the probe's accuracy on the real task minus on the control task, separates what the representation encodes from what the probe memorizes. Prefer linear probes and report selectivity or a random-network baseline.
- **Decodable is not used.** A property can be present in a layer without the model relying on it. A probe can often predict the data source (which camera, which hospital, which website) from image embeddings; that is a warning sign worth knowing ([[Distribution Shift]]), but it does not prove the classifier uses the source. Only an **intervention** shows use: remove the probed direction from the activations (project it out) and check whether the downstream prediction changes.

### Concepts as directions

A probe shows that a layer contains a concept. **TCAV** (Kim et al., 2018) asks the next question: does the concept push the model's output up or down? Take the concept $$C$$ = "striped texture" and the class $$k$$ = "zebra".

1. Collect example images of the concept and random counterexamples, and record their activations in layer $$l$$.
2. Train a linear classifier to separate the two groups. The vector perpendicular to its decision boundary points from "not striped" to "striped". This is the **concept activation vector** $$v_C$$.
3. Take an image $$x$$ of the class and ask: if its activation $$h_l$$ moved a little in the direction $$v_C$$, would the class score $$f_k$$ rise or fall? The dot product of the gradient with $$v_C$$ answers this. It is the directional derivative from [[Partial Derivatives and Gradients]]:

$$
S_{C, k}(x) = \nabla_{h_l} f_k(x)^\top v_C .
$$

With only two activations, a gradient of $$(0.5, -0.2)$$ and $$v_C = (0.8, 0.6)$$ give $$S = 0.5 \cdot 0.8 - 0.2 \cdot 0.6 = 0.28$$. This is positive, so for this image more "striped" means a higher zebra score.

The **TCAV score** is the fraction of class-$$k$$ inputs with $$S_{C, k}(x) > 0$$. Repeating with several random counterexample sets gives a significance test. The appeal is that the explanation is in the user's vocabulary (concepts a domain expert would name) rather than in pixels.

## Mechanistic interpretability

The methods so far treat the network mostly as a box: which input mattered, what can be read from a layer. **Mechanistic interpretability** opens it and asks for the algorithm: which parts exist, what each one stands for, and how they work together. It has its own note, [[Mechanistic Interpretability]], with activation maps of single channels, sparse autoencoders, circuits, and their limits.

## Using interpretability without fooling yourself

In practice, the methods earn their keep as debugging tools more than as explanations for end users. A short procedure for an image classifier:

1. Compute attributions (IG or Grad-CAM, or attention heatmaps for MIL models) on a sample of correct and incorrect predictions from every data source.
2. Look for attention on things that are not the object: background, watermarks, text overlays, borders, blur, rulers or markers. Any such pattern is a shortcut to investigate with the metadata tests of [[Data Quality]].
3. For the patterns that matter, compare heatmaps quantitatively with expert annotations (boxes or masks) on a held-out set rather than by eye on chosen examples.
4. Run the randomization sanity check once for the method you use.
5. When a hypothesis emerges ("the model uses the background"), test it by intervention: mask those regions, or remove the concept direction, and measure the change in prediction.

And state results in the language of the method: "these regions received high attention" or "this concept direction increases the score", not "the model decides by looking at X".

Treat a language model's own explanation with the same care: it is output, not a readout of the computation ([[Reasoning and Chain-of-Thought]]). When Chen et al. (2025) planted hints in prompts, reasoning models that used a hint said so in only 25% (Claude 3.7 Sonnet) and 39% (DeepSeek R1) of the cases on average.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">For the linear score $$f(x) = 2x_1 - 3x_2 + 1$$, compute the integrated gradients at $$x = (1, 2)$$ with the baseline $$x' = (0, 0)$$, and check completeness.</summary>

For a linear model $$\mathrm{IG}_i = w_i (x_i - x'_i)$$, so $$\mathrm{IG} = (2 \cdot 1, -3 \cdot 2) = (2, -6)$$. They sum to $$-4$$, and indeed $$f(x) - f(x') = (2 - 6 + 1) - 1 = -4$$ ([Completeness](#completeness)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Your integrated-gradients attributions for one image sum to 3.1, but $$f(x) - f(x')$$ is 4.0. What is the most likely cause, and how do you fix it?</summary>

The Riemann sum that approximates the path integral has too few points, so it misses part of the change along the path. Increase the number of steps $$m$$ (typically 20 to 300) until the sum of attributions is close to $$f(x) - f(x')$$ ([Baselines and steps](#baselines-and-steps)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You re-initialize the top layers of a trained network and recompute a saliency method's maps, and they look almost the same as before. What do you conclude?</summary>

The method fails the model-randomization sanity check: its maps do not depend on what the network learned, so they reflect the image (edges, contrast) or the architecture. Do not use it to explain this model; plain gradients and Grad-CAM passed this test ([Sanity checks for saliency](#sanity-checks-for-saliency)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">A linear probe predicts which camera took each photo from your classifier's embeddings with 95% accuracy. Does this show that the classifier uses the camera to make its predictions?</summary>

No: decodable is not the same as used. It is a warning sign worth following up. To show use, intervene: project the camera direction out of the activations and check whether the classifier's predictions change ([Probing representations](#probing-representations)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why is a deep transformer's attention map not a reliable explanation of its prediction?</summary>

After the first layer each position holds a mixture of many tokens, so a weight on position $$j$$ is a weight on a blend. The output also depends on the value vectors, not only on the weights; dozens of heads and the MLPs share the computation; and very different attention patterns can give the same prediction. If you need attributions, use a gradient-based method and test it.

</details>

## Learn more

- Sundararajan, Taly and Yan, [Axiomatic Attribution for Deep Networks](https://arxiv.org/abs/1703.01365): integrated gradients and the completeness axiom.
- Adebayo et al., [Sanity Checks for Saliency Maps](https://arxiv.org/abs/1810.03292).
- Selvaraju et al., [Grad-CAM](https://arxiv.org/abs/1610.02391).
- Jain and Wallace, [Attention is not Explanation](https://arxiv.org/abs/1902.10186).
- Hewitt and Liang, [Designing and Interpreting Probes with Control Tasks](https://arxiv.org/abs/1909.03368).
- Kim et al., [Interpretability Beyond Feature Attribution: TCAV](https://arxiv.org/abs/1711.11279).
- Chen et al., [Reasoning Models Don't Always Say What They Think](https://arxiv.org/abs/2505.05410).
- Distill: [Feature Visualization](https://distill.pub/2017/feature-visualization/), [The Building Blocks of Interpretability](https://distill.pub/2018/building-blocks/) and [Zoom In: An Introduction to Circuits](https://distill.pub/2020/circuits/zoom-in/).
