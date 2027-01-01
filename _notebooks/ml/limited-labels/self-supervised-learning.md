---
title: Self-Supervised Learning
updated: 2027-01-01
order: 2
tags: [limited-labels, representation-learning]
aliases: [SSL, Self-Supervision, Pretext Tasks, Masked Autoencoders, MAE, DINO, BYOL]
---

> **Why it matters.** Labels are scarce and expensive; raw photos, text, audio and video are almost free. Self-supervised learning manufactures a training signal from the data itself (hide a part and predict it, or show two views and ask for agreement) and trains an encoder whose features then solve many labelled tasks with little labelled data. Every large language model and most modern vision and speech backbones are pretrained this way.

**Builds on:** [[Transfer Learning]] · [[Contrastive Learning]] · [[Embeddings]] · [[Vision Transformer]] · [[Language Models]] · [[Cross-Entropy and KL Divergence]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Semi-Supervised Learning]] · [[Multiple Instance Learning]] · [[Distribution Shift]]
{: .nb-path}

## Labels from the data itself

A supervised classifier needs pairs $$(x, y)$$, and someone has to write down every $$y$$. Self-supervised learning (SSL) gets its targets from $$x$$ alone. Three examples show the pattern:

- **Text.** Delete a word from a sentence and ask the model to fill it in. The deleted word is the label, and the web holds trillions of them.
- **Photos.** Crop the same photo twice, shift the colours, and ask the network to recognize that the two crops come from one image. The label is "same photo or not", known by construction.
- **Speech and video.** Mask a stretch of audio or a set of video frames and predict what was there from the context.

Formally, SSL defines a transformation that turns an unlabelled example $$x$$ into an input and a target, $$(\tilde x, t) = T(x)$$, and trains an ordinary supervised loss on these pairs. Nobody cares about the task itself; nobody needs a model that fills in missing words. The point is the **representation** the network must build to solve it: to fill in "the ___ barked at the mailman" it has to know about dogs; to match two crops of a photo it has to recognize the object rather than the pixels. After this **pretraining**, the network (or its encoder part) is reused for the tasks we do have labels for, usually with far fewer labels than training from scratch would need ([[Transfer Learning]]).

The methods differ in what $$T$$ is. The rest of this note goes through the four families in rough historical order: hand-made pretext tasks, contrastive learning, self-distillation and redundancy reduction, and masked or next-token prediction.

## Early pretext tasks

The first deep SSL methods for images (2015 to 2018) invented a puzzle and trained a classifier to solve it:

- **Relative position** (Doersch et al.): show two patches of a photo and predict where the second sits relative to the first (8 possible positions).
- **Jigsaw** (Noroozi and Favaro): cut a photo into a 3 by 3 grid of tiles, shuffle them with one of a fixed subset of the $$9! = 362{,}880$$ permutations, and predict which permutation was used.
- **Rotation** (Gidaris et al.): rotate the photo by 0°, 90°, 180° or 270° and predict the angle, a 4-way classification. To know which way is up, the network must recognize objects: sky above, feet below, text left to right.
- **Colorization**: predict the colour channels from the grayscale image.

Figure 1 shows the rotation task: the labels 0 to 3 come from the transformation applied, not from any annotator.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-rotation-pretext.png" alt="Diagram: one photo of a blue bird on a branch is rotated by 0, 90, 180 and 270 degrees, giving four images X0 to X3. Each rotated image goes through the same ConvNet model F, and the objective for each is to maximize the probability of the correct rotation class, y = 0, 1, 2 or 3." width="600" loading="lazy">
<figcaption>Figure 1. The rotation pretext task. Each training image is rotated by one of four angles and the network is trained, with ordinary cross-entropy, to say which one was applied. Telling an upside-down bird from an upright one requires knowing what birds, branches and sky look like, so the features learned for this 4-way puzzle are useful for recognition.
<span class="nb-credit">Source: Gidaris, Singh &amp; Komodakis (2018), <a href="https://arxiv.org/abs/1803.07728">Unsupervised Representation Learning by Predicting Image Rotations</a>, Fig. 2.</span></figcaption>
</figure>

These worked better than random initialization but clearly worse than supervised pretraining on ImageNet. Their weakness is **shortcuts**: any low-level cue that solves the puzzle will be learned instead of semantics. The relative-position network learned to exploit chromatic aberration of camera lenses (colour fringes that shift towards the image corners) to tell where a patch came from, and jigsaw solvers can match tiles by their edges. Each puzzle needed hand-made defences (gaps between tiles, colour dropping). The puzzles were also arbitrary: there is no principled reason why predicting rotations should produce the features a downstream task needs. The next generation replaced puzzles with a general principle, **invariance to augmentations**.

## Joint embeddings and the collapse problem

Take an image $$x$$, draw two random augmentations $$x_1 = a_1(x)$$, $$x_2 = a_2(x)$$ (random crop, flip, colour jitter, blur), and ask an encoder $$f$$ to map both to the same embedding. Whatever the augmentations change, colour, exact crop, the embedding must ignore; whatever they keep, the identity of the object, it may encode. This **joint-embedding** idea is behind contrastive learning, BYOL, DINO, Barlow Twins and VICReg.

The obvious loss is the squared distance between the two embeddings,

$$
\mathcal{L}_{\text{inv}}(f) = \mathbb{E}_{x,\, a_1,\, a_2} \big\lVert f(a_1(x)) - f(a_2(x)) \big\rVert^2 .
$$

It has a fatal flaw. A squared norm is never negative, so $$\mathcal{L}_{\text{inv}} \ge 0$$ for every encoder. Now take the constant encoder $$f(x) = c$$ for all $$x$$:

$$
\mathcal{L}_{\text{inv}}(c) = \mathbb{E} \lVert c - c \rVert^2
$$

$$
= 0 .
$$

So the constant map reaches the global minimum, and gradient descent can find it easily: shrinking all weights towards an output that ignores the input lowers the loss at every step. The same holds for the cosine version $$-\cos(f(x_1), f(x_2))$$, whose minimum $$-1$$ is again reached by any constant direction. This is **complete collapse**: an encoder that maps everything to one point is perfectly invariant and perfectly useless.

Every joint-embedding method is therefore an invariance term plus some mechanism that rules out the trivial solution. There are three main mechanisms:

1. **Negatives** push embeddings of different images apart (contrastive learning).
2. **Architectural asymmetry**: a predictor and a stop-gradient, often with a slowly moving teacher, keep training away from collapse, even though collapse would still minimize the loss (BYOL, SimSiam). DINO has the stop-gradient and the teacher but no predictor; instead it centres and sharpens the teacher's output.
3. **Regularizing the embedding distribution**: penalize low variance and correlated dimensions directly (Barlow Twins, VICReg).

### Contrastive learning

[[Contrastive Learning]] covers this family in depth: the InfoNCE loss is softmax cross-entropy over similarities, where the other image's view is the correct class and the rest of the batch provides negatives. Complete collapse is ruled out, because a constant encoder makes all similarities equal, and then the loss is stuck at its chance value $$\log(K+1)$$ for $$K$$ negatives; a milder form, [dimensional collapse](#complete-and-dimensional-collapse), can still happen. The cost is the need for many negatives (SimCLR used batches of thousands; MoCo keeps a queue) and the problem of false negatives, two different photos of the same kind of thing pushed apart. The next two families avoid negatives entirely.

## Self-distillation without negatives

### BYOL

BYOL (Bootstrap Your Own Latent, Grill et al. 2020) uses two networks with the same architecture, as in Figure 2. The **online** or student network has weights $$\theta$$: an encoder, a projector, and an extra small MLP called the **predictor** $$q_\theta$$. The **target** or teacher network has weights $$\xi$$ and no predictor. For views $$x_1, x_2$$ the student produces $$p = q_\theta(z_\theta(x_1))$$, the teacher produces $$z' = z_\xi(x_2)$$, and after L2-normalizing both ($$\hat p = p / \lVert p \rVert$$, $$\hat z' = z' / \lVert z' \rVert$$) the loss is

$$
\mathcal{L}_{\text{BYOL}} = \big\lVert \hat p - \mathrm{sg}(\hat z') \big\rVert^2
$$

$$
= 2 - 2\, \hat p^\top \hat z' ,
$$

where the second line uses $$\lVert \hat p \rVert = \lVert \hat z' \rVert = 1$$, and $$\mathrm{sg}$$ means stop-gradient: the teacher's output is treated as a constant target. The loss is symmetrized by swapping the views. Only $$\theta$$ is trained by gradient descent. The teacher follows the student as an exponential moving average.

<figure class="nb-fig">
<svg viewBox="0 0 600 250" width="600" role="img" aria-label="Self-distillation: two views of one image go through a student network with a predictor and a teacher network that is an exponential moving average of the student; the loss compares the student prediction with the stop-gradient teacher output">
<rect class="fm" x="10" y="105" width="50" height="40"/><text class="t tc" x="35" y="130">x</text>
<line class="ax" x1="60" y1="115" x2="98" y2="60"/><polygon class="f1" points="98,60 89,64 95,69"/>
<line class="ax" x1="60" y1="135" x2="98" y2="190"/><polygon class="f2" points="98,190 95,181 89,186"/>
<rect class="cm" x="100" y="40" width="64" height="38"/><text class="t tc" x="132" y="64">view x₁</text>
<rect class="cm" x="100" y="172" width="64" height="38"/><text class="t tc" x="132" y="196">view x₂</text>
<line class="ax" x1="164" y1="59" x2="186" y2="59"/><line class="ax" x1="164" y1="191" x2="186" y2="191"/>
<rect class="c1 thick" x="188" y="36" width="120" height="46"/><text class="t tc" x="248" y="56">student fθ, gθ</text><text class="ts tc" x="248" y="72">encoder + projector</text>
<rect class="c2 thick" x="188" y="168" width="120" height="46"/><text class="t tc" x="248" y="188">teacher fξ, gξ</text><text class="ts tc" x="248" y="204">same architecture</text>
<line class="ax" x1="308" y1="59" x2="330" y2="59"/>
<rect class="c1 thick" x="332" y="40" width="80" height="38"/><text class="t tc" x="372" y="56">predictor</text><text class="ts tc" x="372" y="71">qθ (BYOL)</text>
<line class="ax" x1="412" y1="59" x2="470" y2="59"/><text class="t" x="424" y="52">p</text>
<line class="ax" x1="308" y1="191" x2="470" y2="191"/><text class="t" x="424" y="184">z′</text>
<text class="ts" x="330" y="208">stop-gradient: no backprop</text>
<line class="c2 thick" x1="372" y1="181" x2="388" y2="201"/><line class="c2 thick" x1="388" y1="181" x2="372" y2="201"/>
<rect class="fm" x="472" y="95" width="118" height="60"/><text class="t tc" x="531" y="118">loss(p, sg(z′))</text><text class="ts tc" x="531" y="136">e.g. ‖p̂ − ẑ′‖²</text>
<line class="ax" x1="470" y1="59" x2="510" y2="94"/><line class="ax" x1="470" y1="191" x2="510" y2="156"/>
<path class="cm dash" d="M248,82 L248,166"/><polygon class="f2" points="248,168 243,158 253,158"/>
<text class="ts" x="256" y="112">EMA copy of the weights:</text><text class="ts" x="256" y="128">ξ ← m ξ + (1 − m) θ</text>
<text class="ts" x="10" y="240">Only the student gets gradients. The loss is symmetrized by swapping the two views.</text>
</svg>
<figcaption>Figure 2. Self-distillation in BYOL. Two views of one image go through the student (blue) and the teacher (orange). The student has an extra predictor and receives all gradients; the teacher's output is a fixed target (stop-gradient) and its weights are an exponential moving average of the student's. DINO has the same layout without the predictor, with a softmax over K prototypes on both sides and a cross-entropy loss.</figcaption>
</figure>

The BYOL paper draws the two networks stage by stage (Figure 3).

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-byol.png" alt="BYOL architecture diagram. An input image x is turned into two views v and v' by augmentations t and t'. Top row, online network: v goes through f_theta to a representation y_theta, through g_theta to a projection z_theta, and through q_theta to a prediction q_theta(z_theta). Bottom row, target network: v' goes through f_xi to y'_xi and g_xi to z'_xi, then a stop-gradient gives sg(z'_xi). A dashed arrow labelled loss connects the prediction to the target." loading="lazy">
<figcaption>Figure 3. BYOL as drawn in its paper. The online network (top, weights θ) maps a view v to a representation y_θ, a projection z_θ and a prediction q_θ(z_θ); the target network (bottom, weights ξ, an exponential moving average of θ) maps the other view v′ to z′_ξ, and the loss pulls the normalized prediction toward sg(z′_ξ). After training only the encoder f_θ is kept, and y_θ is the representation.
<span class="nb-credit">Source: Grill et al. (2020), <a href="https://arxiv.org/abs/2006.07733">Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning</a>, Fig. 2.</span></figcaption>
</figure>

### The EMA update and what it averages

The student changes at every step, and its output is noisy. If the teacher were an exact copy, the target would jump around just as much. So after each optimizer step on $$\theta$$ the teacher moves only a small part of the way towards the student. With momentum $$m \in [0, 1)$$:

$$
\xi_t = m\, \xi_{t-1} + (1 - m)\, \theta_t .
$$

Follow one weight with $$m = 0.9$$. The teacher has 0.50 and the student jumps to 1.00: the new teacher value is $$0.9 \cdot 0.50 + 0.1 \cdot 1.00 = 0.55$$. The student falls to 0.80: the teacher becomes $$0.9 \cdot 0.55 + 0.1 \cdot 0.80 = 0.575$$. The student moved by 0.20, the teacher by only 0.025.

**Which students are in the average?** Replace $$\xi_{t-1}$$ by its own formula, and keep going:

$$
\xi_t = (1 - m)\, \theta_t + m \big[ (1 - m)\, \theta_{t-1} + m\, \xi_{t-2} \big]
$$

$$
= (1 - m) \big[ \theta_t + m\, \theta_{t-1} + m^2 \theta_{t-2} + \dots + m^{t-1} \theta_1 \big] + m^t \xi_0 .
$$

So the teacher is a weighted average of all past students. The student from $$k$$ steps ago has weight $$(1 - m) m^k$$: with $$m = 0.9$$ the weights are 0.1, 0.09, 0.081 and so on. They sum to 1 as $$t \to \infty$$ (geometric series: $$(1-m) \sum_k m^k = 1$$).

**How far back does it look?** The mean age of the students in the average is $$\sum_k k (1-m) m^k = m / (1 - m) \approx 1/(1-m)$$ steps. BYOL starts at $$m = 0.996$$, a window of about 250 steps (a weight halves after $$\ln 0.5 / \ln 0.996 \approx 173$$ steps). It then raises $$m$$ to 1 with a cosine schedule, so the teacher freezes at the end.

Two things follow:

- The target moves slowly, so the student chases a stable goal rather than its own noisy output.
- The teacher is an ensemble of recent students, which is why it usually performs better than the student. Weight averaging and Mean Teacher in [[Semi-Supervised Learning]] use the same idea.

### Why BYOL and SimSiam do not collapse

The constant encoder still gives zero loss, so why does training not find it? The loss does not forbid it. What prevents it is the way the weights are updated, and two ingredients matter: the predictor and the stop-gradient.

**What the experiments show.** SimSiam (Chen and He, 2021) is BYOL with $$m = 0$$: the teacher is the student itself, but with stop-gradient on the target branch. That leaves only the two ingredients to test:

- With both, it learns good features.
- Without the stop-gradient, it collapses immediately.
- Without the predictor, it collapses too.

**One way to understand it.** The authors describe training as two alternating steps, much like [[k-Means Clustering]], which alternates between assigning points to centres and moving the centres. Give every image $$x$$ its own target vector $$\eta_x$$ and consider the loss

$$
\mathcal{L}(\theta, \eta) = \mathbb{E}_{x, a} \big\lVert F_\theta(a(x)) - \eta_x \big\rVert^2 .
$$

1. **Keep the network fixed and choose the targets.** The best target for an image is the average of its embeddings over all augmentations, $$\eta_x = \mathbb{E}_a [F_\theta(a(x))]$$. If three crops of one photo give 1.0, 1.2 and 1.7 in some coordinate, the target there is 1.3.
2. **Keep the targets fixed and improve the network.** Take a gradient step that moves the embeddings towards those targets.

In step 2 the targets must not move, and the stop-gradient does exactly that. Without it, the gradient could also lower the loss by moving all the targets together, which is the way to collapse. In step 1 SimSiam does not compute the full average. It uses the embedding of one random augmentation, and the predictor learns to make up for the difference.

**What is known beyond this.** Tian et al. (2021) analysed linear networks and showed that the predictor's weights align with the correlation structure of the embeddings, which keeps useful directions alive. Neither argument proves that collapse can never happen, and it does happen when the setup is off:

- In the linear analysis, too much weight decay makes it unavoidable.
- BYOL trained without the moving average collapses if the predictor learns too slowly.
- SimSiam loses part of its dimensions when the network is too small for the dataset (Li et al. 2022).

So monitor for it, as described at the end of this note.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-simsiam.png" alt="SimSiam diagram. An image x gives two views x1 and x2. Each goes through an encoder f with shared weights. On the left a predictor h follows the encoder; arrows from the predictor and from the right encoder meet at the word similarity. A dashed arrow with a cross on the right branch is labelled stop-grad." width="440" loading="lazy">
<figcaption>Figure 4. SimSiam. Two augmented views x₁ and x₂ of one image go through the same encoder f; a predictor h on one side tries to match the other side's output, which is treated as a constant (stop-grad). The loss is symmetrized by swapping the views. There is no momentum encoder and there are no negatives: the predictor and the stop-gradient alone prevent collapse.
<span class="nb-credit">Source: Chen and He (2020), <a href="https://arxiv.org/abs/2011.10566">Exploring Simple Siamese Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

### DINO

DINO (self-DIstillation with NO labels, Caron et al. 2021) keeps the EMA teacher but changes the output. Both networks end in a head that produces $$K$$ logits (65,536 in the paper), turned into a distribution over $$K$$ learned "prototypes" with a softmax. The student is trained to match the teacher's distribution with cross-entropy:

$$
\mathcal{L}_{\text{DINO}} = - \sum_{k=1}^{K} P_t(x_1)_k \log P_s(x_2)_k ,
$$

$$
P_s(x) = \mathrm{softmax}\big(g_\theta(x) / \tau_s\big), \qquad P_t(x) = \mathrm{softmax}\big((g_\xi(x) - c) / \tau_t\big) .
$$

There is no predictor. Two operations on the teacher prevent collapse, and each blocks one of the two ways a softmax output can collapse:

- **Centering.** The teacher's logits have a running mean $$c$$ subtracted, $$c \leftarrow m_c\, c + (1 - m_c) \frac{1}{B} \sum_{b} g_\xi(x_b)$$ with $$m_c = 0.9$$. If one prototype starts to win for every image, its logit rises in the batch mean too, and subtracting the mean removes its advantage. Centering prevents **one-hot collapse** (every image to the same prototype), but alone it drives the teacher towards the uniform distribution.
- **Sharpening.** A low teacher temperature $$\tau_t$$ (0.04, warmed up to 0.07 in the paper, against $$\tau_s = 0.1$$ for the student) makes the teacher's distribution peaked. Sharpening prevents **uniform collapse**, but alone it drives towards one dominant prototype.

Write the cross-entropy as $$H(P_t, P_s) = H(P_t) + \mathrm{KL}(P_t \,\Vert\, P_s)$$ ([[Cross-Entropy and KL Divergence]]). Both collapsed states make the KL term zero, because the student can copy a teacher that ignores its input: uniform collapse has $$H(P_t) = \log K$$, one-hot collapse has $$H(P_t) = 0$$. Healthy training sits between, with a teacher entropy well below $$\log K$$ and a KL term that does not vanish. Plotting the two terms separately during training is a direct collapse monitor.

DINO adds **multi-crop**: two global crops (224 pixels) and several small local crops (96 pixels) per image. The teacher sees only global crops, the student sees all, so the student must predict the global content from a small part, a "local to global" correspondence that is cheap because small crops cost little compute. DINO features trained on [[Vision Transformer|ViTs]] showed a striking property: the attention maps of the class token segment the main object without ever seeing a mask, and a plain k-NN classifier on the frozen features is already strong.

Figure 5 is DINO's own sketch, drawn for one pair of views.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-dino.png" alt="DINO diagram. An image x gives two views x1 and x2. Left, x1 goes through the student g_theta_s, then a softmax, giving p1. Right, x2 goes through the teacher g_theta_t, then centering, then a softmax, giving p2, with a stop-gradient mark (sg) above it. An arrow labelled ema points from the student to the teacher. At the top the loss is written as minus p2 log p1." width="400" loading="lazy">
<figcaption>Figure 5. DINO, drawn for one pair of views. The student g_θs and the teacher g_θt have the same architecture; the teacher's weights are an exponential moving average (ema) of the student's. The teacher's output is centred, both outputs go through a softmax with a temperature, and the student is trained with the cross-entropy −p₂ log p₁ to match the teacher, whose output is a constant (sg, stop-gradient).
<span class="nb-credit">Source: Caron et al. (2021), <a href="https://arxiv.org/abs/2104.14294">Emerging Properties in Self-Supervised Vision Transformers</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Redundancy reduction

The third mechanism attacks collapse head-on: if collapse means the embedding has no variance, or all its dimensions carry the same information, penalize exactly that. These methods need neither negatives nor a teacher; both branches share weights and gradients flow through both.

### Barlow Twins

Take a batch of images, two views of each, and look at the embeddings one dimension at a time. Barlow Twins (Zbontar et al. 2021) asks two questions:

- When dimension $$i$$ is high for view A of an image, is it also high for view B? It should be, because both views show the same image.
- When dimension $$i$$ is high, is another dimension $$j$$ high too? It should not be, because then the two dimensions carry the same information.

Both answers are correlations, numbers between −1 and 1. Put them in a table $$\mathcal{C}$$ with one row per dimension of view A and one column per dimension of view B. For an embedding with two dimensions, a good encoder and one whose two dimensions copy each other might give

$$
\mathcal{C}_{\text{good}} = \begin{pmatrix} 0.9 & 0.1 \\ 0.1 & 0.9 \end{pmatrix}, \qquad \mathcal{C}_{\text{copy}} = \begin{pmatrix} 0.9 & 0.9 \\ 0.9 & 0.9 \end{pmatrix} .
$$

The ideal is the identity matrix: 1 on the diagonal, 0 elsewhere. The loss measures how far $$\mathcal{C}$$ is from it:

$$
\mathcal{L}_{\text{BT}} = \sum_{i} (1 - \mathcal{C}_{ii})^2 + \lambda \sum_{i} \sum_{j \ne i} \mathcal{C}_{ij}^2 .
$$

The first term asks each dimension to agree across the two views (invariance). The second asks different dimensions to be uncorrelated (redundancy reduction). In the example the first term is $$0.1^2 + 0.1^2 = 0.02$$ for both matrices, but the second sum is $$0.02$$ for the good encoder and $$1.62$$ for the copying one. The paper uses a small weight $$\lambda = 5 \times 10^{-3}$$, because with $$d$$ dimensions there are $$d(d-1)$$ off-diagonal terms.

To compute the table, each dimension is first standardized over the batch (zero mean, unit variance). With $$z^A_{b,i}$$ the $$i$$-th dimension of view A of image $$b$$, in a batch of $$B$$ images, the entries of this $$d \times d$$ cross-correlation matrix are

$$
\mathcal{C}_{ij} = \frac{\sum_{b} z^A_{b,i}\, z^B_{b,j}}{\sqrt{\sum_{b} (z^A_{b,i})^2}\, \sqrt{\sum_{b} (z^B_{b,j})^2}} .
$$

Pushing $$\mathcal{C}$$ to the identity rules out both kinds of collapse:

- A constant dimension has zero variance, so it cannot correlate with anything, and its diagonal term stays at 1.
- Two dimensions that copy each other create an off-diagonal entry near 1.

The name comes from the neuroscientist Horace Barlow's redundancy-reduction hypothesis for sensory coding.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-barlow-twins.png" alt="Diagram: an image X is distorted twice into YA and YB; each passes through a shared encoder and projector, f theta, giving embeddings ZA and ZB, with the encoder output marked as the representation used for transfer tasks. The embeddings give an empirical cross-correlation matrix C across the feature dimension, shown as a grey matrix with a dark diagonal, which the loss L_BT pulls toward a target identity matrix I." width="600" loading="lazy">
<figcaption>Figure 6. Barlow Twins. Two distorted views of each image in a batch pass through the same encoder and projector; the loss compares the d × d cross-correlation matrix of the two batches of embeddings with the identity. The diagonal term makes each feature agree across views; the off-diagonal term decorrelates different features. After training, the projector is dropped and the encoder output is used downstream.
<span class="nb-credit">Source: Zbontar et al. (2021), <a href="https://arxiv.org/abs/2103.03230">Barlow Twins: Self-Supervised Learning via Redundancy Reduction</a>, Fig. 1.</span></figcaption>
</figure>

### VICReg

VICReg (Bardes, Ponce and LeCun, 2022) splits the same idea into three explicit terms. For a batch of embeddings $$Z = [z_1, \dots, z_n]$$ from the first views and $$Z'$$ from the second, each $$z_i \in \mathbb{R}^d$$, with $$z^j$$ the vector of the $$j$$-th coordinate over the batch:

$$
\mathcal{L}_{\text{VICReg}} = \lambda\, s(Z, Z') + \mu \big[ v(Z) + v(Z') \big] + \nu \big[ c(Z) + c(Z') \big] .
$$

**Invariance**, the mean squared distance between paired embeddings:

$$
s(Z, Z') = \frac{1}{n} \sum_{i=1}^{n} \lVert z_i - z'_i \rVert^2 .
$$

**Variance**, a hinge on the standard deviation of every dimension, which must stay above a target $$\gamma$$ (set to 1):

$$
v(Z) = \frac{1}{d} \sum_{j=1}^{d} \max\Big(0,\; \gamma - \sqrt{\mathrm{Var}(z^j) + \varepsilon}\Big) .
$$

**Covariance**, the sum of squared off-diagonal entries of the covariance matrix, scaled by $$1/d$$:

$$
C(Z) = \frac{1}{n - 1} \sum_{i=1}^{n} (z_i - \bar z)(z_i - \bar z)^\top , \qquad c(Z) = \frac{1}{d} \sum_{i \ne j} C(Z)_{ij}^2 .
$$

The paper uses $$\lambda = \mu = 25$$, $$\nu = 1$$ and $$\varepsilon = 10^{-4}$$. Each term rules out one failure:

- **Complete collapse** is now expensive. A constant encoder has $$s = 0$$ and $$c = 0$$, but every dimension has variance 0, so each hinge equals $$1 - \sqrt{10^{-4}} = 0.99$$, $$v(Z) = v(Z') = 0.99$$, and the loss is $$25 \cdot 1.98 = 49.5$$, far from the minimum.
- **Dimensional collapse** is expensive too. If two coordinates copy each other with unit variance, their covariance is 1, and the covariance term pays $$2 \cdot 1^2 / d$$ for that pair.
- **Invariance** alone would collapse; variance and covariance alone would produce noise. The three together want embeddings that agree across views, spread out in every direction, and use their dimensions for different information.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-vicreg.png" alt="VICReg diagram. A batch of images I is transformed by t and t' drawn from T into two batches of views X and X'. Each goes through an encoder (f_theta or f'_theta') to representations Y and Y', then an expander (h_phi or h'_phi') to embeddings Z and Z'. On the right, stacked embedding vectors show curved arrows for the covariance term c(Z), a double arrow for the variance term v(Z), and a vertical arrow s(Z, Z') between the two branches. A legend explains each symbol." loading="lazy">
<figcaption>Figure 7. VICReg. A batch of images I is transformed twice into batches of views X and X′, encoded into representations Y and Y′ and expanded into embeddings Z and Z′. The invariance term s pulls paired embeddings together; on each branch, the variance term v keeps the standard deviation of every embedding dimension above a threshold, and the covariance term c pushes the off-diagonal covariances to zero. The two branches may even have different architectures.
<span class="nb-credit">Source: Bardes, Ponce and LeCun (2021), <a href="https://arxiv.org/abs/2105.04906">VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning</a>, Fig. 1.</span></figcaption>
</figure>

**Why a hinge on the standard deviation and not on the variance?** Near collapse, the gradient must still push the samples apart. The gradient of the variance fades to zero there, while the gradient of the standard deviation keeps its size.

<details class="nb-more" markdown="1">
<summary markdown="span">Comparing the two gradients</summary>

For one dimension with values $$z_1, \dots, z_n$$, mean $$\bar z$$ and standard deviation $$\sigma$$:

$$
\frac{\partial \mathrm{Var}}{\partial z_k} = \frac{2 (z_k - \bar z)}{n - 1}, \qquad \frac{\partial \sigma}{\partial z_k} = \frac{\partial \sqrt{\mathrm{Var}}}{\partial z_k} = \frac{z_k - \bar z}{(n - 1)\, \sigma} .
$$

Take the norm of each gradient vector over $$k$$, using $$\sum_k (z_k - \bar z)^2 = (n - 1) \sigma^2$$:

$$
\lVert \nabla \mathrm{Var} \rVert = \frac{2 \sqrt{(n-1)\sigma^2}}{n - 1} = \frac{2 \sigma}{\sqrt{n - 1}} ,
$$

$$
\lVert \nabla \sigma \rVert = \frac{\sqrt{(n-1)\sigma^2}}{(n - 1)\, \sigma} = \frac{1}{\sqrt{n - 1}} .
$$

The variance gradient vanishes as $$\sigma \to 0$$, exactly when it is needed most; the standard-deviation gradient has the same size at every scale. (The $$\varepsilon$$ keeps the square root differentiable at exactly zero.)

</details>

Barlow Twins and VICReg link SSL to classical statistics: the covariance penalty is the decorrelation that [[Principal Component Analysis|PCA]] performs, and the variance term is a whitening constraint. Both work best with a wide projector (8,192 dimensions in the papers), which is discarded after pretraining like SimCLR's.

## Masked modelling

The fourth family goes back to the oldest idea, reconstruction, but with a twist: hide a large part of the input and predict it from the rest. No augmentation design and no collapse problem: the target is real data, so a constant output gives a large loss.

### BERT and masked language modelling

BERT (Devlin et al. 2018) selects 15% of the tokens in a sentence; of those, 80% are replaced by a [MASK] token, 10% by a random token and 10% left unchanged, so the model cannot learn that only [MASK] positions matter. A bidirectional [[Transformer]] predicts the original tokens with cross-entropy over the vocabulary. Because the encoder sees context on both sides, its token representations are excellent for understanding tasks (classification, tagging, retrieval), and for years "pretrain BERT, then fine-tune" was the standard NLP recipe.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-bert.png" alt="BERT diagram in two parts. Left, Pre-training: an unlabelled sentence pair, Masked Sentence A and Masked Sentence B, is tokenized as [CLS], Tok 1 to Tok N, [SEP], Tok 1 to Tok M, embedded as E vectors, and passed through a box labelled BERT that outputs C and T vectors; red arrows on top are labelled NSP and Mask LM. Right, Fine-Tuning: three stacked copies labelled MNLI, NER and SQuAD; the front one takes a question and paragraph pair and predicts a Start/End Span. Dotted arrows carry the pre-trained weights from left to right." loading="lazy">
<figcaption>Figure 8. BERT's two stages. Pre-training (left): a pair of sentences, with some tokens masked, is packed into one sequence with [CLS] and [SEP] tokens; the Transformer encoder is trained with masked language modelling (Mask LM) at the masked positions and next-sentence prediction (NSP) from the [CLS] output C. Fine-tuning (right): the same weights start every downstream task (MNLI, NER and SQuAD are shown), each with a small task head, here one that predicts the start and end of the answer span.
<span class="nb-credit">Source: Devlin, Chang, Lee and Toutanova (2018), <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, Fig. 1.</span></figcaption>
</figure>

### Masked autoencoders (MAE)

For images, the same recipe failed for years, and masked autoencoders (MAE, He et al. 2021) explained why. Text is dense in meaning: a missing word is hard to guess. Images are highly **redundant**: neighbouring pixels and patches are strongly correlated, so a missing patch can be filled by interpolating its neighbours without understanding anything. With 15% masking the task is solved by low-level texture continuation. MAE masks **75%** of the patches at random, leaving so little that interpolation fails; to reconstruct a dog's head from a few scattered patches, the model has to know what dogs look like.

The design follows from the high ratio:

1. Split the image into patches as in [[Vision Transformer|ViT]]: a 224 by 224 image with 16 by 16 patches gives 196 patches. Keep a random 25%, i.e. 49.
2. The **encoder**, a full ViT, processes only the 49 visible patches, with no mask tokens. Attention cost grows with the square of the sequence length, so this alone makes pretraining roughly 3 times or more faster than encoding all patches.
3. A small **decoder** receives the encoded visible patches plus a learned mask token at every hidden position (with positional embeddings) and reconstructs the pixels.
4. The loss is the mean squared error on the **masked patches only**, with pixels normalized per patch, which helps.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-mae.png" alt="Diagram: an input image of a flamingo cut into a 5 by 5 grid of patches, most of them greyed out as masked. The few visible patches go into a large encoder, producing a short column of encoded tokens. These are placed back among grey mask tokens in a full-length sequence, which a small decoder turns into a full set of patches forming the reconstructed target image." width="520" loading="lazy">
<figcaption>Figure 9. The MAE architecture. Most patches are masked (grey); the encoder sees only the visible ones, so its cost scales with a quarter of the sequence. Mask tokens are inserted only before the small decoder, which reconstructs the pixels of the full image; the loss is computed on the masked patches.
<span class="nb-credit">Source: He et al. (2021), <a href="https://arxiv.org/abs/2111.06377">Masked Autoencoders Are Scalable Vision Learners</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

After pretraining the decoder is thrown away. MAE features are weaker than DINO's under a linear probe (the pixel-level target keeps a lot of low-level detail) but excellent after fine-tuning, and the method scales to very large ViTs. The same idea transfers across data types with a ratio that matches each one's redundancy: video is even more redundant than images, and VideoMAE masks around 90% of space-time patches; for speech, HuBERT masks spans of audio frames and predicts discrete cluster targets.

### Predicting features instead of pixels

Pixels are a noisy target. **iBOT** combines the two ideas of this note: the student sees a masked image and must predict, at the masked patches, the teacher's DINO-style prototype distribution computed from the unmasked image. The teacher acts as an online tokenizer that improves with training. **DINOv2** (Oquab et al. 2023) scales this recipe: a DINO loss on the class token, an iBOT loss on patch tokens, a regularizer that spreads the features within a batch, and above all a large automatically curated image collection. Its frozen features work well across classification, segmentation and depth estimation with only a linear head, which made it a common general-purpose vision backbone. **DINOv3** (Siméoni et al. 2025) scales the recipe again, to a ViT with 7 billion parameters and 1.7 billion images, and reports a catch: over such long training the patch features get worse even while the image-level features keep improving. Its fix, *Gram anchoring*, keeps the similarities between patch features close to those of an earlier checkpoint of the teacher. Predicting features of the hidden part, rather than its pixels, is also the idea of I-JEPA and data2vec.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-ibot.png" alt="iBOT diagram. An image x gives two augmented views u (blue) and v (orange), each cut into a grid of patches. Masked token sequences, with hatched mask tokens, go to the student f_s, which has a [CLS] head and a patch head; unmasked sequences go to the teacher f_t, shaded as the online tokenizer, with the same two heads followed by stop-gradients. An EMA arrow points from student to teacher. On the right, a grey dashed cross labelled L_[CLS] compares the [CLS] outputs across views, and curved arrows labelled L_MIM compare the student's masked patch outputs with the teacher's patch outputs." loading="lazy">
<figcaption>Figure 10. The iBOT framework. Two augmented views u and v of an image are partly masked (hatched patches) and fed to the student f_s; the teacher f_t, an exponential moving average of the student, sees the unmasked views and acts as the online tokenizer. There are two losses: L_[CLS], DINO's cross-view loss on the [CLS] outputs, and L_MIM, which asks the student's patch outputs at the masked positions to match the teacher's patch distributions for the same view.
<span class="nb-credit">Source: Zhou et al. (2021), <a href="https://arxiv.org/abs/2111.07832">iBOT: Image BERT Pre-Training with Online Tokenizer</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Next-token prediction is self-supervision

The most successful SSL method of all is the one behind every [[Language Models|language model]]: predict the next token from all previous tokens, $$\max \sum_t \log p_\theta(w_t \mid w_{<t})$$. The labels are the text itself, shifted by one position. It differs from masked modelling in two ways. The context is one-sided, which makes the model a **generator** that can sample text token by token. And every position provides a training signal, not just 15% of them. To predict the next token of arbitrary web text well, a model must pick up grammar, facts, arithmetic and code, which is why the representations transfer to almost everything and why the same model can be prompted instead of fine-tuned ([[In-Context Learning and Prompting]]). Its loss also improves smoothly with scale ([[Pretraining and Scaling Laws]]). Autoregressive pixel models and visual tokenizers exist for images too, but in vision the joint-embedding and masked families remain the main pretraining methods.

## How SSL representations are evaluated

A self-supervised encoder is only as good as what it enables downstream, so its loss value says little (and different methods' losses are not comparable). The standard protocols, on a labelled benchmark such as ImageNet:

- **Linear probe.** Freeze the encoder, extract features $$h(x)$$, and train only a linear classifier (logistic regression) on top. This measures whether the classes are **linearly separable** in feature space. It is cheap and has little room for tuning tricks, so it is the most common headline number. The same tool is used to ask what a layer encodes ([[Interpretability]]).
- **k-NN.** No training at all: classify a test image by a vote among its $$k$$ nearest training images in feature space, by cosine similarity ([[k-Nearest Neighbors]]). DINO reported a weighted 20-NN. It is even more hyperparameter-free and checks that semantically similar images are close, not just separable.
- **Fine-tuning.** Unfreeze everything and train end-to-end on the labelled task. This measures how good a starting point the weights are, and it can rank methods differently: MAE is mediocre under a linear probe but strong after fine-tuning.
- **Low-shot.** Fine-tune or probe with 1% or 10% of the labels, or with a few examples per class. This is the setting SSL is meant for, and the bridge to [[Semi-Supervised Learning]].
- **Transfer.** Evaluate on other datasets and tasks (detection, segmentation, retrieval, other domains), since a general-purpose encoder should not be judged only on the dataset it was pretrained on.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"layout":"blobs","k":10,"regions":true,"names":["cat","dog","car"]}'></div>
<figcaption>Try it: think of the plane as a frozen 2-D feature space and the points as labelled training images. k-NN evaluation classifies a new image by its neighbours there. Drag the query and change k: when classes form tight, separate clusters, a good encoder, the vote is easy and stable; overlapping clusters mean the features did not separate the classes.</figcaption>
</figure>

### Why the representations transfer

A useful way to think about joint-embedding methods: the augmentations define which changes the features should **ignore**, and the collapse-prevention term forces the features to keep **everything else**. If the downstream labels are invariant to the same changes (a dog is a dog in any crop and lighting), the information needed for the label survives and the irrelevant detail is gone, so a simple head suffices. The flip side is a real pitfall: the invariances must match the task. Strong colour jitter makes features insensitive to colour, which is fine for recognizing cars but harmful for telling bird species or ripe from unripe fruit apart; rotation invariance hurts tasks where orientation matters. Masked and next-token objectives make fewer such assumptions, which is one reason they scale more gracefully. The other reason SSL transfers is simply data: pretraining can use orders of magnitude more, and more varied, examples than any labelled set, and features shaped by varied data are more robust to [[Distribution Shift|distribution shift]].

## Complete and dimensional collapse

Collapse comes in two degrees:

- **Complete collapse**: all embeddings are (nearly) the same vector. Downstream accuracy is at chance.
- **Dimensional collapse**: the embeddings vary, but only within a low-dimensional subspace of $$\mathbb{R}^d$$. The encoder is still useful, but wastes capacity, and it happens even in contrastive methods (Jing et al. 2022), where strong augmentation and implicit regularization of the network shrink some directions to zero.

Both are visible in the **spectrum of the embedding covariance**. Collect embeddings $$z_1, \dots, z_n$$ of a held-out set, compute the covariance $$C = \frac{1}{n-1} \sum_i (z_i - \bar z)(z_i - \bar z)^\top$$, and plot its [[Eigenvalues and Eigenvectors|eigenvalues]] sorted from largest to smallest on a log scale. The $$k$$-th eigenvalue is the variance of the embeddings along the $$k$$-th principal direction ([[Principal Component Analysis|PCA]]), so the spectrum shows how many directions are in use.

<figure class="nb-fig">
<svg viewBox="0 0 520 280" width="520" role="img" aria-label="Eigenvalue spectrum of the embedding covariance on a log scale for a healthy encoder, dimensional collapse and complete collapse">
<line class="ax" x1="60" y1="230" x2="440" y2="230"/><line class="ax" x1="60" y1="30" x2="60" y2="230"/>
<line class="grid" x1="60" y1="43.3" x2="440" y2="43.3"/><text class="ts" x="54" y="47.3" text-anchor="end">10⁰</text>
<line class="grid" x1="60" y1="96.7" x2="440" y2="96.7"/><text class="ts" x="54" y="100.7" text-anchor="end">10⁻²</text>
<line class="grid" x1="60" y1="150.0" x2="440" y2="150.0"/><text class="ts" x="54" y="154.0" text-anchor="end">10⁻⁴</text>
<line class="grid" x1="60" y1="203.3" x2="440" y2="203.3"/><text class="ts" x="54" y="207.3" text-anchor="end">10⁻⁶</text>
<text class="ts tc" x="60.0" y="246">1</text>
<text class="ts tc" x="102.2" y="246">8</text>
<text class="ts tc" x="150.5" y="246">16</text>
<text class="ts tc" x="247.0" y="246">32</text>
<text class="ts tc" x="343.5" y="246">48</text>
<text class="ts tc" x="440.0" y="246">64</text>
<text class="t tc" x="250.0" y="268">eigenvalue index (sorted, largest first)</text>
<text class="t" x="10" y="18">variance along each direction</text>
<path class="c1 thick" d="M60.0,43.6 L66.0,45.2 L72.1,47.3 L78.1,49.2 L84.1,51.3 L90.2,52.8 L96.2,55.1 L102.2,56.5 L108.3,58.7 L114.3,60.5 L120.3,62.6 L126.3,64.4 L132.4,66.2 L138.4,68.5 L144.4,70.4 L150.5,72.4 L156.5,73.7 L162.5,76.1 L168.6,78.1 L174.6,80.2 L180.6,81.7 L186.7,84.2 L192.7,85.9 L198.7,87.5 L204.8,89.8 L210.8,91.7 L216.8,93.5 L222.9,95.6 L228.9,97.7 L234.9,99.4 L241.0,101.1 L247.0,103.3 L253.0,105.2 L259.0,107.7 L265.1,109.1 L271.1,111.5 L277.1,112.8 L283.2,114.6 L289.2,116.7 L295.2,118.9 L301.3,120.3 L307.3,122.2 L313.3,124.6 L319.4,126.0 L325.4,128.2 L331.4,130.7 L337.5,131.8 L343.5,134.4 L349.5,136.1 L355.6,138.2 L361.6,140.0 L367.6,142.3 L373.7,144.3 L379.7,145.6 L385.7,148.2 L391.7,150.3 L397.8,152.0 L403.8,153.6 L409.8,155.7 L415.9,157.6 L421.9,159.2 L427.9,161.1 L434.0,163.2 L440.0,165.1"/>
<path class="c2 thick" d="M60.0,50.8 L66.0,51.0 L72.1,51.3 L78.1,51.6 L84.1,51.7 L90.2,51.7 L96.2,51.9 L102.2,52.3 L108.3,201.0 L114.3,201.0 L120.3,201.2 L126.3,201.3 L132.4,201.4 L138.4,201.5 L144.4,201.6 L150.5,201.7 L156.5,201.8 L162.5,201.9 L168.6,202.0 L174.6,202.0 L180.6,202.2 L186.7,202.2 L192.7,202.4 L198.7,202.5 L204.8,202.5 L210.8,202.6 L216.8,202.7 L222.9,202.7 L228.9,202.8 L234.9,202.9 L241.0,203.0 L247.0,203.1 L253.0,203.2 L259.0,203.3 L265.1,203.3 L271.1,203.4 L277.1,203.5 L283.2,203.5 L289.2,203.6 L295.2,203.7 L301.3,203.8 L307.3,203.9 L313.3,204.0 L319.4,204.1 L325.4,204.1 L331.4,204.2 L337.5,204.3 L343.5,204.3 L349.5,204.4 L355.6,204.5 L361.6,204.6 L367.6,204.7 L373.7,204.8 L379.7,204.9 L385.7,205.0 L391.7,205.1 L397.8,205.2 L403.8,205.3 L409.8,205.4 L415.9,205.5 L421.9,205.6 L427.9,205.8 L434.0,205.8 L440.0,205.9"/>
<path class="cm thick" d="M60.0,200.8 L66.0,201.0 L72.1,201.0 L78.1,201.1 L84.1,201.2 L90.2,201.3 L96.2,201.4 L102.2,201.5 L108.3,201.6 L114.3,201.7 L120.3,201.8 L126.3,201.8 L132.4,202.0 L138.4,202.0 L144.4,202.1 L150.5,202.2 L156.5,202.2 L162.5,202.3 L168.6,202.4 L174.6,202.5 L180.6,202.6 L186.7,202.6 L192.7,202.7 L198.7,202.8 L204.8,202.8 L210.8,202.9 L216.8,203.0 L222.9,203.1 L228.9,203.2 L234.9,203.2 L241.0,203.3 L247.0,203.3 L253.0,203.4 L259.0,203.5 L265.1,203.6 L271.1,203.7 L277.1,203.8 L283.2,203.9 L289.2,203.9 L295.2,204.0 L301.3,204.0 L307.3,204.2 L313.3,204.2 L319.4,204.3 L325.4,204.3 L331.4,204.4 L337.5,204.5 L343.5,204.6 L349.5,204.7 L355.6,204.8 L361.6,204.9 L367.6,205.0 L373.7,205.0 L379.7,205.1 L385.7,205.2 L391.7,205.2 L397.8,205.4 L403.8,205.4 L409.8,205.5 L415.9,205.7 L421.9,205.8 L427.9,206.1 L434.0,206.2 L440.0,206.3"/>
<text class="t" x="241.0" y="91.1">healthy</text>
<text class="t" x="118.3" y="182.0">dimensional collapse (8 directions left)</text>
<text class="t" x="241.0" y="223.3">complete collapse (all tiny)</text>
</svg>
<figcaption>Figure 11. Covariance spectra of three synthetic 64-dimensional embeddings (4,000 samples each, built with numpy to show the three shapes). Healthy: variance spread over many directions with a gradual decay. Dimensional collapse: 8 directions carry all the variance and the rest sit at the noise floor. Complete collapse: every direction is at the noise floor, so the total variance is about 10⁵ times smaller than the healthy case.</figcaption>
</figure>

A whole spectrum is awkward to log at every step, so people use one number that summarizes it. Log one of these during every SSL run; a loss curve alone will not tell you the encoder is collapsing.

**Effective rank** counts how many dimensions are in use. Divide the singular values by their sum, $$p_k = \sigma_k / \sum_j \sigma_j$$, so that they become shares that add up to 1, and compute $$\exp(-\sum_k p_k \log p_k)$$, the exponential of their [[Entropy|entropy]]. If four directions have equal shares of 0.25, the result is 4. If the shares are 0.5, 0.5, 0 and 0, it is 2. For the spectra in Figure 11 it is about 32 for the healthy case and 8.6 for dimensional collapse. RankMe (Garrido et al. 2023) showed that it tracks downstream accuracy across hyperparameters without labels.

Effective rank ignores the scale, though. The completely collapsed embedding has a flat noise spectrum and an effective rank near 64, so always look at the total variance too.

**The standard deviation of each coordinate** is cheaper, and SimSiam uses it. First normalize every output to length 1. If these unit vectors are spread evenly over the sphere, the $$d$$ squared coordinates of each vector sum to 1, so each has mean square $$1/d$$ and standard deviation about $$1/\sqrt{d}$$. A collapsed encoder gives a standard deviation near 0.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">MAE splits a 256 by 256 image into 16 by 16 patches and masks 75% of them. How many patches does the encoder see, and how much smaller are its attention matrices than with all patches?</summary>

The image has $$16 \times 16 = 256$$ patches, and the encoder sees 25% of them, 64. An attention matrix has one entry per pair of tokens, so it shrinks from $$256^2$$ to $$64^2$$ entries, 16 times fewer; the per-token layers are 4 times cheaper (see [Masked autoencoders (MAE)](#masked-autoencoders-mae)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a joint-embedding method not be trained with the invariance loss $$\lVert f(x_1) - f(x_2) \rVert^2$$ alone?</summary>

A constant encoder $$f(x) = c$$ makes the loss exactly 0, its global minimum, while carrying no information about the input. Every joint-embedding method therefore adds something that rules this out: negatives, an asymmetric student–teacher design, or a penalty on low variance and correlated dimensions (see [Joint embeddings and the collapse problem](#joint-embeddings-and-the-collapse-problem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Method A ends pretraining with a lower loss than method B. Does that mean A's features are better?</summary>

No. The losses of different SSL methods measure different things and are not comparable, and even within one method a low loss can mean collapse. Judge the encoder by what it enables downstream: a linear probe, k-NN, fine-tuning or low-shot accuracy on a labelled benchmark (see [How SSL representations are evaluated](#how-ssl-representations-are-evaluated)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You pretrain a contrastive encoder with strong colour jitter and then use it to tell ripe from unripe fruit. What could go wrong?</summary>

The augmentations define what the features learn to ignore. Strong colour jitter makes the features insensitive to colour, which is exactly the cue ripeness depends on, so a linear probe may do poorly. Weaken or drop colour augmentation for such a task, or use a masked objective that makes fewer invariance assumptions (see [Why the representations transfer](#why-the-representations-transfer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An EMA teacher uses momentum $$m = 0.99$$. Roughly how many recent student steps does it average over, and after how many steps does a student's weight halve?</summary>

The mean age of the averaged students is $$m/(1-m) = 0.99/0.01 = 99$$, about 100 steps. A weight halves after $$\ln 0.5 / \ln 0.99 \approx 69$$ steps (see [The EMA update and what it averages](#the-ema-update-and-what-it-averages)).

</details>

## Learn more

- Lilian Weng, Lil'Log: the posts [Self-Supervised Representation Learning](https://lilianweng.github.io/posts/2019-11-10-self-supervised/) (pretext tasks) and [Contrastive Representation Learning](https://lilianweng.github.io/posts/2021-05-31-contrastive/) (SimCLR, MoCo, BYOL, Barlow Twins and more) are a guided tour of this note's methods.
- [Grill et al., BYOL](https://arxiv.org/abs/2006.07733): the predictor, the EMA target and its schedule; the ablations on what prevents collapse.
- [Caron et al., DINO](https://arxiv.org/abs/2104.14294): centering and sharpening, multi-crop, and the attention maps that segment objects.
- [Zbontar et al., Barlow Twins](https://arxiv.org/abs/2103.03230) and [Bardes et al., VICReg](https://arxiv.org/abs/2105.04906): the redundancy-reduction losses, each a page of math.
- [He et al., Masked Autoencoders](https://arxiv.org/abs/2111.06377): the masking-ratio study and the asymmetric encoder–decoder design.
- [Devlin et al., BERT](https://arxiv.org/abs/1810.04805) and [Oquab et al., DINOv2](https://arxiv.org/abs/2304.07193): masked language modelling, and the large-scale recipe for general-purpose frozen image features.
- Balestriero et al., "A Cookbook of Self-Supervised Learning" (2023): a practical survey of the families, their hyperparameters and failure modes.
- [Probabilistic Machine Learning (Murphy)](https://probml.github.io/pml-book/): Book 1, the chapter on learning with fewer labelled examples.
