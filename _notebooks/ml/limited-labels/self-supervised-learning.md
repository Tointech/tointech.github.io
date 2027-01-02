---
title: Self-Supervised Learning
updated: 2027-01-02
order: 2
tags: [limited-labels, representation-learning]
aliases: [SSL, Self-Supervision, Pretext Tasks, Masked Autoencoders, MAE, DINO, BYOL]
---

> **Why it matters.** Labels are scarce and expensive; raw photos, text, audio and video are almost free. Self-supervised learning makes its own training targets from the data. It hides a part of an example and asks the network to predict it, or it shows two altered copies (**views**) of the same example and asks for matching outputs. The result is an **encoder**, a network that turns an input into a list of features. These features can then be used for many tasks that have only a few labels. Every large language model and most modern vision and speech backbones are pretrained this way.

**Builds on:** [[Transfer Learning]] · [[Contrastive Learning]] · [[Embeddings]] · [[Vision Transformer]] · [[Language Models]] · [[Cross-Entropy and KL Divergence]] · [[Eigenvalues and Eigenvectors]]<br>**Leads to:** [[Semi-Supervised Learning]] · [[Multiple Instance Learning]] · [[Distribution Shift]]
{: .nb-path}

## Labels from the data itself

A supervised classifier needs pairs $$(x, y)$$ of an input and its label, and someone has to write down every $$y$$. Self-supervised learning (SSL) gets its targets from $$x$$ alone. Three examples show the pattern:

- **Text.** Delete a word from a sentence and ask the model to fill it in. The deleted word is the label, and the web holds trillions of them.
- **Photos.** Crop the same photo twice, shift the colours, and ask the network to recognize that the two crops come from one image. The label is "same photo or not". Nobody has to write it down, because we made the crops ourselves.
- **Speech and video.** Mask a stretch of audio or a set of video frames and predict what was there from the context.

In general, SSL picks a rule $$T$$ that turns an unlabelled example $$x$$ into an input $$\tilde x$$ and a target $$t$$, written $$(\tilde x, t) = T(x)$$. In the text example $$\tilde x$$ is the sentence with a gap and $$t$$ is the deleted word. The network is then trained on these pairs with an ordinary supervised loss. The made-up task is usually not useful in itself. What we want is the **representation**, the features that the network must compute in order to solve it: to fill in "the ___ barked at the mailman" it has to know about dogs; to match two crops of a photo it has to recognize the object rather than the pixels. After this **pretraining**, the network (or its encoder part) is reused for the tasks we do have labels for, usually with far fewer labels than training from scratch would need ([[Transfer Learning]]).

The methods differ mainly in the choice of $$T$$. This note goes through them in rough historical order. First come hand-made puzzles, called pretext tasks. Then come methods that compare two views of one image: contrastive learning, self-distillation and redundancy reduction. Last come methods that predict a hidden part of the input or the next token.

## Early pretext tasks

The first SSL methods for images with deep networks (2015 to 2018) invented a puzzle and trained a network to solve it. Such a puzzle is called a **pretext task**, because it is only an excuse for learning features:

- **Relative position** (Doersch et al.): show two patches of a photo and predict where the second sits relative to the first (8 possible positions).
- **Jigsaw** (Noroozi and Favaro): cut a photo into a 3 by 3 grid of tiles, shuffle them, and predict which order was used. Nine tiles can be ordered in $$9! = 362{,}880$$ ways, too many for a classifier, so only a small fixed selection of these orders is used.
- **Rotation** (Gidaris et al.): rotate the photo by 0°, 90°, 180° or 270° and predict the angle, a 4-way classification. To know which way is up, the network must recognize objects: sky above, feet below, text left to right.
- **Colorization**: predict the colour channels from the grayscale image.

Figure 1 shows the rotation task: the labels 0 to 3 come from the transformation applied, not from any annotator.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-rotation-pretext.png" alt="Diagram: one photo of a blue bird on a branch is rotated by 0, 90, 180 and 270 degrees, giving four images X0 to X3. Each rotated image goes through the same ConvNet model F, and the objective for each is to maximize the probability of the correct rotation class, y = 0, 1, 2 or 3." width="600" loading="lazy">
<figcaption>Figure 1. The rotation pretext task. Each training image is rotated by one of four angles and the network is trained, with ordinary cross-entropy, to say which one was applied. Telling an upside-down bird from an upright one requires knowing what birds, branches and sky look like, so the features learned for this 4-way puzzle are useful for recognition.
<span class="nb-credit">Source: Gidaris, Singh &amp; Komodakis (2018), <a href="https://arxiv.org/abs/1803.07728">Unsupervised Representation Learning by Predicting Image Rotations</a>, Fig. 2.</span></figcaption>
</figure>

A network pretrained on such a puzzle did better on a later labelled task than one starting from random weights, but clearly worse than one pretrained with the labels of ImageNet (photos in 1,000 classes). One weakness is **shortcuts**. If a simple visual cue solves the puzzle, the network learns that cue and not what the objects are. The relative-position network, for example, learned to use a flaw of camera lenses. Lenses shift some colours slightly, which gives coloured edges that depend on the position in the photo (chromatic aberration), and these reveal where a patch came from. Jigsaw networks can match tiles by the lines that continue across their edges. So each puzzle needed its own hand-made defences, such as leaving gaps between the tiles or removing colour. A second weakness is that the choice of puzzle is arbitrary. Nothing guarantees that the features needed to predict a rotation are the ones needed by the labelled task we care about afterwards (the **downstream task**). The next methods replaced puzzles with a more general requirement: the features should stay the same when the image is changed in ways that do not matter. This is called **invariance to augmentations**.

## Joint embeddings and the collapse problem

An **augmentation** is a random change to an image, such as cropping it, flipping it, shifting its colours or blurring it. Take an image $$x$$ and apply two such changes, $$a_1$$ and $$a_2$$. This gives two views, $$x_1 = a_1(x)$$ and $$x_2 = a_2(x)$$. Then ask an encoder $$f$$ to give both views the same output vector (**embedding**). The embedding must then ignore what the augmentations change, such as the colours and the exact crop. It can still record what they leave unchanged, such as which object is shown. This is the **joint-embedding** idea. Contrastive learning and the methods BYOL, DINO, Barlow Twins and VICReg, all explained below, are built on it.

The first loss one would try is the squared distance between the two embeddings, averaged ($$\mathbb{E}$$) over images and augmentations. The subscript "inv" stands for invariance:

$$
\mathcal{L}_{\text{inv}}(f) = \mathbb{E}_{x,\, a_1,\, a_2} \big\lVert f(a_1(x)) - f(a_2(x)) \big\rVert^2 .
$$

Used alone, this loss does not work. A squared distance is never negative, so the smallest possible loss is 0. Now take an encoder that ignores its input and always gives the same vector $$c$$, so $$f(x) = c$$ for every image:

$$
\mathcal{L}_{\text{inv}}(c) = \mathbb{E} \lVert c - c \rVert^2
$$

$$
= 0 .
$$

So this useless encoder reaches the lowest possible loss. Gradient descent can find it easily, because making all outputs smaller and more alike lowers the loss step by step. Measuring similarity by the angle does not help either. The loss $$-\cos(f(x_1), f(x_2))$$ has its minimum, $$-1$$, when both vectors point the same way, and a constant encoder always achieves that. This failure is called **complete collapse**: every image gets the same embedding, so the embedding says nothing about the image.

Every joint-embedding method therefore asks for agreement between views and adds something that prevents collapse. There are three main ways, each explained in its own section below:

1. **Push different images apart.** The embeddings of two different images (called **negatives**) must not be similar. This is contrastive learning.
2. **Treat the two views differently.** One network, the student, learns to match the output of another, the teacher, and only the student receives gradients. A constant output would still give the lowest loss, but training does not end there in practice. BYOL, SimSiam and DINO work this way.
3. **Penalize collapse in the loss.** Add a cost when the embeddings of a batch do not vary, or when two of their dimensions say the same thing. Barlow Twins and VICReg do this.

### Contrastive learning

[[Contrastive Learning]] covers this family in depth. In short, the encoder gets one view and must pick out the other view of the same image among the views of $$K$$ other images, the negatives. Its loss, InfoNCE, is the cross-entropy of this choice among $$K + 1$$ candidates, with a softmax over the similarities.

A collapsed encoder does badly here. All similarities are equal, so it can only guess, each candidate gets probability $$1/(K+1)$$, and the loss stays at $$\log(K+1)$$. With $$K = 255$$ negatives that is $$\log 256 \approx 5.5$$, far above 0. So complete collapse no longer pays off, although a milder form, [dimensional collapse](#complete-and-dimensional-collapse), can still happen.

There are two disadvantages. The method needs many negatives: SimCLR takes them from batches of thousands of images, and MoCo keeps a queue of earlier embeddings. And some negatives are false: two different photos of dogs are pushed apart although they show the same kind of thing. The next two families use no negatives at all.

## Self-distillation without negatives

### BYOL

In [[Knowledge Distillation]] a student network learns to match the outputs of a teacher network. In **self-distillation** the teacher is not a separate, already trained model. It is made from the student itself.

BYOL (Bootstrap Your Own Latent, Grill et al. 2020) uses the two networks in Figure 2:

- The **student** (called the online network in the paper) has weights $$\theta$$. It consists of an encoder $$f_\theta$$, a small network after it called the projector $$g_\theta$$, and a second small network called the **predictor** $$q_\theta$$.
- The **teacher** (the target network in the paper) has an encoder and a projector of the same shape with its own weights $$\xi$$, and no predictor.

Write $$z_\theta(x)$$ for the output of the student's encoder and projector on input $$x$$, and $$z_\xi(x)$$ for the teacher's. The student gets view $$x_1$$ and produces $$p = q_\theta(z_\theta(x_1))$$. The teacher gets view $$x_2$$ and produces $$z' = z_\xi(x_2)$$. So the student must predict, from its own view, what the teacher says about the other one. Both vectors are divided by their length, $$\hat p = p / \lVert p \rVert$$ and $$\hat z' = z' / \lVert z' \rVert$$, so that only their directions count. The loss is their squared distance:

$$
\mathcal{L}_{\text{BYOL}} = \big\lVert \hat p - \mathrm{sg}(\hat z') \big\rVert^2
$$

$$
= 2 - 2\, \hat p^\top \hat z' .
$$

The second line comes from multiplying out the square, $$\lVert \hat p \rVert^2 + \lVert \hat z' \rVert^2 - 2\, \hat p^\top \hat z'$$, where both lengths are 1. The loss is 0 when the two vectors point the same way and 4 when they point in opposite ways.

The symbol $$\mathrm{sg}$$ means **stop-gradient**: the teacher's output is treated as a fixed number when gradients are computed, so only the student's weights $$\theta$$ are trained by gradient descent. The loss is computed a second time with the two views swapped, and the two results are added. The teacher's weights $$\xi$$ are a moving average of the student's weights, explained in the next section.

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
<figcaption>Figure 2. Self-distillation in BYOL. Two views of one image go through the student (blue) and the teacher (orange). The student has an extra predictor and receives all gradients; the teacher's output is a fixed target (stop-gradient) and its weights are an exponential moving average of the student's. DINO, explained further below, has the same layout without the predictor.</figcaption>
</figure>

The BYOL paper draws the two networks stage by stage (Figure 3). It writes v and v′ for the two views that are called x₁ and x₂ here.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-byol.png" alt="BYOL architecture diagram. An input image x is turned into two views v and v' by augmentations t and t'. Top row, online network: v goes through f_theta to a representation y_theta, through g_theta to a projection z_theta, and through q_theta to a prediction q_theta(z_theta). Bottom row, target network: v' goes through f_xi to y'_xi and g_xi to z'_xi, then a stop-gradient gives sg(z'_xi). A dashed arrow labelled loss connects the prediction to the target." loading="lazy">
<figcaption>Figure 3. BYOL as drawn in its paper. The online network (top, weights θ) maps a view v to a representation y_θ, a projection z_θ and a prediction q_θ(z_θ); the target network (bottom, weights ξ, an exponential moving average of θ) maps the other view v′ to z′_ξ, and the loss pulls the normalized prediction toward sg(z′_ξ). After training only the encoder f_θ is kept, and y_θ is the representation.
<span class="nb-credit">Source: Grill et al. (2020), <a href="https://arxiv.org/abs/2006.07733">Bootstrap Your Own Latent: A New Approach to Self-Supervised Learning</a>, Fig. 2.</span></figcaption>
</figure>

### The EMA update and what it averages

The student changes at every step, and its output is noisy. If the teacher were an exact copy, the target would jump around just as much. So after each training step $$t$$ the teacher moves only a small part of the way towards the student. Each teacher weight becomes a mix of its old value and the student's current value. This is called an **exponential moving average** (EMA). The share of the old value is $$m$$, the **momentum**, a number between 0 and 1:

$$
\xi_t = m\, \xi_{t-1} + (1 - m)\, \theta_t .
$$

Follow one weight with $$m = 0.9$$. The teacher has 0.50 and the student jumps to 1.00: the new teacher value is $$0.9 \cdot 0.50 + 0.1 \cdot 1.00 = 0.55$$. The student falls to 0.80: the teacher becomes $$0.9 \cdot 0.55 + 0.1 \cdot 0.80 = 0.575$$. The student moved by 0.20, the teacher by only 0.025.

**Which students are in the average?** The old teacher $$\xi_{t-1}$$ was itself computed by the same formula from $$\theta_{t-1}$$ and $$\xi_{t-2}$$. Put that in, and keep going back to the starting weights $$\xi_0$$:

$$
\xi_t = (1 - m)\, \theta_t + m \big[ (1 - m)\, \theta_{t-1} + m\, \xi_{t-2} \big]
$$

$$
= (1 - m) \big[ \theta_t + m\, \theta_{t-1} + m^2 \theta_{t-2} + \dots + m^{t-1} \theta_1 \big] + m^t \xi_0 .
$$

So the teacher is a weighted average of all past students. The student from $$k$$ steps ago has weight $$(1 - m) m^k$$: with $$m = 0.9$$ the weights are 0.1 for the current student, then $$0.1 \cdot 0.9 = 0.09$$, $$0.1 \cdot 0.9^2 = 0.081$$ and so on. After many steps they add up to 1, as the weights of an average should, and the starting value $$\xi_0$$ no longer counts, because $$m^t$$ goes to 0.

**How far back does it look?** Each past student has an age $$k$$, the number of steps since it was current. Averaging the ages with the weights above gives $$\sum_k k (1-m) m^k = m / (1 - m)$$ steps. For $$m = 0.9$$ that is 9 steps. BYOL starts at $$m = 0.996$$, which gives $$0.996 / 0.004 = 249$$ steps. Another way to measure it is to ask when the weight of a student has halved. That needs $$m^k = 0.5$$, so $$k = \ln 0.5 / \ln 0.996 \approx 173$$ steps. During training BYOL raises $$m$$ slowly to 1. At $$m = 1$$ the teacher no longer changes.

Two things follow:

- The target moves slowly, so the student chases a stable goal rather than its own noisy output.
- The teacher averages many recent students, so their random errors partly cancel. This is why its features usually give a higher accuracy than the student's. Mean Teacher in [[Semi-Supervised Learning]] uses the same idea.

### Why BYOL and SimSiam do not collapse

In BYOL, too, an encoder with a constant output gives zero loss, so why does training not find it? The loss does not forbid it. What prevents it is the way the weights are updated, and two ingredients matter: the predictor and the stop-gradient.

**What the experiments show.** SimSiam (Chen and He, 2021) is BYOL with $$m = 0$$: the teacher is the student itself, but with stop-gradient on the target branch. That leaves only the two ingredients to test:

- With both, it learns useful features: a linear classifier on them reaches 67.7% accuracy on ImageNet.
- Without the stop-gradient, it collapses immediately: the accuracy is 0.1%, as good as guessing among 1,000 classes.
- Without the predictor, it collapses too, again with 0.1%.

**One way to understand it.** The authors describe training as two alternating steps, much like [[k-Means Clustering]], which alternates between assigning points to centres and moving the centres. Give every image $$x$$ its own target vector $$\eta_x$$, let $$F_\theta$$ be the whole network, and let $$a$$ be a random augmentation. The loss asks the network's output for every view of an image to be close to the image's target:

$$
\mathcal{L}(\theta, \eta) = \mathbb{E}_{x, a} \big\lVert F_\theta(a(x)) - \eta_x \big\rVert^2 .
$$

1. **Keep the network fixed and choose the targets.** The best target for an image is the average of its embeddings over all augmentations, $$\eta_x = \mathbb{E}_a [F_\theta(a(x))]$$. If three crops of one photo give 1.0, 1.2 and 1.7 in the first coordinate, the target there is $$3.9 / 3 = 1.3$$.
2. **Keep the targets fixed and improve the network.** Take a gradient step that moves the embeddings towards those targets.

In step 2 the targets must not move, and the stop-gradient does exactly that. Without it, the gradient could also lower the loss by moving all the targets together, which is the way to collapse. In step 1 SimSiam does not compute the full average. It uses the embedding of one random augmentation, and the predictor learns to make up for the difference.

**What is known beyond this.** Tian et al. (2021) analysed networks with only linear layers. There the predictor adapts to the directions in which the embeddings vary most, and this keeps those directions from shrinking to zero. Neither argument proves that collapse can never happen, and it does happen in some settings:

- In the linear analysis, too much weight decay makes it unavoidable.
- BYOL trained without the moving average collapses if the predictor learns too slowly.
- SimSiam's embeddings stop using part of their dimensions when the network is too small for the dataset (Li et al. 2022).

So check for collapse during training. The section [Complete and dimensional collapse](#complete-and-dimensional-collapse) shows how.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-simsiam.png" alt="SimSiam diagram. An image x gives two views x1 and x2. Each goes through an encoder f with shared weights. On the left a predictor h follows the encoder; arrows from the predictor and from the right encoder meet at the word similarity. A dashed arrow with a cross on the right branch is labelled stop-grad." width="440" loading="lazy">
<figcaption>Figure 4. SimSiam. Two augmented views x₁ and x₂ of one image go through the same encoder f; a predictor h on one side tries to match the other side's output, which is treated as a constant (stop-grad). The loss is computed again with the views swapped. There is no moving-average teacher and there are no negatives: the predictor and the stop-gradient alone keep training from collapsing.
<span class="nb-credit">Source: Chen and He (2020), <a href="https://arxiv.org/abs/2011.10566">Exploring Simple Siamese Representation Learning</a>, Fig. 1.</span></figcaption>
</figure>

### DINO

DINO (self-DIstillation with NO labels, Caron et al. 2021) keeps the EMA teacher but changes the output. Both networks end in a layer that gives $$K$$ scores (here $$K$$ is 65,536, not a number of negatives), and a softmax turns the scores into $$K$$ probabilities. This looks like a classifier with $$K$$ classes, but nobody defined the classes. They are learned groups of images, called **prototypes**. The student $$P_s$$ is trained with cross-entropy to give the same probabilities as the teacher $$P_t$$:

$$
\mathcal{L}_{\text{DINO}} = - \sum_{k=1}^{K} P_t(x_1)_k \log P_s(x_2)_k ,
$$

$$
P_s(x) = \mathrm{softmax}\big(g_\theta(x) / \tau_s\big), \qquad P_t(x) = \mathrm{softmax}\big((g_\xi(x) - c) / \tau_t\big) .
$$

Here $$g_\theta(x)$$ and $$g_\xi(x)$$ are the $$K$$ scores of the student and the teacher, and $$c$$ is a vector explained below. The **temperatures** $$\tau_s$$ and $$\tau_t$$ divide the scores before the softmax. A low temperature makes the largest probability larger and the others smaller.

There is no predictor. A softmax output can collapse in two ways: every image goes to the same prototype, or every image gets the same probability $$1/K$$ for all prototypes. Two operations on the teacher prevent this, one for each way:

- **Centering.** The vector $$c$$ holds the average teacher score of each prototype over recent images, and it is subtracted from the teacher's scores. If one prototype starts to win for every image, its average score rises too, and the subtraction removes its advantage. This prevents **one-hot collapse**, where every image goes to the same prototype. Used alone, centering would push the teacher towards equal probabilities. The average is another EMA, computed from each batch of $$B$$ images: $$c \leftarrow m_c\, c + (1 - m_c) \frac{1}{B} \sum_{b} g_\xi(x_b)$$ with $$m_c = 0.9$$.
- **Sharpening.** The teacher gets a low temperature, $$\tau_t = 0.04$$ at the start and 0.07 later, against $$\tau_s = 0.1$$ for the student. So the teacher puts most of its probability on a few prototypes. This prevents **uniform collapse**, where all probabilities are $$1/K$$. Used alone, sharpening would let one prototype take over.

**How to see collapse in DINO.** The cross-entropy is a sum of two parts, $$H(P_t, P_s) = H(P_t) + \mathrm{KL}(P_t \,\Vert\, P_s)$$ ([[Cross-Entropy and KL Divergence]]). The first is the entropy of the teacher, which says how evenly its probabilities are spread. The second, the KL divergence, says how far the student is from the teacher. If the teacher gives the same output for every image, the student can copy it exactly, so the KL part goes to 0 in both kinds of collapse. The entropy tells which kind it is: 0 for one-hot collapse, and $$\log K = \log 65{,}536 \approx 11.1$$ for uniform collapse. In healthy training the entropy stays between these two values and the KL part stays above 0. So plot the two parts separately during training.

DINO also uses more than two views per image, called **multi-crop**: two large crops, scaled to 224 pixels, that cover much of the image, and several small ones, scaled to 96 pixels, that cover a small part. The teacher sees only the large crops and the student sees all of them. So from a small part, such as an ear, the student must predict what the teacher says about the whole dog. The small crops add little computation, because they have few pixels.

DINO was trained with a [[Vision Transformer]]. In such a network the class token collects information from the patches, and its attention weights show which patches it looks at. After DINO training these patches outline the main object in the image, although no outlines were ever given in training. The features are also good enough that a [[k-Nearest Neighbors]] classifier, which needs no training, reached 78.3% accuracy on ImageNet with a small ViT.

Figure 5 is the paper's own sketch for one pair of views. The roles of the two views are swapped compared with the formula above: here the student gets x₁ and the teacher x₂.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-dino.png" alt="DINO diagram. An image x gives two views x1 and x2. Left, x1 goes through the student g_theta_s, then a softmax, giving p1. Right, x2 goes through the teacher g_theta_t, then centering, then a softmax, giving p2, with a stop-gradient mark (sg) above it. An arrow labelled ema points from the student to the teacher. At the top the loss is written as minus p2 log p1." width="400" loading="lazy">
<figcaption>Figure 5. DINO, drawn for one pair of views. The student g_θs and the teacher g_θt have the same architecture; the teacher's weights are an exponential moving average (ema) of the student's. The teacher's output is centred, both outputs go through a softmax with a temperature, and the student is trained with the cross-entropy −p₂ log p₁ to match the teacher, whose output is a constant (sg, stop-gradient).
<span class="nb-credit">Source: Caron et al. (2021), <a href="https://arxiv.org/abs/2104.14294">Emerging Properties in Self-Supervised Vision Transformers</a>, Fig. 2. CC BY 4.0.</span></figcaption>
</figure>

## Redundancy reduction

The third way puts collapse into the loss. An embedding has collapsed if it does not vary from image to image, or if all its dimensions carry the same information (they are **redundant**). So add a penalty for exactly that. These methods need neither negatives nor a teacher. Both views go through the same network, and gradients are computed through both.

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

The first term asks each dimension to agree across the two views (invariance). The second asks different dimensions to be uncorrelated (redundancy reduction). In the example both matrices have 0.9 on the diagonal, so the first term is $$(1 - 0.9)^2 + (1 - 0.9)^2 = 0.02$$ for both. The second sum is $$0.1^2 + 0.1^2 = 0.02$$ for the good encoder and $$0.9^2 + 0.9^2 = 1.62$$ for the copying one. The factor $$\lambda$$ balances the two terms. The paper uses a small value, $$\lambda = 5 \times 10^{-3}$$, because with $$d$$ dimensions there are $$d$$ entries on the diagonal but $$d(d-1)$$ outside it.

To compute the table, the mean over the batch is first subtracted from each dimension. Then entry $$\mathcal{C}_{ij}$$ is the ordinary correlation between dimension $$i$$ of view A and dimension $$j$$ of view B: multiply the two values for every image, add up, and divide by the sizes of both. With $$z^A_{b,i}$$ the $$i$$-th dimension of view A of image $$b$$, in a batch of $$B$$ images, the entries of this $$d \times d$$ cross-correlation matrix are

$$
\mathcal{C}_{ij} = \frac{\sum_{b} z^A_{b,i}\, z^B_{b,j}}{\sqrt{\sum_{b} (z^A_{b,i})^2}\, \sqrt{\sum_{b} (z^B_{b,j})^2}} .
$$

Pushing $$\mathcal{C}$$ to the identity rules out both kinds of collapse:

- A dimension that is the same for every image cannot be correlated with anything. Its diagonal entry is 0 and not 1, so it costs $$(1 - 0)^2 = 1$$.
- Two dimensions that copy each other create an off-diagonal entry near 1, which is also penalized.

The method is named after the neuroscientist Horace Barlow. He proposed that the brain turns the signals from the senses into a code whose parts do not repeat each other.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-barlow-twins.png" alt="Diagram: an image X is distorted twice into YA and YB; each passes through a shared encoder and projector, f theta, giving embeddings ZA and ZB, with the encoder output marked as the representation used for transfer tasks. The embeddings give an empirical cross-correlation matrix C across the feature dimension, shown as a grey matrix with a dark diagonal, which the loss L_BT pulls toward a target identity matrix I." width="600" loading="lazy">
<figcaption>Figure 6. Barlow Twins. Two distorted views of each image in a batch pass through the same encoder and projector; the loss compares the d × d cross-correlation matrix of the two batches of embeddings with the identity. The diagonal term makes each feature agree across views; the off-diagonal term decorrelates different features. After training, the projector is dropped and the encoder output is used downstream.
<span class="nb-credit">Source: Zbontar et al. (2021), <a href="https://arxiv.org/abs/2103.03230">Barlow Twins: Self-Supervised Learning via Redundancy Reduction</a>, Fig. 1.</span></figcaption>
</figure>

### VICReg

VICReg (Bardes, Ponce and LeCun, 2022) writes the same wishes as three separate terms, and the name joins them: variance, invariance, covariance. Take a batch of $$n$$ images. Let $$Z = [z_1, \dots, z_n]$$ be the embeddings of their first views and $$Z'$$ those of their second views, each embedding with $$d$$ numbers. The loss is

$$
\mathcal{L}_{\text{VICReg}} = \lambda\, s(Z, Z') + \mu \big[ v(Z) + v(Z') \big] + \nu \big[ c(Z) + c(Z') \big] ,
$$

where $$\lambda$$, $$\mu$$ and $$\nu$$ set how much each term counts.

**Invariance**, $$s$$: the two views of an image should have the same embedding. It is the mean squared distance between the paired embeddings:

$$
s(Z, Z') = \frac{1}{n} \sum_{i=1}^{n} \lVert z_i - z'_i \rVert^2 .
$$

**Variance**, $$v$$: every dimension should vary from image to image. Let $$z^j$$ be the $$n$$ values of dimension $$j$$ over the batch. Their standard deviation should be at least $$\gamma = 1$$. If it is lower, the missing part is the penalty; if it is higher, the penalty is 0. (A penalty of this shape is called a **hinge**. The tiny $$\varepsilon$$ only keeps the square root well behaved at 0.)

$$
v(Z) = \frac{1}{d} \sum_{j=1}^{d} \max\Big(0,\; \gamma - \sqrt{\mathrm{Var}(z^j) + \varepsilon}\Big) .
$$

**Covariance**, $$c$$: two different dimensions should not vary together. Compute the covariance matrix $$C(Z)$$ of the embeddings, where $$\bar z$$ is their mean. Its entry $$(i, j)$$ says how strongly dimensions $$i$$ and $$j$$ vary together. Add the squares of all entries with $$i \ne j$$ and divide by $$d$$:

$$
C(Z) = \frac{1}{n - 1} \sum_{i=1}^{n} (z_i - \bar z)(z_i - \bar z)^\top , \qquad c(Z) = \frac{1}{d} \sum_{i \ne j} C(Z)_{ij}^2 .
$$

The paper uses $$\lambda = \mu = 25$$, $$\nu = 1$$ and $$\varepsilon = 10^{-4}$$. Each term rules out one failure:

- **Complete collapse** is now expensive. A constant encoder has $$s = 0$$ and $$c = 0$$, but every dimension has variance 0, so each hinge equals $$1 - \sqrt{10^{-4}} = 0.99$$, $$v(Z) = v(Z') = 0.99$$, and the loss is $$\mu \cdot (0.99 + 0.99) = 25 \cdot 1.98 = 49.5$$. An embedding that meets all three wishes would have a loss of 0.
- **Dimensional collapse**, where several dimensions carry the same information, is expensive too. If two dimensions copy each other and have variance 1, their covariance is 1. It appears twice in the matrix, at $$(i, j)$$ and $$(j, i)$$, so this pair costs $$2 \cdot 1^2 / d$$.
- **Meaningless embeddings** are ruled out by the invariance term. Random vectors vary a lot and their dimensions are unrelated, so the variance and covariance terms alone would accept them. But two views of one image would then get different vectors.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-vicreg.png" alt="VICReg diagram. A batch of images I is transformed by t and t' drawn from T into two batches of views X and X'. Each goes through an encoder (f_theta or f'_theta') to representations Y and Y', then an expander (h_phi or h'_phi') to embeddings Z and Z'. On the right, stacked embedding vectors show curved arrows for the covariance term c(Z), a double arrow for the variance term v(Z), and a vertical arrow s(Z, Z') between the two branches. A legend explains each symbol." loading="lazy">
<figcaption>Figure 7. VICReg. A batch of images I is transformed twice into batches of views X and X′, encoded into representations Y and Y′ and expanded into embeddings Z and Z′. The invariance term s pulls paired embeddings together; on each branch, the variance term v keeps the standard deviation of every embedding dimension above a threshold, and the covariance term c pushes the off-diagonal covariances to zero. The two branches may even have different architectures.
<span class="nb-credit">Source: Bardes, Ponce and LeCun (2021), <a href="https://arxiv.org/abs/2105.04906">VICReg: Variance-Invariance-Covariance Regularization for Self-Supervised Learning</a>, Fig. 1.</span></figcaption>
</figure>

**Why use the standard deviation and not the variance?** When the embeddings have almost collapsed, the gradient must still push them apart. The gradient of the variance goes to zero there, so training would stay stuck. The gradient of the standard deviation keeps its size.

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

There is a link to classical statistics. [[Principal Component Analysis|PCA]] rotates data so that its coordinates become uncorrelated, which is what the covariance penalty asks for. Scaling every coordinate to variance 1 as well is called whitening, and the variance term asks for something close to it. Both methods work best when the projector gives very long embeddings, with 8,192 numbers in the papers. As in SimCLR, the projector is thrown away after pretraining and the encoder's output is used.

## Masked modelling

The last family does not compare views. It hides a part of the input and predicts that part from the rest. Nobody has to choose augmentations, and there is no collapse problem. The target is real data, which differs from example to example, so a network that always gives the same output has a large loss.

### BERT and masked language modelling

BERT (Devlin et al. 2018) is a [[Transformer]] for text. For each sentence it selects 15% of the tokens (words or word pieces) at random and must predict what they were. Of the selected tokens, 80% are replaced by a special [MASK] token, 10% by a random token, and 10% are left unchanged. In a text of 200 tokens that means 30 selected tokens: 24 masked, 3 random and 3 unchanged. The last two groups are there because later tasks contain no [MASK] tokens, so the model must also learn good features for ordinary tokens. The prediction is a classification over the whole vocabulary, trained with cross-entropy.

BERT reads the words on both sides of a gap (it is **bidirectional**). This suits tasks where the whole text is given, such as classifying a sentence, marking the names in it, or finding relevant documents. For several years, pretraining BERT and then fine-tuning it was the usual approach to such language tasks.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-bert.png" alt="BERT diagram in two parts. Left, Pre-training: an unlabelled sentence pair, Masked Sentence A and Masked Sentence B, is tokenized as [CLS], Tok 1 to Tok N, [SEP], Tok 1 to Tok M, embedded as E vectors, and passed through a box labelled BERT that outputs C and T vectors; red arrows on top are labelled NSP and Mask LM. Right, Fine-Tuning: three stacked copies labelled MNLI, NER and SQuAD; the front one takes a question and paragraph pair and predicts a Start/End Span. Dotted arrows carry the pre-trained weights from left to right." loading="lazy">
<figcaption>Figure 8. BERT's two stages. Pre-training (left): a pair of sentences, with some tokens masked, is packed into one sequence with [CLS] and [SEP] tokens; the Transformer encoder is trained with masked language modelling (Mask LM) at the masked positions and next-sentence prediction (NSP), a yes/no question asked at the [CLS] output C: does sentence B follow sentence A? Fine-tuning (right): the same weights are the starting point for every downstream task, each with its own small head. Shown are MNLI (does one sentence follow logically from another?), NER (find the names in a text) and SQuAD (answer a question by marking the start and end of the answer in a paragraph).
<span class="nb-credit">Source: Devlin, Chang, Lee and Toutanova (2018), <a href="https://arxiv.org/abs/1810.04805">BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding</a>, Fig. 1.</span></figcaption>
</figure>

### Masked autoencoders (MAE)

For images, masking became a leading method only years after BERT. The authors of masked autoencoders (MAE, He et al. 2021) give a reason. In a text, a missing word is usually hard to guess without understanding the sentence. Images are very **redundant**: neighbouring patches look alike, so a missing patch of sky or grass can be filled by continuing what is around it, without understanding anything. Hiding 15% of an image is therefore too easy. MAE hides **75%** of the patches, chosen at random. Most hidden patches then have few visible neighbours to continue from; to reconstruct a dog's head from a few scattered patches, the model has to know what dogs look like.

Because so much is hidden, the network can be built to save computation:

1. Split the image into patches as in [[Vision Transformer|ViT]]: a 224 by 224 image with 16 by 16 patches gives 196 patches. Keep a random 25%, i.e. 49.
2. The **encoder**, a full ViT, processes only the 49 visible patches, a quarter of the sequence. The cost of comparing all pairs in attention grows with the square of the length, so that part becomes 16 times cheaper, and the rest 4 times. Overall, the authors report that pretraining is 3 times faster or more.
3. A small **decoder** receives the encoded visible patches. At each of the 147 hidden positions it receives a mask token, one learned vector that means "missing", plus a positional embedding that says where the gap is. It outputs the pixels of every patch.
4. The loss is the mean squared error between the predicted and the true pixels, on the **masked patches only**. Before comparing, the true pixels of each patch are shifted and scaled to mean 0 and variance 1. In the paper this gave better features.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-mae.png" alt="Diagram: an input image of a flamingo cut into a 5 by 5 grid of patches, most of them greyed out as masked. The few visible patches go into a large encoder, producing a short column of encoded tokens. These are placed back among grey mask tokens in a full-length sequence, which a small decoder turns into a full set of patches forming the reconstructed target image." width="520" loading="lazy">
<figcaption>Figure 9. The MAE architecture. Most patches are masked (grey); the encoder sees only the visible ones, so it processes only a quarter of the sequence. Mask tokens are inserted only before the small decoder, which reconstructs the pixels of the full image; the loss is computed on the masked patches.
<span class="nb-credit">Source: He et al. (2021), <a href="https://arxiv.org/abs/2111.06377">Masked Autoencoders Are Scalable Vision Learners</a>, Fig. 1. CC BY 4.0.</span></figcaption>
</figure>

After pretraining the decoder is thrown away. A linear classifier on MAE's frozen features is less accurate than one on DINO's. To predict pixels, the features must also store details such as colour and texture, and the class is not easy to read from them with a linear layer. After fine-tuning, MAE reaches high accuracy, also with very large ViTs.

The same idea works for other kinds of data. The more the parts of an example repeat each other, the more must be hidden. In a video, neighbouring frames are almost the same, so VideoMAE hides around 90% of the patches. For speech, HuBERT hides stretches of the sound. It does not predict the sound itself but a group number: short pieces of sound are first sorted into groups by clustering, and the network predicts the group of each hidden piece.

### Predicting features instead of pixels

Exact pixels contain many details that say nothing about the content, such as the position of each blade of grass. Instead, a network can predict the *features* of the hidden patches. Several methods do this:

- **iBOT** combines masking with DINO. The student sees an image with hidden patches, the teacher sees the full image. For each hidden patch, the student must predict the probabilities over prototypes that the teacher gives for that patch. So the teacher turns patches into something like words, and it gets better at this during training. This is why the paper calls it an online tokenizer.
- **DINOv2** (Oquab et al. 2023) uses the DINO loss on the class token, the iBOT loss on the patch tokens, and a term that spreads the features of a batch apart. It trains on a much larger collection of images, selected automatically. With only a linear layer on its frozen features, it does well at classification, at segmentation (giving every pixel a class) and at depth estimation (saying how far away each pixel is). This made it a common general-purpose vision backbone.
- **DINOv3** (Siméoni et al. 2025) uses a ViT with 7 billion parameters and 1.7 billion images. Its authors report a problem: in such long training the features of single patches get worse, even while the features of the whole image keep improving. Their solution, *Gram anchoring*, compares every pair of patches in an image and keeps these similarities close to those given by the teacher at an earlier point of training.
- **I-JEPA** and **data2vec** also predict the features of the hidden part and not its pixels or words.

<figure class="nb-fig">
<img src="/assets/img/notebook/self-supervised-learning-ibot.png" alt="iBOT diagram. An image x gives two augmented views u (blue) and v (orange), each cut into a grid of patches. Masked token sequences, with hatched mask tokens, go to the student f_s, which has a [CLS] head and a patch head; unmasked sequences go to the teacher f_t, shaded as the online tokenizer, with the same two heads followed by stop-gradients. An EMA arrow points from student to teacher. On the right, a grey dashed cross labelled L_[CLS] compares the [CLS] outputs across views, and curved arrows labelled L_MIM compare the student's masked patch outputs with the teacher's patch outputs." loading="lazy">
<figcaption>Figure 10. The iBOT framework. Two augmented views u and v of an image are partly masked (hatched patches) and fed to the student f_s; the teacher f_t, an exponential moving average of the student, sees the unmasked views and acts as the online tokenizer. There are two losses: L_[CLS], DINO's cross-view loss on the [CLS] outputs, and L_MIM, which asks the student's patch outputs at the masked positions to match the teacher's patch distributions for the same view.
<span class="nb-credit">Source: Zhou et al. (2021), <a href="https://arxiv.org/abs/2111.07832">iBOT: Image BERT Pre-Training with Online Tokenizer</a>, Fig. 3. CC BY 4.0.</span></figcaption>
</figure>

## Next-token prediction is self-supervision

The most widely used SSL method is the one behind large [[Language Models|language models]]: predict the next token of a text from all tokens before it. For "the dog barked", the model sees "the" and must predict "dog", then sees "the dog" and must predict "barked". The labels are the text itself, shifted by one position. As a formula, training maximizes $$\sum_t \log p_\theta(w_t \mid w_{<t})$$, where $$w_t$$ is token number $$t$$, $$w_{<t}$$ are the tokens before it, and $$p_\theta$$ is the probability that the model with weights $$\theta$$ gives.

This differs from masked modelling in two ways. The model sees only the text on the left, so it can also write new text, one token after another. And every position gives a training signal, not just 15% of them.

To predict the next token well in all kinds of web text, a model needs grammar, facts, arithmetic and some programming. So one pretrained model is useful for very different tasks, often with written instructions in place of fine-tuning ([[In-Context Learning and Prompting]]). Its loss also falls in a predictable way as the model and the data grow ([[Pretraining and Scaling Laws]]). There are models that predict an image pixel by pixel or piece by piece in the same manner. But for learning image features, the joint-embedding and masked methods remain the main choices.

## How SSL representations are evaluated

A self-supervised encoder is trained in order to be used for other tasks. So it is judged by its accuracy on labelled tasks, not by its loss in pretraining. Losses of different methods cannot be compared anyway, because they measure different things. These are the usual tests, often done on ImageNet:

- **Linear probe.** Freeze the encoder, extract features $$h(x)$$, and train only a linear classifier (logistic regression) on top. This measures whether flat boundaries can separate the classes in feature space, that is, whether they are **linearly separable**. It is cheap, and there are few settings to tune, so comparisons are fairer. It is the number reported most often.
- **k-NN.** No training at all: classify a test image by a vote among its $$k$$ nearest training images in feature space, by cosine similarity ([[k-Nearest Neighbors]]). DINO used $$k = 20$$, with closer neighbours counting more. Here $$k$$ is almost the only setting. The test asks for more than a linear probe does: images of the same class must be close to each other, not just on the same side of a boundary.
- **Fine-tuning.** Continue training all weights on the labelled task. This measures how good a starting point the weights are. The ranking of methods can change: MAE is behind DINO with a linear probe but reaches high accuracy after fine-tuning.
- **Low-shot.** Fine-tune or probe with 1% or 10% of the labels, or with a few examples per class. This is the situation SSL is meant for: many unlabelled examples, few labels. [[Semi-Supervised Learning]] starts from the same situation.
- **Transfer.** Repeat the tests on other datasets and other tasks, such as finding objects or searching for similar images. An encoder for general use should not be judged only on the dataset it was pretrained on.

<figure class="nb-fig">
<div class="nb-widget" data-widget="knn" data-config='{"layout":"blobs","k":10,"regions":true,"names":["cat","dog","car"]}'></div>
<figcaption>Try it: think of the plane as a frozen 2-D feature space and the points as labelled training images. k-NN evaluation classifies a new image by its neighbours there. Drag the query and change k. Inside a tight cluster of one class, the vote stays the same whatever k is. Where clusters of different classes overlap, the vote changes with k. A good encoder gives tight, separate clusters.</figcaption>
</figure>

### Why the representations transfer

Why should features learned without labels be useful for a task with labels? For joint-embedding methods, there are two parts to the answer. The augmentations decide which changes the features should **ignore**. Preventing collapse forces the features to keep telling images apart, so they must record something about the **rest**. A dog is still a dog after cropping or a change of light. So what these features drop is not needed for the label "dog", and what they keep includes what is needed. A simple linear head can then be enough.

But the augmentations must fit the task. Random colour changes teach the features to ignore colour. That does little harm for recognizing cars, but a lot for telling ripe from unripe fruit. In the same way, features that ignore rotation cannot tell a 6 from a 9. Masked and next-token methods do not need such choices.

A second reason holds for all SSL methods. Since no labels are needed, pretraining can use far more examples, and more varied ones, than any labelled dataset has. Features learned from varied data also tend to suffer less when the test data differ from the training data ([[Distribution Shift]]).

## Complete and dimensional collapse

Collapse comes in two degrees:

- **Complete collapse**: all embeddings are (nearly) the same vector. A classifier on them can only guess.
- **Dimensional collapse**: the embeddings have $$d$$ numbers but vary in only a few directions, like points in space that all lie on one line. The encoder is still useful, but most of its dimensions carry nothing new. This happens even in contrastive methods (Jing et al. 2022). Two causes are strong augmentations and the tendency of gradient descent in deep networks to shrink directions that are little used.

To see either one, ask how much the embeddings vary in each direction. Take the embeddings $$z_1, \dots, z_n$$ of $$n$$ images that were not used in training, and compute their covariance matrix $$C = \frac{1}{n-1} \sum_i (z_i - \bar z)(z_i - \bar z)^\top$$, as in VICReg. Its [[Eigenvalues and Eigenvectors|eigenvectors]] are the main directions of variation found by [[Principal Component Analysis|PCA]], and each eigenvalue is the variance along one of them. Sort the eigenvalues from largest to smallest and plot them. This list is called the **spectrum**. Directions with an eigenvalue near 0 are not used. The axis in Figure 11 is logarithmic, because the values differ by factors of up to a million.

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
<figcaption>Figure 11. Covariance spectra of three artificial sets of 64-dimensional embeddings (4,000 random vectors each, made to show the three shapes). Healthy: the variance falls slowly and is spread over many directions. Dimensional collapse: 8 directions carry almost all the variance, and the rest contain only a little added noise, about 10⁻⁶. Complete collapse: every direction contains only this noise, so the total variance is about 10⁵ times smaller than the healthy case.</figcaption>
</figure>

A whole plot is awkward to record again and again during training, so people record one number that summarizes it. There are two common choices. Record one of them in every SSL run, because the loss alone does not show collapse: in BYOL, for example, a collapsing encoder has a very low loss.

**Effective rank** counts roughly how many directions are in use. It starts from the singular values $$\sigma_1, \sigma_2, \dots$$ of the table of embeddings, with one row per image ([[Singular Value Decomposition]]). Up to a common factor, they are the square roots of the eigenvalues above. Divide them by their sum, $$p_k = \sigma_k / \sum_j \sigma_j$$, so that they become shares that add up to 1, and compute $$\exp(-\sum_k p_k \log p_k)$$, the exponential of their [[Entropy|entropy]]. If four directions have equal shares of 0.25, the entropy is $$\log 4$$ and the result is 4. If the shares are 0.5, 0.5, 0 and 0, the entropy is $$\log 2$$ and the result is 2. For the spectra in Figure 11 it is about 32 for the healthy case and 8.6 for dimensional collapse. Garrido et al. (2023), who call this measure RankMe, found that when a method is trained with different settings, those with a higher effective rank usually also give a higher accuracy on later tasks. So it helps to choose settings without any labels.

Effective rank looks only at shares and not at sizes. In complete collapse all 64 directions have about the same tiny noise, so their shares are equal and the effective rank is near 64, which looks perfect. So always check the total variance (the sum of the eigenvalues) too.

**The standard deviation of each coordinate** is cheaper, and the SimSiam paper uses it. First divide every output by its length, so that all have length 1. The squares of the $$d$$ coordinates of such a vector add up to 1, so on average each square is $$1/d$$. If the vectors point evenly in all directions, each coordinate has mean 0, and its standard deviation is about $$1/\sqrt{d}$$. For $$d = 2048$$ that is about 0.022. If all outputs are the same vector, the standard deviation is 0. So a healthy run stays near $$1/\sqrt{d}$$, and a collapsing one falls towards 0.

## Check yourself

<details class="nb-check" markdown="1">
<summary markdown="span">MAE splits a 256 by 256 image into 16 by 16 patches and masks 75% of them. How many patches does the encoder see, and how much smaller are its attention matrices than with all patches?</summary>

There are $$256 / 16 = 16$$ patches per side, so $$16 \times 16 = 256$$ patches, and the encoder sees 25% of them, 64. An attention matrix has one entry per pair of tokens, so it shrinks from $$256^2 = 65{,}536$$ to $$64^2 = 4{,}096$$ entries, 16 times fewer. The layers that process each token separately become 4 times cheaper (see [Masked autoencoders (MAE)](#masked-autoencoders-mae)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Why can a joint-embedding method not be trained with the invariance loss $$\lVert f(x_1) - f(x_2) \rVert^2$$ alone?</summary>

A constant encoder $$f(x) = c$$ makes the loss exactly 0, its global minimum, while carrying no information about the input. So every joint-embedding method adds something against this: negatives, a student and a teacher that are treated differently, or a penalty when dimensions do not vary or copy each other (see [Joint embeddings and the collapse problem](#joint-embeddings-and-the-collapse-problem)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">Method A ends pretraining with a lower loss than method B. Does that mean A's features are better?</summary>

No. The losses of different SSL methods measure different things and are not comparable, and even within one method a low loss can mean collapse. Compare the encoders by their accuracy on the same labelled task, with a linear probe, k-NN, fine-tuning, or only a few labels (see [How SSL representations are evaluated](#how-ssl-representations-are-evaluated)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">You pretrain a contrastive encoder with strong colour jitter and then use it to tell ripe from unripe fruit. What could go wrong?</summary>

The augmentations define what the features learn to ignore. Strong colour jitter makes the features insensitive to colour, which is exactly the cue ripeness depends on, so a linear probe may do poorly. For such a task, use weaker colour changes or none, or use a masked method, which does not train the features to ignore colour (see [Why the representations transfer](#why-the-representations-transfer)).

</details>

<details class="nb-check" markdown="1">
<summary markdown="span">An EMA teacher uses momentum $$m = 0.99$$. Roughly how many recent student steps does it average over, and after how many steps does a student's weight halve?</summary>

The mean age of the students in the average is $$m/(1-m) = 0.99/0.01 = 99$$, about 100 steps. The weight of a student is multiplied by 0.99 at every step, so it halves after $$\ln 0.5 / \ln 0.99 \approx 69$$ steps (see [The EMA update and what it averages](#the-ema-update-and-what-it-averages)).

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
